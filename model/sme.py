"""Spatial Motion Extractor (SME) preprocessing.

The paper specifies zero trainable parameters: frame differencing, binary
motion masking, morphological dilation, and a dot product with the next RGB
frame. The output used for training is the cached STE pseudo-image tensor
with shape ``(10, 3, 224, 224)`` and dtype ``uint8``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SMEConfig:
    clip_len: int = 30
    size: int = 224
    threshold: float = 0.10
    dilation_kernel: int = 3
    dilation_iterations: int = 12
    pad_mode: str = "repeat_last"
    distance: str = "sqrt_mean_rgb_delta"
    pseudo_rounding: str = "round"


def uniform_frame_indices(n_frames: int, clip_len: int) -> np.ndarray:
    """Return clip_len indices uniformly spanning the decoded clip."""
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    if clip_len <= 0:
        raise ValueError("clip_len must be positive")
    if n_frames == 1:
        return np.zeros((clip_len,), dtype=np.int64)
    return np.rint(np.linspace(0, n_frames - 1, clip_len)).astype(np.int64)


def resize_rgb_clip_uint8(frames: np.ndarray, size: int) -> np.ndarray:
    """Resize a ``T,H,W,3`` RGB uint8 clip using torch bilinear semantics.

    This mirrors the resizing path in ``week1_abaw/scripts/eval_rwf_clip.py``
    without applying ImageNet normalization before SME.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected T,H,W,3 RGB frames, got shape {frames.shape}")
    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    x = x.float()
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    x = x.clamp_(0.0, 255.0).round_().to(torch.uint8)
    return x.permute(0, 2, 3, 1).contiguous().numpy()


def make_raw_clip_uint8(frames: list[np.ndarray], config: SMEConfig) -> np.ndarray:
    """Sample and resize decoded RGB frames for SME.

    The first assumption set uses a single 30-frame clip uniformly sampled
    over the full video, then resized to 224x224 before motion extraction.
    """
    if not frames:
        raise ValueError("cannot make a clip from an empty frame list")
    idxs = uniform_frame_indices(len(frames), config.clip_len)
    clip = np.stack([frames[int(i)] for i in idxs], axis=0)
    if clip.dtype != np.uint8:
        clip = np.clip(clip, 0, 255).astype(np.uint8)
    return resize_rgb_clip_uint8(clip, config.size)


def _motion_mask(prev_rgb: np.ndarray, next_rgb: np.ndarray, config: SMEConfig) -> np.ndarray:
    prev = prev_rgb.astype(np.float32) / 255.0
    nxt = next_rgb.astype(np.float32) / 255.0
    delta = nxt - prev
    if config.distance == "sqrt_mean_rgb_delta":
        # Round-1 locked default (RMS over RGB). This exact line keeps the A0
        # cache byte-reproducible; do not alter it.
        d = np.sqrt(np.mean(delta * delta, axis=2))
    elif config.distance == "euclidean_rgb_delta":
        # Paper Eq.1 literal: d_t = sqrt(sum_i (F^i_{t+1} - F^i_t)^2) over RGB.
        # In exact arithmetic d_euclidean = sqrt(3) * d_rms, so euclidean@(0.10*sqrt(3))
        # reproduces rms@0.10 bit-for-bit on uint8-quantized clips (round-4 EQV proof);
        # euclidean@0.10 is the denser literal-threshold candidate C1.
        d = np.sqrt(np.sum(delta * delta, axis=2))
    else:
        raise ValueError(f"unsupported SME distance: {config.distance}")
    mask = (d > config.threshold).astype(np.uint8)
    kernel = np.ones((config.dilation_kernel, config.dilation_kernel), dtype=np.uint8)
    dilated = cv2.dilate(mask, kernel, iterations=config.dilation_iterations)
    return (dilated > 0).astype(np.uint8)


def frames_to_motion_frames_uint8(frames: np.ndarray, config: SMEConfig) -> np.ndarray:
    """Convert a resized RGB clip to 30 motion-highlighted RGB frames.

    Thirty input frames produce 29 consecutive differences. The missing last
    motion frame is padded by repeating the final computed motion frame.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected T,H,W,3 RGB frames, got shape {frames.shape}")
    if frames.shape[0] < 2:
        raise ValueError("SME requires at least two frames")
    motion = []
    for t in range(frames.shape[0] - 1):
        mask = _motion_mask(frames[t], frames[t + 1], config)
        motion.append(frames[t + 1] * mask[:, :, None])
    if config.pad_mode != "repeat_last":
        raise ValueError(f"unsupported SME pad mode: {config.pad_mode}")
    while len(motion) < config.clip_len:
        motion.append(motion[-1].copy())
    if len(motion) > config.clip_len:
        motion = motion[: config.clip_len]
    return np.stack(motion, axis=0).astype(np.uint8, copy=False)


def motion_frames_to_pseudo_images_uint8(motion_frames: np.ndarray, config: SMEConfig) -> np.ndarray:
    """Build STE pseudo-images from 30 motion RGB frames.

    Frames are grouped into 10 non-overlapping triplets. Each RGB motion frame
    is channel-averaged to one grayscale channel; the three grayscale frames in
    the triplet become the three channels of one pseudo-image.
    """
    if motion_frames.shape[0] != config.clip_len:
        raise ValueError(f"expected {config.clip_len} motion frames, got {motion_frames.shape[0]}")
    if motion_frames.ndim != 4 or motion_frames.shape[-1] != 3:
        raise ValueError(f"expected T,H,W,3 motion frames, got shape {motion_frames.shape}")
    slots = config.clip_len // 3
    if slots * 3 != config.clip_len:
        raise ValueError("clip_len must be divisible by 3 for STE grouping")
    grouped = motion_frames.reshape(slots, 3, motion_frames.shape[1], motion_frames.shape[2], 3)
    gray = grouped.astype(np.float32).mean(axis=-1)
    if config.pseudo_rounding == "round":
        gray = np.rint(gray)
    elif config.pseudo_rounding != "floor":
        raise ValueError(f"unsupported pseudo rounding: {config.pseudo_rounding}")
    return np.clip(gray, 0, 255).astype(np.uint8)


def frames_to_pseudo_images_uint8(frames: np.ndarray, config: SMEConfig) -> np.ndarray:
    """Convert resized RGB frames directly to cached STE pseudo-images."""
    motion = frames_to_motion_frames_uint8(frames, config)
    return motion_frames_to_pseudo_images_uint8(motion, config)


# ---------------------------------------------------------------------------
# Week-4 Round-2 ADDITIVE soft grayscale SME (paper-literal D1+D2). These are
# NEW functions; every function above is byte-identical to the locked source so
# the A0 (binary) cache stays byte-reproducible. The paper (Sensors 2024 24,668
# §3.2) gives a GRAYSCALE d_t (Eq.1, no threshold/binarize anywhere in the text),
# grayscale dilation -> b_t, and M_t = F_{t+1}·b_t. Eq.2's formula is a channel
# SUM while its prose says "average": S1 uses the mean (prose), S2 the sum (3x
# mean) via a loader multiplier. Output stays float32 (no uint8 rounding).
# ---------------------------------------------------------------------------

def soft_motion_map_float32(prev_rgb: np.ndarray, next_rgb: np.ndarray, config: SMEConfig) -> np.ndarray:
    """Soft grayscale motion map ``b`` in [0,1] (no threshold, no binarization).

    ``d`` is the normalized Euclidean distance over RGB,
    ``sqrt(sum_rgb((next/255 - prev/255)^2)) / sqrt(3)``, which is mathematically
    identical to the normalized RMS used by B0 and bounded to [0,1]
    (transform-control proves equality to <=1e-7). ``b`` is the *grayscale*
    (local-maximum) dilation of ``d`` with a 3x3 all-ones kernel for
    ``dilation_iterations`` iterations.
    """
    prev = prev_rgb.astype(np.float32) / np.float32(255.0)
    nxt = next_rgb.astype(np.float32) / np.float32(255.0)
    delta = nxt - prev
    d = np.sqrt(np.sum(delta * delta, axis=2)) / np.sqrt(np.float32(3.0))
    d = d.astype(np.float32)
    kernel = np.ones((config.dilation_kernel, config.dilation_kernel), dtype=np.float32)
    b = cv2.dilate(d, kernel, iterations=config.dilation_iterations)
    return b.astype(np.float32, copy=False)


def frames_to_soft_motion_frames_float32(frames: np.ndarray, config: SMEConfig) -> np.ndarray:
    """Resized RGB clip -> 30 soft motion frames ``M_t`` (float32, range 0..255).

    ``M_t = F_{t+1} * b_t`` (b broadcast over the 3 RGB channels). 30 frames give
    29 motion frames; the 30th repeats the final motion frame (B0 ``repeat_last``).
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected T,H,W,3 RGB frames, got shape {frames.shape}")
    if frames.shape[0] < 2:
        raise ValueError("soft SME requires at least two frames")
    motion = []
    for t in range(frames.shape[0] - 1):
        b = soft_motion_map_float32(frames[t], frames[t + 1], config)
        m = frames[t + 1].astype(np.float32) * b[:, :, None]
        motion.append(m.astype(np.float32, copy=False))
    if config.pad_mode != "repeat_last":
        raise ValueError(f"unsupported SME pad mode: {config.pad_mode}")
    while len(motion) < config.clip_len:
        motion.append(motion[-1].copy())
    if len(motion) > config.clip_len:
        motion = motion[: config.clip_len]
    return np.stack(motion, axis=0).astype(np.float32, copy=False)


def soft_motion_frames_to_pseudo_float32(motion_frames: np.ndarray, config: SMEConfig) -> np.ndarray:
    """30 soft motion frames -> ``(10,3,224,224)`` float32 pseudo-images.

    Eq.2 channel **mean** (paper prose "average"), no rounding and no clipping.
    Three consecutive grayscale motion frames become the three channels of one
    pseudo-image (identical grouping to B0).
    """
    if motion_frames.shape[0] != config.clip_len:
        raise ValueError(f"expected {config.clip_len} motion frames, got {motion_frames.shape[0]}")
    if motion_frames.ndim != 4 or motion_frames.shape[-1] != 3:
        raise ValueError(f"expected T,H,W,3 motion frames, got shape {motion_frames.shape}")
    slots = config.clip_len // 3
    if slots * 3 != config.clip_len:
        raise ValueError("clip_len must be divisible by 3 for STE grouping")
    grouped = motion_frames.reshape(slots, 3, motion_frames.shape[1], motion_frames.shape[2], 3)
    pseudo = grouped.astype(np.float32).mean(axis=-1)
    return pseudo.astype(np.float32, copy=False)


def frames_to_soft_pseudo_float32(frames: np.ndarray, config: SMEConfig) -> np.ndarray:
    """Convert a resized RGB clip directly to float32 soft-mean pseudo-images."""
    motion = frames_to_soft_motion_frames_float32(frames, config)
    return soft_motion_frames_to_pseudo_float32(motion, config)
