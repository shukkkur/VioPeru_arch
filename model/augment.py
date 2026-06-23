"""Train-only clip-consistent augmentation for cached SME pseudo-images.

Round-2 robustness addition (NOT a paper-stated detail). The paper's only
augmentation paragraph (Sensors 2024 24 668 sec 4.3.3) describes the
SepConvLSTM comparator, not the proposal. This module implements the exact
augmentation preregistered in round2/PLAN.md sec 3.3.

Every sampled spatial and intensity parameter is sampled ONCE per clip and
applied identically across the whole ``(10, 3, 224, 224)`` pseudo-image tensor
(the 10 temporal slots are treated as a 4D batch so torchvision's functional
transforms apply the same operation to each slot). Evaluation never augments.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


@dataclass(frozen=True)
class ClipAugmentConfig:
    """Preregistered VioPeru train-only augmentation (PLAN.md sec 3.3)."""

    enabled: bool = False
    hflip_p: float = 0.5
    rrc_scale_lo: float = 0.75
    rrc_scale_hi: float = 1.0
    rrc_ratio_lo: float = 0.9
    rrc_ratio_hi: float = 1.1
    rrc_size: int = 224
    rotation_deg: float = 7.0  # uniform in [-deg, +deg]
    rotation_fill: float = 0.0
    brightness_lo: float = 0.8
    brightness_hi: float = 1.2
    contrast_lo: float = 0.8
    contrast_hi: float = 1.2
    blur_p: float = 0.2
    blur_sigma_lo: float = 0.1
    blur_sigma_hi: float = 2.0
    blur_kernel: int = 9  # unspecified implementation detail; odd kernel for sigma<=2

    def to_dict(self) -> dict:
        return asdict(self)


def _uniform(gen: torch.Generator, lo: float, hi: float) -> float:
    return float(lo + (hi - lo) * torch.rand((), generator=gen).item())


def _rrc_params(height: int, width: int, scale, ratio, gen: torch.Generator):
    """Replicate torchvision RandomResizedCrop.get_params with our generator.

    Using our own generator keeps the whole augmentation deterministic and
    independent of any process-global RNG / DataLoader worker state.
    """
    area = float(height * width)
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target_area = area * _uniform(gen, scale[0], scale[1])
        aspect = math.exp(_uniform(gen, log_ratio[0], log_ratio[1]))
        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))
        if 0 < w <= width and 0 < h <= height:
            i = int(torch.randint(0, height - h + 1, (1,), generator=gen).item())
            j = int(torch.randint(0, width - w + 1, (1,), generator=gen).item())
            return i, j, h, w
    # Fallback: center crop matching the input aspect ratio.
    in_ratio = width / height
    if in_ratio < ratio[0]:
        w = width
        h = int(round(w / ratio[0]))
    elif in_ratio > ratio[1]:
        h = height
        w = int(round(h * ratio[1]))
    else:
        w = width
        h = height
    i = (height - h) // 2
    j = (width - w) // 2
    return i, j, h, w


def augment_clip(clip: torch.Tensor, cfg: ClipAugmentConfig, gen: torch.Generator):
    """Augment one clip ``(10, 3, H, W)`` float tensor in 0..255 range.

    Returns ``(augmented_clip, params)`` where ``params`` records every sampled
    value so a run is fully auditable. All sampled parameters are shared across
    the 10 slots and 3 channels.
    """
    if clip.ndim != 4 or clip.shape[0] != 10 or clip.shape[1] != 3:
        raise ValueError(f"expected (10,3,H,W) clip, got {tuple(clip.shape)}")
    x = clip
    params: dict = {}

    # --- geometric (shared across all 10 slots) ---
    do_flip = bool(torch.rand((), generator=gen).item() < cfg.hflip_p)
    if do_flip:
        x = TF.hflip(x)
    params["hflip"] = do_flip

    h_in, w_in = int(x.shape[-2]), int(x.shape[-1])
    i, j, ch, cw = _rrc_params(
        h_in, w_in,
        (cfg.rrc_scale_lo, cfg.rrc_scale_hi),
        (cfg.rrc_ratio_lo, cfg.rrc_ratio_hi),
        gen,
    )
    x = TF.resized_crop(
        x, i, j, ch, cw, [cfg.rrc_size, cfg.rrc_size],
        interpolation=InterpolationMode.BILINEAR, antialias=True,
    )
    params["rrc_top_left_h_w"] = [i, j, ch, cw]

    angle = _uniform(gen, -cfg.rotation_deg, cfg.rotation_deg)
    x = TF.rotate(
        x, angle, interpolation=InterpolationMode.BILINEAR,
        fill=float(cfg.rotation_fill),
    )
    params["rotation_deg"] = angle

    # --- intensity (shared scalars; references computed over the whole clip) ---
    brightness = _uniform(gen, cfg.brightness_lo, cfg.brightness_hi)
    x = x * brightness
    params["brightness"] = brightness

    contrast = _uniform(gen, cfg.contrast_lo, cfg.contrast_hi)
    mean = x.mean()
    x = (x - mean) * contrast + mean
    params["contrast"] = contrast

    do_blur = bool(torch.rand((), generator=gen).item() < cfg.blur_p)
    if do_blur:
        sigma = _uniform(gen, cfg.blur_sigma_lo, cfg.blur_sigma_hi)
        x = TF.gaussian_blur(x, kernel_size=cfg.blur_kernel, sigma=sigma)
        params["blur_sigma"] = sigma
    else:
        params["blur_sigma"] = None

    x = x.clamp(0.0, 255.0)
    return x, params


def augment_batch(batch: torch.Tensor, cfg: ClipAugmentConfig, gen: torch.Generator):
    """Augment a ``(B, 10, 3, H, W)`` float batch, one independent draw per clip."""
    if not cfg.enabled:
        return batch, []
    out = []
    all_params = []
    for b in range(batch.shape[0]):
        aug, params = augment_clip(batch[b], cfg, gen)
        out.append(aug)
        all_params.append(params)
    return torch.stack(out, dim=0), all_params
