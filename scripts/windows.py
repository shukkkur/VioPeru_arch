#!/usr/bin/env python3
"""Consecutive-window SME caching, dataset, and clip-level aggregation (round 3).

The paper operates on 30 CONSECUTIVE frames (SME on consecutive pairs, STE on
consecutive triplets, the real-time loop buffers 30 frames at 30 fps) but never
states how 30 frames are selected from a 5 s mixed-FPS clip for training. The A0
cache uniformly samples 30 indices across the whole video, which inflates
non-fight motion occupancy. This module supplies the alternative hypothesis
(round3/PLAN S1): decode the whole clip, cut it into 30-frame CONSECUTIVE
windows, train on one deterministic window per video per epoch, and evaluate by
mean of the per-window two-class probabilities (one row per video).

Single-variable invariant (S0 vs S1): the windowed SME pseudo-image uses the
SAME ``SMEConfig`` as A0 (distance ``sqrt_mean_rgb_delta``, threshold 0.10,
channel-mean pseudo, 3x3 dilation x12). ONLY the frame-selection step differs.
``a3_sme_config`` returns exactly A0's config and a unit test asserts equality.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from common import read_video_rgb
from model.sme import SMEConfig, frames_to_pseudo_images_uint8, resize_rgb_clip_uint8

A3_ASSUMPTION_ID = "A3_consec30"


def a3_sme_config() -> SMEConfig:
    """A0's exact SME configuration. Only frame selection differs in A3."""
    return SMEConfig()


def consecutive_window_starts(n_frames: int, clip_len: int = 30, stride: int = 30) -> list[int]:
    """Stride-``stride`` window starts plus an end-aligned ``n_frames-clip_len`` start.

    Every returned start ``s`` yields a window of exactly ``clip_len`` consecutive
    decoded frames ``[s, s+1, ..., s+clip_len-1]`` within ``[0, n_frames)``. Starts
    are unique and sorted. If ``n_frames < clip_len`` there is no valid start; the
    caller pads a single window (see :func:`compute_video_windows`).
    """
    if clip_len <= 0 or stride <= 0:
        raise ValueError("clip_len and stride must be positive")
    if n_frames < clip_len:
        return []  # handled by caller via repeat-padding
    last = n_frames - clip_len
    starts = set(range(0, last + 1, stride))
    starts.add(last)  # end-aligned tail window
    return sorted(starts)


def read_video_meta(path: Path) -> dict:
    """Frame count and FPS via OpenCV (``read_video_rgb`` returns neither)."""
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return {"fps": fps, "frame_count_meta": n_meta}


def _path_sha1(path: Path) -> str:
    return hashlib.sha1(str(Path(path).resolve()).encode("utf-8", "surrogateescape")).hexdigest()


def window_pseudo_images(frames: list[np.ndarray], start: int, config: SMEConfig) -> np.ndarray:
    """SME pseudo-images ``(10,3,224,224)`` uint8 for one consecutive window."""
    clip = np.stack([frames[start + k] for k in range(config.clip_len)], axis=0)
    if clip.dtype != np.uint8:
        clip = np.clip(clip, 0, 255).astype(np.uint8)
    clip = resize_rgb_clip_uint8(clip, config.size)
    pseudo = frames_to_pseudo_images_uint8(clip, config)
    if pseudo.shape != (config.clip_len // 3, 3, config.size, config.size):
        raise RuntimeError(f"bad pseudo shape {pseudo.shape} at start {start}")
    return pseudo


def compute_video_windows(path: Path, config: SMEConfig, stride: int = 30):
    """Return ``(stack uint8 (W,10,3,224,224), manifest)`` for one video.

    For ``n_frames >= clip_len`` every window is exactly 30 consecutive decoded
    frames. For ``n_frames < clip_len`` a single repeat-padded window is built
    (the same ``repeat_last`` policy the SME already uses) and flagged.
    """
    frames = read_video_rgb(Path(path))
    n = len(frames)
    meta = read_video_meta(Path(path))
    clip_len = config.clip_len
    starts = consecutive_window_starts(n, clip_len, stride)
    padded = False
    window_frame_indices: list[list[int]] = []
    pseudos: list[np.ndarray] = []
    if not starts:
        padded = True
        idxs = list(range(n)) + [n - 1] * (clip_len - n)
        clip = np.stack([frames[i] for i in idxs], axis=0)
        if clip.dtype != np.uint8:
            clip = np.clip(clip, 0, 255).astype(np.uint8)
        clip = resize_rgb_clip_uint8(clip, config.size)
        pseudos.append(frames_to_pseudo_images_uint8(clip, config))
        window_frame_indices.append(idxs)
        starts = [0]
    else:
        for s in starts:
            pseudos.append(window_pseudo_images(frames, s, config))
            window_frame_indices.append([s + k for k in range(clip_len)])
    stack = np.stack(pseudos, axis=0).astype(np.uint8, copy=False)
    manifest = {
        "source_path": str(Path(path).resolve()),
        "source_path_sha1": _path_sha1(Path(path)),
        "decoded_frame_count": int(n),
        "fps": meta["fps"],
        "frame_count_meta": meta["frame_count_meta"],
        "clip_len": int(clip_len),
        "stride": int(stride),
        "n_windows": int(stack.shape[0]),
        "window_starts": [int(s) for s in starts],
        "window_frame_indices": window_frame_indices,
        "padded_short_clip": bool(padded),
        "shape": list(stack.shape),
        "dtype": str(stack.dtype),
        "assumption_id": A3_ASSUMPTION_ID,
        "sme_config": config.__dict__,
    }
    return stack, manifest


def select_epoch_window(n_windows: int, epoch: int) -> int:
    """Deterministic epoch-dependent single-window index (epoch is 1-indexed).

    Cycles through a video's windows across epochs so every window is visited.
    """
    if n_windows <= 0:
        raise ValueError("n_windows must be positive")
    return (int(epoch) - 1) % n_windows


@dataclass(frozen=True)
class WindowedVideo:
    path: str
    label: int
    cache_path: str
    n_windows: int
    window_starts: tuple[int, ...]


class WindowedCacheDataset(Dataset):
    """Per-video dataset over consecutive-window caches ``(W,10,3,224,224)`` uint8.

    ``mode='train_single'``: one window per video per epoch (deterministic via
    :func:`select_epoch_window`); ``__getitem__`` returns one ``(10,3,224,224)``
    window so the optimizer step count equals one-sample-per-video (identical to
    uniform30). ``mode='eval_all'`` / ``'train_mil'``: returns the full window
    stack for that video (variable W); aggregation/MIL is done by the loop.
    """

    def __init__(self, videos: list[WindowedVideo], mode: str) -> None:
        if mode not in ("train_single", "eval_all", "train_mil"):
            raise ValueError(f"bad mode {mode!r}")
        self.videos = list(videos)
        self.mode = mode
        self._epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.videos)

    def __getitem__(self, idx: int):
        v = self.videos[idx]
        cache = Path(v.cache_path)
        if not cache.exists():
            raise FileNotFoundError(f"missing windowed cache for {v.path}: {cache}")
        if self.mode == "train_single":
            arr = np.load(cache, mmap_mode="r")
            sel = select_epoch_window(arr.shape[0], self._epoch)
            window = np.array(arr[sel])  # writable copy out of the read-only mmap
            if window.shape != (10, 3, 224, 224):
                raise ValueError(f"bad window shape {window.shape} for {cache}")
            return torch.from_numpy(window), int(v.label), v.path, int(v.window_starts[sel])
        arr = np.ascontiguousarray(np.load(cache))
        if arr.ndim != 5 or arr.shape[1:] != (10, 3, 224, 224):
            raise ValueError(f"bad stack shape {arr.shape} for {cache}")
        return torch.from_numpy(arr), int(v.label), v.path, list(v.window_starts)


def collate_train_single(batch):
    """3-tuple ``(x,(B,10,3,224,224), y, paths)`` so the uniform30 ``train_epoch``
    consumes it unchanged. The per-epoch window choice is deterministic
    (:func:`select_epoch_window`) and recorded in run metadata, so it needs no
    per-batch plumbing."""
    xs, ys, paths, _starts = zip(*batch)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long), list(paths)


def train_epoch_mil(model, videos, optimizer, criterion, device, batch_size: int,
                    amp: bool, batch_scheduler=None, grad_clip: float = 0.0,
                    reapply_bn=None):
    """All-window MIL training epoch (diagnostic policy ``all_mil``).

    Per video, all windows are forwarded and their logits mean-pooled to ONE
    per-video logit; videos are grouped into batches of ``batch_size`` so the
    optimizer-step count equals one-step-per-video-batch (NOT per-window) — this
    preserves the step semantics rather than silently flattening windows.
    """
    model.train()
    if reapply_bn is not None:
        reapply_bn()
    ds = WindowedCacheDataset(videos, mode="train_mil")
    order = torch.randperm(len(ds)).tolist()
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    total_loss, total, correct = 0.0, 0, 0
    lr_applied: list[float] = []
    for b0 in range(0, len(order), batch_size):
        idxs = order[b0:b0 + batch_size]
        lr_applied.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        logits_list, ys = [], []
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            for j in idxs:
                stack, label, _path, _starts = ds[j]
                x = stack.to(device, non_blocking=True)
                wl = model(x)                       # (W,2)
                logits_list.append(wl.mean(dim=0, keepdim=True))  # (1,2) MIL-mean
                ys.append(int(label))
            batch_logits = torch.cat(logits_list, dim=0)          # (B,2)
            y = torch.tensor(ys, dtype=torch.long, device=device)
            loss = criterion(batch_logits, y)
        scaler.scale(loss).backward()
        if grad_clip and grad_clip > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if batch_scheduler is not None:
            batch_scheduler.step()
        total_loss += float(loss.detach().item()) * len(idxs)
        correct += int((batch_logits.detach().argmax(dim=1) == y).sum().item())
        total += len(idxs)
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "n": total,
        "lr_start": lr_applied[0] if lr_applied else None,
        "lr_min": min(lr_applied) if lr_applied else None,
        "lr_max": max(lr_applied) if lr_applied else None,
        "lr_end": float(optimizer.param_groups[0]["lr"]),
    }


@torch.inference_mode()
def evaluate_windowed(model, videos: list[WindowedVideo], device, amp: bool = False):
    """Clip-level eval by mean of per-window two-class softmax probabilities.

    Returns ``(clip_rows, window_rows)``. Exactly one clip row per video; every
    window also retained. Windows of a video are run together (variable W) so no
    cross-video flattening occurs.
    """
    model.eval()
    clip_rows: list[dict] = []
    window_rows: list[dict] = []
    ds = WindowedCacheDataset(videos, mode="eval_all")
    for i in range(len(ds)):
        stack, label, path, starts = ds[i]
        x = stack.to(device, non_blocking=True)  # (W,10,3,224,224) uint8
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(x)                    # (W,2)
        probs = torch.softmax(logits.float(), dim=1)  # (W,2)
        for w in range(probs.shape[0]):
            window_rows.append({
                "path": path, "label": int(label), "window_index": int(w),
                "window_start": int(starts[w]),
                "logits": [float(v) for v in logits[w].float().cpu().tolist()],
                "scores": [float(v) for v in probs[w].cpu().tolist()],
                "prob_violence": float(probs[w, 1].cpu().item()),
            })
        mean_prob = probs.mean(dim=0)            # (2,) mean over windows
        pred = int(torch.argmax(mean_prob).item())
        clip_rows.append({
            "path": path, "label": int(label),
            "n_windows": int(probs.shape[0]),
            "scores": [float(v) for v in mean_prob.cpu().tolist()],
            "prob_violence": float(mean_prob[1].cpu().item()),
            "pred": pred,
        })
    return clip_rows, window_rows


def sidecar_meta_path(cache_path: Path) -> Path:
    """Per-video provenance sidecar next to the ``.npy`` stack."""
    cache_path = Path(cache_path)
    return cache_path.with_name(cache_path.stem + ".meta.json")


def build_windowed_videos(items, cache_root: Path, assumption_id: str) -> list[WindowedVideo]:
    """Attach windowed-cache paths; read true per-video window starts from the sidecar."""
    import json

    from common import cache_file_for

    out: list[WindowedVideo] = []
    for it in items:
        cp = cache_file_for(Path(cache_root), assumption_id, it)
        if not Path(cp).exists():
            raise FileNotFoundError(f"missing windowed cache for {it.path}: {cp}")
        arr = np.load(cp, mmap_mode="r")
        n_w = int(arr.shape[0])
        meta_path = sidecar_meta_path(cp)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            starts = tuple(int(s) for s in meta.get("window_starts", range(n_w)))
            if len(starts) != n_w:
                raise ValueError(
                    f"sidecar window count {len(starts)} != stack windows {n_w} for {cp}"
                )
        else:
            starts = tuple(range(n_w))  # index fallback; caching always writes the sidecar
        out.append(WindowedVideo(it.path, int(it.label), str(cp), n_w, starts))
    return out
