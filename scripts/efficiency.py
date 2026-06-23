#!/usr/bin/env python3
"""Measure cached-forward and raw-frames-to-logits latency on the local GPU."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS_DIR, write_json
from model import SMEConfig, build_vioperu_model, frames_to_pseudo_images_uint8


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_cached_forward(model, device: torch.device, warmup: int, iters: int) -> list[float]:
    x = torch.randint(0, 256, (1, 10, 3, 224, 224), dtype=torch.uint8, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        sync(device)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            sync(device)
            times.append(time.perf_counter() - t0)
    return times


def timed_raw_e2e(model, device: torch.device, config: SMEConfig, warmup: int, iters: int) -> list[float]:
    frames = np.random.randint(0, 256, (config.clip_len, config.size, config.size, 3), dtype=np.uint8)
    with torch.inference_mode():
        for _ in range(warmup):
            pseudo = frames_to_pseudo_images_uint8(frames, config)
            x = torch.from_numpy(pseudo).unsqueeze(0).to(device)
            _ = model(x)
        sync(device)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            pseudo = frames_to_pseudo_images_uint8(frames, config)
            x = torch.from_numpy(pseudo).unsqueeze(0).to(device)
            _ = model(x)
            sync(device)
            times.append(time.perf_counter() - t0)
    return times


def summarize(times: list[float]) -> dict:
    arr = np.asarray(times, dtype=np.float64)
    return {
        "iters": int(arr.size),
        "mean_ms": float(arr.mean() * 1000.0),
        "median_ms": float(np.median(arr) * 1000.0),
        "p95_ms": float(np.percentile(arr, 95) * 1000.0),
        "clips_per_sec_mean": float(1.0 / arr.mean()),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS_DIR / "efficiency.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights-path", default="")
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--allow-random-init", action="store_true")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.10)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = build_vioperu_model(
        pretrained=args.pretrained,
        weights_path=args.weights_path or None,
        allow_random_init=args.allow_random_init or not args.pretrained,
    ).to(device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    config = SMEConfig(threshold=args.threshold)
    cached_times = timed_cached_forward(model, device, args.warmup, args.iters)
    raw_times = timed_raw_e2e(model, device, config, args.warmup, args.iters)
    peak = None
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) / 1024**3
    result = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "weight_metadata": model.weight_metadata,
        "cached_pseudo_model_forward": summarize(cached_times),
        "raw_30_rgb_to_logits_excluding_decode": summarize(raw_times),
        "paper_latency_s_per_30fr": 0.072,
        "peak_vram_gb": peak,
        "notes": [
            "Raw timing starts from already-decoded/resized RGB frames and includes cv2 SME morphology plus model forward.",
            "Cached timing uses uint8 (10,3,224,224) pseudo-images already in GPU memory.",
        ],
    }
    write_json(Path(args.out), result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
