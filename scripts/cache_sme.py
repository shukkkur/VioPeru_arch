#!/usr/bin/env python3
"""Cache SME pseudo-images as uint8 ``(10,3,224,224)`` arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from common import (
    DEFAULT_CACHE_ROOT,
    attach_cache_paths,
    build_items,
    limit_per_class,
    read_video_rgb,
    save_manifest,
)
from model.sme import (
    SMEConfig,
    frames_to_pseudo_images_uint8,
    make_raw_clip_uint8,
    uniform_frame_indices,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_fps(path: Path) -> float | None:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 0 else None


def _write_meta(cache_path: Path, item, config: SMEConfig, assumption_id: str,
                n_decoded: int, pseudo) -> None:
    """Additive per-clip provenance sidecar (does not affect the .npy output)."""
    idxs = uniform_frame_indices(n_decoded, config.clip_len).tolist()
    meta = {
        "source_path": item.path,
        "source_realpath": str(Path(item.path).resolve()),
        "source_sha256": _sha256_file(Path(item.path)),
        "decoded_frame_count": int(n_decoded),
        "fps": _probe_fps(Path(item.path)),
        "sampled_frame_indices": idxs,
        "shape": list(pseudo.shape),
        "dtype": str(pseudo.dtype),
        "distance_mode": config.distance,
        "threshold": config.threshold,
        "clip_len": config.clip_len,
        "size": config.size,
        "dilation_kernel": config.dilation_kernel,
        "dilation_iterations": config.dilation_iterations,
        "pseudo_rounding": config.pseudo_rounding,
        "assumption_id": assumption_id,
    }
    cache_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def cache_item(item, config: SMEConfig, overwrite: bool = False,
               assumption_id: str = "", write_meta: bool = False) -> dict:
    cache_path = Path(item.cache_path)
    if cache_path.exists() and not overwrite:
        arr = np.load(cache_path, mmap_mode="r")
        return {
            "path": item.path,
            "cache_path": str(cache_path),
            "status": "exists",
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
    frames = read_video_rgb(Path(item.path))
    raw_clip = make_raw_clip_uint8(frames, config)
    pseudo = frames_to_pseudo_images_uint8(raw_clip, config)
    if pseudo.shape != (10, 3, config.size, config.size):
        raise RuntimeError(f"bad pseudo-image shape for {item.path}: {pseudo.shape}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npy")
    np.save(tmp, pseudo)
    tmp.replace(cache_path)
    if write_meta:
        _write_meta(cache_path, item, config, assumption_id, len(frames), pseudo)
    return {
        "path": item.path,
        "cache_path": str(cache_path),
        "status": "written",
        "shape": list(pseudo.shape),
        "dtype": str(pseudo.dtype),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["rwf", "vioperu", "hockey", "movies"])
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--assumption-id", default="A0_sme010_gte_r16")
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--distance-mode", default="sqrt_mean_rgb_delta",
                    choices=["sqrt_mean_rgb_delta", "euclidean_rgb_delta"],
                    help="SME Eq.1 distance; sqrt_mean_rgb_delta is the round-1/A0 RMS "
                         "default (byte-reproducible), euclidean_rgb_delta is the paper-literal "
                         "sqrt(sum) form used by round-4 C1/EQV")
    ap.add_argument("--threshold", type=float, default=0.10)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--clip-len", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-per-class", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--manifest-dir", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    config = SMEConfig(clip_len=args.clip_len, size=args.size, threshold=args.threshold,
                       distance=args.distance_mode)
    cache_root = Path(args.cache_root)
    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else cache_root / args.assumption_id / "manifests"
    metadata = {
        "dataset": args.dataset,
        "assumption_id": args.assumption_id,
        "sme_config": config.__dict__,
        "seed": args.seed,
        "limit_per_class": args.limit_per_class,
    }
    for split in args.splits:
        raw_items = build_items(args.dataset, split, seed=args.seed)
        raw_items = limit_per_class(raw_items, args.limit_per_class or None, seed=args.seed)
        items = attach_cache_paths(raw_items, cache_root, args.assumption_id)
        print(f"[cache] {args.dataset}/{split}: {len(items)} clips", flush=True)
        t0 = time.perf_counter()
        statuses = []
        for idx, item in enumerate(items, 1):
            try:
                statuses.append(cache_item(item, config, overwrite=args.overwrite,
                                           assumption_id=args.assumption_id, write_meta=True))
            except Exception as exc:
                statuses.append(
                    {
                        "path": item.path,
                        "cache_path": item.cache_path,
                        "status": "error",
                        "error": repr(exc),
                    }
                )
                print(f"[cache][error] {item.path}: {exc}", flush=True)
            if idx % 50 == 0 or idx == len(items):
                written = sum(1 for s in statuses if s["status"] == "written")
                exists = sum(1 for s in statuses if s["status"] == "exists")
                errors = sum(1 for s in statuses if s["status"] == "error")
                print(
                    f"[cache] {idx}/{len(items)} written={written} exists={exists} errors={errors}",
                    flush=True,
                )
        elapsed = time.perf_counter() - t0
        split_metadata = dict(metadata)
        split_metadata.update(
            {
                "split": split,
                "elapsed_sec": elapsed,
                "status_counts": {
                    "written": sum(1 for s in statuses if s["status"] == "written"),
                    "exists": sum(1 for s in statuses if s["status"] == "exists"),
                    "error": sum(1 for s in statuses if s["status"] == "error"),
                },
                "statuses": statuses,
            }
        )
        manifest_path = manifest_dir / f"{args.dataset}_{split}.json"
        save_manifest(manifest_path, items, split_metadata)
        if split_metadata["status_counts"]["error"]:
            raise SystemExit(f"{split_metadata['status_counts']['error']} cache errors in {args.dataset}/{split}")


if __name__ == "__main__":
    main()
