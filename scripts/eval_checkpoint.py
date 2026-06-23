#!/usr/bin/env python3
"""Evaluate a saved VioPeru architecture checkpoint on a cached split.

CRITICAL (round 3): GTE activation (relu vs identity) and the inter-FC ReLU are
PARAMETER-FREE, so a checkpoint trained with ``identity`` loads cleanly into a
default ``relu`` model under ``strict=True`` yet computes a DIFFERENT function.
This script therefore reconstructs ``gte_activation`` / ``gte_hidden`` /
``gte_reduction`` from ``ckpt['args']`` (falling back to CLI only when absent)
and prints what it resolved, so the judged FP(87)/val(56) evaluation cannot be
silently wrong. It also supports consecutive-window aggregation so a windowed
judged recipe is evaluated with the same clip-level mean-probability rule.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from common import (
    DEFAULT_CACHE_ROOT,
    RESULTS_DIR,
    attach_cache_paths,
    build_items,
    limit_per_class,
    prediction_summary,
    save_manifest,
    write_json,
)
from model import build_vioperu_model
from train_eval import evaluate, make_loader
from windows import build_windowed_videos, evaluate_windowed


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True, choices=["rwf", "hockey", "movies", "vioperu"])
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--assumption-id", default="",
                    help="default empty: read assumption_id from the checkpoint args")
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--weights-path", default="")
    ap.add_argument("--allow-random-init", action="store_true")
    ap.add_argument("--sampling", default="", choices=["", "uniform30", "consecutive"],
                    help="override sampling; default reads it from the checkpoint args")
    # GTE fallbacks (used only when the checkpoint does not record them)
    ap.add_argument("--gte-reduction", type=int, default=16)
    ap.add_argument("--gte-hidden", type=int, default=0)
    ap.add_argument("--gte-activation", default="relu", choices=["relu", "identity"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--max-eval-per-class", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ck_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    # Reconstruct the architecture exactly as trained; checkpoint wins over CLI.
    res_hidden = ck_args.get("gte_hidden", args.gte_hidden)
    res_reduction = ck_args.get("gte_reduction", args.gte_reduction)
    res_activation = ck_args.get("gte_activation", args.gte_activation)
    res_sampling = args.sampling or ck_args.get("sampling", "uniform30")
    res_assumption = args.assumption_id or ck_args.get("assumption_id", "A0_sme010_gte_r16")
    print(f"[eval_checkpoint] resolved gte_hidden={res_hidden} gte_reduction={res_reduction} "
          f"gte_activation={res_activation} sampling={res_sampling} assumption_id={res_assumption}",
          flush=True)

    model = build_vioperu_model(
        pretrained=args.pretrained,
        weights_path=args.weights_path or None,
        allow_random_init=args.allow_random_init,
        gte_reduction=res_reduction,
        gte_hidden=(res_hidden if res_hidden and res_hidden > 0 else None),
        gte_activation=res_activation,
    ).to(device)
    model.load_state_dict(ckpt.get("model", ckpt), strict=True)

    items = build_items(args.dataset, args.eval_split, seed=args.seed)
    items = limit_per_class(items, args.max_eval_per_class or None, seed=args.seed)
    items = attach_cache_paths(items, Path(args.cache_root), res_assumption)
    out = Path(args.out) if args.out else (
        RESULTS_DIR / f"{Path(args.checkpoint).stem}_{args.dataset}_{args.eval_split}_raw_eval.json"
    )
    save_manifest(
        out.with_name(out.stem + "_manifest.json"),
        items,
        {"dataset": args.dataset, "split": args.eval_split, "assumption_id": res_assumption,
         "resolved_gte": {"hidden": res_hidden, "reduction": res_reduction, "activation": res_activation},
         "sampling": res_sampling},
    )

    if res_sampling == "consecutive":
        videos = build_windowed_videos(items, Path(args.cache_root), res_assumption)
        clip_rows, window_rows = evaluate_windowed(model, videos, device, amp=args.amp)
        summary = prediction_summary(clip_rows)
        raw = {
            "checkpoint": str(Path(args.checkpoint)), "dataset": args.dataset,
            "eval_split": args.eval_split, "sampling": "consecutive",
            "resolved_gte": {"hidden": res_hidden, "reduction": res_reduction, "activation": res_activation},
            "weight_metadata": model.weight_metadata, "summary": summary,
            "per_clip": clip_rows,
        }
        write_json(out, raw)
        write_json(out.with_name(out.stem + "_windows.json"),
                   {"checkpoint": str(Path(args.checkpoint)), "per_window": window_rows})
    else:
        loader = make_loader(items, args.batch_size, shuffle=False, workers=args.workers)
        criterion = nn.CrossEntropyLoss()
        summary, rows = evaluate(model, loader, criterion, device, amp=args.amp)
        raw = {
            "checkpoint": str(Path(args.checkpoint)), "dataset": args.dataset,
            "eval_split": args.eval_split, "sampling": "uniform30",
            "resolved_gte": {"hidden": res_hidden, "reduction": res_reduction, "activation": res_activation},
            "weight_metadata": model.weight_metadata,
            "summary": prediction_summary(rows), "loss_summary": summary, "per_clip": rows,
        }
        write_json(out, raw)
    print(raw["summary"], flush=True)


if __name__ == "__main__":
    main()
