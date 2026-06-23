#!/usr/bin/env python3
"""Build the deterministic seed-17 train-internal split of the 224 author-train clips.

round3/PLAN §3: a balanced 80/20 split of the authors' VioPeru *train* folder only
(112 Fight + 112 NonFight) into 180 fit (90/90) and 44 internal (22/22) clips,
grouped by source video, seed 17. The official val(56)/FP(87) sets are NEVER
touched. This split — not official val — drives every round-3 selection choice.

For VioPeru every train clip is a distinct source video, so grouping is at the
clip level; the windowed dataset keys on the video, so all windows of a video
necessarily land on the same side. The builder is deterministic and importable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from common import build_items
from guards import is_official_test_path

SUBROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = SUBROOT / "round3" / "internal_split.json"


def _path_sha1(path: str) -> str:
    return hashlib.sha1(str(Path(path).resolve()).encode("utf-8", "surrogateescape")).hexdigest()


def build_internal_split(seed: int = 17, train_fraction: float = 0.8) -> dict:
    items = build_items("vioperu", "train", seed=0)  # the 224 author-train clips
    # group by source video == clip path (one window-group per clip for VioPeru)
    by_label: dict[int, list] = {0: [], 1: []}
    for it in items:
        if is_official_test_path(it.path):
            raise SystemExit(f"author-train listing leaked an official-test path: {it.path}")
        by_label[int(it.label)].append(it)
    fit, internal = [], []
    per_class_counts = {}
    rng = random.Random(seed)
    for label in (0, 1):
        group = sorted(by_label[label], key=lambda x: x.path)
        shuffled = list(group)
        rng.shuffle(shuffled)
        n_fit = int(round(len(shuffled) * train_fraction))
        fit.extend(shuffled[:n_fit])
        internal.extend(shuffled[n_fit:])
        per_class_counts[label] = {"total": len(group), "fit": n_fit, "internal": len(shuffled) - n_fit}

    def row(it):
        return {"path": it.path, "label": int(it.label), "name": Path(it.path).name,
                "path_sha1": _path_sha1(it.path)}

    fit = sorted(fit, key=lambda x: x.path)
    internal = sorted(internal, key=lambda x: x.path)
    fit_paths = {r.path for r in fit}
    int_paths = {r.path for r in internal}
    overlap = fit_paths & int_paths
    if overlap:
        raise SystemExit(f"fit/internal overlap: {sorted(overlap)[:3]}")
    return {
        "purpose": "round-3 train-internal split (author-train only); selection evidence, NOT official val",
        "dataset": "vioperu",
        "source_split": "train",
        "seed": seed,
        "train_fraction": train_fraction,
        "group_by": "source_video(==clip for vioperu)",
        "counts": {
            "author_train_total": len(items),
            "fit": len(fit),
            "internal": len(internal),
            "per_class": {"NonFight": per_class_counts[0], "Fight": per_class_counts[1]},
        },
        "official_val_forbidden": True,
        "fp_set_forbidden": True,
        "fit": [row(it) for it in fit],
        "internal": [row(it) for it in internal],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    split = build_internal_split(seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    c = split["counts"]
    print(json.dumps({"out": args.out, "counts": c}, indent=2))


if __name__ == "__main__":
    main()
