#!/usr/bin/env python3
"""Hard guards that keep the official VioPeru val/FP sets out of training.

Round 3 cannot restore test blindness (earlier rounds already observed val/FP),
but every NEW choice must be train-only. These guards make it structurally
impossible for a screen/judged-training entrypoint to ingest official-test paths.
"""

from __future__ import annotations

from pathlib import Path

FORBIDDEN_SUBSTRINGS = (
    "datasets/vioperu/val/",
    "false_positives_validation",
)


def is_official_test_path(path: str) -> bool:
    rp = str(Path(path).resolve()).replace("\\", "/")
    return any(tok in rp for tok in FORBIDDEN_SUBSTRINGS)


def reject_official_test_paths(paths, context: str = "training") -> None:
    """Raise SystemExit if any path is under the official val or FP folders."""
    bad = [p for p in paths if is_official_test_path(p)]
    if bad:
        raise SystemExit(
            f"GUARD[{context}]: {len(bad)} official-test path(s) reached a train-only "
            f"entrypoint, e.g. {bad[:3]}. Official val/FP must never select recipe, "
            f"checkpoint, epoch, threshold, sampling, optimizer, head, or augmentation."
        )
