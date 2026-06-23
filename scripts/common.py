#!/usr/bin/env python3
"""Shared utilities for VioPeru architecture reproduction scripts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
SUBPROJECT_ROOT = SCRIPT_DIR.parent
REPO_ROOT = SUBPROJECT_ROOT.parents[2]
ROUND1_ROOT = SUBPROJECT_ROOT / "round1"
RESULTS_DIR = ROUND1_ROOT / "results"
DEFAULT_CACHE_ROOT = SUBPROJECT_ROOT / "cache"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_eval_helper = _load_module(
    "week1_eval_rwf_clip",
    REPO_ROOT / "runs" / "week1_abaw" / "scripts" / "eval_rwf_clip.py",
)
read_video_rgb = _eval_helper.read_video_rgb
view_starts = _eval_helper.view_starts
week1_list_videos = _eval_helper.list_videos

_week3_common = _load_module(
    "week3_common",
    REPO_ROOT / "runs" / "week3_experiments" / "week3_common.py",
)
write_json = _week3_common.write_json
stats = _week3_common.stats
roc_auc = _week3_common.roc_auc
overfit_gate = _week3_common.overfit_gate


MODEL_PARENT = str(SUBPROJECT_ROOT)
if MODEL_PARENT not in sys.path:
    sys.path.insert(0, MODEL_PARENT)


VIDEO_EXTS = (
    "*.avi",
    "*.AVI",
    "*.mp4",
    "*.MP4",
    "*.mpg",
    "*.MPG",
    "*.mpeg",
    "*.MPEG",
    "*.mov",
    "*.MOV",
    "*.mkv",
    "*.MKV",
)


@dataclass(frozen=True)
class VideoItem:
    path: str
    label: int
    dataset: str
    split: str
    cache_path: str | None = None

    @property
    def path_obj(self) -> Path:
        return Path(self.path)


def project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def path_id(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(REPO_ROOT.resolve())
    except ValueError:
        rel = path.resolve()
    return hashlib.sha1(str(rel).encode("utf-8", errors="surrogateescape")).hexdigest()


def list_video_files(directory: Path) -> list[Path]:
    directory = Path(directory)
    files = list(week1_list_videos(directory))
    seen = {p.resolve() for p in files}
    for pattern in VIDEO_EXTS:
        for path in directory.glob(pattern):
            if path.resolve() not in seen:
                files.append(path)
                seen.add(path.resolve())
    return sorted(files)


def _class_dir_items(root: Path, dataset: str, split: str) -> list[VideoItem]:
    out: list[VideoItem] = []
    for class_name, label in (("NonFight", 0), ("Fight", 1)):
        class_dir = root / split / class_name
        for path in list_video_files(class_dir):
            out.append(VideoItem(str(path), label, dataset, split))
    return sorted(out, key=lambda x: x.path)


def _stratified_split(items: list[VideoItem], seed: int, train_fraction: float = 0.8):
    by_label: dict[int, list[VideoItem]] = {0: [], 1: []}
    for item in items:
        by_label[int(item.label)].append(item)
    rng = random.Random(seed)
    train: list[VideoItem] = []
    val: list[VideoItem] = []
    for label, label_items in by_label.items():
        shuffled = list(label_items)
        rng.shuffle(shuffled)
        n_train = int(round(len(shuffled) * train_fraction))
        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train:])
    return sorted(train, key=lambda x: x.path), sorted(val, key=lambda x: x.path)


def build_items(dataset: str, split: str, seed: int = 0) -> list[VideoItem]:
    dataset = dataset.lower()
    split = split.lower()
    if dataset == "rwf":
        return _class_dir_items(REPO_ROOT / "datasets" / "RWF-2000", "rwf", split)
    if dataset == "vioperu":
        if split == "fp":
            root = REPO_ROOT / "datasets" / "vioperu" / "false_positives_validation"
            return [VideoItem(str(p), 0, "vioperu", "fp") for p in list_video_files(root)]
        return _class_dir_items(REPO_ROOT / "datasets" / "vioperu", "vioperu", split)
    if dataset == "hockey":
        root = REPO_ROOT / "datasets" / "hockey_fight" / "data"
        all_items = []
        for path in list_video_files(root):
            stem = path.name.lower()
            if stem.startswith("fi"):
                label = 1
            elif stem.startswith("no"):
                label = 0
            else:
                raise ValueError(f"cannot infer Hockey label from {path}")
            all_items.append(VideoItem(str(path), label, "hockey", "all"))
        train, val = _stratified_split(sorted(all_items, key=lambda x: x.path), seed)
        if split == "train":
            return [VideoItem(i.path, i.label, i.dataset, "train") for i in train]
        if split in {"val", "test"}:
            return [VideoItem(i.path, i.label, i.dataset, "val") for i in val]
        if split == "all":
            return all_items
        raise ValueError(f"unsupported Hockey split: {split}")
    if dataset == "movies":
        root = REPO_ROOT / "datasets" / "movie_fight"
        all_items = [
            VideoItem(str(path), 1, "movies", "all")
            for path in list_video_files(root / "fights")
        ]
        all_items.extend(
            VideoItem(str(path), 0, "movies", "all")
            for path in list_video_files(root / "noFights")
        )
        train, val = _stratified_split(sorted(all_items, key=lambda x: x.path), seed)
        if split == "train":
            return [VideoItem(i.path, i.label, i.dataset, "train") for i in train]
        if split in {"val", "test"}:
            return [VideoItem(i.path, i.label, i.dataset, "val") for i in val]
        if split == "all":
            return all_items
        raise ValueError(f"unsupported Movies split: {split}")
    raise ValueError(f"unsupported dataset: {dataset}")


def limit_per_class(items: list[VideoItem], per_class: int | None, seed: int = 0) -> list[VideoItem]:
    if per_class is None or per_class <= 0:
        return items
    rng = random.Random(seed)
    out: list[VideoItem] = []
    for label in (0, 1):
        label_items = [item for item in items if int(item.label) == label]
        rng.shuffle(label_items)
        out.extend(label_items[:per_class])
    return sorted(out, key=lambda x: x.path)


def cache_file_for(cache_root: Path, assumption_id: str, item: VideoItem) -> Path:
    return Path(cache_root) / assumption_id / item.dataset / f"{path_id(Path(item.path))}.npy"


def attach_cache_paths(items: Iterable[VideoItem], cache_root: Path, assumption_id: str) -> list[VideoItem]:
    out = []
    for item in items:
        cache_path = cache_file_for(cache_root, assumption_id, item)
        out.append(VideoItem(item.path, item.label, item.dataset, item.split, str(cache_path)))
    return out


def load_manifest(path: Path) -> list[VideoItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [VideoItem(**row) for row in data["items"]]


def save_manifest(path: Path, items: list[VideoItem], metadata: dict) -> None:
    write_json(Path(path), {"metadata": metadata, "items": [asdict(i) for i in items]})


def confusion_metrics(labels: list[int], preds: list[int]) -> dict:
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    n = max(1, len(labels))
    return {
        "n": len(labels),
        "accuracy": (tp + tn) / n,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "support": {"NonFight": labels.count(0), "Fight": labels.count(1)},
    }


def prediction_summary(rows: list[dict]) -> dict:
    labels = [int(r["label"]) for r in rows]
    preds = [int(r["pred"]) for r in rows]
    probs = [float(r["prob_violence"]) for r in rows]
    out = confusion_metrics(labels, preds)
    out["roc_auc"] = roc_auc(labels, probs) if len(set(labels)) == 2 else None
    out["prob_violence_stats"] = stats(probs)
    # Round-2 degeneracy / collapse observability (additive keys).
    out["pred_counts"] = {"NonFight": preds.count(0), "Fight": preds.count(1)}
    out["n_predicted_classes"] = len(set(preds))
    out["n_distinct_prob_violence_1e6"] = len({round(p, 6) for p in probs})
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
