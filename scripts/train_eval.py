#!/usr/bin/env python3
"""Train and evaluate the VioPeru SME/STE/GTE model from cached SME tensors.

Round-2 additions (all additive; the round-1 default path is unchanged when the
new flags are absent):

* ``--freeze-bn`` / ``--freeze-bn-affine``: freeze backbone BatchNorm running
  stats (and optionally affine), reapplied after every ``model.train()``.
* ``--augment``: train-only clip-consistent augmentation (PLAN.md sec 3.3).
* ``--gte-hidden``: explicit GTE hidden width (open-spec candidate A2).
* Full collapse observability: per-epoch LR start/min/max/end + global peak,
  predicted-class counts, probability spread, raw train predictions, BN running
  state hashes, ImageNet weight identity, and ``.DONE`` only after validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from common import (
    DEFAULT_CACHE_ROOT,
    RESULTS_DIR,
    VideoItem,
    attach_cache_paths,
    build_items,
    limit_per_class,
    prediction_summary,
    save_manifest,
    set_seed,
    write_json,
)
from model import build_vioperu_model
from model.augment import ClipAugmentConfig, augment_batch
from model.bn_utils import (
    all_backbone_bn_in_eval,
    backbone_bn_modules,
    bn_mode_metadata,
    bn_running_state_sha256,
    freeze_backbone_bn_affine,
    set_backbone_bn_eval,
)
from model.backbone_policy import (
    apply_backbone_policy,
    backbone_bn_in_train_mode,
    conv_norm_stats,
    reapply_backbone_policy_train_mode,
)
from guards import reject_official_test_paths
from windows import (
    A3_ASSUMPTION_ID,
    WindowedCacheDataset,
    build_windowed_videos,
    collate_train_single,
    evaluate_windowed,
    select_epoch_window,
    train_epoch_mil,
)


class CachedPseudoDataset(Dataset):
    def __init__(self, items, loader_multiplier: float = 1.0) -> None:
        self.items = list(items)
        # week4 R2: off-by-default input multiplier applied BEFORE STE's div-255.
        # 1.0 (B0 uint8 / S1 float32) returns the array UNCHANGED -> the default
        # path is byte-identical; 3.0 realizes Eq.2 channel-sum (S2) on the S1 cache.
        self.loader_multiplier = float(loader_multiplier)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        cache_path = Path(item.cache_path)
        if not cache_path.exists():
            raise FileNotFoundError(f"missing SME cache for {item.path}: {cache_path}")
        arr = np.load(cache_path)
        if arr.shape != (10, 3, 224, 224):
            raise ValueError(f"bad cache shape {arr.shape} for {cache_path}")
        if self.loader_multiplier != 1.0:
            return (torch.from_numpy(arr).to(torch.float32).mul_(self.loader_multiplier),
                    int(item.label), item.path)
        return torch.from_numpy(arr), int(item.label), item.path


def collate(batch):
    xs, ys, paths = zip(*batch)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long), list(paths)


def make_loader(items, batch_size: int, shuffle: bool, workers: int,
                loader_multiplier: float = 1.0) -> DataLoader:
    return DataLoader(
        CachedPseudoDataset(items, loader_multiplier=loader_multiplier),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
        drop_last=False,
    )


def train_epoch(model, loader, optimizer, criterion, device, amp: bool,
                batch_scheduler=None, grad_clip: float = 0.0,
                freeze_bn: bool = False, aug_cfg=None, aug_gen=None,
                policy_reapply=None) -> dict:
    model.train()
    if freeze_bn:
        # Reapply AFTER model.train(): .train() recursively re-enables BN.
        set_backbone_bn_eval(model)
    if policy_reapply is not None:
        # Round-3 backbone policy (e.g. frozen_eval_bn) re-asserts BN mode after
        # .train(); frozen_adaptive_bn/finetune intentionally keep BN in train.
        policy_reapply()
    total_loss = 0.0
    total = 0
    correct = 0
    lr_applied: list[float] = []
    order: list[str] = []   # week4 R2: exact sample consumption order (pairing evidence)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    for x, y, _paths in loader:
        order.extend(_paths)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if aug_cfg is not None and aug_cfg.enabled:
            x, _ = augment_batch(x.float(), aug_cfg, aug_gen)
        lr_applied.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        if grad_clip and grad_clip > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if batch_scheduler is not None:
            batch_scheduler.step()
        total_loss += float(loss.detach().item()) * int(y.numel())
        pred = logits.detach().argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    lr_end = float(optimizer.param_groups[0]["lr"])
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "n": total,
        "lr_start": lr_applied[0] if lr_applied else None,
        "lr_min": min(lr_applied) if lr_applied else None,
        "lr_max": max(lr_applied) if lr_applied else None,
        "lr_end": lr_end,
        "bn_all_eval_during_step": (all_backbone_bn_in_eval(model) if freeze_bn else None),
        "sample_order_digest": _sample_order_digest(order),
    }


@torch.inference_mode()
def evaluate(model, loader, criterion, device, amp: bool) -> tuple[dict, list[dict]]:
    model.eval()
    rows = []
    total_loss = 0.0
    total = 0
    for x, y, paths in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        probs = torch.softmax(logits.float(), dim=1)
        total_loss += float(loss.detach().item()) * int(y.numel())
        total += int(y.numel())
        for i, path in enumerate(paths):
            prob = probs[i].detach().cpu().tolist()
            logit = logits[i].float().detach().cpu().tolist()
            pred = int(np.argmax(prob))
            rows.append(
                {
                    "path": path,
                    "label": int(y[i].detach().cpu().item()),
                    "logits": [float(v) for v in logit],
                    "scores": [float(v) for v in prob],
                    "prob_violence": float(prob[1]),
                    "pred": pred,
                }
            )
    summary = prediction_summary(rows)
    summary["loss"] = total_loss / max(total, 1)
    return summary, rows


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, args, metadata: dict,
                    batch_scheduler=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            # week4 R2 additive key: persist the active OneCycle batch scheduler so
            # epoch-100 checkpoints carry their full scheduler state. Additive only;
            # eval loads ckpt['model'] so historical checkpoints stay loadable.
            "batch_scheduler": None if batch_scheduler is None else batch_scheduler.state_dict(),
            "epoch": epoch,
            "args": vars(args),
            "metadata": metadata,
        },
        path,
    )


def _file_sha256(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canon_state_sha256(state_dict) -> str:
    """Deterministic per-tensor digest over a model state_dict (week4 R2 pairing
    evidence). IDENTICAL algorithm to round2/canary.py so the live run and the
    canary harness agree byte-for-byte. Read-only; no tensor/RNG mutation."""
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        t = state_dict[k]
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _sample_order_digest(paths_in_order: list[str]) -> str:
    """sha256 over the exact per-epoch training sample consumption order (week4 R2
    pairing evidence: arms within a fold must share an identical sequence)."""
    h = hashlib.sha256()
    h.update("\n".join(paths_in_order).encode("utf-8", errors="surrogateescape"))
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["rwf", "hockey", "movies", "vioperu"])
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--assumption-id", default="A0_sme010_gte_r16")
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    ap.add_argument("--run-id", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--adam-eps", type=float, default=1e-9)
    ap.add_argument(
        "--optimizer",
        default="adam",
        choices=["adam", "adamw"],
        help=(
            "optimizer implementation; adam is the paper-stated/default path, "
            "adamw is diagnostic-only decoupled weight decay"
        ),
    )
    ap.add_argument("--scheduler", default="plateau", choices=["plateau", "none", "onecycle"])
    ap.add_argument("--plateau-factor", type=float, default=0.5)
    ap.add_argument("--plateau-patience", type=int, default=2)
    ap.add_argument("--plateau-min-lr", type=float, default=1e-8)
    ap.add_argument("--max-lr", type=float, default=0.0,
                    help="OneCycle peak LR; defaults to --lr when 0")
    ap.add_argument("--warmup-pct", type=float, default=0.3,
                    help="OneCycle pct_start (warmup fraction)")
    ap.add_argument("--grad-clip", type=float, default=0.0,
                    help="max grad-norm; 0 disables clipping")
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--weights-path", default="")
    ap.add_argument("--allow-random-init", action="store_true")
    ap.add_argument("--init-from-checkpoint", default="",
                    help="week4/round3 PIVOT full-model warm-start. OFF by default ('' => the "
                         "default/scratch path is byte-identical to the pinned pre-edit source). "
                         "When a path is given, AFTER build_vioperu_model the full model state_dict "
                         "(ckpt['model'] or a bare state_dict) is loaded strict=True (MODEL weights "
                         "only; optimizer/scheduler stay fresh). Used to fine-tune from the RWF-2000 "
                         "pretrained checkpoint. Loads tensors only => consumes NO global RNG, so the "
                         "per-epoch shuffle order is identical to the scratch path.")
    ap.add_argument("--gte-reduction", type=int, default=16)
    ap.add_argument("--gte-hidden", type=int, default=0,
                    help="explicit GTE hidden width; 0 uses the reduction-based default")
    ap.add_argument("--gte-activation", default="relu", choices=["relu", "identity"],
                    help="inter-FC GTE activation; identity is the paper-literal "
                         "(no ReLU) round-3 S0 choice, relu preserves round-1/2 graph")
    ap.add_argument("--backbone-policy", default="finetune",
                    choices=["finetune", "frozen_adaptive_bn", "frozen_eval_bn"],
                    help="finetune=all trainable (round-1/2 default); "
                         "frozen_adaptive_bn=freeze STE params, BN train-mode adapts (S2); "
                         "frozen_eval_bn=freeze STE params + BN eval (diagnostic only)")
    ap.add_argument("--sampling", default="uniform30", choices=["uniform30", "consecutive"],
                    help="uniform30=A0 single uniform 30-frame clip (default); "
                         "consecutive=A3 30-frame consecutive windows + clip aggregation (S1)")
    ap.add_argument("--train-window-policy", default="single_epoch",
                    choices=["single_epoch", "all_mil"],
                    help="consecutive-sampling training: single deterministic window/video "
                         "per epoch (primary), or all-window MIL-mean (diagnostic)")
    ap.add_argument("--internal-split", default="",
                    help="round3/internal_split.json; trains on its 'fit' list and "
                         "evaluates on its 'internal' list (author-train only, no official val)")
    ap.add_argument("--inner-split", default="",
                    help="week4/round1 cross-fitted nested-CV fold JSON (keys: train, "
                         "inner_val, outer_holdout). OFF by default. When set: trains on "
                         "'train', evaluates 'inner_val' EVERY epoch to stream a best-so-far "
                         "selected checkpoint, then (after the selection lock) evaluates the "
                         "untouched 'outer_holdout' with both the selected and epoch-100 "
                         "checkpoints. Author-train only; never touches official val/FP.")
    ap.add_argument("--inner-select-floor", type=int, default=5,
                    help="inner-split: earliest epoch eligible for selection (guards against "
                         "untrained-state AUC flukes); selector picks earliest epoch >= floor "
                         "with strictly-maximal inner_val ROC-AUC")
    ap.add_argument("--round2-fold", default="",
                    help="week4/round2 INNER-ONLY mode. OFF by default. Reads a canonical "
                         "fold_k.json; trains on 'train' ONLY for fixed epochs; evaluates "
                         "'inner_val' once after the final epoch; NEVER forwards 'outer_holdout' "
                         "(parsed only to official-guard it and assert disjointness). Mutually "
                         "exclusive with --inner-split/--internal-split. Author-train only.")
    ap.add_argument("--loader-multiplier", type=float, default=1.0,
                    help="week4/round2 input multiplier applied BEFORE STE div-255. 1.0 (default) "
                         "leaves the cache array unchanged (B0/S1); 3.0 realizes Eq.2 channel-SUM "
                         "(S2) on the shared soft-mean float32 cache.")
    ap.add_argument("--freeze-bn", action="store_true",
                    help="freeze backbone BatchNorm running stats (eval mode during training)")
    ap.add_argument("--freeze-bn-affine", action="store_true",
                    help="also freeze backbone BN affine params (requires --freeze-bn)")
    ap.add_argument("--augment", action="store_true",
                    help="enable train-only clip-consistent augmentation (PLAN sec 3.3)")
    ap.add_argument("--aug-seed", type=int, default=-1,
                    help="augmentation RNG seed; -1 uses --seed")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--deterministic", action="store_true",
                    help="canary-only: disable cudnn.benchmark + enable cudnn.deterministic so "
                         "two identical runs are bit-identical (OFF by default; never used for "
                         "judged S0 folds)")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--max-train-per-class", type=int, default=0)
    ap.add_argument("--max-eval-per-class", type=int, default=0)
    ap.add_argument("--eval-train", action="store_true")
    ap.add_argument("--done", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.freeze_bn_affine and not args.freeze_bn:
        raise SystemExit("--freeze-bn-affine requires --freeze-bn")
    if args.backbone_policy != "finetune" and (args.freeze_bn or args.freeze_bn_affine):
        raise SystemExit(
            "--backbone-policy and --freeze-bn are mutually exclusive axes; "
            "frozen_adaptive_bn/frozen_eval_bn already define BN behavior"
        )
    if args.sampling == "consecutive" and args.assumption_id == "A0_sme010_gte_r16":
        raise SystemExit(
            "--sampling consecutive requires the A3 window cache; pass "
            f"--assumption-id {A3_ASSUMPTION_ID} (A0 is the uniform-30 clip cache)"
        )
    if args.train_window_policy == "all_mil" and args.sampling != "consecutive":
        raise SystemExit("--train-window-policy all_mil requires --sampling consecutive")
    if args.inner_split:
        if args.internal_split:
            raise SystemExit("--inner-split and --internal-split are mutually exclusive")
        if args.sampling != "uniform30":
            raise SystemExit("--inner-split (week4 R1) supports only --sampling uniform30 (A0)")
    if args.round2_fold:
        if args.inner_split or args.internal_split:
            raise SystemExit("--round2-fold is mutually exclusive with --inner-split/--internal-split")
        if args.sampling != "uniform30":
            raise SystemExit("--round2-fold (week4 R2) supports only --sampling uniform30")
    set_seed(args.seed)
    if args.deterministic:
        # Canary-only reproducibility (OFF by default; judged S0 runs keep benchmark=True).
        # Makes two identical runs bit-identical so the inner-eval path can be tested cleanly.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    run_id = args.run_id or f"{args.dataset}_{args.train_split}_to_{args.eval_split}_seed{args.seed}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)

    inner_mode = bool(args.inner_split)
    round2_mode = bool(args.round2_fold)
    outer_items = None
    round2_outer_paths: list[str] = []
    if round2_mode:
        # week4 R2 INNER-ONLY: train on fold['train'], evaluate fold['inner_val']
        # ONCE after the final epoch. 'outer_holdout' is parsed ONLY to official-
        # guard it and assert disjointness; it is NEVER loaded or evaluated here
        # (outer assessment is a separate eval-only step after the candidate lock).
        split = json.loads(Path(args.round2_fold).read_text(encoding="utf-8"))
        train_items = [VideoItem(r["path"], int(r["label"]), args.dataset, "train")
                       for r in split["train"]]
        eval_items = [VideoItem(r["path"], int(r["label"]), args.dataset, "inner_val")
                      for r in split["inner_val"]]
        round2_outer_paths = [r["path"] for r in split["outer_holdout"]]
        train_items = attach_cache_paths(train_items, cache_root, args.assumption_id)
        eval_items = attach_cache_paths(eval_items, cache_root, args.assumption_id)
        train_paths = {it.path for it in train_items}
        eval_paths = {it.path for it in eval_items}
        outer_paths = set(round2_outer_paths)
        if train_paths & outer_paths or eval_paths & outer_paths or train_paths & eval_paths:
            raise SystemExit("--round2-fold: train/inner_val/outer_holdout must be pairwise disjoint")
    elif inner_mode:
        # week4 R1 cross-fitted nested CV: train on 'train', SELECT a checkpoint
        # each epoch on 'inner_val', then ASSESS on the untouched 'outer_holdout'.
        # All three lists are author-train clips only (guarded below).
        split = json.loads(Path(args.inner_split).read_text(encoding="utf-8"))
        train_items = [VideoItem(r["path"], int(r["label"]), args.dataset, "train")
                       for r in split["train"]]
        eval_items = [VideoItem(r["path"], int(r["label"]), args.dataset, "inner_val")
                      for r in split["inner_val"]]
        outer_items = [VideoItem(r["path"], int(r["label"]), args.dataset, "outer_holdout")
                       for r in split["outer_holdout"]]
        train_items = attach_cache_paths(train_items, cache_root, args.assumption_id)
        eval_items = attach_cache_paths(eval_items, cache_root, args.assumption_id)
        outer_items = attach_cache_paths(outer_items, cache_root, args.assumption_id)
    elif args.internal_split:
        # Train on the seed-17 'fit' list, evaluate on the 'internal' list; both
        # are author-train clips only. This is how round-3 screens make every
        # selection choice without ever touching official val/FP.
        split = json.loads(Path(args.internal_split).read_text(encoding="utf-8"))
        train_items = [VideoItem(r["path"], int(r["label"]), args.dataset, "train")
                       for r in split["fit"]]
        eval_items = [VideoItem(r["path"], int(r["label"]), args.dataset, "internal")
                      for r in split["internal"]]
        train_items = attach_cache_paths(train_items, cache_root, args.assumption_id)
        eval_items = attach_cache_paths(eval_items, cache_root, args.assumption_id)
    else:
        train_items = build_items(args.dataset, args.train_split, seed=args.seed)
        train_items = limit_per_class(train_items, args.max_train_per_class or None, seed=args.seed)
        train_items = attach_cache_paths(train_items, cache_root, args.assumption_id)
        if args.eval_train:
            eval_items = train_items
        else:
            eval_items = build_items(args.dataset, args.eval_split, seed=args.seed)
            eval_items = limit_per_class(eval_items, args.max_eval_per_class or None, seed=args.seed)
            eval_items = attach_cache_paths(eval_items, cache_root, args.assumption_id)

    # Hard guard: no official VioPeru val/FP path may ever enter TRAINING. (Eval
    # may legitimately be official val for the single judged run; training never.)
    reject_official_test_paths([it.path for it in train_items], context="train")
    if inner_mode:
        # week4 R1 is author-train ONLY: inner_val and outer_holdout are also guarded.
        reject_official_test_paths([it.path for it in eval_items], context="inner_val")
        reject_official_test_paths([it.path for it in outer_items], context="outer_holdout")
    if round2_mode:
        # week4 R2 is author-train ONLY; guard inner_val AND the never-loaded outer list.
        reject_official_test_paths([it.path for it in eval_items], context="inner_val")
        reject_official_test_paths(round2_outer_paths, context="outer_holdout_guard_only")

    aug_seed = args.seed if args.aug_seed < 0 else args.aug_seed
    aug_cfg = ClipAugmentConfig(enabled=bool(args.augment))
    aug_gen = torch.Generator()
    aug_gen.manual_seed(int(aug_seed))

    save_manifest(
        out_dir / f"{run_id}_train_manifest.json",
        train_items,
        {
            "dataset": args.dataset, "split": args.train_split, "assumption_id": args.assumption_id,
            "augmentation": aug_cfg.to_dict(), "aug_seed": aug_seed,
        },
    )
    save_manifest(
        out_dir / f"{run_id}_eval_manifest.json",
        eval_items,
        {"dataset": args.dataset, "split": args.eval_split, "assumption_id": args.assumption_id,
         "augmentation": {"enabled": False}},
    )

    gte_hidden = args.gte_hidden if args.gte_hidden > 0 else None
    model = build_vioperu_model(
        pretrained=args.pretrained,
        weights_path=args.weights_path or None,
        allow_random_init=args.allow_random_init,
        gte_reduction=args.gte_reduction,
        gte_hidden=gte_hidden,
        gte_activation=args.gte_activation,
    ).to(device)

    # --- week4/round3 PIVOT: optional full-model warm-start (additive; OFF by default) ---
    # When --init-from-checkpoint is set, replace the freshly-built (ImageNet backbone +
    # initialized heads) weights with a previously-trained FULL model state_dict (e.g. the
    # RWF-2000 pretrained checkpoint), strict=True. This runs AFTER set_seed and BEFORE the
    # optimizer / initial-state hash / dataloaders, and copies tensors only, so it consumes
    # NO global RNG: the per-epoch shuffle order is identical to the scratch path while the
    # initial model state differs (the paired pretrain-vs-scratch contrast). Empty path =>
    # byte-identical default path (proven by the round3 A/B/C canary).
    init_ckpt_sha256 = None
    init_loaded_state_sha256 = None
    if args.init_from_checkpoint:
        init_ckpt_path = Path(args.init_from_checkpoint)
        if not init_ckpt_path.exists():
            raise SystemExit(f"--init-from-checkpoint path does not exist: {init_ckpt_path}")
        init_ckpt_sha256 = _file_sha256(str(init_ckpt_path))
        _loaded = torch.load(init_ckpt_path, map_location=device)
        _state = _loaded["model"] if isinstance(_loaded, dict) and "model" in _loaded else _loaded
        model.load_state_dict(_state, strict=True)
        init_loaded_state_sha256 = _canon_state_sha256(model.state_dict())
        print(f"[init-from-checkpoint] loaded {init_ckpt_path} "
              f"(file_sha={init_ckpt_sha256[:16]}..., state_sha={init_loaded_state_sha256[:16]}...)",
              flush=True)

    # --- backbone training policy BEFORE optimizer construction (round 3) ---
    # The policy may freeze STE params (requires_grad=False); the optimizer is
    # then built over requires_grad params only, so frozen tensors never update.
    policy_meta = apply_backbone_policy(model, args.backbone_policy)
    policy_reapply = (
        (lambda: reapply_backbone_policy_train_mode(model, args.backbone_policy))
        if args.backbone_policy == "frozen_eval_bn" else None
    )

    # --- BatchNorm freeze BEFORE optimizer construction (round-2 axis) ---
    if args.freeze_bn:
        set_backbone_bn_eval(model)
    frozen_affine_params = 0
    if args.freeze_bn_affine:
        frozen_affine_params = freeze_backbone_bn_affine(model)
    bn_meta = bn_mode_metadata(model, args.freeze_bn, args.freeze_bn_affine)
    bn_running_state_initial = bn_meta["backbone_bn_running_state_sha256"]
    conv_norm_initial = conv_norm_stats(model)
    # week4 R2 pairing evidence: initial model-state hash BEFORE training. Arms
    # within a fold must share this exactly (front-end is the only difference).
    initial_model_state_sha256 = _canon_state_sha256(model.state_dict())

    criterion = nn.CrossEntropyLoss()
    optimizer_cls = torch.optim.Adam if args.optimizer == "adam" else torch.optim.AdamW
    optimizer = optimizer_cls(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )

    # --- data loaders: uniform30 (A0) vs consecutive windows (A3) ---
    consecutive = args.sampling == "consecutive"
    train_videos = eval_videos = None
    train_loader = eval_loader = None
    if consecutive:
        train_videos = build_windowed_videos(train_items, cache_root, args.assumption_id)
        eval_videos = build_windowed_videos(eval_items, cache_root, args.assumption_id)
        if args.train_window_policy == "single_epoch":
            train_loader = DataLoader(
                WindowedCacheDataset(train_videos, mode="train_single"),
                batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                pin_memory=torch.cuda.is_available(), collate_fn=collate_train_single,
                drop_last=False,
            )
        # all_mil consumes train_videos directly via train_epoch_mil (no loader)
    else:
        train_loader = make_loader(train_items, args.batch_size, shuffle=True, workers=args.workers,
                                   loader_multiplier=args.loader_multiplier)
        eval_loader = make_loader(eval_items, args.batch_size, shuffle=False, workers=args.workers,
                                  loader_multiplier=args.loader_multiplier)
    outer_loader = (make_loader(outer_items, args.batch_size, shuffle=False, workers=args.workers,
                                loader_multiplier=args.loader_multiplier)
                    if inner_mode else None)

    scheduler = None          # epoch-stepped (plateau, on train loss)
    batch_scheduler = None    # batch-stepped (onecycle = paper's "One-Cycle")
    scheduler_config: dict = {"type": args.scheduler}
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=args.plateau_factor,
            patience=args.plateau_patience,
            min_lr=args.plateau_min_lr,
        )
        scheduler_config.update(
            {"factor": args.plateau_factor, "patience": args.plateau_patience,
             "min_lr": args.plateau_min_lr}
        )
    elif args.scheduler == "onecycle":
        max_lr = args.max_lr if args.max_lr and args.max_lr > 0 else args.lr
        if train_loader is not None:
            steps_per_epoch = max(1, len(train_loader))
        else:  # all_mil: one optimizer step per video-batch
            import math
            steps_per_epoch = max(1, math.ceil(len(train_videos) / args.batch_size))
        batch_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=args.epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=args.warmup_pct,
        )
        scheduler_config.update(
            {"max_lr": max_lr, "pct_start": args.warmup_pct,
             "steps_per_epoch": steps_per_epoch,
             "total_steps": args.epochs * steps_per_epoch}
        )

    weights_path = model.weight_metadata.get("weights_path")
    metadata = {
        "run_id": run_id,
        "dataset": args.dataset,
        "train_n": len(train_items),
        "eval_n": len(eval_items),
        "device": str(device),
        "weight_metadata": model.weight_metadata,
        "imagenet_weights_sha256": _file_sha256(weights_path),
        "scheduler_choice": (
            "ReduceLROnPlateau on epoch training loss" if scheduler is not None
            else "OneCycleLR per-batch (paper One-Cycle)" if batch_scheduler is not None
            else "none"
        ),
        "scheduler_config": scheduler_config,
        "optimizer_choice": args.optimizer,
        "grad_clip": args.grad_clip,
        "bn_mode": bn_meta,
        "bn_running_state_initial_sha256": bn_running_state_initial,
        "augmentation": aug_cfg.to_dict(),
        "aug_seed": aug_seed,
        "gte_hidden_effective": model.gte.hidden,
        "gte_reduction": args.gte_reduction,
        "gte_activation": model.gte.activation,
        "backbone_policy": policy_meta,
        "sampling": args.sampling,
        "train_window_policy": args.train_window_policy if consecutive else None,
        "assumption_id": args.assumption_id,
        "conv_norm_initial": conv_norm_initial,
        "internal_split": args.internal_split or None,
        "initial_model_state_sha256": initial_model_state_sha256,
        "init_from_checkpoint": args.init_from_checkpoint or None,
        "init_from_checkpoint_sha256": init_ckpt_sha256,
        "init_from_checkpoint_loaded_state_sha256": init_loaded_state_sha256,
        "loader_multiplier": args.loader_multiplier,
        "round2_fold": args.round2_fold or None,
        "round2_outer_holdout_n": (len(round2_outer_paths) if round2_mode else None),
        "round2_outer_holdout_forwarded": (False if round2_mode else None),
    }

    # Complete invocation manifest written up-front (before the long loop).
    write_json(
        out_dir / f"{run_id}_command.json",
        {
            "argv": sys.argv,
            "args": vars(args),
            "run_id": run_id,
            "metadata": metadata,
            "created_unix": time.time(),
        },
    )
    print(json.dumps(metadata, indent=2), flush=True)

    history = []
    observed_peak_lr = 0.0
    observed_min_lr = float("inf")
    # --- inner-split (week4 R1) streamable selection state (off otherwise) ---
    inner_selected_ckpt = (out_dir / f"{run_id}_inner_selected.pt") if inner_mode else None
    inner_epoch_records: list[dict] = []   # per-epoch inner_val summary + raw per-clip rows
    inner_best_auc = -1.0
    inner_selected_epoch = None
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.perf_counter()
        if consecutive and args.train_window_policy == "all_mil":
            train_metrics = train_epoch_mil(
                model, train_videos, optimizer, criterion, device, args.batch_size,
                amp=args.amp, batch_scheduler=batch_scheduler, grad_clip=args.grad_clip,
                reapply_bn=policy_reapply,
            )
        else:
            if consecutive:
                # deterministic epoch-dependent single window per video
                train_loader.dataset.set_epoch(epoch)
            train_metrics = train_epoch(
                model, train_loader, optimizer, criterion, device, amp=args.amp,
                batch_scheduler=batch_scheduler, grad_clip=args.grad_clip,
                freeze_bn=args.freeze_bn, aug_cfg=aug_cfg, aug_gen=aug_gen,
                policy_reapply=policy_reapply,
            )
        if scheduler is not None:
            scheduler.step(train_metrics["loss"])
        lr = float(optimizer.param_groups[0]["lr"])
        if train_metrics["lr_max"] is not None:
            observed_peak_lr = max(observed_peak_lr, train_metrics["lr_max"])
            observed_min_lr = min(observed_min_lr, train_metrics["lr_min"])
        record = {
            "epoch": epoch,
            "lr": lr,
            "lr_start": train_metrics["lr_start"],
            "lr_min": train_metrics["lr_min"],
            "lr_max": train_metrics["lr_max"],
            "lr_end": train_metrics["lr_end"],
            "train": {k: train_metrics.get(k) for k in ("loss", "accuracy", "n", "bn_all_eval_during_step")},
            "sample_order_digest": train_metrics.get("sample_order_digest"),
            "elapsed_sec": time.perf_counter() - epoch_t0,
        }
        history.append(record)
        print(
            f"[epoch {epoch:03d}/{args.epochs}] loss={train_metrics['loss']:.5f} "
            f"acc={train_metrics['accuracy']:.4f} lr[{train_metrics['lr_start']:.3g}->"
            f"{train_metrics['lr_max']:.3g}->{train_metrics['lr_end']:.3g}] "
            f"sec={record['elapsed_sec']:.1f}",
            flush=True,
        )
        if inner_mode:
            # SELECTION TELEMETRY ONLY. Evaluate inner_val (read-only, eval mode,
            # inference_mode -> no BN-stat update, no grad). We additionally SAVE and
            # RESTORE the CPU+CUDA RNG state around the eval so the next epoch's train
            # DataLoader shuffle is GUARANTEED identical to the flag-off trajectory,
            # making non-perturbation structural rather than merely empirical. The outer
            # holdout is NEVER touched here, so it cannot affect epoch selection.
            _cpu_rng = torch.get_rng_state()
            _cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            inner_summary, inner_rows = evaluate(model, eval_loader, criterion, device, amp=args.amp)
            torch.set_rng_state(_cpu_rng)
            if _cuda_rng is not None:
                torch.cuda.set_rng_state_all(_cuda_rng)
            inner_auc = inner_summary.get("roc_auc")
            inner_epoch_records.append({
                "epoch": epoch,
                "inner_val_auc": inner_auc,
                "inner_val_acc": inner_summary.get("accuracy"),
                "inner_val_loss": inner_summary.get("loss"),
                "pred_counts": inner_summary.get("pred_counts"),
                "per_clip": inner_rows,
            })
            # streamable selector: earliest epoch >= floor with strictly-maximal
            # inner_val ROC-AUC. Strict '>' keeps the EARLIEST epoch among ties and
            # makes best-so-far retention exact (no future lookahead needed).
            eligible = (epoch >= args.inner_select_floor) and (inner_auc is not None)
            if eligible and inner_auc > inner_best_auc:
                inner_best_auc = inner_auc
                inner_selected_epoch = epoch
                save_checkpoint(inner_selected_ckpt, model, optimizer, scheduler, epoch, args, metadata)
            print(f"    [inner_val] epoch={epoch} auc={inner_auc} "
                  f"(best={inner_best_auc:.5f}@{inner_selected_epoch})", flush=True)

    bn_running_state_final = bn_running_state_sha256(model)
    bn_running_state_unchanged = (
        bool(bn_running_state_final == bn_running_state_initial) if args.freeze_bn else None
    )

    metadata["bn_running_state_final_sha256"] = bn_running_state_final
    metadata["bn_running_state_unchanged"] = bn_running_state_unchanged
    metadata["observed_peak_lr"] = observed_peak_lr
    metadata["observed_min_lr"] = (None if observed_min_lr == float("inf") else observed_min_lr)

    # Erosion diagnostic: final vs init backbone conv-norm ratio (coupled Adam
    # drives this to ~0.004 on collapse; AdamW keeps it ~1.1-1.3; frozen
    # backbones must be exactly 1.0). Persist both so the verifier can recompute.
    conv_norm_final = conv_norm_stats(model)
    mn_i = conv_norm_initial.get("mean_conv_norm")
    mn_f = conv_norm_final.get("mean_conv_norm")
    metadata["conv_norm_final"] = conv_norm_final
    metadata["conv_norm_final_over_initial"] = (mn_f / mn_i) if (mn_i and mn_i > 0) else None
    metadata["backbone_eroded"] = bool(mn_i and mn_f is not None and (mn_f / mn_i) < 0.5)

    checkpoint_path = out_dir / f"{run_id}_last.pt"
    save_checkpoint(checkpoint_path, model, optimizer, scheduler, args.epochs, args, metadata,
                    batch_scheduler=batch_scheduler)

    eval_window_rows = train_window_rows = None
    if consecutive:
        # clip-level mean-probability aggregation; one row per video + window rows
        eval_rows, eval_window_rows = evaluate_windowed(model, eval_videos, device, amp=args.amp)
        train_rows, train_window_rows = evaluate_windowed(model, train_videos, device, amp=args.amp)
        eval_summary = prediction_summary(eval_rows)
        train_summary = prediction_summary(train_rows)
    else:
        eval_summary, eval_rows = evaluate(model, eval_loader, criterion, device, amp=args.amp)
        train_summary, train_rows = evaluate(model, train_loader, criterion, device, amp=args.amp)

    inner_split_artifacts: dict[str, Path] = {}
    if inner_mode:
        # === 1. LOCK the selection (derived ONLY from inner_val) BEFORE any outer eval ===
        if inner_selected_epoch is None:  # documented degenerate fallback
            inner_selected_epoch = args.epochs
            inner_best_auc = None
            save_checkpoint(inner_selected_ckpt, model, optimizer, scheduler, args.epochs, args, metadata)
        aucs = [r["inner_val_auc"] for r in inner_epoch_records]
        inner_curve = []
        for i, r in enumerate(inner_epoch_records):
            window = [a for a in aucs[max(0, i - 2):i + 1] if a is not None]
            inner_curve.append({
                "epoch": r["epoch"], "inner_val_auc": r["inner_val_auc"],
                "inner_val_acc": r["inner_val_acc"], "inner_val_loss": r["inner_val_loss"],
                "inner_val_auc_trailing3": (sum(window) / len(window) if window else None),
            })
        inner_lock_path = out_dir / f"{run_id}_inner_selection.json"
        write_json(inner_lock_path, {
            "run_id": run_id, "fold_json": args.inner_split,
            "selector": "earliest epoch >= floor with strictly-maximal inner_val ROC-AUC",
            "select_floor": args.inner_select_floor,
            "tie_rule": "earliest epoch among exact AUC ties (strict '>' best-so-far retention)",
            "smoothing": "NONE for selection; trailing-3 mean recorded as telemetry only",
            "selected_epoch": inner_selected_epoch,
            "selected_inner_val_auc": inner_best_auc,
            "epoch100_inner_val_auc": (aucs[-1] if aucs else None),
            "n_epochs": len(inner_curve), "inner_val_curve": inner_curve,
            "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        inner_epochs_path = out_dir / f"{run_id}_inner_epochs.json"
        write_json(inner_epochs_path, {
            "metadata": {"run_id": run_id, "split": "inner_val", "fold_json": args.inner_split},
            "selected_epoch": inner_selected_epoch, "per_epoch": inner_epoch_records,
        })
        # === 2. ASSESS the untouched outer_holdout AFTER the lock exists ===
        # model currently holds epoch-100 weights (per-epoch inner eval never mutates params).
        outer_e100_summary, outer_e100_rows = evaluate(model, outer_loader, criterion, device, amp=args.amp)
        outer_e100_path = out_dir / f"{run_id}_outer_epoch100.json"
        write_json(outer_e100_path, {
            "checkpoint": str(checkpoint_path), "epoch": args.epochs, "split": "outer_holdout",
            "fold_json": args.inner_split, "summary": outer_e100_summary, "per_clip": outer_e100_rows,
        })
        # load the inner-selected checkpoint into the SAME model object (no GTE-activation
        # reload trap: identical architecture, strict=True) and assess the same holdout.
        sel_state = torch.load(inner_selected_ckpt, map_location=device)
        model.load_state_dict(sel_state["model"], strict=True)
        outer_sel_summary, outer_sel_rows = evaluate(model, outer_loader, criterion, device, amp=args.amp)
        outer_sel_path = out_dir / f"{run_id}_outer_selected.json"
        write_json(outer_sel_path, {
            "checkpoint": str(inner_selected_ckpt), "epoch": inner_selected_epoch,
            "split": "outer_holdout", "fold_json": args.inner_split,
            "gte": {"activation": model.gte.activation, "hidden": model.gte.hidden,
                    "reduction": args.gte_reduction},
            "summary": outer_sel_summary, "per_clip": outer_sel_rows,
        })
        # restore epoch-100 weights so the process ends in a documented state
        model.load_state_dict(torch.load(checkpoint_path, map_location=device)["model"], strict=True)
        metadata["inner_split"] = {
            "fold_json": args.inner_split, "selected_epoch": inner_selected_epoch,
            "selected_inner_val_auc": inner_best_auc, "outer_holdout_n": len(outer_items),
            "outer_selected_auc": outer_sel_summary.get("roc_auc"),
            "outer_epoch100_auc": outer_e100_summary.get("roc_auc"),
            "selected_checkpoint": str(inner_selected_ckpt),
            "epoch100_checkpoint": str(checkpoint_path),
        }
        inner_split_artifacts = {
            "inner_selection": inner_lock_path, "inner_epochs": inner_epochs_path,
            "outer_epoch100": outer_e100_path, "outer_selected": outer_sel_path,
            "inner_selected_ckpt": inner_selected_ckpt,
        }

    final = {
        "metadata": metadata,
        "args": vars(args),
        "checkpoint": str(checkpoint_path),
        "epochs_completed": args.epochs,
        "elapsed_sec": time.perf_counter() - t0,
        "final_loss": history[-1]["train"]["loss"] if history else None,
        "observed_peak_lr": observed_peak_lr,
        "observed_min_lr": metadata["observed_min_lr"],
        "bn_running_state_unchanged": bn_running_state_unchanged,
        "history": history,
        "train_final": train_summary,
        "eval_final": eval_summary,
    }
    train_log_path = out_dir / f"{run_id}_train_log.json"
    write_json(train_log_path, final)

    raw_eval_path = out_dir / f"{run_id}_raw_eval.json"
    write_json(raw_eval_path, {
        "metadata": metadata,
        "checkpoint": str(checkpoint_path),
        "split": args.eval_split,
        "summary": eval_summary,
        "per_clip": eval_rows,
    })
    raw_train_eval_path = out_dir / f"{run_id}_raw_train_eval.json"
    write_json(raw_train_eval_path, {
        "metadata": metadata,
        "checkpoint": str(checkpoint_path),
        "split": args.train_split,
        "summary": train_summary,
        "per_clip": train_rows,
    })

    if consecutive:
        # retain per-window rows alongside the aggregated per-clip rows
        write_json(out_dir / f"{run_id}_raw_eval_windows.json", {
            "checkpoint": str(checkpoint_path), "split": args.eval_split,
            "aggregation": "mean of per-window two-class softmax probabilities",
            "per_window": eval_window_rows,
        })
        write_json(out_dir / f"{run_id}_raw_train_eval_windows.json", {
            "checkpoint": str(checkpoint_path), "split": args.train_split,
            "aggregation": "mean of per-window two-class softmax probabilities",
            "per_window": train_window_rows,
        })

    # --- validate every expected artifact before writing .DONE ---
    expected = {
        "train_manifest": out_dir / f"{run_id}_train_manifest.json",
        "eval_manifest": out_dir / f"{run_id}_eval_manifest.json",
        "command": out_dir / f"{run_id}_command.json",
        "train_log": train_log_path,
        "raw_eval": raw_eval_path,
        "raw_train_eval": raw_train_eval_path,
        "checkpoint": checkpoint_path,
    }
    expected.update(inner_split_artifacts)
    problems = []
    for name, path in expected.items():
        if not path.exists() or path.stat().st_size == 0:
            problems.append(f"missing/empty {name}: {path}")
    # readability + row-count checks on JSON artifacts
    try:
        re_rows = json.loads(raw_eval_path.read_text())["per_clip"]
        rt_rows = json.loads(raw_train_eval_path.read_text())["per_clip"]
        if len(re_rows) != len(eval_items):
            problems.append(f"raw_eval rows {len(re_rows)} != eval_n {len(eval_items)}")
        if len(rt_rows) != len(train_items):
            problems.append(f"raw_train_eval rows {len(rt_rows)} != train_n {len(train_items)}")
        torch.load(checkpoint_path, map_location="cpu")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"validation read failure: {exc!r}")

    if problems:
        for p in problems:
            print(f"[VALIDATION-FAIL] {p}", flush=True)
        raise SystemExit("artifact validation failed; .DONE not written")

    done_path = Path(args.done) if args.done else out_dir / f"{run_id}.DONE"
    done_path.write_text(
        json.dumps({
            "run_id": run_id,
            "epochs_completed": args.epochs,
            "train_acc_final": train_summary.get("accuracy"),
            "eval_acc_final": eval_summary.get("accuracy"),
            "observed_peak_lr": observed_peak_lr,
            "bn_mode": bn_meta["mode"],
            "bn_running_state_unchanged": bn_running_state_unchanged,
            "inner_split": (metadata.get("inner_split") if inner_mode else None),
            "validated_artifacts": sorted(expected.keys()),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {done_path}", flush=True)


if __name__ == "__main__":
    main()
