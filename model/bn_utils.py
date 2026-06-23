"""BatchNorm-freeze utilities for the STE MobileNetV2 backbone (round 2).

The only normalization layers in the VioPeru model are the 52 ``BatchNorm2d``
modules inside the shared MobileNetV2 backbone (``ste.features``). The GTE has
no normalization. These helpers freeze running statistics (eval mode) and,
optionally, the affine parameters, so the faithful OneCycle peak LR ``1e-3`` is
applied without the batch=2 BN-stat collapse seen in round 1.
"""

from __future__ import annotations

import hashlib

from torch import nn

BACKBONE_PREFIX = "ste.features"


def backbone_bn_modules(model) -> list[tuple[str, nn.BatchNorm2d]]:
    """Return (name, module) for every backbone BatchNorm2d, in module order."""
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.BatchNorm2d) and name.startswith(BACKBONE_PREFIX)
    ]


def non_backbone_bn_modules(model) -> list[tuple[str, nn.BatchNorm2d]]:
    """Any BatchNorm2d outside the backbone (expected empty for this model)."""
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.BatchNorm2d) and not name.startswith(BACKBONE_PREFIX)
    ]


def set_backbone_bn_eval(model) -> None:
    """Force every backbone BatchNorm2d into eval mode (frozen running stats).

    Must be re-applied after every ``model.train()`` because ``.train()``
    recursively flips submodules back to training mode.
    """
    for _, mod in backbone_bn_modules(model):
        mod.eval()


def freeze_backbone_bn_affine(model) -> int:
    """Set affine weight/bias ``requires_grad=False`` for backbone BN.

    Returns the number of affine parameters frozen.
    """
    n = 0
    for _, mod in backbone_bn_modules(model):
        for p in (mod.weight, mod.bias):
            if p is not None:
                p.requires_grad_(False)
                n += int(p.numel())
    return n


def all_backbone_bn_in_eval(model) -> bool:
    return all(not mod.training for _, mod in backbone_bn_modules(model))


def bn_running_state_sha256(model) -> str:
    """Deterministic hash of all backbone BN running stats + num_batches_tracked."""
    h = hashlib.sha256()
    for name, mod in backbone_bn_modules(model):
        for attr in ("running_mean", "running_var", "num_batches_tracked"):
            t = getattr(mod, attr, None)
            if t is None:
                continue
            arr = t.detach().cpu().contiguous()
            h.update(name.encode("utf-8"))
            h.update(attr.encode("utf-8"))
            h.update(arr.numpy().tobytes())
    return h.hexdigest()


def trainable_frozen_counts(model) -> tuple[int, int]:
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    frozen = sum(int(p.numel()) for p in model.parameters() if not p.requires_grad)
    return trainable, frozen


def bn_mode_metadata(model, freeze_bn: bool, freeze_bn_affine: bool) -> dict:
    """Full BN-mode descriptor persisted into logs and checkpoints."""
    bns = backbone_bn_modules(model)
    if freeze_bn and freeze_bn_affine:
        mode = "stats_affine_frozen"
    elif freeze_bn:
        mode = "stats_only"
    else:
        mode = "none"
    trainable, frozen = trainable_frozen_counts(model)
    return {
        "freeze_bn": bool(freeze_bn),
        "freeze_bn_affine": bool(freeze_bn_affine),
        "mode": mode,
        "num_backbone_bn_modules": len(bns),
        "num_non_backbone_bn_modules": len(non_backbone_bn_modules(model)),
        "backbone_bn_module_names": [n for n, _ in bns],
        "trainable_param_count": trainable,
        "frozen_param_count": frozen,
        "backbone_bn_running_state_sha256": bn_running_state_sha256(model),
    }
