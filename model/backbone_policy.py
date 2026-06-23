"""Backbone training policies for the STE MobileNetV2 (round 3).

The paper never states whether the MobileNetV2 backbone is fully fine-tuned or
used as a fixed pretrained feature extractor (§3.3 calls it "a spatial feature
extractor"; §3.1 says the GTE "fine-tunes the model" — ambiguous). Round 3
treats this as an explicit open-spec axis with three policies:

* ``finetune``           — every parameter trainable; backbone BatchNorm in
                           train mode. This is the round-1/round-2 default and
                           is unchanged when the policy flag is absent.
* ``frozen_adaptive_bn`` — freeze ALL ``ste.*`` parameters (conv + BN affine):
                           they are set ``requires_grad=False`` so the optimizer,
                           built over ``requires_grad`` params, never updates
                           them. Backbone BatchNorm is LEFT IN TRAIN MODE so its
                           running-stat BUFFERS adapt to the SME pseudo-image
                           distribution (≈56% exact zeros, far from ImageNet
                           dense stats). Only the GTE head learns. This encodes
                           the "fixed pretrained feature extractor" reading and,
                           because the backbone is frozen, coupled Adam's
                           ``weight_decay`` can no longer erase the conv weights
                           (the round-2 collapse mechanism). S2 in round3/PLAN.
* ``frozen_eval_bn``     — same parameter freeze but backbone BN forced to EVAL
                           (running stats frozen at ImageNet values). Diagnostic
                           only: round-2 showed frozen ImageNet BN mis-normalizes
                           SME pseudo-images. Never a default candidate.

Only the 52 ``ste.features.*`` BatchNorm2d are normalization layers (the GTE has
none), so "backbone BN" == those modules. ``frozen_eval_bn`` must re-apply eval
after every ``model.train()`` because ``.train()`` recurses.
"""

from __future__ import annotations

from torch import nn

from .bn_utils import (
    backbone_bn_modules,
    bn_running_state_sha256,
    non_backbone_bn_modules,
    set_backbone_bn_eval,
)

STE_PREFIX = "ste."
POLICIES = ("finetune", "frozen_adaptive_bn", "frozen_eval_bn")


def _is_ste_param(name: str) -> bool:
    return name.startswith(STE_PREFIX)


def freeze_ste_parameters(model) -> int:
    """Set ``requires_grad=False`` for every STE (backbone) parameter.

    Returns the number of parameter tensors frozen. BN running-stat buffers are
    NOT parameters and are unaffected (they still update in train mode).
    """
    n = 0
    for name, p in model.named_parameters():
        if _is_ste_param(name) and p.requires_grad:
            p.requires_grad_(False)
            n += 1
    return n


def backbone_bn_in_train_mode(model) -> bool:
    mods = backbone_bn_modules(model)
    return bool(mods) and all(m.training for _, m in mods)


def apply_backbone_policy(model, policy: str) -> dict:
    """Apply the policy BEFORE optimizer construction. Returns audit metadata.

    Mutates ``requires_grad`` and BN train/eval mode. Idempotent for parameter
    freezing. For ``frozen_eval_bn`` the caller must also call
    :func:`reapply_backbone_policy_train_mode` after each ``model.train()``.
    """
    if policy not in POLICIES:
        raise ValueError(f"unsupported backbone policy: {policy!r} (choose {POLICIES})")
    frozen_tensors = 0
    if policy in ("frozen_adaptive_bn", "frozen_eval_bn"):
        frozen_tensors = freeze_ste_parameters(model)
    if policy == "frozen_eval_bn":
        set_backbone_bn_eval(model)

    ste_param_names = [n for n, _ in model.named_parameters() if _is_ste_param(n)]
    head_param_names = [n for n, _ in model.named_parameters() if not _is_ste_param(n)]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    trainable_count = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    frozen_count = sum(int(p.numel()) for p in model.parameters() if not p.requires_grad)
    bns = backbone_bn_modules(model)
    return {
        "policy": policy,
        "ste_param_tensors_frozen": frozen_tensors,
        "num_ste_param_tensors": len(ste_param_names),
        "num_head_param_tensors": len(head_param_names),
        "num_trainable_param_tensors": len(trainable),
        "num_frozen_param_tensors": len(frozen),
        "trainable_param_count": trainable_count,
        "frozen_param_count": frozen_count,
        "trainable_param_names_sample": trainable[:8],
        "head_param_names": head_param_names,
        "backbone_bn_mode": "eval" if policy == "frozen_eval_bn" else "train",
        "num_backbone_bn_modules": len(bns),
        "num_non_backbone_bn_modules": len(non_backbone_bn_modules(model)),
        "backbone_bn_running_state_sha256": bn_running_state_sha256(model),
        "all_ste_frozen": (policy in ("frozen_adaptive_bn", "frozen_eval_bn")),
    }


def conv_norm_stats(model, zero_eps: float = 1e-8) -> dict:
    """L2 norms of all backbone conv weights, for erosion detection.

    Persist this at init and after training: ``mean_norm`` and the per-layer
    norms let the verifier compute the final/init ratio (round-2 collapse showed
    coupled-Adam drives the ratio to ~0.004 while AdamW keeps it ~1.1-1.3) and
    ``frac_below_1e-8`` quantifies how many conv coefficients were dissolved.
    """
    import torch

    norms = {}
    total = 0
    near_zero = 0
    for name, p in model.named_parameters():
        if name.startswith("ste.features") and name.endswith(".weight") and p.ndim == 4:
            norms[name] = float(p.detach().float().norm().item())
            total += int(p.numel())
            near_zero += int((p.detach().float().abs() < zero_eps).sum().item())
    vals = list(norms.values())
    return {
        "n_conv_layers": len(vals),
        "mean_conv_norm": float(sum(vals) / len(vals)) if vals else None,
        "total_conv_coeffs": total,
        "frac_conv_coeffs_below_1e-8": (near_zero / total) if total else None,
        "per_layer_norm": norms,
    }


def reapply_backbone_policy_train_mode(model, policy: str) -> None:
    """Re-assert BN mode after ``model.train()`` (which recurses to submodules).

    ``frozen_eval_bn`` must re-force eval; ``frozen_adaptive_bn`` and ``finetune``
    intentionally keep BN in train mode, so this is a no-op for them.
    """
    if policy == "frozen_eval_bn":
        set_backbone_bn_eval(model)
