#!/usr/bin/env python3
"""M0 architecture gate: params, FLOPs, and forward-shape sanity."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.models import mobilenet_v2

from common import RESULTS_DIR, write_json
from model import build_vioperu_model


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def compute_flops(model: torch.nn.Module, dummy: torch.Tensor) -> tuple[int | None, str | None]:
    try:
        from fvcore.nn import FlopCountAnalysis

        flops = FlopCountAnalysis(model, dummy)
        total = int(flops.total())
        unsupported = flops.unsupported_ops()
        message = None
        if unsupported:
            message = f"unsupported_ops={dict(unsupported)}"
        return total, message
    except Exception as exc:
        return None, repr(exc)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS_DIR / "m0_arch_gate.json"))
    ap.add_argument("--weights-path", default="")
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--allow-random-init", action="store_true")
    ap.add_argument("--gte-reduction", type=int, default=16)
    ap.add_argument("--gte-hidden", type=int, default=0,
                    help="explicit GTE hidden width; 0 uses the reduction-based default")
    ap.add_argument("--gte-activation", default="relu", choices=["relu", "identity"])
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    model = build_vioperu_model(
        pretrained=args.pretrained,
        weights_path=args.weights_path or None,
        allow_random_init=args.allow_random_init or not args.pretrained,
        gte_reduction=args.gte_reduction,
        gte_hidden=(args.gte_hidden if args.gte_hidden > 0 else None),
        gte_activation=args.gte_activation,
    )
    model.eval()
    dummy = torch.zeros((1, 10, 3, 224, 224), dtype=torch.float32)
    with torch.inference_mode():
        logits = model(dummy)
    functional_params = count_params(model)
    mobilenet_full_params = count_params(mobilenet_v2(weights=None))
    gte_params = count_params(model.gte)
    headline_params = mobilenet_full_params + gte_params
    flops_total, flops_note = compute_flops(model, dummy)
    result = {
        "model": "SME(0 params) + shared MobileNetV2.features STE + temporal-SE GTE",
        "gte_hidden": model.gte.hidden,
        "gte_activation": model.gte.activation,
        "weight_metadata": model.weight_metadata,
        "functional_params": functional_params,
        "functional_params_M": functional_params / 1_000_000,
        "mobilenet_v2_full_params": mobilenet_full_params,
        "gte_head_params": gte_params,
        "headline_params": headline_params,
        "headline_params_M": headline_params / 1_000_000,
        "flops": flops_total,
        "flops_G": None if flops_total is None else flops_total / 1_000_000_000,
        "flops_note": flops_note,
        "forward_output_shape": list(logits.shape),
        "output_classes": int(logits.shape[-1]),
        "duplicated_backbone_suspect": functional_params > 20_000_000,
        "passes": {
            "headline_params_3p3_to_3p8_M": 3.3 <= headline_params / 1_000_000 <= 3.8,
            "functional_params_2p0_to_2p6_M": 2.0 <= functional_params / 1_000_000 <= 2.6,
            "flops_2p8_to_3p5_G": False
            if flops_total is None
            else 2.8 <= flops_total / 1_000_000_000 <= 3.5,
            "output_is_2_logits": list(logits.shape) == [1, 2],
            "shared_backbone_by_params": functional_params < 5_000_000,
        },
    }
    result["pass"] = all(result["passes"].values())
    write_json(Path(args.out), result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
