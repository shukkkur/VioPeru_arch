"""Short Temporal Extractor (STE) with one shared MobileNetV2 backbone."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1)


def _default_mobilenet_cache_path() -> Path:
    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    filename = Path(urlparse(weights.url).path).name
    return Path(torch.hub.get_dir()) / "checkpoints" / filename


def resolve_mobilenet_weights_path(weights_path: str | None = None) -> Path | None:
    if weights_path:
        path = Path(weights_path).expanduser()
        return path if path.exists() else None
    default_path = _default_mobilenet_cache_path()
    return default_path if default_path.exists() else None


def build_mobilenet_v2_features(
    pretrained: bool = True,
    weights_path: str | None = None,
    allow_random_init: bool = False,
) -> tuple[nn.Sequential, dict]:
    """Build MobileNetV2 features.

    The faithful default is TorchVision's ImageNet-1K V1 checkpoint. V1 is
    chosen instead of DEFAULT/V2 because the paper used an older PyTorch-era
    MobileNetV2 setup and reports the classic 3.4M / 0.3G accounting.
    """
    weights_enum = MobileNet_V2_Weights.IMAGENET1K_V1
    metadata = {
        "requested_pretrained": bool(pretrained),
        "weights_enum": None,
        "weights_url": None,
        "weights_path": None,
        "random_init": False,
    }
    if pretrained:
        if weights_path:
            path = resolve_mobilenet_weights_path(weights_path)
            if path is None:
                raise FileNotFoundError(f"MobileNetV2 weights path does not exist: {weights_path}")
            model = mobilenet_v2(weights=None)
            state = torch.load(path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=True)
            metadata["weights_path"] = str(path)
        else:
            try:
                model = mobilenet_v2(weights=weights_enum, progress=True)
            except Exception:
                if not allow_random_init:
                    raise
                model = mobilenet_v2(weights=None)
                metadata["random_init"] = True
            else:
                metadata["weights_enum"] = "MobileNet_V2_Weights.IMAGENET1K_V1"
                metadata["weights_url"] = weights_enum.url
                cached = resolve_mobilenet_weights_path(None)
                metadata["weights_path"] = None if cached is None else str(cached)
        if metadata["weights_path"] is None and metadata["weights_enum"] is None:
            if not allow_random_init:
                expected = str(_default_mobilenet_cache_path())
                raise FileNotFoundError(
                    "MobileNetV2 ImageNet weights are not available locally. "
                    f"Expected torchvision cache at {expected}, or pass --weights-path. "
                    "Use --allow-random-init only for non-faithful smoke/diagnostic runs."
                )
            metadata["random_init"] = True
    else:
        model = mobilenet_v2(weights=None)
        metadata["random_init"] = True
    return model.features, metadata

class ShortTemporalExtractor(nn.Module):
    """Apply a single shared MobileNetV2 feature extractor to all 10 slots."""

    out_channels = 1280

    def __init__(
        self,
        pretrained: bool = True,
        weights_path: str | None = None,
        allow_random_init: bool = False,
    ) -> None:
        super().__init__()
        self.features, self.weight_metadata = build_mobilenet_v2_features(
            pretrained=pretrained,
            weights_path=weights_path,
            allow_random_init=allow_random_init,
        )
        self.register_buffer("imagenet_mean", IMAGENET_MEAN.clone(), persistent=False)
        self.register_buffer("imagenet_std", IMAGENET_STD.clone(), persistent=False)

    def forward(self, pseudo_images: torch.Tensor) -> torch.Tensor:
        """Return feature map ``B,10,1280,7,7`` from raw 0..255 pseudo-images."""
        if pseudo_images.ndim != 5:
            raise ValueError(f"expected B,T,3,H,W pseudo-images, got {tuple(pseudo_images.shape)}")
        if pseudo_images.shape[1] != 10 or pseudo_images.shape[2] != 3:
            raise ValueError(f"expected B,10,3,H,W pseudo-images, got {tuple(pseudo_images.shape)}")
        x = pseudo_images.float().div(255.0)
        mean = self.imagenet_mean.to(device=x.device, dtype=x.dtype)
        std = self.imagenet_std.to(device=x.device, dtype=x.dtype)
        x = (x - mean) / std
        b, t, c, h, w = x.shape
        y = self.features(x.reshape(b * t, c, h, w))
        return y.reshape(b, t, self.out_channels, y.shape[-2], y.shape[-1])
