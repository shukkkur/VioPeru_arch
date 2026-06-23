"""End-to-end STE/GTE model for cached SME pseudo-images."""

from __future__ import annotations

from torch import nn
import torch

from .gte import GlobalTemporalExtractor
from .ste import ShortTemporalExtractor


class VioPeruModel(nn.Module):
    """Model that consumes cached ``B,10,3,224,224`` SME pseudo-images."""

    def __init__(
        self,
        pretrained: bool = True,
        weights_path: str | None = None,
        allow_random_init: bool = False,
        gte_reduction: int = 16,
        gte_hidden: int | None = None,
        gte_activation: str = "relu",
    ) -> None:
        super().__init__()
        self.ste = ShortTemporalExtractor(
            pretrained=pretrained,
            weights_path=weights_path,
            allow_random_init=allow_random_init,
        )
        self.gte = GlobalTemporalExtractor(
            reduction=gte_reduction, hidden=gte_hidden, activation=gte_activation
        )

    @property
    def weight_metadata(self) -> dict:
        return dict(self.ste.weight_metadata)

    def forward_features(self, pseudo_images: torch.Tensor) -> torch.Tensor:
        return self.ste(pseudo_images)

    def forward(self, pseudo_images: torch.Tensor) -> torch.Tensor:
        return self.gte(self.forward_features(pseudo_images))


def build_vioperu_model(
    pretrained: bool = True,
    weights_path: str | None = None,
    allow_random_init: bool = False,
    gte_reduction: int = 16,
    gte_hidden: int | None = None,
    gte_activation: str = "relu",
) -> VioPeruModel:
    return VioPeruModel(
        pretrained=pretrained,
        weights_path=weights_path,
        allow_random_init=allow_random_init,
        gte_reduction=gte_reduction,
        gte_hidden=gte_hidden,
        gte_activation=gte_activation,
    )
