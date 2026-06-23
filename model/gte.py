"""Global Temporal Extractor (GTE)."""

from __future__ import annotations

from torch import nn
import torch


class GlobalTemporalExtractor(nn.Module):
    """SE-style temporal recalibration followed by a two-logit classifier."""

    def __init__(
        self,
        slots: int = 10,
        channels: int = 1280,
        reduction: int = 16,
        num_classes: int = 2,
        hidden: int | None = None,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        # Explicit ``hidden`` (round-2 open-spec candidate A2 uses h=4) overrides
        # the reduction-based default; default preserves round-1 behavior exactly.
        if hidden is None or hidden <= 0:
            hidden = max(1, slots // reduction)
        # Round-3 open-spec: the paper §3.4 states only "two fully connected
        # layers followed by a sigmoid function" and Figure 9 draws a single
        # "FC x 2" block with no activation between them. The inter-FC ReLU is an
        # SE-Net convention, NOT paper-stated, and is provably dead at init for
        # hidden<=4 (round-3 _recompute_diagnostics: FC1 pre-activation negative
        # for all 32 RWF clips at h=1). ``identity`` removes it (more paper-literal,
        # restores gradient flow at the literal h=1 width). Default ``relu``
        # preserves the exact round-1/round-2 graph and checkpoint compatibility
        # (ReLU/Identity are parameter-free, so state_dict keys are unchanged).
        if activation not in ("relu", "identity"):
            raise ValueError(f"unsupported GTE activation: {activation!r}")
        self.slots = slots
        self.channels = channels
        self.reduction = reduction
        self.hidden = hidden
        self.activation = activation
        self.fc1 = nn.Linear(slots, hidden)
        self.act = nn.ReLU(inplace=True) if activation == "relu" else nn.Identity()
        self.fc2 = nn.Linear(hidden, slots)
        self.sigmoid = nn.Sigmoid()
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 5:
            raise ValueError(f"expected B,T,C,H,W features, got {tuple(features.shape)}")
        if features.shape[1] != self.slots or features.shape[2] != self.channels:
            raise ValueError(
                f"expected B,{self.slots},{self.channels},H,W features, got {tuple(features.shape)}"
            )
        s = features.mean(dim=(-1, -2))
        q = s.mean(dim=2)
        e = self.sigmoid(self.fc2(self.act(self.fc1(q))))
        pooled = (s * e.unsqueeze(-1)).sum(dim=1)
        return self.classifier(pooled)
