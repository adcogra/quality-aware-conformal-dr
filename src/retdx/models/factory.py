"""Model factory for P1: a timm backbone with a referable-DR head and an optional quality head.

- Dropout before the heads (`head_dropout`); the MC-dropout member of regime (c) keeps it
  active at inference.
- The quality head (3 EyeQ classes) exists only in regime (c).
- FLAIR is refused: its pretraining includes EyePACS, Messidor-2, IDRiD and APTOS, which would
  contaminate the internal and external test sets. Any
  retinal foundation model must be checked the same way before it is added here.
"""

from __future__ import annotations

import torch
from torch import nn

EXCLUDED_BACKBONES = ("flair",)


class DiagnosticNet(nn.Module):
    def __init__(self, backbone: str, pretrained: bool, head_dropout: float, quality_head: bool, drop_path_rate: float = 0.0):
        super().__init__()
        import timm

        if any(name in backbone.lower() for name in EXCLUDED_BACKBONES):
            raise ValueError(f"{backbone} is excluded: its pretraining overlaps the P1 test sets.")
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path_rate)
        features = self.backbone.num_features
        self.dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(features, 1)
        self.quality_head = nn.Linear(features, 3) if quality_head else None

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.dropout(self.backbone(images))
        out = {"logit": self.head(features).squeeze(1)}
        if self.quality_head is not None:
            out["quality_logits"] = self.quality_head(features)
        return out

    def enable_mc_dropout(self) -> None:
        """Eval mode everywhere except the head dropout, for MC-dropout sampling."""
        self.eval()
        self.dropout.train()


def create_model(backbone: str, pretrained: bool = True, head_dropout: float = 0.0, quality_head: bool = False,
                 drop_path_rate: float = 0.0) -> DiagnosticNet:
    return DiagnosticNet(backbone, pretrained, head_dropout, quality_head, drop_path_rate)
