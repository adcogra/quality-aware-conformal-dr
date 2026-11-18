"""Inference for evaluation: deterministic outputs and MC-dropout samples.

In `DiagnosticNet` the only dropout is on the backbone features, right before the linear
heads, and the backbone runs in eval mode. So MC-dropout does not need T full forward passes:
the features are computed once and T dropout masks are applied to them before the head. This
is exactly what T passes with `enable_mc_dropout()` would give (same Bernoulli(1 - p) masks,
scaled by 1 / (1 - p)), with a seeded generator so the samples are reproducible.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from retdx.engine.train import _normalise


@torch.no_grad()
def features_and_outputs(model, loader, device, transform=None) -> dict[str, np.ndarray]:
    """Backbone features, referable logit, quality logits (regime c) and labels, in eval mode.

    `transform(images, batch_number)` (images in [0, 1] on the device) is applied before the
    model, e.g. a seeded retdeg degradation that is the same for every model.
    """
    model.eval()
    feats, logits, quality, labels, indices = [], [], [], [], []
    for number, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True).float() / 255
        if transform is not None:
            images = transform(images, number)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            features = model.backbone(_normalise(images))
        features = features.float()
        feats.append(features.cpu())
        logits.append(model.head(features).squeeze(1).cpu())
        if model.quality_head is not None:
            quality.append(model.quality_head(features).cpu())
        labels.append(batch["label"])
        indices.append(batch["index"])
    out = {"features": torch.cat(feats).numpy(), "logit": torch.cat(logits).numpy(),
           "label": torch.cat(labels).numpy(), "index": torch.cat(indices).numpy()}
    if quality:
        out["quality_logits"] = torch.cat(quality).numpy()
    return out


@torch.no_grad()
def mc_dropout_logits(head: nn.Linear, features, p: float, passes: int = 30, seed: int = 0,
                      chunk: int = 4096) -> np.ndarray:
    """(passes, N) logits of the head under dropout of rate `p` on the features."""
    if not 0 <= p < 1:
        raise ValueError(f"dropout rate must be in [0, 1), got {p}")
    features = torch.as_tensor(np.asarray(features, dtype=np.float32))
    generator = torch.Generator().manual_seed(seed)
    weight, bias = head.weight.detach().cpu().float(), head.bias.detach().cpu().float()
    samples = []
    for _ in range(passes):
        rows = []
        for start in range(0, len(features), chunk):
            block = features[start : start + chunk]
            mask = (torch.rand(block.shape, generator=generator) >= p).float() / (1 - p)
            rows.append((block * mask) @ weight.T + bias)
        samples.append(torch.cat(rows).squeeze(1))
    return torch.stack(samples).numpy()
