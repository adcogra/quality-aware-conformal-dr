"""Crude synthetic fundus images, for tests and for developing without real data.

They only provide structure to degrade: they are NOT realistic and must never be used
to judge the realism of the model or in any figure of a paper.
"""

from __future__ import annotations

import math

import torch

from retdeg.params import FieldOfView
from retdeg.model import linear_to_srgb


def _draw_vessels(x: torch.Tensor, y: torch.Tensor, disc_x: float, generator, device) -> torch.Tensor:
    """Darkening map from curved vessels leaving the optic disc."""
    darkening = torch.zeros_like(x)
    for branch in range(8):
        direction = (branch / 8) * 2 * math.pi + float(torch.rand(1, generator=generator)) * 0.4
        px, py, heading = disc_x, 0.0, direction
        for _ in range(9):
            heading += (float(torch.rand(1, generator=generator)) - 0.5) * 0.7
            qx, qy = px + 0.16 * math.cos(heading), py + 0.16 * math.sin(heading)
            dx, dy = qx - px, qy - py
            t = (((x - px) * dx + (y - py) * dy) / (dx * dx + dy * dy)).clamp(0, 1)
            distance = torch.hypot(x - (px + t * dx), y - (py + t * dy))
            darkening = torch.maximum(darkening, torch.exp(-((distance / 0.012) ** 2)))
            px, py = qx, qy
    return darkening


def synthetic_fundus(
    n: int, size: int, generator: torch.Generator | None = None, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, FieldOfView]:
    """Return (B, 3, size, size) encoded images and their field of view."""
    fov = FieldOfView.centered(n, size, device)
    axis = torch.arange(size, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    x = (xx - fov.cx[0]) / fov.radius[0]
    y = (yy - fov.cy[0]) / fov.radius[0]
    rho = torch.hypot(x, y)

    images = []
    for _ in range(n):
        base = torch.tensor([0.55, 0.20, 0.07], device=device)[:, None, None]
        linear = base * (1.0 - 0.35 * rho**2)[None]

        side = 1.0 if float(torch.rand(1, generator=generator)) < 0.5 else -1.0
        disc_x = 0.45 * side
        macula = torch.exp(-(torch.hypot(x + 0.05 * side, y) / 0.16) ** 2)
        linear = linear * (1 - 0.45 * macula)[None]
        disc = torch.exp(-(torch.hypot(x - disc_x, y) / 0.11) ** 4)
        linear = linear + disc[None] * torch.tensor([0.45, 0.42, 0.25], device=device)[:, None, None]
        linear = linear * (1 - 0.7 * _draw_vessels(x, y, disc_x, generator, device))[None]

        for _lesion in range(12):
            lx, ly = (2 * torch.rand(2, generator=generator) - 1).tolist()
            spot = torch.exp(-(torch.hypot(x - 0.7 * lx, y - 0.7 * ly) / 0.012) ** 2)
            linear = linear * (1 - 0.8 * spot)[None]

        image = linear_to_srgb(linear.clamp(0, 1)) * (rho <= 1)[None]
        images.append(image)
    return torch.stack(images), fov
