"""Image-quality descriptors used to calibrate retdeg against real low-quality photographs.

Each descriptor is computed inside the field of view and returns one value per image. They
are deliberately simple and interpretable, so that degraded Good images can be compared with
real Usable and Reject images descriptor by descriptor:

- sharpness: variance of the Laplacian of the lightly smoothed green channel (defocus,
  motion), robust to pixel noise;
- brightness: mean luminance (exposure, small pupil, vignetting);
- non_uniformity: coefficient of variation of the low-pass luminance (vignetting, uneven
  illumination);
- visible_field: share of the field brighter than a dark level (pupil crop, blink, darkness);
- detail_contrast: RMS of the band-pass luminance relative to the mean (haze, veil);
- peripheral_reflex: share of the outer ring that is bright and desaturated (crescents,
  halos, reflections).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from retdeg.geometry import normalized_grid
from retdeg.params import FieldOfView

DESCRIPTORS = (
    "sharpness",
    "brightness",
    "non_uniformity",
    "visible_field",
    "detail_contrast",
    "peripheral_reflex",
)
DARK_LEVEL = 0.06  # encoded luminance below which the retina counts as not visible
REFLEX_LUMINANCE = 0.6
REFLEX_MAX_SATURATION = 0.25
RING = (0.8, 1.0)  # outer ring, in units of the field radius
SHARPNESS_SIGMA = 1.5  # pixels at 512 px, applied before the Laplacian
_LUMA = (0.299, 0.587, 0.114)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum(dim=(-2, -1)) / mask.sum(dim=(-2, -1)).clamp(min=1)


def _gaussian_blur(values: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (B, H, W)."""
    radius = max(int(3 * sigma), 1)
    offsets = torch.arange(-radius, radius + 1, device=values.device, dtype=values.dtype)
    kernel = torch.exp(-(offsets**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    x = values[:, None]
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
    return x[:, 0]


def _normalised_blur(values: torch.Tensor, mask: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur inside the mask only, so the black border does not darken the edge."""
    return _gaussian_blur(values * mask, sigma) / _gaussian_blur(mask, sigma).clamp(min=1e-3)


def _erode(mask: torch.Tensor, pixels: int) -> torch.Tensor:
    size = 2 * pixels + 1
    return -F.max_pool2d(-mask[:, None], size, stride=1, padding=pixels)[:, 0]


def describe(image: torch.Tensor, fov: FieldOfView, support: torch.Tensor) -> dict[str, torch.Tensor]:
    """Descriptors of a batch (B, 3, H, W), encoded in [0, 1], within `support` (B, H, W)."""
    size = image.shape[-1]
    mask = support.to(image.dtype)
    inner = _erode(mask, max(size // 128, 2))  # keeps the field edge out of the derivatives
    luma = sum(weight * image[:, channel] for channel, weight in enumerate(_LUMA))
    # Light smoothing first, so that sharpness measures edges and not pixel noise, which
    # would otherwise make noisy, blurred images look sharp.
    green = _normalised_blur(image[:, 1], mask, sigma=SHARPNESS_SIGMA * size / 512)

    laplacian = F.conv2d(
        green[:, None],
        torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=image.device, dtype=image.dtype).view(1, 1, 3, 3),
        padding=1,
    )[:, 0]
    lap_mean = _masked_mean(laplacian, inner)
    sharpness = _masked_mean((laplacian - lap_mean[:, None, None]) ** 2, inner) * 255**2

    brightness = _masked_mean(luma, mask)
    scale = size / 512
    low = _normalised_blur(luma, mask, sigma=24 * scale)
    low_mean = _masked_mean(low, mask)
    low_std = _masked_mean((low - low_mean[:, None, None]) ** 2, mask).sqrt()
    non_uniformity = low_std / low_mean.clamp(min=1e-3)

    visible_field = _masked_mean((luma > DARK_LEVEL).to(image.dtype), mask)

    band = _normalised_blur(luma, mask, sigma=1.5 * scale) - _normalised_blur(luma, mask, sigma=8 * scale)
    detail_contrast = _masked_mean(band**2, inner).sqrt() / brightness.clamp(min=1e-3)

    height, width = image.shape[-2:]
    x, y = normalized_grid(fov.to(image.device), height, width)
    rho = torch.hypot(x, y)
    ring = mask * ((rho >= RING[0]) & (rho <= RING[1])).to(image.dtype)
    high, low_channel = image.max(dim=1).values, image.min(dim=1).values
    saturation = (high - low_channel) / high.clamp(min=1e-3)
    reflex = ((luma > REFLEX_LUMINANCE) & (saturation < REFLEX_MAX_SATURATION)).to(image.dtype)
    peripheral_reflex = _masked_mean(reflex, ring)

    return {
        "sharpness": sharpness,
        "brightness": brightness,
        "non_uniformity": non_uniformity,
        "visible_field": visible_field,
        "detail_contrast": detail_contrast,
        "peripheral_reflex": peripheral_reflex,
    }
