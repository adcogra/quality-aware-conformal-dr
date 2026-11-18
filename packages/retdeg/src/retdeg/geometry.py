"""Field-of-view geometry shared by the degradation model and the sampler.

Both must agree on which pixels still show retina: the sampler enforces the training
threshold on visible retina, and `degrade` reports the same pixels in its valid mask.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from retdeg.params import AcquisitionPose, FieldOfView

_CONTENT_LEVEL = 0.04  # encoded intensity above the black border of the camera
_CONTENT_MIN_SHARE = 0.02


def batch_view(value: torch.Tensor) -> torch.Tensor:
    """Reshape (B,) to (B, 1, 1) for per-sample operations on (B, H, W) maps."""
    return value[:, None, None]


def normalized_grid(fov: FieldOfView, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Coordinates in units of the field-of-view radius, centred on the field of view."""
    device = fov.cx.device
    y = torch.arange(height, device=device, dtype=torch.float32)
    x = torch.arange(width, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return (xx[None] - batch_view(fov.cx)) / batch_view(fov.radius), (yy[None] - batch_view(fov.cy)) / batch_view(
        fov.radius
    )


def field_support(image: torch.Tensor, fov: FieldOfView) -> torch.Tensor:
    """Pixels of the real field of view: the circle minus the bands the camera cut off.

    Cameras often truncate the circle, leaving black bands inside it. Degradations must not
    paint over those bands, which would give a classifier an artificial cue, and the visible
    retina must be measured against this support, not the full circle. Rows and columns are
    used, not single pixels, so that dark retina inside the image stays in the support.
    Fully black images keep the whole circle. Returns a (B, H, W) boolean mask.
    """
    height, width = image.shape[-2:]
    x, y = normalized_grid(fov.to(image.device), height, width)
    field = torch.hypot(x, y) <= 1
    bright = (image.max(dim=1).values > _CONTENT_LEVEL) & field
    bands = []
    for dim, length in ((2, width), (1, height)):
        has_content = bright.sum(dim=dim) > _CONTENT_MIN_SHARE * length
        forward = has_content.int().cummax(dim=1).values.bool()
        backward = has_content.flip(1).int().cummax(dim=1).values.flip(1).bool()
        band = forward & backward
        bands.append(band | ~has_content.any(dim=1, keepdim=True))
    rows, columns = bands
    return field & rows[:, :, None] & columns[:, None, :]


def support_from_bands(
    fov: FieldOfView, height: int, width: int, top: torch.Tensor, bottom: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    """Field support given by the preprocessing: the circle within inclusive row and column bands.

    This is the support stored per image, which is preferred over `field_support`: it does not
    depend on the image content, so dark images and fallback crops get their real field.
    """
    x, y = normalized_grid(fov, height, width)
    device = x.device
    rows = torch.arange(height, device=device)[None, :, None]
    columns = torch.arange(width, device=device)[None, None, :]
    inside_rows = (rows >= batch_view(top.to(device))) & (rows <= batch_view(bottom.to(device)))
    inside_columns = (columns >= batch_view(left.to(device))) & (columns <= batch_view(right.to(device)))
    return (torch.hypot(x, y) <= 1) & inside_rows & inside_columns


def decentration(pose: AcquisitionPose, params: dict) -> tuple[torch.Tensor, ...]:
    """Effective beam offset from the pupil centre: unit direction, size, excess over tolerance.

    Tilt adds to the lateral offset: both move the beam away from the pupil centre.
    """
    ex = pose.delta_x_mm + pose.theta_x_deg * params["theta_to_mm"]
    ey = pose.delta_y_mm + pose.theta_y_deg * params["theta_to_mm"]
    norm = torch.hypot(ex, ey)
    safe = norm.clamp(min=1e-6)
    excess = (norm - params["decentration_tolerance_mm"]).clamp(min=0)
    return ex / safe, ey / safe, norm, excess


def pupil_crop_geometry(pose: AcquisitionPose, params: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Radius and centre of the disc the pupil lets through, and whether it crops at all."""
    ux, uy, _, excess = decentration(pose, params)
    crop = params["pupil_crop"]
    loss = (crop["start_mm"] - pose.pupil_mm).clamp(min=0)
    radius = (1 - loss * crop["radius_loss_per_mm"]).clamp(min=crop["min_radius_frac"])
    cropped = loss > 0
    shift = excess * crop["shift_per_mm"] * cropped
    return radius, ux * shift, uy * shift, cropped


def lid_edge(pose: AcquisitionPose, x: torch.Tensor, params: dict) -> torch.Tensor:
    """Height of the lid margin; the lid descends from the top as blink goes from 0 to 1."""
    return batch_view(-1 + 2 * pose.blink) + params["blink"]["curvature"] * x**2


def unoccluded(pose: AcquisitionPose, x: torch.Tensor, y: torch.Tensor, params: dict) -> torch.Tensor:
    """Pixels where neither the pupil edge nor the lid block more than half of the light.

    This is the hard version of the soft masks in `degrade`, which cross one half exactly at
    the disc radius and at the lid margin, so both report the same pixels.
    """
    radius, px, py, cropped = pupil_crop_geometry(pose, params)
    inside = torch.hypot(x - batch_view(px), y - batch_view(py)) <= batch_view(radius)
    inside = inside | batch_view(~cropped)
    below = (y >= lid_edge(pose, x, params)) | batch_view(pose.blink <= 0)
    return inside & below


def support_on_grid(support: torch.Tensor, fov: FieldOfView, grid_size: int) -> torch.Tensor:
    """Resample an image-grid support onto a square grid spanning the field-of-view circle."""
    batch, height, width = support.shape
    device = support.device
    fov = fov.to(device)
    axis = (torch.arange(grid_size, device=device, dtype=torch.float32) - (grid_size - 1) / 2) / (grid_size / 2)
    gy, gx = torch.meshgrid(axis, axis, indexing="ij")
    px = batch_view(fov.cx) + gx[None] * batch_view(fov.radius)
    py = batch_view(fov.cy) + gy[None] * batch_view(fov.radius)
    # align_corners=True maps -1 and 1 to the centres of the first and last pixels.
    sample_at = torch.stack((2 * px / (width - 1) - 1, 2 * py / (height - 1) - 1), dim=-1)
    resampled = F.grid_sample(support[:, None].float(), sample_at, mode="nearest", align_corners=True)
    return resampled[:, 0] > 0.5
