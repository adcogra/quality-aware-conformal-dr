"""Forward degradation model: retina, optics, reflections, occlusion, motion, sensor, encoding.

Functions are phenomenological: they depend on the pose in a physically motivated way, but
this is not a complete optical model. Physical effects are applied to linear intensity, so
the encoded input is linearised first and encoded again at the end.
"""

from __future__ import annotations

import io
import math
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from retdeg.geometry import batch_view as _batch
from retdeg.geometry import decentration as _decentration
from retdeg.geometry import field_support, lid_edge, normalized_grid, pupil_crop_geometry
from retdeg.params import AcquisitionPose, FieldOfView, SensorParams
from retdeg.sampling import load_config

ALL_FAMILIES = (
    "defocus",
    "vignetting",
    "illumination",
    "crescent",
    "reflex",
    "pupil_crop",
    "blink",
    "motion",
    "noise",
    "jpeg",
    "opacity",
    "exposure",
)
_MIN_BLUR_PX = 0.5


@dataclass
class DegradationResult:
    image: torch.Tensor  # (B, 3, H, W), encoded, in [0, 1]
    valid_mask: torch.Tensor  # (B, H, W): pixels still showing retina
    pose: AcquisitionPose
    sensor: SensorParams


def srgb_to_linear(image: torch.Tensor) -> torch.Tensor:
    return torch.where(image <= 0.04045, image / 12.92, ((image.clamp(min=0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(image: torch.Tensor) -> torch.Tensor:
    return torch.where(image <= 0.0031308, image * 12.92, 1.055 * image.clamp(min=1e-8) ** (1 / 2.4) - 0.055)


def _smoothstep(edge0, edge1, value: torch.Tensor) -> torch.Tensor:
    t = ((value - edge0) / (edge1 - edge0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _fft_blur(linear: torch.Tensor, mask: torch.Tensor, kernels: torch.Tensor, padding: int) -> torch.Tensor:
    """Convolve inside the mask, renormalising so the black border does not bleed in.

    `kernels` is (B, H+padding, W+padding), with its origin at index (0, 0).
    """
    height, width = linear.shape[-2:]
    size = (height + padding, width + padding)
    spectrum = torch.fft.rfft2(kernels / kernels.sum(dim=(-2, -1), keepdim=True), s=size)
    numerator = torch.fft.irfft2(torch.fft.rfft2(linear * mask[:, None], s=size) * spectrum[:, None], s=size)
    denominator = torch.fft.irfft2(torch.fft.rfft2(mask, s=size) * spectrum, s=size)
    numerator = numerator[..., :height, :width]
    denominator = denominator[..., :height, :width]
    return (numerator / denominator[:, None].clamp(min=1e-3)).clamp(0, 1) * mask[:, None]


def _kernel_coordinates(height: int, width: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed pixel offsets laid out with wrap-around, as the FFT expects."""
    ky = torch.fft.fftfreq(height, d=1 / height, device=device)
    kx = torch.fft.fftfreq(width, d=1 / width, device=device)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    return xx, yy


def _apply_defocus(linear, mask, radius_px: torch.Tensor) -> torch.Tensor:
    active = radius_px >= _MIN_BLUR_PX
    if not active.any():
        return linear
    padding = int(radius_px[active].max().ceil()) + 2
    height, width = linear.shape[-2:]
    xx, yy = _kernel_coordinates(height + padding, width + padding, linear.device)
    radius = _batch(radius_px[active])
    kernels = (radius - torch.hypot(xx, yy)[None] + 0.5).clamp(0, 1)
    output = linear.clone()
    output[active] = _fft_blur(linear[active], mask[active], kernels, padding)
    return output


def _apply_motion(linear, mask, length_px: torch.Tensor, angle_deg: torch.Tensor) -> torch.Tensor:
    active = length_px >= 2 * _MIN_BLUR_PX
    if not active.any():
        return linear
    padding = int(length_px[active].max().ceil()) + 2
    height, width = linear.shape[-2:]
    xx, yy = _kernel_coordinates(height + padding, width + padding, linear.device)
    angle = torch.deg2rad(angle_deg[active])
    along = xx[None] * _batch(torch.cos(angle)) + yy[None] * _batch(torch.sin(angle))
    across = -xx[None] * _batch(torch.sin(angle)) + yy[None] * _batch(torch.cos(angle))
    half = _batch(length_px[active]) / 2
    kernels = (1 - across.abs()).clamp(0, 1) * (half - along.abs() + 0.5).clamp(0, 1)
    output = linear.clone()
    output[active] = _fft_blur(linear[active], mask[active], kernels, padding)
    return output


def _low_frequency_field(batch: int, cells: int, height: int, width: int, generator, device) -> torch.Tensor:
    """Smooth random field in [-1, 1] of shape (B, H, W)."""
    coarse = 2 * torch.rand(batch, 1, cells, cells, generator=generator, device=device) - 1
    return F.interpolate(coarse, size=(height, width), mode="bicubic", align_corners=True)[:, 0].clamp(-1, 1)


def _jpeg_round_trip(array: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))


def jpeg_threads() -> int:
    """Threads for the JPEG round trip: RETDEG_JPEG_THREADS, else OMP_NUM_THREADS, else the cores.

    The launchers set OMP_NUM_THREADS to the CPU quota, so the pool never oversubscribes it.
    """
    for name in ("RETDEG_JPEG_THREADS", "OMP_NUM_THREADS"):
        if value := os.environ.get(name):
            return max(int(value), 1)
    return os.cpu_count() or 1


_POOL: ThreadPoolExecutor | None = None


def _pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=jpeg_threads(), thread_name_prefix="retdeg-jpeg")
    return _POOL


def _compress_jpeg(image: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
    """Real JPEG round trip, on CPU, only for samples with quality above zero.

    The batch crosses to the CPU once and back once; the images are encoded in a thread pool,
    since Pillow releases the GIL while it encodes and decodes. The result does not depend on
    the number of threads.
    """
    indices = torch.nonzero(quality > 0).flatten()
    if len(indices) == 0:
        return image.clone()
    arrays = (image[indices].permute(0, 2, 3, 1).clamp(0, 1) * 255).round().byte().cpu().numpy()
    qualities = [int(q) for q in quality[indices].tolist()]
    decoded = list(_pool().map(_jpeg_round_trip, arrays, qualities))
    restored = torch.from_numpy(np.stack(decoded)).to(image.device, image.dtype).permute(0, 3, 1, 2) / 255
    output = image.clone()
    output[indices] = restored
    return output


def _camera_noise(white: torch.Tensor, p: dict, radius_px: torch.Tensor) -> torch.Tensor:
    """Turn white per-pixel RGB noise into camera-like noise, with the same unit variance.

    In a fundus camera the noise is born on the Bayer sensor, interpolated by demosaicing
    and smoothed by in-camera processing before JPEG: it is mostly luminance, with grain
    larger than a pixel. The luminance and chroma parts
    are taken from the same draw, so the random stream is unchanged, then blurred with a
    Gaussian of `sigma_px` (at a 256 px field radius, scaled with the image) and mixed with
    chroma at `chroma_share` of the luminance amplitude.
    """
    mean = white.mean(dim=1, keepdim=True)
    luminance = mean * math.sqrt(white.shape[1])  # unit variance
    chroma = (white - mean) * math.sqrt(white.shape[1] / (white.shape[1] - 1))  # unit variance
    sigma = float(p["sigma_px"]) * float(radius_px.mean()) / 256
    if sigma > 0.2:
        radius = max(int(math.ceil(3 * sigma)), 1)
        offsets = torch.arange(-radius, radius + 1, device=white.device, dtype=white.dtype)
        kernel = torch.exp(-(offsets**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        gain = 1 / float((kernel**2).sum())  # restores unit variance after a 1D pass
        def blur(field: torch.Tensor) -> torch.Tensor:
            channels = field.shape[1]
            k = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
            field = F.conv2d(F.pad(field, (radius, radius, 0, 0), mode="reflect"), k, groups=channels)
            field = F.conv2d(F.pad(field, (0, 0, radius, radius), mode="reflect"), k.transpose(-1, -2), groups=channels)
            return field * gain
        luminance, chroma = blur(luminance), blur(chroma)
    noise = luminance + p["chroma_share"] * chroma
    return noise / math.sqrt(1 + p["chroma_share"] ** 2)


def degrade(
    image: torch.Tensor,
    fov: FieldOfView,
    pose: AcquisitionPose,
    sensor: SensorParams | None = None,
    enabled: Iterable[str] | None = None,
    generator: torch.Generator | None = None,
    config: dict | None = None,
    support: torch.Tensor | None = None,
) -> DegradationResult:
    """Apply the degradations implied by an acquisition.

    `image` is (B, 3, H, W), encoded, in [0, 1]. `enabled` restricts the families, which is
    how a family is left out of training or shown alone. Samples with nothing to apply are
    returned unchanged. `generator` must live on the image's device. `support` is the (B, H, W)
    field stored by the preprocessing (see `support_from_bands`); without it the field is
    estimated from the image with `field_support`.
    """
    families = set(ALL_FAMILIES if enabled is None else enabled)
    if unknown := families - set(ALL_FAMILIES):
        raise ValueError(f"Unknown degradation families: {unknown}")
    params = (config or load_config())["model"]
    batch, _, height, width = image.shape
    device = image.device
    pose, fov = pose.to(device), fov.to(device)
    sensor = SensorParams.clean(batch, device) if sensor is None else sensor.to(device)
    for name, group in (("pose", pose), ("field of view", fov), ("sensor", sensor)):
        if len(group) != batch:
            raise ValueError(f"The {name} has {len(group)} samples, the image batch has {batch}.")

    x, y = normalized_grid(fov, height, width)
    rho = torch.hypot(x, y)
    if support is None:
        support = field_support(image, fov)
    elif support.shape != (batch, height, width):
        raise ValueError(f"The support has shape {tuple(support.shape)}, expected {(batch, height, width)}.")
    fov_mask = support.to(device).float()
    valid = fov_mask.clone()
    active = torch.zeros(batch, dtype=torch.bool, device=device)

    ux, uy, decentration, excess = _decentration(pose, params)
    distance = pose.delta_d_mm.abs()

    linear = srgb_to_linear(image)

    if "defocus" in families:
        p = params["defocus"]
        # Working-distance error and refractive focus error both blur the image.
        blur_mm = (distance - p["dead_zone_mm"]).clamp(min=0) + pose.focus_error_mm.abs()
        radius_px = blur_mm * p["radius_per_mm"] * fov.radius
        linear = _apply_defocus(linear, fov_mask, radius_px)
        active |= radius_px >= _MIN_BLUR_PX

    if "vignetting" in families:
        p = params["vignetting"]
        strength = (
            (p["pupil_ref_mm"] - pose.pupil_mm).clamp(min=0) * p["per_pupil_mm"]
            + distance * p["per_distance_mm"]
            + excess * p["per_decentration_mm"]
        ).clamp(max=p["max_strength"])
        edge0 = p["radius_frac"] - p["width_frac"]
        edge1 = p["radius_frac"] + p["width_frac"]
        linear = linear * (1 - _batch(strength) * _smoothstep(edge0, edge1, rho))[:, None]
        active |= strength > 0

    if "illumination" in families:
        p = params["illumination"]
        gradient = (excess * p["gradient_per_mm"] + distance * p["gradient_per_distance_mm"]).clamp(
            max=p["max_gradient"]
        )
        ramp = x * _batch(ux) + y * _batch(uy)
        gain = (1 + _batch(gradient) * ramp.clamp(-1, 1)).clamp(min=0.05)
        amplitude = (excess * p["field_per_mm"]).clamp(max=p["max_field"])
        if (amplitude > 0).any():
            field = _low_frequency_field(batch, p["field_cells"], height, width, generator, device)
            gain = gain * (1 + _batch(amplitude) * field).clamp(min=0.05)
        linear = linear * gain[:, None]
        active |= gradient > 0

    if "crescent" in families:
        p = params["crescent"]
        amount = (excess * p["gain_per_mm"]).clamp(max=p["max_gain"])
        shift = excess * p["shift_per_mm"]
        # The crescent is the part of the field outside a disc displaced away from it.
        outside = torch.hypot(x + _batch(ux * shift), y + _batch(uy * shift)) - 1
        weight = _batch(amount) * _smoothstep(0.0, p["edge_frac"], outside) * fov_mask
        color = torch.tensor(p["color"], device=device, dtype=linear.dtype)[None, :, None, None]
        linear = linear + weight[:, None] * color
        active |= amount > 0

    if "reflex" in families:
        p = params["reflex"]
        amount = (
            distance * p["gain_per_distance_mm"] + excess * p["gain_per_decentration_mm"]
        ).clamp(max=p["max_gain"])
        offset = decentration * p["offset_per_mm"]
        squared = (x - _batch(ux * offset)) ** 2 + (y - _batch(uy * offset)) ** 2
        weight = _batch(amount) * torch.exp(-squared / (2 * p["sigma_frac"] ** 2)) * fov_mask
        color = torch.tensor(p["color"], device=device, dtype=linear.dtype)[None, :, None, None]
        linear = linear + weight[:, None] * color
        active |= amount > 0

    if "opacity" in families and (pose.opacity > 0).any():
        # Media opacity (cataract-like): forward scatter adds a low-frequency veil, lowers
        # contrast, desaturates and absorbs some light. It happens inside the eye, so before
        # the pupil and lid occlusions.
        p = params["opacity"]
        amount = pose.opacity.clamp(0, 1)
        cells = p["veil_cells"]
        weights = F.adaptive_avg_pool2d(fov_mask[:, None], cells).clamp(min=1e-3)
        coarse = F.adaptive_avg_pool2d(linear * fov_mask[:, None], cells) / weights
        veil_source = F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
        glow = torch.tensor(p["glow_color"], device=device, dtype=linear.dtype)[None, :, None, None]
        veil = _batch(amount * p["veil_max"])[:, None]
        scattered = veil_source * (1 - p["glow_share"]) + glow * veil_source.mean(dim=(1, 2, 3), keepdim=True) * p["glow_share"]
        linear = (1 - veil) * linear + veil * scattered
        luminance = (linear * torch.tensor([0.2126, 0.7152, 0.0722], device=device, dtype=linear.dtype)[None, :, None, None]).sum(1, keepdim=True)
        keep_color = 1 - _batch(amount * p["desaturation_max"])[:, None]
        linear = (luminance + (linear - luminance) * keep_color) * (1 - _batch(amount * p["absorption_max"])[:, None])
        linear = linear * fov_mask[:, None]
        active |= amount > 0

    if "pupil_crop" in families:
        p = params["pupil_crop"]
        radius, px, py, cropped = pupil_crop_geometry(pose, params)
        distance_map = torch.hypot(x - _batch(px), y - _batch(py))
        keep = 1 - _smoothstep(_batch(radius) - p["edge_frac"], _batch(radius) + p["edge_frac"], distance_map)
        keep = torch.where(_batch(cropped), keep, torch.ones_like(keep))
        linear = linear * keep[:, None]
        valid = valid * (keep > 0.5)
        active |= cropped

    if "blink" in families:
        p = params["blink"]
        closing = pose.blink > 0
        # The lid descends from the top of the field: blink 0 is open, 1 covers it all.
        edge = lid_edge(pose, x, params)
        visible = _smoothstep(edge - p["edge_frac"], edge + p["edge_frac"], y)
        visible = torch.where(_batch(closing), visible, torch.ones_like(visible))
        # The lid is out of focus and not uniform: lit, slightly reddish skin near its margin,
        # darker further in. Without `edge_color` it is a flat colour (older configurations).
        far = torch.tensor(p["color"], device=device, dtype=linear.dtype)[None, :, None, None]
        near = torch.tensor(p.get("edge_color", p["color"]), device=device, dtype=linear.dtype)[None, :, None, None]
        depth = (edge - y).clamp(min=0)[:, None]
        color = far + (near - far) * torch.exp(-depth / p.get("depth_frac", 1.0))
        occluded = (1 - visible)[:, None] * fov_mask[:, None]
        linear = linear * (1 - occluded) + color * occluded
        valid = valid * (visible > 0.5)
        active |= closing

    if "motion" in families:
        p = params["motion"]
        travel_mm = pose.motion_speed_mm_s * pose.exposure_ms / 1000
        length_px = travel_mm * p["length_per_mm"] * fov.radius
        linear = _apply_motion(linear, fov_mask, length_px, pose.motion_angle_deg)
        active |= length_px >= 2 * _MIN_BLUR_PX

    if "exposure" in families:
        gain = sensor.exposure_gain
        linear = linear * _batch(gain)[:, None]
        active |= gain != 1

    linear = linear.clamp(0, 1)

    if "noise" in families:
        # Underexposure means fewer photons for the same signal, so the sensor noise grows by
        # the inverse of the gain (exposure and noise are one coupled cause),
        # up to a physical limit of the camera's gain.
        n = params.get("noise", {})
        amplification = (1 / sensor.exposure_gain.clamp(min=0.05)).clamp(min=1, max=n.get("max_amplification", 20.0))
        shot = _batch(sensor.shot_noise * amplification)[:, None]
        read = _batch(sensor.read_noise * amplification)[:, None]
        variance = shot * linear + read**2
        noise = torch.randn(linear.shape, generator=generator, device=device, dtype=linear.dtype)
        if n:
            noise = _camera_noise(noise, n, fov.radius)
        linear = (linear + variance.sqrt() * noise * fov_mask[:, None]).clamp(0, 1)
        active |= (sensor.shot_noise > 0) | (sensor.read_noise > 0)

    output = linear_to_srgb(linear).clamp(0, 1)

    if "jpeg" in families:
        quality = sensor.jpeg_quality.clamp(0, 100)
        output = torch.where(_batch(active)[:, None], output, image)
        output = _compress_jpeg(output, quality)
        active |= quality > 0

    output = torch.where(_batch(active)[:, None], output, image)
    return DegradationResult(image=output, valid_mask=valid.bool(), pose=pose, sensor=sensor)


def lesion_visibility(lesion_mask: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Share of the lesion area that falls in pixels still showing retina, per sample."""
    lesion = lesion_mask.bool()
    total = lesion.sum(dim=(-2, -1)).clamp(min=1)
    return (lesion & valid_mask).sum(dim=(-2, -1)) / total


