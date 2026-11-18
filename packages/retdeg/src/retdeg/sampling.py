"""Random acquisition parameters per severity level."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from importlib import resources
from pathlib import Path

import torch
import yaml

from retdeg.geometry import support_on_grid, unoccluded
from retdeg.params import AcquisitionPose, FieldOfView, SensorParams

SEVERITIES = ("mild", "moderate", "severe")
# Training threshold on the visible retina: draws below it are truncated towards the target below.
TRAINING_MIN_VISIBLE_FRACTION = 0.5
# Visible retina given to the draws that fall below the threshold, uniformly.
TRAINING_TRUNCATION_TARGET = (0.6, 0.8)
_BISECTION_STEPS = 20


def load_config(path: str | Path | None = None) -> dict:
    """Load a parameter file: a path, the name of a packaged one (`calibrated`,
    `pose_stress`), or by default the packaged `default.yaml`."""
    if path is None or (isinstance(path, str) and "/" not in path and "\\" not in path and not path.endswith(".yaml")):
        name = "default" if path is None else path
        text = resources.files("retdeg").joinpath(f"config/{name}.yaml").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    check_numbers(config)
    return config


def check_numbers(node, where: str = "config") -> None:
    """Refuse a number that YAML read as text, such as `4e-05` under PyYAML's YAML 1.1.

    Every value of a retdeg configuration is a number, a list of numbers, a mapping or a
    plain word; a string that parses as a number is always a typo that would otherwise fail
    late or silently.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            check_numbers(value, f"{where}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            check_numbers(value, f"{where}[{index}]")
    elif isinstance(node, str):
        try:
            float(node)
        except ValueError:
            return
        raise ValueError(f"{where} = {node!r} is a number written as text; write it with a decimal point (e.g. 0.00004).")


def _uniform(low, high, n: int, generator, device) -> torch.Tensor:
    """Uniform draws; `low` and `high` may be floats or (n,) tensors."""
    return low + (high - low) * torch.rand(n, generator=generator, device=device)


def _sample_level(level: dict, n: int, generator, device, always_blink: bool):
    def uniform(bounds):
        return _uniform(bounds[0], bounds[1], n, generator, device)

    def angle():
        return uniform((0.0, 2 * math.pi))

    delta, delta_angle = uniform(level["delta_mm"]), angle()
    theta, theta_angle = uniform(level["theta_deg"]), angle()
    sign = torch.where(torch.rand(n, generator=generator, device=device) < 0.5, -1.0, 1.0)
    probability = 1.0 if always_blink else level["blink_probability"]
    blinking = torch.rand(n, generator=generator, device=device) < probability
    pose = AcquisitionPose(
        delta_x_mm=delta * torch.cos(delta_angle),
        delta_y_mm=delta * torch.sin(delta_angle),
        delta_d_mm=sign * uniform(level["distance_mm"]),
        theta_x_deg=theta * torch.cos(theta_angle),
        theta_y_deg=theta * torch.sin(theta_angle),
        pupil_mm=uniform(level["pupil_mm"]),
        blink=blinking * uniform(level["blink"]),
        motion_speed_mm_s=uniform(level["motion_speed_mm_s"]),
        motion_angle_deg=uniform((0.0, 360.0)),
        exposure_ms=uniform(level["exposure_ms"]),
        focus_error_mm=torch.zeros(n, device=device),
        opacity=torch.zeros(n, device=device),
    )
    sensor = SensorParams(
        shot_noise=uniform(level["shot_noise"]),
        read_noise=uniform(level["read_noise"]),
        jpeg_quality=uniform(level["jpeg_quality"]).round(),
        exposure_gain=torch.ones(n, device=device),
    )
    return pose, sensor


# Causes of a degraded acquisition. Each one drives all of its effects together in `degrade`
# (for example, a pose error gives crescent, vignetting, illumination gradient, reflex and
# a shifted pupil crop at once); the sampler only chooses which causes are present and how
# strong they are: causes, not effects, are activated.
CAUSES = ("pose", "pupil", "blink", "motion", "focus", "exposure", "opacity")


def _sample_causes(level: dict, nominal: dict, n: int, generator, device, forced: Sequence[str] | None):
    """Per-cause sampling: 1 to len(n_causes) causes per image, the rest at nominal values."""
    spec = level["causes"]
    names = [name for name in CAUSES if name in spec]
    if forced is not None:
        if unknown := set(forced) - set(names):
            raise ValueError(f"Causes not defined at this level: {unknown}")
        active = torch.tensor([[name in forced for name in names]] * n, device=device)
    else:
        counts = torch.tensor(level["n_causes"], dtype=torch.float32, device=device)
        k = torch.multinomial(counts.expand(n, -1), 1, generator=generator).squeeze(1) + 1
        weights = torch.tensor([float(spec[name]["weight"]) for name in names], device=device)
        order = torch.multinomial(weights.expand(n, -1), len(names), replacement=False, generator=generator)
        rank = torch.argsort(order, dim=1)
        active = rank < k[:, None]

    def on(name: str) -> torch.Tensor:
        return active[:, names.index(name)] if name in names else torch.zeros(n, dtype=torch.bool, device=device)

    def draw(cause: str, key: str, default: float = 0.0) -> torch.Tensor:
        """Uniform draw for every sample (fixed random stream), kept only where the cause is on."""
        bounds = spec.get(cause, {}).get(key, [default, default])
        values = _uniform(bounds[0], bounds[1], n, generator, device)
        return torch.where(on(cause), values, torch.full_like(values, default))

    delta, delta_angle = draw("pose", "delta_mm"), _uniform(0.0, 2 * math.pi, n, generator, device)
    theta, theta_angle = draw("pose", "theta_deg"), _uniform(0.0, 2 * math.pi, n, generator, device)
    sign = torch.where(torch.rand(n, generator=generator, device=device) < 0.5, -1.0, 1.0)
    pose = AcquisitionPose(
        delta_x_mm=delta * torch.cos(delta_angle),
        delta_y_mm=delta * torch.sin(delta_angle),
        delta_d_mm=sign * draw("pose", "distance_mm"),
        theta_x_deg=theta * torch.cos(theta_angle),
        theta_y_deg=theta * torch.sin(theta_angle),
        pupil_mm=draw("pupil", "pupil_mm", nominal["pupil_mm"]),
        blink=draw("blink", "blink"),
        motion_speed_mm_s=draw("motion", "motion_speed_mm_s"),
        motion_angle_deg=_uniform(0.0, 360.0, n, generator, device),
        exposure_ms=torch.full((n,), float(nominal["exposure_ms"]), device=device),
        focus_error_mm=draw("focus", "focus_error_mm"),
        opacity=draw("opacity", "opacity"),
    )
    quality = level.get("jpeg_quality", [0, 0])
    sensor = SensorParams(
        shot_noise=draw("exposure", "shot_noise"),
        read_noise=draw("exposure", "read_noise"),
        jpeg_quality=_uniform(quality[0], quality[1], n, generator, device).round(),
        exposure_gain=draw("exposure", "exposure_gain", 1.0),
    )
    return pose, sensor


def sample_params(
    severity: str | Sequence[str],
    n: int | None = None,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    config: dict | None = None,
    always_blink: bool = False,
    min_visible_fraction: float | None = None,
    support: torch.Tensor | None = None,
    fov: FieldOfView | None = None,
    causes: Sequence[str] | None = None,
) -> tuple[AcquisitionPose, SensorParams]:
    """Draw acquisitions from one severity level, or from one level per sample.

    With a per-cause configuration (levels with a `causes` block, as in calibrated.yaml),
    each image gets 1 to 3 causes; `causes` forces exactly those causes instead, which is
    how a grid shows one cause at each level. Older configurations draw every parameter.

    `generator` must live on `device`. `always_blink` is meant for visual grids, so that
    the blink family can be shown at every level. `min_visible_fraction` truncates the pupil
    and blink of any acquisition leaving less retina than that (see `truncate_to_visible`):
    training uses it, because such an image keeps a diagnostic label without showing the
    evidence. Evaluation leaves it unset. `support` and `fov` give the real field of view of
    each image, from `field_support`; without them the full circle is assumed.
    """
    config = config or load_config()
    levels = [severity] * n if isinstance(severity, str) else list(severity)
    if n is not None and len(levels) != n:
        raise ValueError(f"Got {len(levels)} severities for n={n}.")
    if unknown := set(levels) - set(config["severity"]):
        raise ValueError(f"Unknown severities: {unknown}")

    order, poses, sensors = [], [], []
    for level in dict.fromkeys(levels):
        positions = [i for i, name in enumerate(levels) if name == level]
        spec = config["severity"][level]
        if "causes" in spec:
            pose, sensor = _sample_causes(spec, config["nominal"], len(positions), generator, device, causes)
        else:
            pose, sensor = _sample_level(spec, len(positions), generator, device, always_blink)
        order.extend(positions)
        poses.append(pose)
        sensors.append(sensor)
    restore = torch.argsort(torch.tensor(order, device=device))
    pose = AcquisitionPose.concat(poses)[restore]
    sensor = SensorParams.concat(sensors)[restore]

    if min_visible_fraction is not None:
        pose, _ = truncate_to_visible(pose, levels, min_visible_fraction, generator, config, support, fov)
    return pose, sensor


def visible_fraction(
    pose: AcquisitionPose,
    config: dict | None = None,
    grid_size: int = 64,
    support: torch.Tensor | None = None,
    fov: FieldOfView | None = None,
) -> torch.Tensor:
    """Share of the real field of view still showing retina after pupil crop and blink.

    Pixels count as visible where the lid and the pupil edge transmit at least half of the
    light, the same criterion as `DegradationResult.valid_mask`. With `support`, the (B, H, W)
    mask from `field_support`, and its `fov`, the share is measured against the field the
    camera really captured, bands cut from the circle excluded; otherwise against the circle.
    """
    config = config or load_config()
    device = pose.pupil_mm.device
    axis = (torch.arange(grid_size, device=device, dtype=torch.float32) - (grid_size - 1) / 2) / (grid_size / 2)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    field = (torch.hypot(x, y) <= 1)[None]
    if support is not None:
        if fov is None:
            raise ValueError("A support needs the field of view it was computed with.")
        field = field & support_on_grid(support.to(device), fov, grid_size)
    visible = field & unoccluded(pose, x[None], y[None], config["model"])
    return visible.sum(dim=(-2, -1)) / field.sum(dim=(-2, -1)).clamp(min=1)


def _bisect(passes, low: torch.Tensor, high: torch.Tensor, keep_low: bool) -> torch.Tensor:
    """Find the boundary of a monotone pass/fail test, per sample, on the passing side.

    `passes(values)` returns a boolean per sample. With `keep_low`, `low` passes and `high`
    fails, and the largest passing value is returned; otherwise the reverse, and the smallest.
    """
    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2
        ok = passes(middle)
        if keep_low:
            low, high = torch.where(ok, middle, low), torch.where(ok, high, middle)
        else:
            low, high = torch.where(ok, low, middle), torch.where(ok, middle, high)
    return low if keep_low else high


def truncate_to_visible(
    pose: AcquisitionPose,
    levels: Sequence[str],
    min_visible_fraction: float,
    generator: torch.Generator | None = None,
    config: dict | None = None,
    support: torch.Tensor | None = None,
    fov: FieldOfView | None = None,
    grid_size: int = 64,
    target_range: tuple[float, float] = TRAINING_TRUNCATION_TARGET,
) -> tuple[AcquisitionPose, torch.Tensor]:
    """Bring every acquisition below `min_visible_fraction` to a visible retina in `target_range`.

    Rejection would keep each level's count but spend many draws on the severe level, and
    truncating exactly at the threshold would pile the truncated draws there. Here only
    acquisitions below the threshold change, and only in the two parameters that occlude the
    field. Each gets a target drawn uniformly from `target_range` and moves along the segment
    from its own pupil and blink towards the least occluding values of its level (pupil at
    which cropping starts, the level's mildest blink, or no blink if it was not blinking),
    stopping where the target is reached. The mix of pupil and lid occlusion of the original
    draw is kept. Decentration, defocus, motion and sensor parameters keep their values.
    Returns the new pose and which acquisitions were truncated, so the effective mixture can
    be documented.
    """
    low_target, high_target = target_range
    if not min_visible_fraction <= low_target <= high_target <= 1:
        raise ValueError(f"The target range {target_range} must lie between the threshold and 1.")
    config = config or load_config()
    model = config["model"]
    device = pose.pupil_mm.device
    if support is not None and fov is None:
        raise ValueError("A support needs the field of view it was computed with.")

    def measure(candidate: AcquisitionPose, rows: torch.Tensor) -> torch.Tensor:
        rows_support = None if support is None else support.to(device)[rows]
        rows_fov = None if fov is None else fov.to(device)[rows]
        return visible_fraction(candidate, config, grid_size, rows_support, rows_fov)

    everyone = torch.arange(len(pose), device=device)
    truncated = measure(pose, everyone) < min_visible_fraction
    if not truncated.any():
        return pose, truncated

    rows = torch.nonzero(truncated).flatten()
    chosen = pose[rows]
    names = [levels[i] for i in rows.tolist()]
    target = _uniform(low_target, high_target, len(rows), generator, device)
    def lowest_blink(level: dict) -> float:
        bounds = level["causes"].get("blink", {}).get("blink", [0.0, 0.0]) if "causes" in level else level["blink"]
        return float(bounds[0])

    blink_low = torch.tensor([lowest_blink(config["severity"][name]) for name in names], device=device)
    start = torch.full_like(chosen.pupil_mm, model["pupil_crop"]["start_mm"])
    pupil_open = torch.maximum(start, chosen.pupil_mm)
    floor = torch.where(chosen.blink > 0, torch.minimum(blink_low, chosen.blink), torch.zeros_like(chosen.blink))

    def passes(**changes) -> torch.Tensor:
        return measure(replace(chosen, **changes), rows) >= target

    # If the least occluding end still hides too much, lower its blink until it reaches the target.
    lowered = ~passes(pupil_mm=pupil_open, blink=floor)
    if lowered.any():
        largest = _bisect(lambda b: passes(pupil_mm=pupil_open, blink=b), torch.zeros_like(floor), floor, keep_low=True)
        floor = torch.where(lowered, largest, floor)
        if not passes(pupil_mm=pupil_open, blink=floor).all():
            raise RuntimeError(f"No acquisition can keep {low_target} of the retina visible.")

    def along(s: torch.Tensor) -> dict:
        # s = 0 is the least occluding end, s = 1 the original draw; occlusion grows with s.
        return {"pupil_mm": pupil_open + s * (chosen.pupil_mm - pupil_open), "blink": floor + s * (chosen.blink - floor)}

    s = _bisect(lambda value: passes(**along(value)), torch.zeros_like(target), torch.ones_like(target), keep_low=True)
    result = replace(chosen, **along(s))
    if not passes(**along(s)).all():
        raise RuntimeError("Truncation left an acquisition below its visible-retina target.")

    merged = {}
    for name in ("pupil_mm", "blink"):
        values = getattr(pose, name).clone()
        values[rows] = getattr(result, name)
        merged[name] = values
    return replace(pose, **merged), truncated
