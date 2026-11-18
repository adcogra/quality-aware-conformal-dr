"""Crop the black border, centre the field of view and resize.

No intensity normalisation is applied: it would hide the illumination problems under study.
Images whose circle cannot be fitted fall back to a simpler crop and are flagged, never
dropped, because failures concentrate in dark images and dropping them would bias the
lowest-quality stratum.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ANALYSIS_SIZE = 512
BACKGROUND_THRESHOLD = 12
MIN_FOV_AREA_FRACTION = 0.05
MAX_FIT_RESIDUAL = 0.02
FIT_ITERATIONS = 5


@dataclass(frozen=True)
class FieldOfView:
    """Circle of the field of view, in pixels of the image it was estimated on."""

    cx: float
    cy: float
    radius: float
    status: str  # "circle", "fallback_bbox" or "fallback_full"
    residual: float = float("nan")


def _fit_circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle fit (Kasa)."""
    design = np.column_stack([x, y, np.ones_like(x)])
    solution, *_ = np.linalg.lstsq(design, x**2 + y**2, rcond=None)
    cx, cy = solution[0] / 2, solution[1] / 2
    return cx, cy, float(np.sqrt(max(solution[2] + cx**2 + cy**2, 0.0)))


def estimate_fov(gray: np.ndarray) -> FieldOfView:
    """Estimate the field of view from a grayscale image with values in [0, 255].

    The circle is fitted to the left and right mask edges of each row, which remain valid
    when the camera truncates the top and bottom of the circle.
    """
    height, width = gray.shape
    mask = gray > BACKGROUND_THRESHOLD
    full = FieldOfView(width / 2, height / 2, min(height, width) / 2, "fallback_full")
    if mask.mean() < MIN_FOV_AREA_FRACTION:
        return full

    rows = np.flatnonzero(mask.sum(axis=1) > 0.02 * width)
    columns = np.flatnonzero(mask.sum(axis=0) > 0.02 * height)
    if len(rows) == 0 or len(columns) == 0:
        return full
    top, bottom = rows[0], rows[-1]
    left, right = columns[0], columns[-1]
    bbox = FieldOfView(
        (left + right) / 2, (top + bottom) / 2, max(right - left, bottom - top) / 2, "fallback_bbox"
    )

    xs, ys = [], []
    for row in rows:
        hits = np.flatnonzero(mask[row])
        xs += [hits[0], hits[-1]]
        ys += [row, row]
    x, y = np.asarray(xs, float), np.asarray(ys, float)

    keep = np.ones_like(x, dtype=bool)
    cx, cy, radius = bbox.cx, bbox.cy, bbox.radius
    for _ in range(FIT_ITERATIONS):
        if keep.sum() < 20:
            return bbox
        cx, cy, radius = _fit_circle(x[keep], y[keep])
        distance = np.abs(np.hypot(x - cx, y - cy) - radius)
        keep = distance <= max(2.0, 2.0 * np.median(distance[keep]))
    if radius <= 0:
        return bbox
    residual = float(np.median(np.abs(np.hypot(x[keep] - cx, y[keep] - cy) - radius)) / radius)

    implausible = (
        residual > MAX_FIT_RESIDUAL
        or keep.mean() < 0.5
        or radius < 0.25 * min(height, width)
        or radius > max(height, width)
        or not (0 <= cx < width and 0 <= cy < height)
    )
    if implausible:
        return FieldOfView(bbox.cx, bbox.cy, bbox.radius, "fallback_bbox", residual)
    return FieldOfView(float(cx), float(cy), float(radius), "circle", residual)


@dataclass(frozen=True)
class OutputField:
    """Field of view in pixel indices of the cropped image, which is what `retdeg` uses.

    The crop centres the estimated circle, so the circle is always the inscribed one; for
    fallbacks that circle is only the bounding box's and the bands carry the real field.
    The field is the circle restricted to rows `top..bottom` and columns `left..right`
    (inclusive), the bands where the camera recorded content.
    """

    field_cx: float
    field_cy: float
    field_radius: float
    field_top: int
    field_bottom: int
    field_left: int
    field_right: int
    field_fraction: float  # share of the circle inside the bands


def content_bands(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    """First and last rows and columns with content, as used by `estimate_fov`, or None."""
    height, width = gray.shape
    mask = gray > BACKGROUND_THRESHOLD
    rows = np.flatnonzero(mask.sum(axis=1) > 0.02 * width)
    columns = np.flatnonzero(mask.sum(axis=0) > 0.02 * height)
    if len(rows) == 0 or len(columns) == 0:
        return None
    return int(rows[0]), int(rows[-1]), int(columns[0]), int(columns[-1])


def field_mask(size: int, top: int, bottom: int, left: int, right: int) -> np.ndarray:
    """Boolean (size, size) mask of the field: the inscribed circle within the bands."""
    yy, xx = np.mgrid[:size, :size]
    centre = (size - 1) / 2
    disc = np.hypot(xx - centre, yy - centre) <= size / 2
    return disc & (yy >= top) & (yy <= bottom) & (xx >= left) & (xx <= right)


def output_field(gray: np.ndarray, fov: FieldOfView, size: int) -> OutputField:
    """Map the content bands of the analysis image into the cropped image.

    `gray` and `fov` share the same coordinates. Pixel index i covers [i, i + 1) in
    continuous coordinates, the convention PIL's affine transform follows.
    """
    scale = size / (2 * fov.radius)
    bands = content_bands(gray)
    if bands is None:
        top, bottom, left, right = 0, size - 1, 0, size - 1
    else:
        row0, row1, col0, col1 = bands

        def to_output(start: float, stop: float, origin: float) -> tuple[int, int]:
            # Output pixels whose centre lies inside [start, stop) of the analysis image.
            low = (start - origin) * scale - 0.5
            high = (stop - origin) * scale - 0.5
            return max(int(np.ceil(low)), 0), min(int(np.floor(high)), size - 1)

        top, bottom = to_output(row0, row1 + 1, fov.cy - fov.radius)
        left, right = to_output(col0, col1 + 1, fov.cx - fov.radius)
    inside = field_mask(size, top, bottom, left, right).sum()
    circle = field_mask(size, 0, size - 1, 0, size - 1).sum()
    centre = (size - 1) / 2
    return OutputField(centre, centre, size / 2, top, bottom, left, right, float(inside / circle))


def crop_to_fov(image: Image.Image, fov: FieldOfView, size: int) -> Image.Image:
    """Crop the square bounding the circle, padding with black, and resize."""
    half = fov.radius
    box = (fov.cx - half, fov.cy - half, fov.cx + half, fov.cy + half)
    scale = size / (2 * half)
    return image.transform(
        (size, size),
        Image.Transform.AFFINE,
        (1 / scale, 0, box[0], 0, 1 / scale, box[1]),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(0, 0, 0),
    )


def preprocess_image(image: Image.Image, size: int) -> tuple[Image.Image, FieldOfView, OutputField]:
    """Crop one RGB photograph to its field of view: the whole preprocessing, in memory."""
    small = image.copy()
    small.thumbnail((ANALYSIS_SIZE, ANALYSIS_SIZE))
    ratio = image.width / small.width
    gray = np.asarray(small.convert("L"))
    found = estimate_fov(gray)
    fov = FieldOfView(found.cx * ratio, found.cy * ratio, found.radius * ratio, found.status, found.residual)
    return crop_to_fov(image, fov, size), fov, output_field(gray, found, size)


def preprocess_file(source: Path, destination: Path, size: int, jpeg_quality: int = 95) -> dict:
    """Preprocess one image and return its record, including any failure."""
    record = {"source": str(source), "destination": str(destination), "size": size}
    try:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        record |= {"original_width": image.width, "original_height": image.height}
        cropped, fov, field = preprocess_image(image, size)
        destination.parent.mkdir(parents=True, exist_ok=True)
        cropped.save(destination, "JPEG", quality=jpeg_quality, subsampling=0)
        record |= asdict(fov) | asdict(field) | {"error": ""}
    except Exception as error:  # noqa: BLE001 - a corrupt file must be recorded, not stop the batch
        record |= {"status": "error", "error": repr(error)}
    return record
