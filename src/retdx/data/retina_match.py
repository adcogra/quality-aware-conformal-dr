"""Decide whether two fundus photographs show the same retina (duplicate audit, version 2).

Low-resolution appearance does not work: every fundus photograph looks alike at 32 px. Two
stages compare vessel structure instead:

1. `vessel_descriptor`: a vector of the vessel map (green channel, high-pass, 64x64) used to
   find each image's nearest neighbours. Cheap, only proposes candidates.
2. `match_inliers`: ORB keypoints on the contrast-enhanced green channel, matched with a
   ratio test, and a similarity transform fitted with RANSAC. The geometrically consistent
   inliers, and the number of distinct image cells they cover, are the evidence: they
   survive recompression, rescaling, cropping and illumination changes, and different
   retinas give few. Fits with an implausible scale or rotation count as no match.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DESCRIPTOR_SIZE = 256  # image size for the vessel map
DESCRIPTOR_GRID = 64  # vessel map pooled to this many cells per side
MATCH_SIZE = 512
ORB_FEATURES = 1500
RATIO = 0.8
RANSAC_PIXELS = 6.0
SCALE_RANGE = (0.5, 2.0)
# Copies and re-takes of one retina are barely rotated; a large rotation means the fit locked
# onto a rotationally symmetric structure such as the optic disc rim.
MAX_ROTATION_DEG = 15.0
CELL = 64  # inliers are also counted by distinct cells of this size, so one region cannot carry a match
_DARK = 15  # green level below which pixels are outside the retina


def _green(image: Image.Image, size: int) -> np.ndarray:
    return np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))[..., 1]


def _retina_mask(green: np.ndarray, erode: int) -> np.ndarray:
    mask = (green > _DARK).astype(np.uint8)
    if erode > 0:
        mask = cv2.erode(mask, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))
    return mask


def _vessel_map(green: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Dark structure relative to its surround (vessels, haemorrhages), zero elsewhere.

    Bright structure (camera dust, reflections, exudates) is clipped away: it sits at fixed
    image positions in every photograph of a camera and would match across different eyes.
    The normalised blur keeps the dark border from creating a ring of false vessels.
    """
    green = green.astype(np.float32)
    mask = mask.astype(np.float32)
    blur = cv2.GaussianBlur(green * mask, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(mask, (0, 0), sigma), 1e-3)
    return np.clip(blur - green, 0, None) * mask


def vessel_descriptor(image: Image.Image) -> np.ndarray:
    """Unit vector of the pooled vessel map; zero for an image with no retina."""
    green = _green(image, DESCRIPTOR_SIZE)
    mask = _retina_mask(green, erode=4)
    vessels = _vessel_map(green, mask, sigma=6)
    level = vessels[mask > 0].mean() if mask.sum() > 0 else 0.0
    vessels = vessels / max(level, 1e-3)
    factor = DESCRIPTOR_SIZE // DESCRIPTOR_GRID
    pooled = vessels.reshape(DESCRIPTOR_GRID, factor, DESCRIPTOR_GRID, factor).mean(axis=(1, 3)).flatten()
    pooled = pooled - pooled.mean()
    norm = np.linalg.norm(pooled)
    return (pooled / norm if norm > 1e-6 else np.zeros_like(pooled)).astype(np.float32)


@dataclass
class Keypoints:
    points: np.ndarray  # (N, 2) float32, pixel coordinates at MATCH_SIZE
    descriptors: np.ndarray | None  # (N, 32) uint8, or None without keypoints


KEYPOINT_MARGIN = 24  # pixels at MATCH_SIZE kept away from the field edge (notches, rim glare)
BRIGHT_SPOT_PX = 17  # bright structures narrower than this are removed before matching


def keypoints(image: Image.Image) -> Keypoints:
    """ORB keypoints of the vessel map, away from the field edge.

    Version 2 used the contrast-enhanced green channel and matched different eyes through
    fixed camera artefacts (bright dust spots, the field notch) at identical positions. Only
    dark structure is kept now.
    """
    green = _green(image, MATCH_SIZE)
    mask = _retina_mask(green, erode=KEYPOINT_MARGIN)
    # Opening removes bright spots smaller than the element, which would otherwise leave a
    # dark halo in the vessel map; dark vessels are unchanged by it.
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BRIGHT_SPOT_PX, BRIGHT_SPOT_PX))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, element)
    vessels = _vessel_map(green, mask, sigma=8)
    top = np.percentile(vessels[mask > 0], 99.5) if mask.sum() > 0 else 0.0
    enhanced = (np.clip(vessels / max(top, 1e-3), 0, 1) * 255).astype(np.uint8)
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES, fastThreshold=10)
    found, descriptors = orb.detectAndCompute(enhanced, mask)
    points = np.array([point.pt for point in found], dtype=np.float32).reshape(-1, 2)
    return Keypoints(points, descriptors)


def load_keypoints(path: str | Path) -> Keypoints:
    with Image.open(path) as opened:
        return keypoints(opened)


@dataclass
class MatchResult:
    inliers: int
    cells: int  # distinct CELL x CELL cells holding inliers
    matches: int
    scale: float  # of the fitted similarity; nan when none was fitted
    rotation_deg: float


def match_inliers(a: Keypoints, b: Keypoints) -> MatchResult:
    """Inliers of a RANSAC similarity between the ratio-test matches of two images.

    Fits with an implausible scale or rotation count as zero inliers.
    """
    none = float("nan")
    if a.descriptors is None or b.descriptors is None or len(a.points) < 3 or len(b.points) < 3:
        return MatchResult(0, 0, 0, none, none)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(a.descriptors, b.descriptors, k=2)
    good = [first for first, *rest in pairs if rest and first.distance < RATIO * rest[0].distance]
    if len(good) < 3:
        return MatchResult(0, 0, len(good), none, none)
    source = a.points[[match.queryIdx for match in good]]
    target = b.points[[match.trainIdx for match in good]]
    transform, inlier_mask = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PIXELS, maxIters=2000, confidence=0.995
    )
    if transform is None:
        return MatchResult(0, 0, len(good), none, none)
    scale = float(np.hypot(transform[0, 0], transform[1, 0]))
    rotation = float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
    plausible = SCALE_RANGE[0] <= scale <= SCALE_RANGE[1] and abs(rotation) <= MAX_ROTATION_DEG
    if not plausible:
        return MatchResult(0, 0, len(good), scale, rotation)
    kept = source[inlier_mask[:, 0] > 0]
    cells = len({(int(x // CELL), int(y // CELL)) for x, y in kept})
    return MatchResult(len(kept), cells, len(good), scale, rotation)
