"""Pose-dependent fundus image degradation model.

`sample_params` draws an acquisition from a severity level, and `degrade` applies any
acquisition to an image. A simulator can therefore supply its own poses to `degrade`.
`field_support` gives the real field of view of each image, which the training threshold on
visible retina is measured against.
"""

from retdeg.geometry import field_support, support_from_bands
from retdeg.model import ALL_FAMILIES, DegradationResult, degrade
from retdeg.params import AcquisitionPose, FieldOfView, SensorParams
from retdeg.sampling import (
    SEVERITIES,
    TRAINING_MIN_VISIBLE_FRACTION,
    TRAINING_TRUNCATION_TARGET,
    load_config,
    sample_params,
    truncate_to_visible,
    visible_fraction,
)

__version__ = "0.1.0"

__all__ = [
    "ALL_FAMILIES",
    "SEVERITIES",
    "TRAINING_MIN_VISIBLE_FRACTION",
    "TRAINING_TRUNCATION_TARGET",
    "AcquisitionPose",
    "DegradationResult",
    "FieldOfView",
    "SensorParams",
    "degrade",
    "field_support",
    "support_from_bands",
    "load_config",
    "sample_params",
    "truncate_to_visible",
    "visible_fraction",
]
