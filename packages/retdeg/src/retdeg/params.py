"""Acquisition parameters. All fields are per-sample tensors of shape (B,)."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch


class _TensorFields:
    """Shared behaviour for dataclasses whose fields are all (B,) tensors."""

    def to(self, device: torch.device | str):
        return type(self)(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def __len__(self) -> int:
        return len(getattr(self, fields(self)[0].name))

    def __getitem__(self, index):
        """Return a sub-batch; an integer index keeps the batch dimension."""
        if isinstance(index, int):
            index = [index]
        return type(self)(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @classmethod
    def concat(cls, items: list):
        return cls(**{f.name: torch.cat([getattr(i, f.name) for i in items]) for f in fields(cls)})


@dataclass
class AcquisitionPose(_TensorFields):
    """Camera-eye relative pose and eye state.

    The scalar lateral offset and entry angle of the original specification are vectors
    here, because crescents and illumination gradients have a direction.
    """

    delta_x_mm: torch.Tensor
    delta_y_mm: torch.Tensor
    delta_d_mm: torch.Tensor  # working-distance error, signed
    theta_x_deg: torch.Tensor
    theta_y_deg: torch.Tensor
    pupil_mm: torch.Tensor
    blink: torch.Tensor  # 0 is fully open, 1 is fully closed
    motion_speed_mm_s: torch.Tensor
    motion_angle_deg: torch.Tensor
    exposure_ms: torch.Tensor
    focus_error_mm: torch.Tensor  # refractive focus error, as equivalent mm of working distance
    opacity: torch.Tensor  # media opacity (cataract-like veil), 0 clear to 1 dense

    @classmethod
    def nominal(cls, n: int, device: torch.device | str = "cpu", pupil_mm: float = 8.0) -> AcquisitionPose:
        """Perfect alignment with a dilated pupil: no degradation."""
        zeros = lambda: torch.zeros(n, device=device)  # noqa: E731
        return cls(
            delta_x_mm=zeros(),
            delta_y_mm=zeros(),
            delta_d_mm=zeros(),
            theta_x_deg=zeros(),
            theta_y_deg=zeros(),
            pupil_mm=torch.full((n,), pupil_mm, device=device),
            blink=zeros(),
            motion_speed_mm_s=zeros(),
            motion_angle_deg=zeros(),
            exposure_ms=zeros(),
            focus_error_mm=zeros(),
            opacity=zeros(),
        )


@dataclass
class SensorParams(_TensorFields):
    """Sensor and encoding parameters, which do not depend on the pose."""

    shot_noise: torch.Tensor  # variance per unit of linear intensity
    read_noise: torch.Tensor  # standard deviation in linear intensity
    jpeg_quality: torch.Tensor  # 1-100; 0 disables compression
    exposure_gain: torch.Tensor  # multiplies linear intensity; 1 is correct exposure

    @classmethod
    def clean(cls, n: int, device: torch.device | str = "cpu") -> SensorParams:
        zeros = lambda: torch.zeros(n, device=device)  # noqa: E731
        return cls(shot_noise=zeros(), read_noise=zeros(), jpeg_quality=zeros(), exposure_gain=torch.ones(n, device=device))


@dataclass
class FieldOfView(_TensorFields):
    """Circle of the field of view in pixels of the image."""

    cx: torch.Tensor
    cy: torch.Tensor
    radius: torch.Tensor

    @classmethod
    def centered(cls, n: int, size: int, device: torch.device | str = "cpu") -> FieldOfView:
        """The geometry produced by the preprocessing: a circle inscribed in the square."""
        center = (size - 1) / 2
        return cls(
            cx=torch.full((n,), center, device=device),
            cy=torch.full((n,), center, device=device),
            radius=torch.full((n,), size / 2, device=device),
        )
