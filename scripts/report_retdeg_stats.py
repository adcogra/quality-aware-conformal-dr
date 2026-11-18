"""Measure how much retina each severity leaves, and how fast the model runs.

The retinal fraction matters for label validity: a sample with little retina left keeps
its diagnostic label but may no longer show the evidence for it.
"""

from __future__ import annotations

import argparse
import time

import torch

from retdeg import SEVERITIES, FieldOfView, degrade, sample_params
from retdeg.synthetic import synthetic_fundus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    size = 128
    image = synthetic_fundus(1, size, torch.Generator().manual_seed(args.seed))[0].to(device)
    full_area = degrade(image, FieldOfView.centered(1, size), sample_params("mild", 1)[0], enabled=()).valid_mask.sum()

    print(f"device={device} samples={args.samples} (retinal fraction relative to the undegraded field)")
    for severity in SEVERITIES:
        generator = torch.Generator(device).manual_seed(args.seed)
        fractions = []
        for start in range(0, args.samples, 64):
            n = min(64, args.samples - start)
            pose, sensor = sample_params(severity, n, generator=generator, device=device)
            result = degrade(
                image.repeat(n, 1, 1, 1),
                FieldOfView.centered(n, size),
                pose,
                sensor,
                enabled={"pupil_crop", "blink"},
                generator=generator,
            )
            fractions.append(result.valid_mask.sum(dim=(-2, -1)) / full_area)
        values = torch.cat(fractions).float()
        quantiles = torch.quantile(values, torch.tensor([0.05, 0.5, 0.95], device=device)).tolist()
        print(
            f"{severity}: mean={values.mean():.3f} p05={quantiles[0]:.3f} p50={quantiles[1]:.3f} "
            f"p95={quantiles[2]:.3f} below_0.25={(values < 0.25).float().mean():.3f} "
            f"below_0.10={(values < 0.10).float().mean():.3f}"
        )

    for size, batch in ((224, 64), (512, 16)):
        image = synthetic_fundus(1, size, torch.Generator().manual_seed(args.seed))[0].to(device).repeat(batch, 1, 1, 1)
        fov = FieldOfView.centered(batch, size)
        for severity in SEVERITIES:
            generator = torch.Generator(device).manual_seed(args.seed)
            pose, sensor = sample_params(severity, batch, generator=generator, device=device)
            for label, enabled in (
                ("all", None),
                ("no_jpeg", {"defocus", "vignetting", "illumination", "crescent", "reflex", "pupil_crop", "blink", "motion", "noise"}),
            ):
                torch.cuda.synchronize() if device == "cuda" else None
                start = time.perf_counter()
                for _ in range(5):
                    degrade(image, fov, pose, sensor, enabled=enabled, generator=generator)
                torch.cuda.synchronize() if device == "cuda" else None
                rate = 5 * batch / (time.perf_counter() - start)
                print(f"speed {size}px bs{batch} {severity} {label}: {rate:.0f} images/s")


if __name__ == "__main__":
    main()
