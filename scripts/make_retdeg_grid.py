"""Grid of examples per degradation family and severity, for review by an ophthalmologist.

Without --images it uses synthetic images, which are only for checking that the code
behaves and must not be sent for review or used in a paper.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from retdeg import ALL_FAMILIES, SEVERITIES, FieldOfView, degrade, sample_params
from retdeg.synthetic import synthetic_fundus

SENSOR_FAMILIES = {"noise", "jpeg"}


def load_images(paths: list[Path], size: int) -> tuple[torch.Tensor, FieldOfView]:
    """Load images already cropped to their field of view."""
    arrays = []
    for path in paths:
        with Image.open(path) as image:
            arrays.append(np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)))
    tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float() / 255
    return tensor, FieldOfView.centered(len(paths), size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="*", help="Images cropped to their field of view")
    parser.add_argument("--output", type=Path, required=True, help="Path without extension")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.images:
        images, fov = load_images(args.images, args.size)
        source = "real"
    else:
        images, fov = synthetic_fundus(1, args.size, torch.Generator().manual_seed(args.seed))
        source = "SYNTHETIC: code check only, not for review"
    images = images[:1].to(device)
    fov = fov[0]

    rows = [*ALL_FAMILIES, "all"]
    columns = ["original", *SEVERITIES]
    figure, axes = plt.subplots(len(rows), len(columns), figsize=(2.3 * len(columns), 2.3 * len(rows)))
    for row, family in enumerate(rows):
        for column, title in enumerate(columns):
            axis = axes[row, column]
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(title, fontsize=10)
            if column == 0:
                axis.set_ylabel(family, fontsize=10)
                shown = images
            else:
                generator = torch.Generator(device).manual_seed(args.seed + column)
                pose, sensor = sample_params(
                    title, 1, generator=generator, device=device, always_blink=family == "blink"
                )
                enabled = None if family == "all" else {family}
                shown = degrade(images, fov, pose, sensor, enabled=enabled, generator=generator).image
            axis.imshow(shown[0].permute(1, 2, 0).cpu().numpy())
    figure.suptitle(source, fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output.with_suffix(".png"), dpi=150)
    figure.savefig(args.output.with_suffix(".pdf"))
    print(f"Saved {args.output}.png and .pdf ({source})")


if __name__ == "__main__":
    main()
