"""Minimal retdeg example: degrade a synthetic fundus image at the three calibrated levels.

    pip install ./packages/retdeg
    python examples/retdeg_minimal.py [--output retdeg_example.png]

Runs on the CPU in a few seconds and needs only retdeg and its dependencies (torch, numpy,
pillow, pyyaml). Replace the synthetic image with a real fundus photograph, cropped to the field
of view and resized to a square, to degrade it.
"""

import argparse

import numpy as np
import torch
from PIL import Image

from retdeg import SEVERITIES, degrade, load_config, sample_params
from retdeg.synthetic import synthetic_fundus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="retdeg_example.png")
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    generator = torch.Generator().manual_seed(0)
    config = load_config("calibrated")
    image, fov = synthetic_fundus(1, args.size, generator=generator)
    panels = [image[0]]
    for level in SEVERITIES:
        pose, sensor = sample_params([level], generator=generator, config=config)
        result = degrade(image, fov, pose, sensor, generator=generator, config=config)
        visible = float(result.valid_mask.float().mean())
        print(f"{level:>8}: output {tuple(result.image.shape)}, visible retina {visible:.2f} of the image")
        panels.append(result.image[0])
    strip = torch.cat(panels, dim=2).clamp(0, 1)
    Image.fromarray((strip.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(args.output)
    print(f"saved {args.output}: original, mild, moderate, severe")


if __name__ == "__main__":
    main()
