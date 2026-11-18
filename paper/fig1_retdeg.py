"""Figure 1 of the paper: retdeg (calibrated configuration, severe level) applied to one IDRiD image.

Panels: the original image, each cause alone at the severe level (pose, defocus, small pupil,
under-exposure with sensor noise, media opacity, blink) and a severe mixture of two causes.

Input: `IDRiD_05.png` cropped to its field of view, as written by
`scripts/idrid_lesion_visibility.py --cropped-to DIR` from the IDRiD images (IEEE DataPort, CC BY 4.0;
see docs/REPRODUCE.md). The figure must credit IDRiD.

    python paper/fig1_retdeg.py --image DIR/IDRiD_05.png [--output paper/figures]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from retdeg.geometry import field_support
from retdeg.model import degrade
from retdeg.params import FieldOfView
from retdeg.sampling import load_config, sample_params

CALIBRATED = Path(__file__).resolve().parents[1] / "packages/retdeg/src/retdeg/config/calibrated.yaml"
PANELS = [("Original", None, None)] + [
    (label, "severe", [cause]) for cause, label in [
        ("pose", "Pose (camera-eye\nmisalignment)"), ("focus", "Defocus"), ("pupil", "Small pupil"),
        ("exposure", "Under-exposure\n+ sensor noise"), ("opacity", "Media opacity"), ("blink", "Blink")]
] + [("Severe, mixed\n(2 causes)", "severe", ["pose", "focus"])]


def panels(image_path: Path) -> list[torch.Tensor]:
    """The eight panels, as (3, H, W) tensors in [0, 1] (before clamping)."""
    cfg = load_config(str(CALIBRATED))
    img = Image.open(image_path).convert("RGB").resize((512, 512), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float()[None] / 255
    fov = FieldOfView.centered(1, 512)
    sup = field_support(x, fov)
    outs = []
    for i, (_, lev, causes) in enumerate(PANELS):
        if lev is None:
            outs.append(x[0])
            continue
        best = None
        # For the small pupil, the smallest pupil of the first 40 draws; otherwise the first draw.
        for sd in range(40):
            g = torch.Generator().manual_seed(100 * i + sd)
            p, s_ = sample_params(lev, n=1, generator=g, config=cfg, causes=causes, support=sup, fov=fov)
            key = float(p.pupil_mm[0]) if causes == ["pupil"] else sd
            if best is None or key < best[0]:
                best = (key, p, s_)
            if causes != ["pupil"]:
                break
        _, pose, sensor = best
        r = degrade(x, fov, pose, sensor, generator=torch.Generator().manual_seed(11 + i), config=cfg, support=sup)
        outs.append(r.image[0])
    return outs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True, help="IDRiD_05.png cropped to its field of view")
    parser.add_argument("--output", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outs = panels(args.image)
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig, axs = plt.subplots(2, 4, figsize=(3.5, 2.05))
    for ax, (lab, _, _), im in zip(axs.flat, PANELS, outs):
        ax.imshow(im.permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(lab, fontsize=6.2, pad=2)
        ax.axis("off")
    plt.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.005, wspace=0.04, hspace=0.32)
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "fig1_retdeg.pdf", dpi=300)
    fig.savefig(args.output / "fig1_retdeg.png", dpi=200)


if __name__ == "__main__":
    main()
