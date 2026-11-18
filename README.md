# Coverage That Fails Silently: Quality- and Class-Conditional Conformal Prediction for Diabetic Retinopathy Screening

Code, pre-registered analysis plan and aggregated results of the study on the robustness and uncertainty of a
referable diabetic retinopathy (DR) classifier under acquisition degradations, submitted to the IEEE Journal of
Biomedical and Health Informatics.

The study asks three pre-registered questions on EyePACS, with Messidor-2 as an external test set, and a fourth on
APTOS 2019:

- **H1.** Does training with realistic acquisition degradations improve the AUC on low-quality images without
  making it worse on good-quality ones?
- **H2.** Does uncertainty, above all epistemic uncertainty, grow with degradation and correlate with image
  quality?
- **H3.** Does standard conformal prediction lose coverage on low-quality images, and does Mondrian conformal
  prediction by quality stratum recover it?
- **H4.** Does Mondrian conformal prediction by stratum × class miss fewer referable images among predicted
  low-quality images (APTOS 2019)?

The repository contains:

- **`retdeg`** (`packages/retdeg/`): a differentiable, GPU-batched simulator of fundus acquisition degradations
  (pose, pupil, blink, motion, focus, exposure and sensor, media opacity), driven by causes rather than isolated
  effects, with a configuration calibrated against real EyePACS images.
- **The study code** (`src/retdx/`, `scripts/`, `configs/`): preprocessing, patient-level partitions, duplicate
  audit, training of the three regimes, evaluation, temperature scaling, conformal prediction (LAC and APS,
  marginal and Mondrian), uncertainty decomposition, the hypothesis tests, the exploratory analyses and the
  figures of the paper.
- **The analysis plan** (`preregistration/`), frozen before the test set was opened, with its timeline.
- **Aggregated results** (`results/`) behind every number of the paper and of its supplementary material.
- **Partition assignments** (`data_splits/`): identifiers only, without images or labels.

No images, labels, model weights or per-image predictions are distributed. The datasets must be obtained from
their official sources (see `docs/REPRODUCE.md`).

## How to cite

If you use this code or `retdeg`, please cite the paper and this repository (see `CITATION.cff`; the archived
version has a DOI on Zenodo).

## Installation

With [uv](https://docs.astral.sh/uv/) and Python 3.11:

```bash
uv sync
uv run python -m pytest -q tests packages/retdeg/tests
```

With Docker (CUDA 12.6 base image; the environment is built from `uv.lock`):

```bash
bash docker/build.sh
docker/run.sh --data /path/to/data --outputs /path/to/outputs --gpus 0 --cpus 16 -- \
    python -m pytest -q tests packages/retdeg/tests
```

`retdeg` alone can be installed as a package:

```bash
pip install ./packages/retdeg
```

## retdeg quick start

```python
import torch
from retdeg import FieldOfView, degrade, load_config, sample_params

config = load_config("calibrated")                    # the calibrated configuration of the paper
images = torch.rand(4, 3, 512, 512)                   # a batch of RGB fundus images in [0, 1], centred
fov = FieldOfView.centered(4, 512)                    # circular field of view of each image
pose, sensor = sample_params(["severe"] * 4, config=config, generator=torch.Generator().manual_seed(0))
degraded = degrade(images, fov, pose, sensor, config=config).image
print(degraded.shape)                                 # torch.Size([4, 3, 512, 512])
```

`examples/retdeg_minimal.py` runs the same example on a synthetic fundus image and saves the result. The
configurations are described in `docs/retdeg_configs.md` and every parameter in
`packages/retdeg/PARAMETERS.md`.

## Structure

```
packages/retdeg/      degradation simulator (package, configurations and tests)
src/retdx/            study code: data, training engine, evaluation, metrics, models
scripts/              entry points, in the order given in docs/REPRODUCE.md
paper/                scripts of the figures and tables of the manuscript (read results/)
examples/             minimal retdeg example
configs/              Hydra configurations; configs/machine/example.yaml holds the paths to set
docker/               Dockerfile, image tag, build and local run scripts
tests/                tests of the study code
preregistration/      analysis plan (Spanish original, byte for byte), timeline, unofficial translation
results/              aggregated results behind the tables and figures
data_splits/          patient-level partitions and duplicate components (identifiers only)
docs/                 REPRODUCE.md, retdeg configurations, clinical assessment protocol
```

## Reproduction and pre-registration

- `docs/REPRODUCE.md`: how to obtain each dataset, the order of the scripts, and which script and configuration
  produce each table and figure.
- `preregistration/`: the analysis plan as frozen before the test set was opened, the current plan with its
  errata, and the timeline of the study taken from the git history.

## Licences

- Code: MIT (`LICENSE`).
- `preregistration/`, `results/` and `data_splits/`: CC BY 4.0 (`LICENSE-data.md`). The datasets themselves are
  not covered: their own terms apply.
- Figure 1 of the paper uses images of IDRiD (CC BY 4.0), with attribution.
