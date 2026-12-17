# Coverage That Fails Silently: Quality- and Class-Conditional Conformal Prediction for Diabetic Retinopathy Screening

[![DOI](https://zenodo.org/badge/DOI/DOI_PENDING.svg)](https://doi.org/DOI_PENDING)

Code, pre-registered analysis plan and aggregated results of the paper of the same title by Adrián Colomer and
Alfonso Antón. **Status: submitted to the IEEE Journal of Biomedical and Health Informatics (under review).**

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

## What this repository contains

- **`retdeg`** (`packages/retdeg/`): a differentiable, GPU-batched simulator of fundus acquisition degradations
  (pose, pupil, blink, motion, focus, exposure and sensor, media opacity), driven by causes rather than isolated
  effects, with a configuration calibrated against real EyePACS train images.
- **Training and evaluation code** (`src/retdx/`, `scripts/`, `configs/`): preprocessing, training of the three
  regimes (5-member deep ensembles and MC-dropout), evaluation, temperature scaling, conformal prediction (LAC and
  APS, marginal and Mondrian), uncertainty decomposition, the hypothesis tests and the exploratory analyses.
- **The frozen analysis plan** (`preregistration/`): the plan as frozen before the test set was opened, byte for
  byte, tagged `analysis-plan-frozen` in the development repository, with SHA-256
  `32dfe58988a7b0f119854de8ff846b68c82d4cf69935cb686c73002e28cd7131` (`analysis_plan_P1_frozen.md`); the current
  plan with its errata; an unofficial English translation; and the timeline of the study.
- **Patient-level partitions** (`data_splits/eyepacs_partitions.csv`): both eyes of a patient always go to the same
  partition; identifiers only.
- **The duplicate audit** (`scripts/audit_duplicates*.py`, `results/duplicate_audit/`,
  `data_splits/aptos2019_duplicate_components.csv`): near-duplicate components across EyePACS and APTOS 2019.
- **Scripts of the tables and figures** (`paper/`, `scripts/make_paper_figures.py`, `scripts/block_b.py`) and the
  **aggregated results** they read (`results/`).

## What it does not contain, and why

No images, no labels, no model weights and no per-image predictions. The datasets have their own terms and must be
downloaded from their providers:

| Dataset | Use | Source |
| --- | --- | --- |
| EyePACS (Kaggle Diabetic Retinopathy Detection) | Training, calibration and internal test | <https://www.kaggle.com/competitions/diabetic-retinopathy-detection> |
| EyeQ | Quality labels of EyePACS | <https://github.com/HzFu/EyeQ> |
| Messidor-2 (and the adjudicated grades of Krause et al.) | External test | <https://www.adcis.net/en/third-party/messidor2/>, <https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades> |
| APTOS 2019 Blindness Detection | Test of H4 | <https://www.kaggle.com/competitions/aptos2019-blindness-detection> |
| IDRiD | Lesion visibility under `retdeg` and Figure 1 only | <https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid> |

`docs/REPRODUCE.md` says exactly what to download from each source.

## Installation

With [uv](https://docs.astral.sh/uv/) and Python 3.11, from the lock file:

```bash
uv sync --frozen
uv run python -m pytest -q tests packages/retdeg/tests
```

With Docker (the environment is built from `uv.lock`):

```bash
bash docker/build.sh
docker/run.sh --data "$RETDX_ROOT/data" --outputs "$RETDX_ROOT/outputs" --gpus 0 --cpus 16 -- \
    python -m pytest -q tests packages/retdeg/tests
```

`retdeg` alone can be installed as a package: `pip install ./packages/retdeg`.

## Reproduction

**(a) Tables and figures from the aggregated results (minutes, CPU only).** The scripts in `paper/` read only
`results/` and write the LaTeX rows and figures of the paper and of the supplement:

```bash
uv run python paper/fig2_fig3.py --results results --output paper/figures
uv run python paper/supp_tables_s1_s2_s5_s9_s10_s15_s17.py --repo . --output paper/tables/supp_part1.json
uv run python paper/supp_tables_s6_s19_table3.py --results results --output paper/tables/supp_part2.json
uv run python paper/supp_table_s20.py --results results --output paper/tables/supp_table_s20.json
```

Figure 1 also needs one IDRiD image (`paper/fig1_retdeg.py --image ...`, see `docs/REPRODUCE.md`). Recomputing the
aggregated results themselves from per-image predictions needs level (b).

**(b) Full retraining.** Download the datasets, set the paths in `configs/machine/example.yaml` (all paths hang from
`$RETDX_ROOT`) and run the steps of `docs/REPRODUCE.md` in order: preprocessing, partitions and duplicate audit,
`retdeg` calibration, the 16 models of the core, evaluation, H4 and the exploratory analyses. The study used NVIDIA
A100 40 GB GPUs; one network takes 45–66 min to train.

## Which script produces each table and figure

| Item | Script | Inputs |
| --- | --- | --- |
| Fig. 1, `retdeg` on IDRiD | `paper/fig1_retdeg.py` | one IDRiD image (not included) |
| Fig. 2, coverage (H3, by class, across datasets) | `paper/fig2_fig3.py` | `results/test_evaluation/`, `results/h4/` |
| Fig. 3, uncertainty (H2) | `paper/fig2_fig3.py` | `results/paper_figures/`, `results/test_evaluation/` |
| Table I, partitions | `scripts/make_paper_figures.py` | `results/paper_figures/table1_data.csv` |
| Table II, confirmatory results (H1-H3) | `scripts/evaluate.py`, `scripts/make_paper_figures.py` | `results/paper_figures/table2_sequences.csv` |
| Table III, screening decisions | `paper/supp_tables_s6_s19_table3.py` (`oper`, `asym`) | `results/block_b/` |
| S1, S2, S5, S9, S10, S15, S17 | `paper/supp_tables_s1_s2_s5_s9_s10_s15_s17.py` | `results/retdeg/`, `results/power/`, `results/test_evaluation/` |
| S3, timeline; S4, change log | — | `preregistration/TIMELINE.md`, section 6 of `preregistration/analysis_plan_P1.md` |
| S6-S8, S11-S14, S18, S19 | `paper/supp_tables_s6_s19_table3.py` | `results/test_evaluation/`, `results/block_b/` |
| S16, member agreement | `scripts/describe_member_agreement.py` | `results/test_evaluation/severe_agreement_12nov.json` |
| S20, clinical assessment of `retdeg` | `paper/supp_table_s20.py` | `results/clinical_assessment/` (aggregated counts only) |

`docs/REPRODUCE.md` gives the full mapping, including the exploratory results and the independent verification.

## Repository structure

```
packages/retdeg/      degradation simulator (package, configurations and tests)
src/retdx/            study code: data, training engine, evaluation, metrics, models
scripts/              entry points, in the order given in docs/REPRODUCE.md
paper/                scripts of the figures and tables of the manuscript (read results/)
configs/              Hydra configurations; configs/machine/example.yaml holds the paths to set
docker/               Dockerfile, image tag, build and local run scripts
tests/                tests of the study code
preregistration/      analysis plan (Spanish original, byte for byte), timeline, unofficial translation
results/              aggregated results behind the tables and figures
data_splits/          patient-level partitions and duplicate components (identifiers only)
docs/                 REPRODUCE.md, retdeg configurations, clinical assessment protocol
examples/             minimal retdeg example
```

## Citation

Please cite the paper and this repository; the metadata are in [`CITATION.cff`](CITATION.cff) (GitHub shows them
under "Cite this repository"). The archived version has a DOI on Zenodo (badge above).

## Licences

- Code: MIT (`LICENSE`).
- `preregistration/`, `results/` and `data_splits/`: CC BY 4.0 (`LICENSE-data.md`). The datasets themselves are
  not covered: their own terms apply.
- Figure 1 of the paper uses an IDRiD image (CC BY 4.0), with attribution.

## Funding

Agencia Estatal de Investigación, project PID2024-161597OA-I00 (FOMENT).
