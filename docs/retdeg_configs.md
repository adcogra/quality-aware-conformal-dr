# retdeg configurations: `calibrated` and `pose_stress`

The configuration files are in `packages/retdeg/src/retdeg/config/`.

## Why there are two

`retdeg` has two uses that ask for different things.

1. **Training, and measuring robustness to the real low quality of EyePACS (H1-H3).** Degraded images must look
   like real Usable and Reject images. If they do not, augmentation teaches the model to resist artefacts that do
   not exist, and an evaluation on synthetic degradations says nothing about real low quality. This is what
   **`calibrated.yaml`** is for.
2. **Studying camera-eye pose**, which a robotic fundus camera would control. Here pose and pupil errors beyond
   those in EyePACS matter: EyePACS photographs were taken by a technician, so a calibration against them would
   cut the range down to what a human lets through. This is what **`pose_stress.yaml`** is for.

Mixing both uses in a single configuration would force a choice between realism with respect to EyePACS and
coverage of pose errors.

## `calibrated.yaml`: training

- **Sampling by causes:** each image gets 1 to 3 causes among pose, pupil, blink, motion, focus,
  exposure/sensor and media opacity. Each cause produces all of its effects at once in `degrade`; a pose error,
  for example, produces a crescent, vignetting, an illumination gradient, a reflex and a shifted pupil crop.
  Effects are never drawn separately.
- **The level** (mild, moderate, severe) is the intensity of the causes, not how many are stacked.
- **Calibration** is against the 10/25/50/75/90 quantiles of six quality descriptors (`retdeg.descriptors`) of
  **train** images: moderate against Usable and severe against Reject. The metric is the mean, over descriptors,
  of the normalised Wasserstein distance. Calibration uses 600 images per stratum and validation another,
  disjoint, 600 per stratum, also from train (`scripts/calibrate_retdeg.py`).
- **During training**, acquisitions with less than 50 % of visible retina are truncated to a visible fraction
  drawn uniformly in 60-80 %, and 50 % of the samples are degraded, with a 50/35/15 mixture of the three levels.

## `pose_stress.yaml`: evaluation only

- Only pose causes (lateral offset, working distance, tilt) and the pupil, with wide ranges.
- **It is not calibrated against EyePACS and is never used for training.** It is used to evaluate how
  performance and conformal coverage fall with the type and size of the pose error.

## `default.yaml`

The original configuration, without sampling by causes. It is kept for compatibility and for the tests; it is not
used in the experiments of the paper.

## What is calibrated and what is not

- **Severe** is the only level presented as calibrated against real data, with a fraction of the way towards
  Reject of 0.52 on the validation sample (`results/retdeg/calibration_final_validation/`).
- **Moderate**, once the levels are ordered, sits practically at the top of the mild level, and is as close to
  Usable as an undegraded Good image (fraction +0.002): in EyePACS, Usable images can hardly be told from Good
  ones with global descriptors. In the paper the moderate level is "mild-to-intermediate stress", not a calibrated
  level.
- **Exposure gain** is two-sided around 1, so the ordering rule is applied on the under-exposure side
  (`scripts/order_levels.py`).
