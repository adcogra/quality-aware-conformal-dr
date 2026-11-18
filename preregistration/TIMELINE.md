# Timeline of the study

Every entry comes from the git history of the development repository (commit hash, commit date in
CET, and tag where there is one). The development repository is private; its commit hashes are given
so that the order of events is verifiable against its history. Plan hashes are SHA-256 of
`docs/analysis_plan_P1.md` at that commit.

## Plan files in this folder

| File | What it is | SHA-256 |
| --- | --- | --- |
| `analysis_plan_P1_frozen.md` | The plan as frozen before the test set was opened (tag `analysis-plan-frozen`), byte for byte | `32dfe58988a7b0f119854de8ff846b68c82d4cf69935cb686c73002e28cd7131` |
| `analysis_plan_P1.md` | The current plan: the frozen plan plus errata 1-5 in its section 6 and H4 in its section 7, byte for byte (commit `c5f2d02`) | `e22eb6f6dde2f1b4b5c0c0bcfc2bdf1493252bb4f91d7f97cc38fd898c1567c8` |
| `analysis_plan_P1_frozen.en.md` | Unofficial English translation of the frozen plan | — |

The Spanish files are the ones that hold.

## Milestones

| Date (CET) | Milestone | Commit | Tag | Plan SHA-256 |
| --- | --- | --- | --- | --- |
| 2026-11-06 14:00 | Repository and reproducible environment set up | `5b1de38` | | |
| 2026-11-07 00:30 | Initial study protocol (the plan of hypotheses H1-H3 and their criteria) in the repository, with the label table, partitions, preprocessing and `retdeg` | `734714e` | | |
| 2026-11-10 21:23 | First draft of the analysis plan | `16215bb` | | `a14c7b3f…f219` |
| 2026-11-11 21:31 | Code of the dress rehearsal on the validation set (run 21:32-21:59; one model per regime); first evaluation results seen, validation only | `f459bcb` | | |
| 2026-11-11 22:00 | Rehearsal finished; pre-registered rules applied to its inputs (Δ = 0.01; declared H3c power) | `7edd621` | | |
| 2026-11-11 23:14 | **Analysis plan frozen**, before the test set was opened | `5ab2e20` | `analysis-plan-frozen` | `32dfe589…7131` |
| 2026-11-12 07:15 | Erratum 1 (see below) | `2d6e950` | | `197c25eb…77d0` |
| 2026-11-12 12:49 | Erratum 2; evaluation code frozen | `95db2f2`, `7885d36` | `eval-code-frozen` (`7885d36`) | `bed3cb92…cfb1` |
| 2026-11-12 12:50 | **Internal test set opened** (final evaluation, run 12:50-14:13); Messidor-2 opened in the same run | `7885d36` | `test-opened` | |
| 2026-11-12 16:35 | **H4 registered** for APTOS 2019, before APTOS was downloaded, with its power analysis (erratum 3) | `3b1705a` | `h4-preregistered` (first position) | `34742c04…f52e` |
| 2026-11-12 17:04 | H4: secondary local recalibration added, still before APTOS was obtained (part of erratum 3) | `8c5333f` | `h4-preregistered` (moved here) | `bc7d90c2…028c` |
| 2026-11-12 evening | **APTOS 2019 downloaded** (Kaggle) by the first author, after the H4 tag; integrity and preprocessing recorded at 23:02 | `adbacd4` | | |
| 2026-11-12 23:15 | Duplicate audit of APTOS (images only, no labels or predictions) | `a472606` | | |
| 2026-11-12 23:27 | **Amendment of the H4 bootstrap** before APTOS was opened: resampling and half split by APTOS duplicate component; by image as sensitivity (erratum 4) | `6c8f0e7` | `h4-preregistered` (final position) | `fb03acc7…d8d` |
| 2026-11-12 23:32 | APTOS opened: H4 evaluated (results recorded at 23:37) | `27cce74` | | |
| 2026-11-13 14:30 | Erratum 5: extension B not carried out | `c5f2d02` | | `e22eb6f6…67c8` |
| 2026-11-13 14:31 | **Results frozen** (core, seed extension, H4, Messidor-2, coverage by class) | `567c0d4` | `results-frozen` | |
| 2026-11-17 10:31-11:46 | **Block B: exploratory analyses added after the test set was opened** (supplementary; no training, no new inference) | `199cf37` to `57cf225` | | |

The tag `h4-preregistered` was moved twice on 2026-11-12, each time before APTOS was obtained or
opened; its three positions are listed above.

## Errata to the frozen plan (section 6 of `analysis_plan_P1.md`)

| No. | Commit | What changed |
| --- | --- | --- |
| 1 | `2d6e950` | Only section 6: records the commits in which the regime of the H3 sequence and of the H2 family had been fixed, before the dress rehearsal. |
| 2 | `95db2f2` | Declared power of H3c changed from 73-82 % to 72-80 %, with the real size of the predicted Reject stratum of the 5-member ensemble (1,092 images) instead of the single model of the rehearsal. |
| 3 | `3b1705a`, `8c5333f` | H4 added (section 7), registered after the internal test set was opened and before APTOS 2019 was downloaded, with its power analysis; then its secondary local recalibration on two random halves of APTOS. |
| 4 | `6c8f0e7` | Amendment of H4 before APTOS was opened: the bootstrap (primary and secondary) resamples APTOS duplicate components, not single images; the halves keep components together; the analysis by single image becomes a sensitivity analysis. Criterion, statistic, number of resamples, seed and the minimum of 30 referable images are unchanged. |
| 5 | `c5f2d02` | Extension B (training without one degradation family) was not carried out, for reasons of priority; no result of the paper comes from it. |

## Other records

- **retdeg calibration:** seven configurations were evaluated against real EyePACS train images
  (rounds 2, 3, 4 and 5, and the revisions 5.1, 5.2 and 5.3 of round 5). Only the final one (5.3) is
  distributed, as `packages/retdeg/src/retdeg/config/calibrated.yaml`, with its validation in
  `results/retdeg/calibration_final_validation/`.
- **Seed extension (extension A):** trained after the test set was opened, evaluated with the frozen
  evaluation code (tag `eval-code-frozen`); secondary results.
