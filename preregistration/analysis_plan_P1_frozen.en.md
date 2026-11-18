# P1 analysis plan (frozen on 11 Nov 2026) — UNOFFICIAL TRANSLATION

> **Unofficial translation.** The plan that holds is the Spanish original,
> `analysis_plan_P1_frozen.md` (SHA-256 `32dfe58988a7b0f119854de8ff846b68c82d4cf69935cb686c73002e28cd7131`, git tag
> `analysis-plan-frozen`). This English version is provided for convenience only; where the two differ, the Spanish text
> prevails. References to internal review notes and to the project log are kept as in the original, but those documents are
> not part of this repository. One absolute path on the analysis server has been replaced by a placeholder.

**Status: frozen** after the final review by Adrián (`reviews/revision_final_plan_11nov.md`), with the git tag `analysis-plan-frozen` and the SHA-256 of this file in `PROGRESS.md`. It was frozen **before test was opened** and **after a dress rehearsal on val** (11 Nov, one model per regime). Hypotheses, criteria, margins and sequences were not changed because of what was seen in that rehearsal. Whatever was added after it is marked as such and is secondary or exploratory. Since the freeze only errata are accepted, recorded in §6. Nothing in this document is tuned by looking at test.

## 0. Data, models and fixed rules

- **Partitions** frozen on 8 Nov (manifest `71a656a5…`). `test` and `reserved_p4` are only opened in phase 4 (`phase4=True`).
- **Messidor-2** is the external test set: 1,748 images, of which the 4 ungradable ones are excluded. With the adjudicated Krause grades it is **the reference with clean labels**. The Kaggle labels of EyePACS have known noise at the boundary between grades 1 and 2: the most confident errors of a0 on `val` are of that kind.
- **Models:** regimes (a), (b) and (c), each with a 5-member ensemble (seeds pre-registered in `configs/train.yaml`), plus **one MC-dropout model, only in regime (c)** (cMC), as in `reviews/plan_P1.md`: 16 models. cMC has its own pre-registered seed, dropout of 0.2 before the heads and 30 passes at inference.
- **Weight of the quality loss in (c):** 0.5 (`quality_loss_weight`), fixed on 10 Nov (commit `9bc2fad`) before any model of (c) was trained, and not tuned afterwards. `reviews/plan_P1.md` foresaw a small search of this weight on `val`, which was not done: only the lr was tuned, with the rule below.
- **Training:** 12 epochs in every regime; the best epoch by AUC on `val` is kept. The full curve is saved (`history.json`: losses, AUC and uncalibrated ECE on `val` at each epoch) for the supplementary material. a0 overfits early: the `val` loss rises from epoch 3 and the best AUC is at epoch 2. The 12 epochs are kept anyway, because `retdeg` regularises and (b) and (c) may reach their optimum later.
- **Learning rate (pre-registered rule):** regime (a), member 0, is trained with 5·10⁻⁵, 10⁻⁴ and 2·10⁻⁴. The lr with the highest AUC on `val` (at its best epoch) wins; if its advantage over 10⁻⁴ is below 0.002, 10⁻⁴ is kept (`scripts/lr_decision.py`). The winner is applied equally to the three regimes. If it favours any, it is the base regime, which makes the test of H1 conservative. Nothing else is tuned.
- **Calibration and conformal prediction:** a common temperature, fitted on `calib_T` on the ensemble prediction. Conformal thresholds are fitted on `calib_C`. No training reads `calib_T` or `calib_C`, which a test checks.
- **Quality strata:** real EyeQ (Good, Usable, Reject) and the stratum predicted by the head of (c). Images without EyeQ in `val`, `calib_*` and `test` do not enter the stratified analyses or Mondrian-EyeQ, but do enter Mondrian-predicted and the marginal metrics. Both versions are reported: all images and only those with EyeQ.
- **Synthetic degradations for evaluation:** `retdeg` r5.3, frozen (`2a20c2d1…`), with the full range of each level, without truncation and with the fraction of visible retina at each level. Only the severe level is presented as calibrated against real data; the moderate one is "mild-to-intermediate stress" (`docs/retdeg_configs.md`). `pose_stress` is used only for the pose analysis.

## 1. Hypotheses and criteria

### H1. Degradation augmentation improves AUC in low quality without making it worse in good quality
- **Primary comparisons:** (b) against (a) and (c) against (a), with the ensemble of each regime, on the internal `test` set.
- **"Low quality" is Usable ∪ Reject according to EyeQ**, as pre-registered in `reviews/plan_P1.md` (§4).
  - The previous draft of this plan used only Reject: that was an error, and it is corrected.
  - Usable and Reject separately are secondary analyses.
- **Improvement in low quality:** AUC difference in Usable ∪ Reject. Met if the lower limit of the 95 % CI of the difference is > 0.
  - **Its power cannot be computed without knowing the real effect,** which is neither known nor estimated on test. Therefore no power is declared for this step.
- **Non-inferiority in good quality:** AUC difference in the Good stratum, with margin Δ. Met if the lower limit of the 95 % bootstrap CI of the difference is > −Δ.
  - **Rule for Δ, pre-registered before the figures were known:** Δ is the smallest value of {0.01; 0.015} with power ≥ 80 % in the simulation of §3.1.
  - The simulation uses the AUC in Good and the correlation of the scores of (a) and (b) estimated on **val**, in the dress rehearsal. Test is never used for this.
  - The rehearsal applies the rule and records the result in `PROGRESS.md` and in §3.1.
- **A single chain in a fixed sequence** (§3):
  1. (b) beats (a) in low quality;
  2. (b) is not inferior to (a) in Good;
  3. (c) beats (a) in low quality;
  4. (c) is not inferior to (a) in Good.
  - (c) is (b) plus the quality head, so the hierarchy makes sense and gives maximum power to the main result on `retdeg`.
- **Quality shortcut:** prevalence is higher in Reject. A trivial classifier that only uses quality is used as a comparison, to check that quality does not explain the improvement.
- **Secondary:**
  - the AUC by synthetic level (mild, moderate, severe) on the degraded Good test images;
  - Messidor-2;
  - the Usable stratum;
  - (c) against (b).

### H2. Uncertainty, above all epistemic uncertainty, grows with degradation and correlates with quality
- **Measure:** mutual information of the ensemble (epistemic) and mean entropy of the members (aleatoric), in nats. MC-dropout as a baseline, **only in regime (c)** (cMC).
- **Regime of the H2 family:** the ensemble of (c), the same as for H3 and the only one with an MC-dropout baseline. This is a clarification: it was fixed in `scripts/evaluate.py` (`--h2-regime c`) before the dress rehearsal. In (a) and (b) the same contrasts are reported as secondary.
- **Scope of MC-dropout:** the only dropout of `DiagnosticNet` is before the linear heads, so MC-dropout here amounts to **"last-layer dropout"**. The backbone is deterministic and only the head varies.
  - **Implementation:** features are computed once and 30 masks are applied to them (`src/retdx/eval/inference.py`). This is exact for this model and equal to 30 passes with `enable_mc_dropout()`.
  - **Limitation:** it is a weak baseline of approximate Bayesian uncertainty, and is presented as such in the paper: it does not capture the uncertainty of the feature extractor.
  - **Sensitivity, only if time allows (not a priority):** stochastic depth (drop path) of the ConvNeXt active at inference, with 30 full passes.
- **Deterministic degraded set** (`src/retdx/eval/degraded_set.py`):
  - each image and level has its own seed, the SHA-256 of "image|level|global seed";
  - it is generated only once, as lossless PNG, with a manifest of seeds, visible fractions and SHA-256 per file;
  - the hash of the manifest identifies the set and goes into the results;
  - every model reads the same files.
- **Contrast 1, with synthetic degradation:** on the Good test images, each image is evaluated undegraded and at the three levels (0 < mild < moderate < severe). The statistic is the Spearman correlation between epistemic uncertainty and level, over all image-level pairs. Met if it is > 0 and its 95 % CI excludes 0. The CI comes from a patient bootstrap that carries the four levels of each image along.
- **Contrast 2, with real quality:** Spearman between epistemic uncertainty and the EyeQ stratum (Good < Usable < Reject) on test, with a 95 % CI by patient bootstrap that excludes 0.
- **Contrast 3, "above all epistemic":** ρ epistemic − ρ aleatoric, where ρ is the Spearman correlation with the EyeQ stratum on test. Met if the lower limit of the 95 % CI is > 0. The difference is paired, with the same patient resampling for both correlations.
  - It is pre-registered in `reviews/plan_P1.md` (§4).
  - The previous draft of this plan did not include it: it is restored.
- **H2 family:** the 3 contrasts, with Holm on the confidence levels (§3).
- **Robustness and secondary:**
  - Jonckheere–Terpstra for the ordered trend in both contrasts;
  - the AUROC of the epistemic uncertainty to separate Reject from Good;
  - the same with the aleatoric uncertainty and with MC-dropout;
  - the trend against the fraction of visible retina and against the pose errors of `pose_stress`.

### H3. Standard conformal prediction loses coverage in low quality and Mondrian conformal prediction by stratum recovers it
- **Primary method: LAC**, on the ensemble with temperature, with target 1 − α = 0.90 (α = 0.10). Only LAC decides whether H3 is accepted or rejected.
- **Regime of the H3 sequence:** the ensemble of (c), whose quality head gives the predicted stratum. This is a clarification: it was fixed in `scripts/evaluate.py` before the dress rehearsal. The coverage of (a) and (b) is reported as secondary.
- **Secondary:**
  - **APS** (randomised, with a seed), as a robustness analysis, with its own Holm family, not counting for the decision;
  - α = 0.05;
  - the variant without temperature. **The variant with temperature is the main one,** because that is how the primary method is defined; the variant without temperature is secondary.
- **Primary estimand: coverage conditional on the calibration** ("training-conditional"; Vovk 2012; Bian and Barber 2023; `reviews/potencia_H3_revision.md`).
  - What is deployed is a single predictor calibrated with `calib_C`, so the primary CI comes from a patient bootstrap on test only, with the calibration fixed.
  - **Secondary:** the coverage with `calib_C` also resampled, to report how much it varies with the calibration.
- **Pre-registered fixed sequence** (gatekeeping; each step with its unadjusted 95 % CI, and only if the previous one was met):
  1. **H3a, marginal conformal prediction under-covers in Reject:** upper limit < 0.90.
  2. **H3b, Mondrian-EyeQ is not inferior:** in Reject, lower limit ≥ 0.90 − δ, with the real EyeQ stratum (oracle).
  3. **H3c, Mondrian with the predicted stratum is not inferior:** the same criterion, with the stratum of the quality head of (c). It is the version usable in practice, because it does not need oracle labels.
  - If a step fails, the following ones are reported as exploratory.
  - APS follows the same sequence in its secondary family.
  - **δ = 0.03,** approved on 11 Nov (`reviews/potencia_decisiones_11nov.md`). It is the smallest δ with power ≥ 80 % for H3b (§3.1).
    - **Clinical justification:** in rejectable images, the prediction set does not let more than 3 cases in 100 escape beyond the target.
  - **H3c goes last,** with the same δ and no special margins.
    - **Declared power: 73 to 82 %,** conditional on passing H3a and H3b, with the real size of the predicted stratum of `calib_C` (1,255 images) measured in the dress rehearsal (§3.1). Before the rehearsal, with assumed sizes, the range was 67 to 81 %.
    - **If H3c fails,** it is reported as a result (the predicted stratum is not enough to recover coverage), not as a failure of the study.
    - The sequence is not reordered and α is not split: H3b is the central result.
- **"The CI includes 0.90" is not a criterion.** It is reported only descriptively: it is an absence of evidence and is met more easily the less precise the interval is.
- **Always reported:**
  - the coverage by stratum **and by class**, because a failure on the positives is what is clinically serious;
  - the mean set size;
  - the number of calibration images of each stratum.
- **Added after the dress rehearsal on val. Exploratory, not confirmatory:**
  - **Reason:** on val, the coverage of the Reject positives was 0.49 to 0.66, also with Mondrian. Reporting coverage by class was already pre-registered; what follows is added after seeing that result.
  - **Mondrian by stratum × class:** label-conditional conformal prediction within each stratum, with one threshold per cell (stratum, class). The number of calibration images of each cell is reported. With the EyeQ stratum and with the predicted one, for LAC and APS.
  - **Missed-referable rate:** fraction of referable images whose set is {not referable}, by stratum and by variant (marginal, Mondrian and Mondrian by stratum × class).
  - It is the clinically relevant outcome of contribution C4 (silent failures). It does not enter any sequence or change any criterion.

## 2. Metrics

- **Classification**, overall and by quality stratum: AUC, ECE with 15 equal-mass bins, Brier, NLL and AURC (confidence max(p, 1 − p)).
- **Conformal prediction:** coverage, mean set size and fraction of empty or full sets.
- **Implementation** in `src/retdx/eval/` and `src/retdx/metrics/`, with tests on synthetic data with a known answer.

## 3. Inference

- **Intervals:** patient bootstrap, with 2,000 resamples and 95 % percentiles. The two eyes of a patient go together, and patients linked by duplicates form a cluster. Comparisons between regimes are paired: the same resampling is used for both.
- **Conformal coverage:**
  - **primary:** conditional on the calibration, with a patient bootstrap on test only and `calib_C` fixed (§1, H3);
  - **secondary:** with `calib_C` also resampled by patient.
- **Fixed models in H1:** the trained regimes are the ones compared, and the patient bootstrap is on test only.
- **Messidor-2:** bootstrap by component of internal duplicates (68 pairs). As a sensitivity analysis, one image of each pair is excluded.
- **Multiplicity.**
  - **H1 and H3: fixed sequence** (gatekeeping), with an unadjusted 95 % CI at each step (`retdx.eval.bootstrap.fixed_sequence`). A step is confirmatory only if all the previous ones were met; after the first failure, the rest are reported as exploratory. The family-wise error stays at 5 % without splitting α.
    - **H3 (LAC):** H3a → H3b → H3c (§1). **APS:** the same sequence, in a secondary family.
    - **H1, a single chain** (approved on 11 Nov):
      1. (b) − (a) in Usable ∪ Reject > 0;
      2. (b) − (a) in Good > −Δ;
      3. (c) − (a) in Usable ∪ Reject > 0;
      4. (c) − (a) in Good > −Δ.
      - If (b) does not improve in low quality, nothing about (c) is confirmatory. This is accepted in exchange for not splitting α.
  - **H2: Holm on the confidence levels** of its 3 contrasts (`holm_intervals`):
    - they are ordered by the bootstrap equivalent of the p value;
    - the j-th of m is evaluated with the CI of level 1 − 0.05/(m − j + 1);
    - as soon as one fails, the procedure stops.
  - **Secondary analyses** are reported uncorrected and marked as exploratory.

### 3.1 Power

**Script and seed:** `scripts/power_analysis.py`, commit `cb30a45`, seed 20261111, 2,000 simulations with 1,000 patient resamples each. Result in `results/power/power_h3_h1_cb30a45.json`. The Monte Carlo error is ±0.9 points at a power of 80 %.

**Only sizes, never results.** The sizes and the patient structure of the frozen partitions are used:

| Set | Images | Patients | With both eyes |
| --- | --- | --- | --- |
| Reject of `calib_C` | 822 | 704 | 118 |
| Reject of test | 1,645 | 1,397 | 248 |
| All of `calib_C` | 6,168 | 3,084 | 3,084 |
| Good of test | 4,918 | 3,250 | 1,668 |

The proportion of referable images in the Good test images is 0.1706.

**Simulation of H3:**
- **LAC scores** uniform and exchangeable within the Mondrian group, with a correlation between the eyes of a patient ρ_eye ∈ {0; 0.5}.
- **`calib_C` is redrawn in each replicate,** so the true conditional coverage fluctuates around 0.90: SD 0.0102 to 0.0109 and mean 0.900 to 0.901.
- **The CI comes from test only.** Its mean half-width is 0.0144 to 0.0149.
- **Scenarios:**
  - true marginal coverage in Reject of 0.85 and 0.87;
  - size of the predicted Reject stratum in `calib_C` of 616, 822 and 1,028 images (0.75, 1 and 1.25 times the EyeQ one).
  - The real size of the predicted stratum will come from the head of (c) on `calib_C` in the dress rehearsal.

**H3: power by step of the sequence** (each step includes having passed the previous ones). Range over ρ_eye and the size of the predicted stratum:

| Step | True marginal coverage | δ = 0.015 | δ = 0.02 | δ = 0.025 | δ = 0.03 |
| --- | --- | --- | --- | --- | --- |
| H3a | 0.85 | 1.00 | 1.00 | 1.00 | 1.00 |
| H3a | 0.87 | 0.92–0.96 | 0.92–0.96 | 0.92–0.96 | 0.92–0.96 |
| H3b (without the H3a gate) | — | 0.50–0.53 | 0.65–0.70 | 0.76–0.80 | **0.86–0.88** |
| H3b after H3a | 0.85 | 0.50–0.53 | 0.65–0.70 | 0.76–0.80 | **0.86–0.88** |
| H3b after H3a | 0.87 | 0.45–0.50 | 0.59–0.66 | 0.70–0.76 | 0.79–0.84 |
| H3c after H3a and H3b | 0.85 | 0.32–0.34 | 0.48–0.53 | 0.62–0.67 | 0.75–0.81 |
| H3c after H3a and H3b | 0.87 | 0.27–0.31 | 0.42–0.49 | 0.55–0.63 | 0.67–0.76 |

**Decision on δ, approved on 11 Nov** (rule: the smallest δ of the set with power ≥ 80 %): **δ = 0.03**.
- With δ = 0.03, H3b reaches 86-88 % if the true marginal coverage is 0.85.
- If it is 0.87, it stays at 79-84 %, borderline.
- δ = 0.025 gives 76-80 %, below.
- **Clinical justification:** in rejectable images, the prediction set does not let more than 3 cases in 100 escape beyond the 10 % target.
- **H3c,** last in the sequence: with δ = 0.03 its power is 67-81 %, conditional on passing H3a and H3b. With the real size of the predicted stratum (dress rehearsal, below), the declared power is 73-82 %.

**H3a:** power of 1.00 to detect a true marginal coverage of 0.85, and of 0.92 to 0.96 for one of 0.87.

**H1: non-inferiority in Good** (rule for Δ in §1: the smaller of {0.01; 0.015} with power ≥ 80 %, with the val inputs) (Δ = 0.01, 95 % CI, fixed models, patient bootstrap on test, correlation between eyes of 0.5). This is the power of the step on its own. In the sequence, the improvement in Reject, whose real effect is unknown, has to be passed first.

| AUC in Good | Correlation of scores between (a) and (b) | Δ = 0.01 | Δ = 0.015 | Δ = 0.02 |
| --- | --- | --- | --- | --- |
| 0.93 | 0.7 | 0.65 | 0.94 | 1.00 |
| 0.93 | 0.8 | 0.79 | 0.99 | 1.00 |
| 0.93 | 0.9 | 0.97 | 1.00 | 1.00 |
| 0.96 | 0.7 | 0.87 | 1.00 | 1.00 |
| 0.96 | 0.8 | 0.96 | 1.00 | 1.00 |
| 0.96 | 0.9 | 1.00 | 1.00 | 1.00 |

- **With Δ = 0.01**, power reaches 80 % except with an AUC in Good of 0.93 and a correlation ≤ 0.8.
- **With Δ = 0.015**, it does in every scenario.
- **What fixes the value:** the dress rehearsal estimates on val the AUC in Good and the correlation of the scores of (a) and (b). It then repeats this simulation with those values (`power_h1_val_inputs.json`) and the one of H3c with the real size of the predicted stratum (`power_h3_pred_size.json`). Those figures follow.

**Figures of the dress rehearsal on val (11 Nov, commit `f459bcb`; outputs in [path on the analysis server]/eval_dryrun/val_11nov/).** The inputs come from val, with a single model per regime. Test has not been looked at.

- **H1:** the AUC in Good of (b) is 0.957 and the within-class score correlation between (a) and (b) is 0.92 (0.91 in negatives and 0.99 in positives). With these inputs the power is 1.00 both with Δ = 0.01 and with Δ = 0.015; the mean half-width of the 95 % CI is 0.0034. **By the rule, Δ = 0.01** (`h1_margin_decision.json`).
- **H3c:** the Reject stratum predicted by the head of (c) in `calib_C` has **1,255 images**, against 822 in EyeQ Reject. With δ = 0.03 the power of H3c, conditional on passing H3a and H3b, is **73-82 %** (ρ_eye from 0 to 0.5 and true marginal coverage of 0.85 or 0.87). **This is the declared power of H3c** (`power_h3_pred_size.json`).

## 4. Sensitivity analyses

- **Problematic crops:** the fallback crops (`fallback_bbox` and `fallback_full`) and the 27 near-black images are excluded.
- **Duplicates:** the test images with a possible duplicate in train according to the audit versions with 12 and 16 cells are excluded from test (`results/duplicate_audit_v3/sensitivity.csv`), and it is checked that the results do not change.
- **Images without EyeQ:** two versions, all and only those with EyeQ.
- **Variability between seeds:** extension A, if it arrives in time.

## 5. Extensions (recipes fixed in advance)

- **A. Seeds:** 2 more ensembles per regime and MC-dropout in each seed.
- **B. Excluded family:** regime (b) is trained without defocus blur (`exclude_families: [defocus]`) and evaluated with it (ensemble of 3).
- **C. Second external test set: APTOS 2019** (public train set), with referable = grade ≥ 2.
  - Since it has no quality labels, the strata come from the quality head of (c).
  - Same protocol as with Messidor-2, but with a bootstrap by image, because there is no patient identifier. It is declared as a limitation: images of the same patient may not be independent.
  - **Only if the core has finished before 2 December.** The download has Kaggle terms: Adrián does it.

## 6. Change log

**Time reference:** the dress rehearsal on val ran on 11 Nov from 21:32 to 21:59 (commit `f459bcb`), with one model per regime, except (a), with the three of the lr sweep. It was the first time evaluation results were seen, and only on val. **Test has not been opened.** Each change states whether it is before or after that rehearsal.

| No. | Date | Change | Reason | Commit | Relative to the rehearsal |
| --- | --- | --- | --- | --- | --- |
| 1 | 10 Nov | Draft of the plan: H1-H3 with the criteria of `reviews/plan_P1.md` §4 | First version | `16215bb` | Before |
| 2 | 10 Nov | Closed with Adrián's answers: non-inferiority margin of 0.01 in H1; APTOS 2019 as extension C; Mondrian-predicted in the primary H3 family; Messidor-2 as the reference with clean labels; 12 epochs in every regime; val curve and ECE per epoch for the supplementary material; margin of 0.002 in the lr rule | `reviews/estado_10nov_a0_revision.md` | `02ca1aa` | Before |
| 3 | 11 Nov | LAC is the primary method of H3 and APS secondary, in its own family; Holm on confidence levels; contrasts and family of H2 | `reviews/estado_11nov_revision.md` | `b2d6487` | Before |
| 4 | 11 Nov | One MC-dropout per regime (aMC, bMC, cMC). **Reverted in change 14** | `reviews/estado_11nov_revision.md` §4 | `b2d6487` | Before |
| 5 | 11 Nov | H3 reformulated as H3a (marginal under-coverage) and H3b (non-inferiority of Mondrian), instead of "the CI includes 0.90"; deterministic degraded set; scope of MC-dropout as last-layer dropout | `reviews/estado_11nov_tarde_revision.md` | `fc66846` | Before |
| 6 | 11 Nov | **Primary estimand of H3: coverage conditional on the calibration** (bootstrap on test only); with `calib_C` resampled, secondary | `reviews/potencia_H3_revision.md` | `a9f708e` | Before |
| 7 | 11 Nov | **Fixed sequence** (gatekeeping) in H1 and H3, instead of Holm; Holm is kept in H2 | `reviews/potencia_H3_revision.md` | `a9f708e` | Before |
| 8 | 11 Nov | **δ = 0.03** in H3b and H3c, by the rule of the smallest δ with power ≥ 80 % in a simulation that uses only sizes | `reviews/potencia_decisiones_11nov.md`; §3.1 | `a9f708e`, `2819474` | Before |
| 9 | 11 Nov | H3c last in the sequence, with the same δ and its declared power (67-81 % with assumed sizes) | `reviews/potencia_decisiones_11nov.md` | `2819474` | Before |
| 10 | 11 Nov | **"Low quality" of H1 is Usable ∪ Reject**, not only Reject; a single chain of 4 steps | Correction: that is how it was pre-registered in `reviews/plan_P1.md` §4 | `2819474` | Before |
| 11 | 11 Nov | **Contrast ρ epistemic − ρ aleatoric restored** as the third contrast of H2 | Correction: it was pre-registered in `reviews/plan_P1.md` §4 and was missing | `2819474` | Before |
| 12 | 11 Nov | Rule for Δ of H1: the smaller of {0.01; 0.015} with power ≥ 80 %, with val inputs | `reviews/potencia_decisiones_11nov.md` | `2819474` | Before (the rule) |
| 13 | 11 Nov | **Δ = 0.01** by the rule of change 12, and **declared power of H3c of 73-82 %** with the real size of the predicted stratum (1,255 images) | Result of the rules already fixed, with inputs from the rehearsal on val | `7edd621` | After (application of earlier rules) |
| 14 | 11 Nov | **MC-dropout only in (c)** (cMC): 16 models. aMC and bMC are not trained | `reviews/plan_P1.md` is restored; change 4 was an error of the review. `scripts/train.py` already required it | Freeze | After (back to what was pre-registered) |
| 15 | 11 Nov | **The variant with temperature is the main one** in H3; without temperature, secondary. "Decided on val" is removed | That is how the primary method is defined ("LAC on the ensemble with temperature") | Freeze | After (decision taken without using the results) |
| 16 | 11 Nov | **Exploratory addition:** Mondrian by stratum × class, with the calibration size of each cell, and missed-referable rate by stratum and variant | On val, the coverage of the Reject positives was 0.49-0.66, also with Mondrian | Freeze | **After. Motivated by what was seen on val; not confirmatory** |
| 17 | 11 Nov | Clarifications: the H3 sequence and the H2 family use the ensemble of (c); the weight of the quality loss of (c) is 0.5, without a search | Already fixed in the code (`7cf47f6`, `2819474`, `9bc2fad`) and missing in the text | Freeze | After (no change of values) |

**Replaced criteria, no longer in force:**
- "The CI includes 0.90 or its lower limit is ≥ 0.89" (H3, `reviews/plan_P1.md`): replaced by H3a and H3b with δ = 0.03 (changes 5 and 8).
- Holm in H1 and H3: replaced by the fixed sequence (change 7).
- "Low quality" as Reject only: it was an error of the draft (change 10).

**Recorded limitations:**
- a0 with lr 10⁻⁴ was trained before the per-epoch ECE was added (commit `d3f8afa`), so its `history.json` does not have it. This does not affect the core, which uses lr 5·10⁻⁵.
- The dress rehearsal used in (a) the three models of the lr sweep and a single member in (b) and (c). Its figures are not results of the paper.

**Errata after the freeze:** none.
