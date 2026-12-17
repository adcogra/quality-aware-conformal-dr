# Reproducing the study

This guide lists where to obtain each dataset, the order of the scripts, and which script and configuration
produce each table and figure. Every script documents its options in its docstring
(`python scripts/NAME.py --help` for the argparse ones; the Hydra ones take `key=value` overrides of their
configuration in `configs/`).

All commands below run inside the project container (`docker/build.sh`, then
`docker/run.sh --data DATA --outputs OUTPUTS [--gpus G] [--cpus N] -- COMMAND`) or in the uv environment
(`uv sync`, then `uv run COMMAND`). Set the paths of your system in `configs/machine/example.yaml` (or a copy of
it, selected with `machine=NAME`).

## 1. Datasets

No image or label is distributed with this repository. Each dataset must be obtained from its official source,
accepting its terms.

| Dataset | Use in the study | Source | What to download |
| --- | --- | --- | --- |
| EyePACS (Kaggle Diabetic Retinopathy Detection) | Training, validation, calibration and internal test | <https://www.kaggle.com/competitions/diabetic-retinopathy-detection> (accept the competition rules) | `train.zip.*`, `test.zip.*`, `trainLabels.csv`; the labels of the Kaggle test set (`retinopathy_solution.csv`) are distributed by the competition and also through TensorFlow Datasets (`diabetic_retinopathy_detection`) |
| EyeQ | Quality labels (Good, Usable, Reject) of EyePACS | <https://github.com/HzFu/EyeQ> | `Label_EyeQ_train.csv` and `Label_EyeQ_test.csv` (image names and quality grades). Only the quality grades are used; DR grades always come from the Kaggle labels |
| Messidor-2 | External test set | ADCIS: <https://www.adcis.net/en/third-party/messidor2/> (request form) | Images and `messidor-2.csv` (eye pairs) |
| Messidor-2 adjudicated grades (Krause et al., 2018) | Labels of Messidor-2 | <https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades> (CC0) | `messidor_data.csv`; the 4 images graded as ungradable are excluded |
| APTOS 2019 Blindness Detection | Test set of H4 | <https://www.kaggle.com/competitions/aptos2019-blindness-detection> (accept the competition rules) | `train.csv` and `train_images/` (public training set; referable = grade ≥ 2) |
| IDRiD | Lesion visibility under `retdeg` and Figure 1 only; never for training or testing | <https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid> (CC BY 4.0) | A. Segmentation and B. Disease Grading |

Expected layout under `data_root` (adapt in the machine configuration): `eyepacs/`, `messidor2/` (with
`messidor-2.csv` and `krause_grades/messidor_data.csv`), `aptos2019/` and the EyeQ label files.

## 2. Partitions

`data_splits/` holds the patient-level partitions used in the paper (image name, patient, partition and duplicate
component) and the duplicate components of APTOS 2019, without any label (`data_splits/README.md`). They can be
used directly, or regenerated with steps 3-4 below, which require a GPU for the duplicate audit.

## 3. Order of the scripts

| Step | Script (configuration) | What it does |
| --- | --- | --- |
| 1 | `scripts/check_split_zip.py`, `scripts/extract_eyepacs.py`, `scripts/extract_messidor2.py` | Check the integrity of the official archives and extract them |
| 2 | `scripts/audit_labels.py` | Audit the label sources (Kaggle train and test labels, EyeQ, Messidor-2 grades): coverage of the Kaggle test solution and agreement with EyeQ. The label table itself is built by `retdx.data.labels` when the manifest is built (step 4) |
| 3 | `scripts/preprocess_images.py` (`configs/preprocess.yaml`; `dataset=eyepacs`, `messidor2`, `aptos2019`) | Crop the field of view and resize to 512 px, with a record of each crop (`records.csv`) |
| 4 | `scripts/audit_duplicates.py` (`configs/audit_duplicates.yaml`; version 1: perceptual hash and thumbnail correlation), then `scripts/audit_duplicates_v2.py` (`configs/audit_duplicates_v2.yaml`, `mode=calibrate`, then `mode=audit`), `scripts/link_components.py` (`configs/link_components.yaml`), `scripts/build_manifest.py` (`configs/build_manifest.yaml`, `freeze=true`) | Duplicate audit and partition freeze. Version 1 only provides inputs to version 3: hard negative pairs for its calibration and the EyePACS–Messidor-2 pairs it re-checks (version 1's own links were discarded). Version 3 (vessel and ConvNeXt neighbours, keypoints with RANSAC) gives the duplicate components, and the freeze moves linked patients to one partition. The partitions of the paper are in `data_splits/`. Regenerating them needs a GPU and, to be exact, the Messidor-2 images as well, because both audit versions check EyePACS against Messidor-2 |
| 5 | `scripts/calibrate_retdeg.py` (`configs/calibrate_retdeg.yaml`), `scripts/order_levels.py`, `scripts/report_retdeg_stats.py` | Calibration of `retdeg` against train images (the final configuration ships as `calibrated.yaml`; only needed to reproduce the calibration) |
| 6 | `scripts/idrid_lesion_visibility.py`, `scripts/check_retdeg_devices.py` | Lesion visibility under `retdeg` (IDRiD) and CPU/GPU equivalence of `retdeg` |
| 7 | `scripts/train.py` (`configs/train.yaml`) with `regime=a member=0 lr=...` for 5·10⁻⁵, 10⁻⁴, 2·10⁻⁴; then `scripts/lr_decision.py` | Pre-registered learning-rate decision |
| 8 | `scripts/train.py regime={a,b,c} member={0..4}` and `scripts/train.py regime=c mc_dropout=true` | The 16 models of the core: three 5-member ensembles and the MC-dropout model of (c) |
| 9 | `scripts/power_analysis.py`, `scripts/power_h4.py` | Power analyses of the plan (sizes only) |
| 10 | `scripts/evaluate.py --eval val ...` | Dress rehearsal on the validation set (not results of the paper) |
| 11 | `scripts/evaluate.py --phase4 --eval test --n-boot 2000 --levels --pose-stress --sensitivity --external messidor2 --run a=... --run b=... --run c=... --mc c=...` | Final evaluation on the internal test set and Messidor-2: H1, H2, H3, secondary and sensitivity analyses, with every per-image prediction saved |
| 12 | `scripts/audit_duplicates_aptos.py` (`configs/audit_duplicates_aptos.yaml`), then `scripts/evaluate_h4.py --open-aptos` | Duplicate components of APTOS and H4 with its local recalibration |
| 13 | `scripts/train.py ensemble_seeds=[...] mc_dropout_seed=...` for two extra seed sets, `scripts/evaluate.py` on each, `scripts/seed_dispersion.py`, `scripts/combined_seeds.py` | Seed extension (secondary) |
| 14 | `scripts/coverage_by_class.py`, `scripts/describe_member_agreement.py`, `scripts/block_b.py` | Coverage by class, member agreement at the severe level, and the exploratory analyses of block B |
| 15 | `scripts/make_paper_figures.py` | Table I and Table II of the paper, and the evaluation figures and tables of `results/paper_figures/` |
| 15b | `paper/fig1_retdeg.py`, `paper/fig2_fig3.py`, `paper/supp_tables_s1_s2_s5_s9_s10_s15_s17.py`, `paper/supp_tables_s6_s19_table3.py`, `paper/supp_table_s20.py` | Figures 1-3, Table III and the supplementary tables of the manuscript (section 4) |
| 16 | `scripts/verify_phase4.py`, `scripts/verify_h4.py` | Independent verification of the confirmatory results, Messidor-2 and H4 (written without the evaluation code) |

The seeds are fixed in the configurations and scripts: ensemble seeds in `configs/train.yaml`, evaluation seed
20261111, H4 seed 20261112, block B seed 20261117. Every run records its commit and image tag, and writes a
`_SUCCESS` marker as its last action.

## 4. Tables and figures

Numbering of the manuscript (v2). The scripts in `paper/` read only `results/` (and, for Figure 1, one IDRiD image)
and write to `paper/figures/` and `paper/tables/` (LaTeX rows in JSON, keyed by table).

### Main text

| Item | How it is produced | Inputs in this repository |
| --- | --- | --- |
| Fig. 1, `retdeg` on IDRiD (calibrated configuration, severe level) | `python paper/fig1_retdeg.py --image DIR/IDRiD_05.png`; the image is IDRiD_05 cropped to its field of view by `scripts/idrid_lesion_visibility.py --cropped-to DIR` from IDRiD (IEEE DataPort, CC BY 4.0; credit IDRiD in the caption) | `packages/retdeg/src/retdeg/config/calibrated.yaml` |
| Fig. 2, coverage (H3; by class and predicted stratum; across datasets) | `python paper/fig2_fig3.py` | `results/test_evaluation/coverage.csv`, `sequences.csv`, `coverage_by_class_345609d.csv`; `results/h4/h4_sets.csv`, `h4_local_sets.csv` |
| Fig. 3, uncertainty (H2) and unanimous false negatives | `python paper/fig2_fig3.py` | `results/paper_figures/fig5_uncertainty_values.csv`, `results/test_evaluation/severe_agreement_12nov.json` |
| Table I, partitions | `scripts/make_paper_figures.py`; the reserved partition from `data_splits/eyepacs_partitions.csv` with the labels | `results/paper_figures/table1_data.csv`, `data_splits/` |
| Table II, confirmatory results (H1, H2, H3) | `scripts/evaluate.py` (step 11), `scripts/make_paper_figures.py` | `results/paper_figures/table2_sequences.csv`, `results/test_evaluation/sequences.csv` |
| Table III, screening decisions | `scripts/block_b.py` B1 and B2; rows in `paper/supp_tables_s6_s19_table3.py` (`oper`, `asym`) | `results/block_b/B1_operational.csv`, `B1_operational_patient.csv`, `B2_asymmetric_alpha.csv` |

### Supplementary material

| Item | How it is produced | Inputs in this repository |
| --- | --- | --- |
| S1, `retdeg` cause ranges | `paper/supp_tables_s1_s2_s5_s9_s10_s15_s17.py` (`causes`) | `calibrated.yaml` |
| S2, calibration distances | same script (`calib`); the calibration itself with `scripts/calibrate_retdeg.py` | `results/retdeg/calibration_final_validation/distance.csv` (and `distance_summary.csv`, `references.csv`: fraction of the way) |
| S3, timeline | — | `preregistration/TIMELINE.md` |
| S4, change log | — | Section 6 of `preregistration/analysis_plan_P1.md` |
| S5, power of H3 | same script (`powh3`, `powh1`); `scripts/power_analysis.py` | `results/power/power_h3_h1_cb30a45.json` |
| S6, AUC by stratum, Messidor-2 and synthetic levels | `paper/supp_tables_s6_s19_table3.py` (`auc`) | `results/test_evaluation/auc_ci.csv`, `external.csv` |
| S7, Table II with and without temperature | same script (`untemp`); `scripts/block_b.py` B5d | `results/block_b/B5d_table2_with_without_temperature.csv` |
| S8, H3 with calib_C resampled, nine ensembles | same script (`h3res`); `scripts/block_b.py` B5b | `results/block_b/B5b_h3_calibC_resampled_9_ensembles.csv` |
| S9, coverage by regime and variant | `paper/supp_tables_s1_s2_s5_s9_s10_s15_s17.py` (`covreg`) | `results/test_evaluation/coverage.csv` |
| S10, Reject coverage by score, α and temperature | same script (`covset`) | `results/test_evaluation/coverage.csv` |
| S11, screening decisions with CIs (B1; LAC and APS; EyePACS, Messidor-2, APTOS) | `paper/supp_tables_s6_s19_table3.py` (`oper`); `scripts/block_b.py` B1 | `results/block_b/B1_operational.csv`, `B1_operational_patient.csv` |
| S12, asymmetric α (B2) | same script (`asym`) | `results/block_b/B2_asymmetric_alpha.csv`, `B2_frontier_eyepacs_test.pdf` |
| S13, calibration prevalence (B3) | same script (`prev`) | `results/block_b/B3_prevalence_summary.csv`, `B3_coverage_vs_calibration_prevalence.pdf` |
| S14, local recalibration against n (B4) | same script (`ncal`) | `results/block_b/B4_local_recalibration_summary.csv`, `B4_coverage_vs_ncal_*.pdf` |
| S15, ensemble against MC-dropout | `paper/supp_tables_s1_s2_s5_s9_s10_s15_s17.py` (rows printed at the end) | `results/test_evaluation/uncertainty.csv` |
| S16, member agreement, regime (c) | `scripts/describe_member_agreement.py` | `results/test_evaluation/severe_agreement_12nov.json` |
| S17, Messidor-2 | `paper/supp_tables_s1_s2_s5_s9_s10_s15_s17.py` (`mess`) | `results/test_evaluation/external.csv` |
| S18, quality head on real and degraded images (B7) | `paper/supp_tables_s6_s19_table3.py` (`qhead`) | `results/block_b/B7_quality_head_on_degraded.csv` |
| S19, grade distribution (B8b) | same script (`grades`) | `results/block_b/B8b_grades.csv` |
| S20, clinical assessment of `retdeg` realism and gradability | `python paper/supp_table_s20.py` (protocol in `docs/clinical_assessment_protocol.md`) | `results/clinical_assessment/assessment_summary.csv`, `gradability_summary.csv` (aggregated counts only) |

### Other results

| Item | How it is produced | Files |
| --- | --- | --- |
| H4 on APTOS 2019 | `scripts/evaluate_h4.py` | `results/h4/` |
| Exact McNemar for H4 (B6), fallback crops (B8c), EyeQ against predicted stratum (B8a) | `scripts/block_b.py` | `results/block_b/B6_*`, `B8a_*`, `B8c_*` |
| Seed extension (combined intervals, dispersion) | `scripts/seed_dispersion.py`, `scripts/combined_seeds.py`; rows `seeds` of `paper/supp_tables_s1_s2_s5_s9_s10_s15_s17.py` | `results/seeds/` |
| Pose stress | `scripts/evaluate.py --pose-stress`; rows `pose` of the same script | `results/test_evaluation/pose_stress.csv` |
| Earlier figures and tables of the evaluation (all families, APS, α = 0.05, no temperature, sensitivity) | `scripts/make_paper_figures.py` | `results/paper_figures/` |
| Lesion visibility under `retdeg` (IDRiD) and CPU/GPU equivalence | `scripts/idrid_lesion_visibility.py`, `scripts/check_retdeg_devices.py` | `results/retdeg/` |
| Duplicate audit and partitions | `scripts/audit_duplicates.py`, `audit_duplicates_v2.py`, `link_components.py`, `build_manifest.py`, `audit_duplicates_aptos.py` | `results/duplicate_audit/`, `results/partitions/`, `results/h4/audit_duplicates_aptos_report.json`, `data_splits/` |
| Independent verification | `scripts/verify_phase4.py`, `scripts/verify_h4.py` | `results/verification/` |

Results whose names carry a short hash (for example `coverage_by_class_345609d.csv`) keep the name under which
they were produced; the hash identifies the commit of the development repository.

## 5. Notes

- **Order matters for the protocol:** the analysis plan was frozen before step 11, H4 was registered before
  APTOS was downloaded, and everything in block B was added after the test set was opened
  (`preregistration/TIMELINE.md`).
- **Determinism:** training on GPUs is not bit-exact across hardware; the evaluation from saved predictions is.
  The figures and tables of the paper can be regenerated exactly from saved per-image predictions, which are
  not distributed (they derive from the datasets' images).
