# Clinical assessment of retdeg

An ophthalmologist (one of the authors) rated 36 shuffled images following
`docs/clinical_assessment_protocol.md`: 30 good-quality EyePACS train images degraded by `retdeg` with the
calibrated configuration (10 per level) and 6 real controls (2 per EyeQ stratum). For each image: realistic
(yes / no) and gradable for diabetic retinopathy (yes / doubtful / no).

Only aggregated counts are distributed; the images, the answer key and the per-image ratings are not.

- `assessment_summary.csv`: one row per group (simulated images by level, real controls by EyeQ stratum) with
  the number of images and the counts of each answer.
- `gradability_summary.csv`: the gradability counts per group, tabulated separately; `paper/supp_table_s20.py`
  checks that both files agree.

Result: all 36 images were rated realistic (30 simulated, 6 real). Gradable: mild 10/10; moderate 6/10 (4
doubtful); severe 4/10 (2 doubtful, 4 not gradable); real controls 5/6 (one Reject image not gradable).

Supplementary Table S20 is produced by `python paper/supp_table_s20.py`.
