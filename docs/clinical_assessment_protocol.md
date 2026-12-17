# Clinical assessment of retdeg realism: protocol

An ophthalmologist rated whether `retdeg` degradations look like real fundus photographs. This file describes the
protocol. The rating material itself (images derived from EyePACS and the answer key) and the per-image ratings are
not distributed, because the material contains EyePACS images. The aggregated counts are in
`results/clinical_assessment/` and Supplementary Table S20 is produced by `paper/supp_table_s20.py`.

## Composition of the material

- **Simulated images:** made from real Good images of the EyePACS **train** partition, with the frozen training
  configuration (`calibrated`) and the training sampling, truncation included:
  - one image per level and cause (3 levels x 7 causes), each cause forced alone;
  - three images per level drawn as in training, with 1 to 3 causes;
  - 30 simulated images in all (10 per level).
- **Blind real controls:** 2 Good, 2 Usable and 2 Reject images of train, mixed in.
- **Order:** all images are shuffled and numbered E01, E02, ...; the key is kept apart from the material.
- **Familiarisation page first:** real train images of each quality stratum, without any label, different from
  the controls and from the bases of the simulated images, and not rated. The material does not mention EyeQ or
  quality grades, which would bias the gradability question.
- Every image is checked against the frozen partitions: nothing comes from test or from the reserved partition.

## Instructions given to the rater (translated from Spanish)

The material contains numbered images in random order. Some are real photographs and others are good-quality
photographs degraded by simulation (blur, decentration, small pupil, blink, motion, exposure, media opacity), at
three intensities. Before starting there are real photographs from the same database, of varying quality, to get
familiar with their appearance; they are not rated.

For each image, on the answer sheet:

1. **Realistic?** (yes / no): could a real fundus camera produce it?
2. **Gradable for DR?** (yes / doubtful / no): could diabetic retinopathy be graded on this image?
3. **Comment** (optional): what looks unrealistic, or what prevents grading.

About 20-30 minutes. Grading the retinopathy itself is not needed.
