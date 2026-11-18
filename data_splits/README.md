# Data splits

These files contain **only identifiers and assignments**: which partition each EyePACS image belongs to, which
patient it comes from, and which duplicate component it is part of; and the duplicate components of APTOS 2019.
They contain **no competition data**: no images, no DR grades or labels, no quality grades.

The images and their labels must be obtained from Kaggle, accepting the terms of each competition
(`docs/REPRODUCE.md`): EyePACS from the Diabetic Retinopathy Detection competition and APTOS 2019 from the APTOS
2019 Blindness Detection competition. EyeQ quality grades are distributed by the EyeQ authors in their own
repository.

## Files

**`eyepacs_partitions.csv`** — 88,702 images, 44,351 patients:

| Column | Meaning |
| --- | --- |
| `image_name` | Kaggle image name, without extension (`10_left`) |
| `patient_id` | Kaggle patient number (the two eyes of a patient share it) |
| `partition` | `train`, `val`, `calib_T` (temperature), `calib_C` (conformal), `test`, or `reserved` (reserved, not used in this study; "Reserved (future work)" in Table I of the paper) |
| `duplicate_component` | Patients linked as possible duplicates by the image audit form one component, named after one of its patients; a patient without links is its own component. All images of a component are in the same partition, and the component is the resampling unit of the patient bootstrap |

Images per partition: train 53,154; val 4,106; calib_T 2,048; calib_C 6,168; test 12,142; reserved 11,084 (5,542 patients).

**`aptos2019_duplicate_components.csv`** — 3,662 images of the public APTOS 2019 training set, in 3,501 duplicate
components (`image_name`, `duplicate_component`). APTOS has no patient identifier; the component is the resampling
unit of H4.

## Regeneration

Both files can be regenerated from the images with the duplicate audit and the partition scripts (steps 3-4 and 12
of `docs/REPRODUCE.md`). This requires a GPU for the image descriptors of the audit, and the exact regeneration of the EyePACS partitions also needs the Messidor-2 images, because the audit checks EyePACS against Messidor-2.

These files are licensed under CC BY 4.0 (`LICENSE-data.md`).
