"""Build the EyePACS label table from the official Kaggle labels and EyeQ quality grades.

Diabetic retinopathy grades always come from Kaggle. The `DR_grade` column of EyeQ is kept
only to document disagreements.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REFERABLE_MIN_GRADE = 2
EXPECTED_TRAIN_IMAGES = 35126
EXPECTED_TEST_IMAGES = 53576
QUALITY_NAMES = {0: "Good", 1: "Usable", 2: "Reject"}
QUALITY_ORDER = {"Good": 0, "Usable": 1, "Reject": 2}
_EYE_NAME = re.compile(r"^(?P<patient>\d+)_(?P<eye>left|right)$")


def _strip_extension(names: pd.Series) -> pd.Series:
    return names.str.replace(r"\.(jpeg|jpg|png)$", "", regex=True)


def build_label_table(labels_dir: str | Path) -> pd.DataFrame:
    """Return one row per EyePACS image, validating coverage and patient names.

    Columns: image, patient, eye, kaggle_split, dr_grade, referable, quality, eyeq_split,
    eyeq_dr_grade. `quality` is missing for images without an EyeQ label.
    """
    labels_dir = Path(labels_dir)
    train = pd.read_csv(labels_dir / "trainLabels.csv").assign(kaggle_split="train")
    test = pd.read_csv(labels_dir / "retinopathy_solution.csv").assign(kaggle_split="test")
    if len(train) != EXPECTED_TRAIN_IMAGES or len(test) != EXPECTED_TEST_IMAGES:
        raise ValueError(f"Unexpected Kaggle label counts: train={len(train)}, test={len(test)}")

    table = pd.concat([train, test], ignore_index=True)[["image", "level", "kaggle_split"]]
    table = table.rename(columns={"level": "dr_grade"})
    table["image"] = _strip_extension(table["image"])
    if table["image"].duplicated().any():
        raise ValueError("Duplicated image names across the Kaggle label files.")

    parts = table["image"].str.extract(_EYE_NAME)
    if parts["patient"].isna().any():
        raise ValueError("Some image names do not follow <patient>_<left|right>.")
    table["patient"] = parts["patient"].astype(int)
    table["eye"] = parts["eye"]
    table["referable"] = (table["dr_grade"] >= REFERABLE_MIN_GRADE).astype(int)

    eyeq = []
    for split in ("train", "test"):
        rows = pd.read_csv(labels_dir / f"Label_EyeQ_{split}.csv", index_col=0)
        eyeq.append(rows.assign(eyeq_split=split))
    eyeq = pd.concat(eyeq, ignore_index=True)
    eyeq["image"] = _strip_extension(eyeq["image"])
    eyeq["quality"] = eyeq["quality"].map(QUALITY_NAMES)
    eyeq = eyeq.rename(columns={"DR_grade": "eyeq_dr_grade"})

    merged = table.merge(eyeq, on="image", how="left", validate="one_to_one")
    if merged["quality"].notna().sum() != len(eyeq):
        raise ValueError("Some EyeQ images are not present in the Kaggle labels.")
    return merged


def eyeq_grade_disagreements(table: pd.DataFrame) -> pd.DataFrame:
    """List images whose EyeQ grade differs from Kaggle, and whether the binary label flips."""
    labelled = table[table["quality"].notna()]
    differing = labelled[labelled["dr_grade"] != labelled["eyeq_dr_grade"]].copy()
    differing["referable_changes"] = (differing["eyeq_dr_grade"] >= REFERABLE_MIN_GRADE).astype(int) != differing[
        "referable"
    ]
    return differing[["image", "dr_grade", "eyeq_dr_grade", "quality", "referable_changes"]]
