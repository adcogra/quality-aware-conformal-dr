"""Patient-level partitions. Both eyes of a patient always share a partition."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from retdx.data.labels import QUALITY_ORDER

PARTITIONS = ("train", "val", "calib_T", "calib_C", "test", "reserved_p4")
# Partitions that the debug configuration must never read.
PROTECTED_FROM_DEBUG = ("val", "calib_T", "calib_C", "test", "reserved_p4")


def _patient_strata(table: pd.DataFrame, unit: str = "patient") -> pd.DataFrame:
    """Describe each unit (a patient, or a group of linked patients) by worst quality, worst
    referable label and labelled eyes."""
    rows = table.assign(quality_rank=table["quality"].map(QUALITY_ORDER))
    grouped = rows.groupby(unit).agg(
        referable=("referable", "max"),
        worst_quality=("quality_rank", "max"),
        labelled_eyes=("quality", "count"),
    )
    grouped["has_eyeq"] = grouped["labelled_eyes"] > 0
    grouped["stratum"] = (
        grouped["referable"].astype(str)
        + "_"
        + grouped["worst_quality"].fillna(-1).astype(int).astype(str)
        + "_"
        + grouped["labelled_eyes"].astype(str)
    )
    return grouped


def _allocate(patients: np.ndarray, fractions: Mapping[str, float], rng: np.random.Generator) -> dict[int, str]:
    """Shuffle one stratum and split it, assigning rounding leftovers to the largest fractions."""
    shuffled = rng.permutation(patients)
    names = list(fractions)
    targets = np.array([fractions[name] for name in names]) * len(shuffled)
    counts = np.floor(targets).astype(int)
    for index in np.argsort(counts - targets)[: len(shuffled) - counts.sum()]:
        counts[index] += 1
    labels = np.repeat(names, counts)
    return dict(zip(shuffled.tolist(), labels.tolist(), strict=True))


def assign_partitions(
    table: pd.DataFrame,
    eyeq_fractions: Mapping[str, float],
    other_fractions: Mapping[str, float],
    seed: int,
) -> pd.DataFrame:
    """Return `table` with a `partition` column, stratified at patient level.

    `eyeq_fractions` applies to patients with at least one EyeQ-labelled eye, and
    `other_fractions` to the rest. Strata are independent of any model or result. Duplicate
    links are applied afterwards with `apply_links`, which only moves linked patients.
    """
    for fractions in (eyeq_fractions, other_fractions):
        if not np.isclose(sum(fractions.values()), 1.0):
            raise ValueError(f"Fractions must sum to 1: {dict(fractions)}")
        if unknown := set(fractions) - set(PARTITIONS):
            raise ValueError(f"Unknown partitions: {unknown}")

    strata = _patient_strata(table)
    rng = np.random.default_rng(seed)
    assignment: dict[int, str] = {}
    for stratum, members in strata.groupby("stratum", sort=True):
        fractions = eyeq_fractions if members["has_eyeq"].iloc[0] else other_fractions
        assignment.update(_allocate(members.index.to_numpy(), fractions, rng))
    return table.assign(partition=table["patient"].map(assignment))


# Partitions nobody is moved into from elsewhere,
# except test when most of the component's images were already there.
SEALED = ("test", "reserved_p4")


def _link_target(images: pd.Series, rng: np.random.Generator) -> str | None:
    """Partition for one linked component, from its images per current partition.

    Returns None when the rule cannot be met without moving someone into a sealed partition.
    """
    if len(images) == 1:
        return str(images.index[0])
    if "train" in images.index:
        return "train"
    if images.get("test", 0) > images.sum() / 2:
        return "test"
    open_partitions = images.drop(labels=[name for name in SEALED if name in images.index])
    if open_partitions.empty:
        # Only test and reserved_p4, without a test majority: reserved_p4, so test receives
        # nothing from outside (18 such components at the freeze).
        return "reserved_p4" if set(images.index) == set(SEALED) else None
    best = open_partitions[open_partitions == open_partitions.max()].index.sort_values()
    return str(best[0]) if len(best) == 1 else str(rng.choice(best))


def apply_links(table: pd.DataFrame, links: Mapping[int, int], seed: int) -> tuple[pd.DataFrame, list[int]]:
    """Move each linked component of patients into one partition, leaving everyone else alone.

    `table` already has the unlinked `partition`; `links` maps patient -> component. Rules:
    a component with a member in train goes to train; otherwise to test only if most of its
    images were already in test; otherwise to the partition with most of its images, never
    into test or reserved_p4 from elsewhere (ties broken by `seed`); a component only in test
    and reserved_p4 without a test majority goes to reserved_p4. Components that cannot meet
    the rules are left as they are and returned, so they can be reported.
    """
    rng = np.random.default_rng(seed)
    linked = table[table["patient"].isin(links)]
    component = linked["patient"].map(links)
    target: dict[int, str] = {}
    unresolved: list[int] = []
    for group, rows in linked.groupby(component, sort=True):
        destination = _link_target(rows["partition"].value_counts().sort_index(), rng)
        if destination is None:
            unresolved.append(group)
            continue
        target.update({patient: destination for patient in rows["patient"].unique()})
    moved = table["patient"].map(target)
    # mask keeps the column's dtype (fillna on the mapped column would turn it into object).
    return table.assign(partition=table["partition"].mask(moved.notna(), moved)), unresolved


def select_debug_subset(table: pd.DataFrame, n_images: int, seed: int) -> pd.DataFrame:
    """Pick whole patients from `train` only, with internal mini-partitions.

    The subset never reads protected partitions, so the full pipeline can run end to end
    without touching them. Its numbers are never reported as results.
    """
    train = table[table["partition"] == "train"]
    eyeq_patients = train.loc[train["quality"].notna(), "patient"].unique()
    other_patients = np.setdiff1d(train["patient"].unique(), eyeq_patients)
    rng = np.random.default_rng(seed)

    # Mini-partitions need quality strata, so most patients come from the EyeQ-labelled pool.
    n_patients = n_images // 2
    n_eyeq = min(int(n_patients * 0.8), len(eyeq_patients))
    n_other = min(n_patients - n_eyeq, len(other_patients))
    chosen = np.concatenate(
        [rng.choice(eyeq_patients, n_eyeq, replace=False), rng.choice(other_patients, n_other, replace=False)]
    )
    mini_names = np.array(["debug_train", "debug_val", "debug_calib_T", "debug_calib_C", "debug_test"])
    mini = rng.choice(mini_names, len(chosen), p=[0.6, 0.1, 0.05, 0.1, 0.15])
    mapping = dict(zip(chosen.tolist(), mini.tolist(), strict=True))
    subset = train[train["patient"].isin(chosen)]
    return subset.assign(debug_partition=subset["patient"].map(mapping))


def check_no_patient_leakage(table: pd.DataFrame) -> None:
    """Raise if a patient appears in more than one partition or lacks one."""
    if table["partition"].isna().any():
        raise ValueError("Some images have no partition.")
    spread = table.groupby("patient")["partition"].nunique()
    if (spread > 1).any():
        raise ValueError(f"{int((spread > 1).sum())} patients appear in several partitions.")


def summarize_partitions(table: pd.DataFrame) -> pd.DataFrame:
    """Count patients, images, positives and quality strata per partition."""
    rows = []
    for name in PARTITIONS:
        part = table[table["partition"] == name]
        row = {
            "partition": name,
            "patients": part["patient"].nunique(),
            "images": len(part),
            "referable": int(part["referable"].sum()),
            "no_eyeq_label": int(part["quality"].isna().sum()),
        }
        for quality in QUALITY_ORDER:
            subset = part[part["quality"] == quality]
            row[quality] = len(subset)
            row[f"{quality}_referable"] = int(subset["referable"].sum())
        rows.append(row)
    return pd.DataFrame(rows)
