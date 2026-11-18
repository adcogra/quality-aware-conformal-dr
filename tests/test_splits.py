"""Tests for patient-level partitions and the debug subset."""

import numpy as np
import pandas as pd
import pytest

from retdx.data.splits import (
    PROTECTED_FROM_DEBUG,
    apply_links,
    assign_partitions,
    check_no_patient_leakage,
    select_debug_subset,
)

EYEQ = {"train": 0.30, "val": 0.10, "calib_T": 0.05, "calib_C": 0.15, "test": 0.30, "reserved_p4": 0.10}
OTHER = {"train": 0.85, "reserved_p4": 0.15}


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for patient in range(4000):
        labelled = patient < 2000
        for eye in ("left", "right"):
            has_quality = labelled and (eye == "left" or rng.random() < 0.5)
            rows.append(
                {
                    "image": f"{patient}_{eye}",
                    "patient": patient,
                    "eye": eye,
                    "referable": int(rng.random() < 0.2),
                    "quality": rng.choice(["Good", "Usable", "Reject"]) if has_quality else None,
                }
            )
    return pd.DataFrame(rows)


def test_eyes_of_a_patient_stay_together(table):
    result = assign_partitions(table, EYEQ, OTHER, seed=1)
    check_no_patient_leakage(result)
    assert (result.groupby("patient")["partition"].nunique() == 1).all()


def test_leakage_check_detects_split_patient(table):
    result = assign_partitions(table, EYEQ, OTHER, seed=1)
    result.loc[result["image"] == "0_left", "partition"] = "train"
    result.loc[result["image"] == "0_right", "partition"] = "test"
    with pytest.raises(ValueError):
        check_no_patient_leakage(result)


def test_partitions_are_deterministic(table):
    first = assign_partitions(table, EYEQ, OTHER, seed=1)["partition"]
    second = assign_partitions(table, EYEQ, OTHER, seed=1)["partition"]
    assert first.equals(second)


def test_seed_changes_partitions(table):
    first = assign_partitions(table, EYEQ, OTHER, seed=1)["partition"]
    second = assign_partitions(table, EYEQ, OTHER, seed=2)["partition"]
    assert not first.equals(second)


def test_patients_without_eyeq_stay_out_of_evaluation_partitions(table):
    result = assign_partitions(table, EYEQ, OTHER, seed=1)
    unlabelled = result[result["patient"] >= 2000]
    assert set(unlabelled["partition"]) == {"train", "reserved_p4"}


def test_fractions_are_respected(table):
    result = assign_partitions(table, EYEQ, OTHER, seed=1)
    labelled = result[result["patient"] < 2000].groupby("patient")["partition"].first()
    shares = labelled.value_counts(normalize=True)
    for name, fraction in EYEQ.items():
        assert shares[name] == pytest.approx(fraction, abs=0.01)


def test_invalid_fractions_are_rejected(table):
    with pytest.raises(ValueError):
        assign_partitions(table, {"train": 0.5}, OTHER, seed=1)


def test_debug_subset_reads_only_train(table):
    result = assign_partitions(table, EYEQ, OTHER, seed=1)
    debug = select_debug_subset(result, 500, seed=1)
    assert set(debug["partition"]) == {"train"}
    assert not set(debug["partition"]) & set(PROTECTED_FROM_DEBUG)
    assert (debug.groupby("patient")["debug_partition"].nunique() == 1).all()
    assert debug["debug_partition"].nunique() == 5


def _links(table, size=3, n_groups=300, seed=5):
    rng = np.random.default_rng(seed)
    patients = rng.permutation(table["patient"].unique())[: size * n_groups]
    return {int(p): int(patients[(i // size) * size]) for i, p in enumerate(patients)}


def test_unlinked_patients_keep_their_partition(table):
    plain = assign_partitions(table, EYEQ, OTHER, seed=1)
    links = _links(table)
    moved, unresolved = apply_links(plain, links, seed=1)
    free = ~moved["patient"].isin(links)
    pd.testing.assert_series_equal(moved.loc[free, "partition"], plain.loc[free, "partition"])
    assert unresolved == [] or all(isinstance(group, int) for group in unresolved)


def test_no_component_is_split_unless_reported(table):
    plain = assign_partitions(table, EYEQ, OTHER, seed=1)
    links = _links(table)
    moved, unresolved = apply_links(plain, links, seed=1)
    component = moved["patient"].map(links)
    spread = moved[component.notna()].groupby(component.dropna())["partition"].nunique()
    assert set(spread[spread > 1].index) == set(unresolved)


def _component(partitions_and_images):
    """Toy table: one patient per (partition, images) entry, all in one component."""
    rows = []
    for patient, (partition, images) in enumerate(partitions_and_images):
        for eye in range(images):
            rows.append({"image": f"{patient}_{eye}", "patient": patient, "partition": partition})
    table = pd.DataFrame(rows)
    return table, {patient: 0 for patient in table["patient"].unique()}


@pytest.mark.parametrize(
    "members, expected",
    [
        ([("val", 2), ("train", 2)], "train"),
        ([("test", 2), ("train", 2)], "train"),
        ([("test", 4), ("val", 2)], "test"),
        ([("test", 2), ("val", 2)], "val"),
        ([("reserved_p4", 4), ("calib_C", 2)], "calib_C"),
        ([("calib_T", 2), ("calib_C", 4)], "calib_C"),
    ],
)
def test_link_rules(members, expected):
    table, links = _component(members)
    moved, unresolved = apply_links(table, links, seed=0)
    assert unresolved == []
    assert set(moved["partition"]) == {expected}


def test_test_and_reserved_tie_goes_to_reserved():
    """Test receives nobody from outside, so such a tie goes to reserved_p4."""
    table, links = _component([("test", 2), ("reserved_p4", 2)])
    moved, unresolved = apply_links(table, links, seed=0)
    assert unresolved == []
    assert set(moved["partition"]) == {"reserved_p4"}
    assert moved["partition"].dtype == table["partition"].dtype


@pytest.mark.parametrize("members", [[("val", 4), ("reserved_p4", 2)], [("calib_C", 2), ("test", 2), ("val", 2)]])
def test_nobody_enters_a_sealed_partition_from_an_open_one(members):
    table, links = _component(members)
    moved, _ = apply_links(table, links, seed=0)
    entered = moved[(moved["partition"] != table["partition"]) & moved["partition"].isin(["test", "reserved_p4"])]
    assert entered.empty
