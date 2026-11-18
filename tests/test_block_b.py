"""Tests of the block-B metric functions (exploratory analyses added after the test set was opened)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from retdx.eval.conformal import calibrate_class_conditional, predict_sets_class_conditional

_spec = importlib.util.spec_from_file_location("block_b_lib", Path(__file__).resolve().parents[1] / "scripts" / "block_b_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

S0, S1, S01, SE = [True, False], [False, True], [True, True], [False, False]


def test_categories_and_parse():
    sets = lib.parse_sets(["0", "1", "01", ""])
    assert sets.tolist() == [S0, S1, S01, SE]
    c = lib.categories(sets)
    assert c["set_0"].tolist() == [True, False, False, False]
    assert c["set_01"].tolist() == [False, False, True, False]
    assert c["set_empty"].tolist() == [False, False, False, True]
    # values outside the encode_sets vocabulary stop the run, including what a numeric read produces
    for bad in ("2", "0;1", "1.0", None, float("nan"), 1, 1.0):
        with pytest.raises(ValueError):
            lib.parse_sets([bad])


def test_parse_matches_encode_sets_roundtrip():
    from retdx.eval.secondary import encode_sets
    sets = np.array([S0, S1, S01, SE])
    assert lib.parse_sets(list(encode_sets(sets))).tolist() == sets.tolist()


def test_full_set_survives_a_csv_read_as_text(tmp_path):
    import csv
    path = tmp_path / "sets.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([["image", "set_lac_x"], ["a", "01"], ["b", ""], ["c", "0"], ["d", "1"]])
    with open(path, newline="") as f:
        cells = [r["set_lac_x"] for r in csv.DictReader(f)]
    assert lib.parse_sets(cells).tolist() == [S01, SE, S0, S1]


def test_operational_metrics_hand_case():
    # 6 images: referable {1}, referable {0} (silent miss), referable {0,1}, non-ref {0}, non-ref {1}, non-ref empty
    sets = np.array([S1, S0, S01, S0, S1, SE])
    y = np.array([1, 1, 1, 0, 0, 0])
    r = lib.weighted_rates(lib.operational_indicators(sets, y), np.ones(6, bool))
    assert r["frac_set_0"] == pytest.approx(2 / 6)
    assert r["frac_set_1"] == pytest.approx(2 / 6)
    assert r["automatic"] == pytest.approx(4 / 6)
    assert r["deferred"] == pytest.approx(2 / 6)
    assert r["missed_referable"] == pytest.approx(1 / 3)
    assert r["sensitivity_system"] == pytest.approx(2 / 3)
    assert r["sensitivity_automatic"] == pytest.approx(1 / 3)
    assert r["specificity_system"] == pytest.approx(2 / 3)
    assert r["coverage"] == pytest.approx(3 / 6)  # 1:{1} yes, 2:{0} no, 3:{01} yes, 4:{0} yes, 5:{1} no, 6:empty no
    assert r["mean_size"] == pytest.approx(6 / 6)  # sizes 1, 1, 2, 1, 1, 0


def test_weighted_rates_match_duplication():
    sets = np.array([S1, S0, S01, S0])
    y = np.array([1, 1, 0, 0])
    w = np.array([[2, 1, 0, 3]], dtype=float)
    ind = lib.operational_indicators(sets, y)
    boot = lib.weighted_rates(ind, np.ones(4, bool), w)
    dup = lib.weighted_rates(lib.operational_indicators(np.repeat(sets, [2, 1, 0, 3], axis=0), np.repeat(y, [2, 1, 0, 3])),
                             np.ones(6, bool))
    for k in dup:
        assert boot[k][0] == pytest.approx(dup[k])


def test_patient_rule():
    # patient A: eyes {0},{1} -> refer; B: {0},{0,1} -> defer; C: {0},{0} -> rescreen; D: {0},empty -> defer
    sets = np.array([S0, S1, S0, S01, S0, S0, S0, SE])
    y = np.array([0, 1, 1, 0, 1, 0, 0, 0])
    patient = ["A", "A", "B", "B", "C", "C", "D", "D"]
    d = lib.patient_decisions(sets, y, patient)
    assert d["patient"].tolist() == ["A", "B", "C", "D"]
    assert d["refer"].tolist() == [True, False, False, False]
    assert d["defer"].tolist() == [False, True, False, True]
    assert d["rescreen"].tolist() == [False, False, True, False]
    assert d["referable"].tolist() == [True, True, True, False]
    r = lib.weighted_rates(lib.patient_indicators(d), np.ones(4, bool))
    assert r["missed_referable"] == pytest.approx(1 / 3)       # C is referable and rescreened
    assert r["sensitivity_automatic"] == pytest.approx(1 / 3)
    assert r["specificity_system"] == pytest.approx(1.0)


def test_asymmetric_thresholds_take_each_class_from_its_alpha():
    rng = np.random.default_rng(0)
    p = rng.random(400)
    y = (rng.random(400) < p).astype(int)
    g = np.where(rng.random(400) < 0.5, "Good", "Reject").astype(object)
    t = lib.asymmetric_class_thresholds(p, y, g, 0.05, 0.20)
    t05 = calibrate_class_conditional("lac", p, y, 0.05, g)
    t20 = calibrate_class_conditional("lac", p, y, 0.20, g)
    for grp in ("Good", "Reject"):
        assert t[(grp, 1)] == t05[(grp, 1)]
        assert t[(grp, 0)] == t20[(grp, 0)]
    # symmetric alphas reduce to the frozen calibration
    assert lib.asymmetric_class_thresholds(p, y, g, 0.1, 0.1) == calibrate_class_conditional("lac", p, y, 0.1, g)
    # class-1 coverage on the calibration data is at least 1 - alpha_1 in every stratum
    sets = predict_sets_class_conditional("lac", p, t, g)
    for grp in ("Good", "Reject"):
        m = (g == grp) & (y == 1)
        assert sets[m, 1].mean() >= 0.95 - 1e-12


def test_asymmetric_small_cell_is_infinite():
    p = np.array([0.9] * 10 + [0.1] * 30)
    y = np.array([1] * 10 + [0] * 30)
    g = np.array(["Reject"] * 40, dtype=object)
    t = lib.asymmetric_class_thresholds(p, y, g, 0.05, 0.10)
    assert math.isinf(t[("Reject", 1)])          # 10 < 19 cells needed at alpha 0.05
    assert math.isfinite(t[("Reject", 0)])
    assert lib.min_cell_size(0.10) == 9 and lib.min_cell_size(0.05) == 19 and lib.min_cell_size(0.20) == 4


def test_mcnemar_exact():
    assert lib.mcnemar_exact(0, 0) == 1.0
    assert lib.mcnemar_exact(2, 0) == pytest.approx(0.5)       # 2 * (1/4)
    assert lib.mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert lib.mcnemar_exact(3, 3) == 1.0
    # textbook: b = 1, c = 9 -> 2 * (1 + 10) / 1024
    assert lib.mcnemar_exact(1, 9) == pytest.approx(22 / 1024)
    assert lib.mcnemar_exact(9, 1) == lib.mcnemar_exact(1, 9)


def test_resample_to_prevalence():
    rng = np.random.default_rng(1)
    labels = np.array([1] * 5 + [0] * 95)
    idx = lib.resample_to_prevalence(labels, 0.4, rng)
    assert len(idx) == 100 and labels[idx].sum() == 40
    assert len(lib.resample_to_prevalence(np.zeros(10, int), 0.2, rng)) == 0


def test_units_split_keeps_units_together():
    rng = np.random.default_rng(2)
    units = np.array(["a", "a", "b", "c", "c", "c", "d"])
    m = lib.units_split(units, 4, rng)
    assert m.sum() <= 4
    for u in set(units):
        assert len(set(m[units == u])) == 1


def test_connected_clusters_join_patients_and_duplicates():
    images = ["a1", "a2", "b1", "b2", "c1", "c2", "d1"]
    patient_pairs = [("a1", "a2"), ("b1", "b2"), ("c1", "c2")]
    duplicates = [("a2", "b1"), ("d1", "zz")]          # a and b linked by a duplicate; zz is not in the set
    cl = lib.connected_clusters(images, patient_pairs + duplicates)
    assert cl.tolist() == ["a1", "a1", "a1", "a1", "c1", "c1", "d1"]
    # no patient is split between clusters, and one cluster joins two patients
    patient = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "c1": "C", "c2": "C", "d1": "D"}
    by_patient = {}
    for img, c in zip(images, cl):
        by_patient.setdefault(patient[img], set()).add(c)
    assert all(len(v) == 1 for v in by_patient.values())
    assert lib.connected_clusters(["x", "y"], []).tolist() == ["x", "y"]


def test_cluster_weights_keep_clusters_whole():
    w = lib.cluster_weights(["x", "x", "y", "z"], 50, 3)
    assert w.shape == (50, 4)
    assert np.all(w[:, 0] == w[:, 1])
    assert np.all(w.sum(axis=1) >= 0)
    # the number of drawn clusters equals the number of clusters
    counts = w[:, [0, 2, 3]]
    assert np.all(counts.sum(axis=1) == 3)
