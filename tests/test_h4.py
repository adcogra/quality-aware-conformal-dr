"""H4 analysis (retdx.eval.h4) and the APTOS loader on synthetic data: no APTOS file is read."""

import numpy as np
import pandas as pd
import pytest

from retdx.data.external import load_aptos2019
from retdx.eval import h4

THRESHOLDS_JSON = {
    "c|lac|mondrian_pred": {"Good": 0.3, "Usable": 0.4, "Reject": 0.5},
    "c|lac|mondrian_pred_x_class": {"Good|0": 0.2, "Good|1": 0.9, "Usable|0": 0.2, "Usable|1": 0.9,
                                    "Reject|0": 0.3, "Reject|1": 0.85},
}


def test_thresholds_from_json_keys():
    th = h4.thresholds_from_json(THRESHOLDS_JSON)
    assert th["mondrian_pred"]["Reject"] == 0.5
    assert th["mondrian_pred_x_class"][("Reject", 1)] == 0.85


def test_missed_referable_and_paired_difference_by_hand():
    th = h4.thresholds_from_json(THRESHOLDS_JSON)
    # Reject, threshold 0.5: class 1 is in the set when 1 - p <= 0.5; x_class: when 1 - p <= 0.85.
    p = np.array([0.2, 0.3, 0.6, 0.1, 0.05])
    y = np.array([1, 1, 1, 0, 1])
    strata = np.array(["Reject"] * 5, dtype=object)
    sets = h4.prediction_sets(p, strata, th)
    # By stratum: referables 0.2, 0.3 and 0.05 are missed (set {0}); 0.6 is not.
    assert h4.missed(sets["mondrian_pred"]).tolist() == [True, True, False, True, True]
    # x_class: 1 - p <= 0.85 for p >= 0.15, so only 0.1 and 0.05 miss class 1; class 0 needs p <= 0.3.
    assert h4.missed(sets["mondrian_pred_x_class"]).tolist() == [False, False, False, True, True]
    out = h4.paired_difference(sets, y, strata, "Reject", n_boot=200, seed=1)
    assert out["n_referable"] == 4
    assert out["missed_mondrian_pred"] == pytest.approx(3 / 4)
    assert out["missed_mondrian_pred_x_class"] == pytest.approx(1 / 4)
    assert out["difference"] == pytest.approx(-0.5)
    assert (out["both_miss"], out["only_mondrian_pred_misses"], out["only_x_class_misses"]) == (1, 2, 0)
    assert out["low"] <= out["difference"] <= out["high"]


def test_split_halves_is_fixed_and_rounds_down():
    names = [f"img{k:03d}" for k in range(11)]
    calib, evaluation = h4.split_halves(names[::-1], seed=20261112)
    calib2, _ = h4.split_halves(names, seed=20261112)
    assert len(calib) == 5 and len(evaluation) == 6
    assert set(calib) | set(evaluation) == set(range(11)) and not set(calib) & set(evaluation)
    # The halves depend on the names, not on the input order.
    assert sorted(np.array(names[::-1])[calib]) == sorted(np.array(names)[calib2])


def test_h4_decision_needs_30_referables():
    rng = np.random.default_rng(0)
    n = 120
    p = rng.random(n)
    y = (rng.random(n) < 0.2).astype(int)
    strata = np.array(["Reject"] * 40 + ["Usable"] * 40 + ["Good"] * 40, dtype=object)
    names = [f"i{k}" for k in range(n)]
    out = h4.h4_analysis(p, y, strata, names, h4.thresholds_from_json(THRESHOLDS_JSON), n_boot=100)
    assert out["primary_reject"]["n_referable"] < 30
    assert out["decision"]["evaluated_as_confirmatory"] is False and out["decision"]["met"] is False
    assert {c["stratum"] for c in out["counts"]} == {"Good", "Usable", "Reject"}
    local = out["local_recalibration"]
    assert local["n_calibration"] == 60 and local["n_evaluation"] == 60
    # Cells with fewer than 9 calibration images get an infinite threshold.
    for cell in local["calibration_cells"]:
        if cell["n"] < 9:
            assert cell["threshold_x_class"] == float("inf")


def write_aptos(tmp_path, statuses=("circle", "fallback_bbox", "circle")):
    ids = ["c3", "a1", "b2"]
    pd.DataFrame({"id_code": ids, "diagnosis": [0, 2, 4]}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"image": ids, "destination": [f"/x/{i}.jpeg" for i in ids], "status": list(statuses), "size": 512,
                  "field_top": 0, "field_bottom": 511, "field_left": 0, "field_right": 511}).to_csv(tmp_path / "records.csv", index=False)
    return tmp_path / "records.csv", tmp_path / "train.csv"


def test_load_aptos2019_is_sealed(tmp_path):
    with pytest.raises(PermissionError):
        load_aptos2019(*write_aptos(tmp_path))


def test_load_aptos2019_labels_and_clusters(tmp_path):
    table = load_aptos2019(*write_aptos(tmp_path), open_aptos=True)
    assert table["image"].tolist() == ["a1", "b2", "c3"]
    assert table["referable"].tolist() == [1, 1, 0]
    assert table["cluster"].nunique() == 3
    assert table["status"].tolist() == ["fallback_bbox", "circle", "circle"]  # fallbacks are kept


def test_load_aptos2019_refuses_failed_crops(tmp_path):
    with pytest.raises(ValueError):
        load_aptos2019(*write_aptos(tmp_path, statuses=("circle", "error", "circle")), open_aptos=True)


def test_split_halves_keeps_components_together():
    names = np.array([f"i{k:02d}" for k in range(20)], dtype=object)
    clusters = names.copy()
    clusters[[1, 2, 3]] = "i01"      # a component of 3
    clusters[[10, 11]] = "i10"       # a component of 2
    calib, evaluation = h4.split_halves(names, seed=20261112, clusters=clusters)
    assert len(calib) + len(evaluation) == 20 and len(calib) <= 10
    for comp in ("i01", "i10"):
        members = set(np.flatnonzero(clusters == comp))
        assert members <= set(calib) or members <= set(evaluation)
    # Without components it is the image-level split.
    a, _ = h4.split_halves(names, seed=20261112)
    b, _ = h4.split_halves(names, seed=20261112, clusters=names)
    assert a.tolist() == b.tolist()


def test_paired_difference_resamples_whole_components():
    th = h4.thresholds_from_json(THRESHOLDS_JSON)
    p = np.array([0.2, 0.2, 0.6, 0.05])
    y = np.array([1, 1, 1, 1])
    strata = np.array(["Reject"] * 4, dtype=object)
    sets = h4.prediction_sets(p, strata, th)
    # Images 0 and 1 are one component: the difference takes only the values of whole draws.
    out = h4.paired_difference(sets, y, strata, "Reject", n_boot=300, seed=3, clusters=np.array(["c", "c", "d", "e"], dtype=object))
    assert out["n_clusters"] == 3 and out["n_referable"] == 4
    assert out["difference"] == pytest.approx(-0.5)


def test_load_aptos2019_clusters_from_components(tmp_path):
    records, labels = write_aptos(tmp_path)
    pd.DataFrame({"image": ["a1", "b2", "c3"], "component": ["a1", "a1", "c3"]}).to_csv(tmp_path / "comp.csv", index=False)
    table = load_aptos2019(records, labels, open_aptos=True, components=tmp_path / "comp.csv")
    assert table["cluster"].tolist() == ["xa1", "xa1", "xc3"]
    pd.DataFrame({"image": ["a1", "b2"], "component": ["a1", "a1"]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError):
        load_aptos2019(records, labels, open_aptos=True, components=tmp_path / "bad.csv")
