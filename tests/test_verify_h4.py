"""Known-answer tests for the independent H4 verifier (numpy and stdlib only)."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_h4.py"
_spec = importlib.util.spec_from_file_location("verify_h4", _SCRIPT)
vh = importlib.util.module_from_spec(_spec)
sys.modules["verify_h4"] = vh
_spec.loader.exec_module(vh)


# --- thresholds and sets ----------------------------------------------------


def test_cell_threshold_min_n_and_rank():
    s = np.arange(1, 9) / 10.0  # n = 8 < 9 -> inf
    assert vh.cell_threshold(s, 0.1) == math.inf
    s9 = np.arange(1, 10) / 10.0  # n = 9: k = ceil(10 * 0.9) = 9 -> max
    assert vh.cell_threshold(s9, 0.1) == pytest.approx(0.9)
    s19 = np.arange(1, 20) / 100.0  # n = 19: k = 18
    assert vh.cell_threshold(s19, 0.1) == pytest.approx(0.18)
    # min_n is applied even where the rank rule alone would give a finite value.
    assert vh.cell_threshold(np.arange(1, 21) / 100.0, 0.5, min_n=30) == math.inf


def test_calibrate_cells():
    # Reject: 9 positives with p = 0.1..0.9 (scores 0.9..0.1) and 3 negatives.
    p = np.concatenate([np.linspace(0.1, 0.9, 9), [0.2, 0.3, 0.4], np.full(10, 0.5)])
    y = np.array([1] * 9 + [0] * 3 + [0] * 10)
    pred = np.array(["Reject"] * 12 + ["Good"] * 10, dtype=object)
    cx = vh.calibrate("mondrian_pred_x_class", p, y, pred, 0.1)
    assert cx["n_calib"]["Reject|1"] == 9 and cx["n_calib"]["Reject|0"] == 3
    assert cx["thresholds"]["Reject|1"] == pytest.approx(0.9)
    assert cx["thresholds"]["Reject|0"] == math.inf
    assert cx["n_calib"]["Usable|0"] == 0 and cx["thresholds"]["Usable|1"] == math.inf
    cs = vh.calibrate("mondrian_pred", p, y, pred, 0.1)
    assert cs["n_calib"] == {"Good": 10, "Reject": 12, "Usable": 0}
    # Reject scores: 0.9..0.1 (positives) and 0.2, 0.3, 0.4; n = 12 -> k = 12 -> max = 0.9.
    assert cs["thresholds"]["Reject"] == pytest.approx(0.9)
    # Good scores all 0.5, n = 10, k = 10.
    assert cs["thresholds"]["Good"] == pytest.approx(0.5)


def test_predict_and_missed():
    cal = {"variant": "mondrian_pred_x_class",
           "thresholds": {"Reject|0": 0.25, "Reject|1": 0.5}}
    # p = 0.375: s0 = 0.375 > 0.25 -> 0 out; s1 = 0.625 > 0.5 -> 1 out -> empty set.
    # p = 0.125: s0 = 0.125 in; s1 = 0.875 out -> {0} (missed if referable).
    # p = 0.5 in 'Good' (no threshold) -> full set.
    in0, in1 = vh.predict(cal, np.array([0.375, 0.125, 0.5]), np.array(["Reject", "Reject", "Good"], dtype=object))
    assert in0.tolist() == [False, True, True]
    assert in1.tolist() == [False, False, True]


def test_parse_set():
    # vocabulary of the pipeline's encode_sets ("01" is the full set, not the number 1)
    assert vh.parse_set("1") == (frozenset({1}), "ok")
    assert vh.parse_set("0") == (frozenset({0}), "ok")
    assert vh.parse_set("01") == (frozenset({0, 1}), "ok")
    assert vh.parse_set("") == (frozenset(), "empty")
    for bad in ("2", "referable", "0;1", "1.0", " 1", None):
        assert vh.parse_set(bad)[1] == "unparsable"


def test_evaluate_counts():
    # Thresholds that give fixed sets per image by construction (p chosen exactly).
    cals = {
        "mondrian_pred": {"variant": "mondrian_pred", "thresholds": {"Reject": 0.25, "Usable": 0.25, "Good": 0.25}},
        "mondrian_pred_x_class": {"variant": "mondrian_pred_x_class", "thresholds": {
            "Reject|0": 0.25, "Reject|1": 0.875, "Usable|0": 0.25, "Usable|1": 0.25,
            "Good|0": 0.25, "Good|1": 0.25}},
    }
    # Reject, all referable:
    #  p = 0.125 -> stratum {0} (missed); x_class: s1 = 0.875 <= 0.875 -> {0,1} (not missed)
    #  p = 0.0625 -> stratum {0}; x_class s1 = 0.9375 > 0.875 -> {0} (missed by both)
    #  p = 0.75 -> stratum {1}; x_class {1} (neither)
    p = np.array([0.125, 0.0625, 0.75, 0.125])
    y = np.array([1, 1, 1, 0])
    pred = np.array(["Reject"] * 4, dtype=object)
    units = np.array(["c1", "c1", "c2", "c3"], dtype=object)
    res = vh.evaluate(cals, p, y, pred, units, n_boot=50, seed=777)
    r = res["strata"]["Reject"]
    assert r["n_images"] == 4 and r["n_referable"] == 3 and r["n_units"] == 3
    assert r["n_missed"] == {"mondrian_pred": 2, "mondrian_pred_x_class": 1}
    assert r["n_missed_both"] == 1
    assert r["n_missed_only_stratum"] == 1
    assert r["n_missed_only_x_class"] == 0
    assert r["n_missed_neither"] == 1
    assert r["diff_x_class_minus_stratum"] == pytest.approx(1 / 3 - 2 / 3)
    assert r["coverage"]["mondrian_pred"]["coverage"] == pytest.approx(2 / 4)
    # x_class sets: {0,1}, {0}, {1}, and the non-referable p = 0.125 -> {0,1}.
    assert r["coverage"]["mondrian_pred_x_class"]["mean_set_size"] == pytest.approx((2 + 1 + 1 + 2) / 4)
    assert r["coverage"]["mondrian_pred_x_class"]["fraction_full_sets"] == pytest.approx(0.5)
    assert r["coverage"]["mondrian_pred_x_class"]["coverage_by_class"] == {"0": 1.0, "1": pytest.approx(2 / 3)}
    assert res["strata"]["Usable"]["n_images"] == 0


# --- halves rule ------------------------------------------------------------


def _walk(units, seed):
    """Reference walk written out step by step for the test."""
    sizes = {}
    for u in units:
        sizes[u] = sizes.get(u, 0) + 1
    names = sorted(sizes)
    perm = np.random.default_rng(seed).permutation(len(names))
    half = len(units) // 2
    calib, total = set(), 0
    for j in perm:
        if total + sizes[names[j]] > half:
            break
        calib.add(names[j])
        total += sizes[names[j]]
    return calib


def test_halves_keep_components_together_and_respect_floor():
    units = ["d", "a", "a", "a", "c", "b", "c", "e", "e", "f", "g"]  # n = 11, floor = 5
    sp = vh.split_halves(units, 20261112)
    is_cal = sp["is_calib"]
    assert sp["floor_half"] == 5
    assert sp["n_calib"] <= 5
    assert sp["n_calib"] + sp["n_eval"] == 11
    for u in set(units):
        flags = {bool(is_cal[i]) for i, v in enumerate(units) if v == u}
        assert len(flags) == 1, u
    assert {u for u, c in zip(units, is_cal) if c} == _walk(units, 20261112)


def test_halves_stop_at_first_overflow():
    # Unit sizes chosen so that "stop" and "skip and continue" differ for some seed.
    units = ["big"] * 4 + ["s1", "s2", "s3", "s4", "m"] + ["m"]  # n = 10, floor = 5
    found = False
    for seed in range(200):
        sp = vh.split_halves(units, seed)
        calib = {u for u, c in zip(units, sp["is_calib"]) if c}
        assert calib == _walk(units, seed)
        names = sorted(set(units))
        order = [names[j] for j in np.random.default_rng(seed).permutation(len(names))]
        if order[0] == "s1" and order[1] == "big":
            # s1 (1) then big (4) -> 5 = floor; the walk continues while not exceeding.
            assert "big" in calib
        if order[0] == "big" and order[1] == "m":
            # big (4) then m (2) -> 6 > 5: stop; singletons after m are not added.
            assert calib == {"big"}
            found = True
    assert found


def test_halves_single_images_equal_permutation_prefix():
    imgs = [f"img{i:03d}" for i in range(17)]
    sp = vh.split_halves(imgs, 20261112)
    names = sorted(imgs)
    perm = np.random.default_rng(20261112).permutation(len(names))
    expected = {names[j] for j in perm[: 17 // 2]}
    assert {u for u, c in zip(imgs, sp["is_calib"]) if c} == expected
    assert sp["n_calib"] == 8 and sp["n_eval"] == 9


# --- component bootstrap -----------------------------------------------------


def test_component_bootstrap_keeps_whole_components():
    # Component X: 2 referables missed only by stratum; Y: 2 referables missed by none.
    units = ["X", "X", "Y", "Y"]
    ref = [1, 1, 1, 1]
    ms = [1, 1, 0, 0]
    mx = [0, 0, 0, 0]
    out = vh.stratum_bootstrap(units, ref, ms, mx, n_boot=500, seed=777, return_draws=True)
    rates = set(np.round(out["_draws"][:, 0], 12).tolist())
    assert rates <= {0.0, 0.5, 1.0}
    assert rates == {0.0, 0.5, 1.0}
    assert set(np.round(out["_draws"][:, 2], 12).tolist()) <= {0.0, -0.5, -1.0}
    assert out["n_units"] == 2
    # With single images as units, intermediate rates appear.
    out_i = vh.stratum_bootstrap(["a", "b", "c", "d"], ref, ms, mx, n_boot=500, seed=777, return_draws=True)
    rates_i = set(np.round(out_i["_draws"][:, 0], 12).tolist())
    assert {0.25, 0.75} & rates_i


def test_component_bootstrap_degenerate_and_varying_referables():
    # Every referable missed by stratum only: the difference is -1 in every resample.
    out = vh.stratum_bootstrap(["A", "B", "C"], [1, 1, 1], [1, 1, 1], [0, 0, 0], 200, 777)
    assert out["diff_x_class_minus_stratum"]["lo"] == pytest.approx(-1.0)
    assert out["diff_x_class_minus_stratum"]["hi"] == pytest.approx(-1.0)
    # A component with only non-referables can be drawn alone: the rate is then NaN (n_valid < n_boot).
    out2 = vh.stratum_bootstrap(["A", "B"], [1, 0], [1, 0], [0, 0], 300, 777)
    assert out2["rate_stratum"]["n_valid"] < 300
    assert out2["rate_stratum"]["lo"] == pytest.approx(1.0)


def test_missed_rates_weighted():
    w = np.array([2, 0, 1, 1])
    ref = np.array([1, 1, 1, 0], dtype=float)
    rs, rx = vh.missed_rates(w, ref, np.array([1, 1, 0, 1.0]), np.array([0, 0, 1, 1.0]))
    assert rs == pytest.approx(2 / 3)
    assert rx == pytest.approx(1 / 3)


def test_side_by_side_half_mapping():
    out = vh.side_by_side_half(["calibration", "evaluation", "calibration"], np.array([True, True, True]))
    assert out["n_differ"] == 1
    out2 = vh.side_by_side_half(["A", "B"], np.array([True, False]))
    assert out2["n_differ"] is None
    assert out2["crosstab_file_vs_mine"] == {"A|calib": 1, "B|eval": 1}


# --- end to end ---------------------------------------------------------------


def _write_csv(path: Path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def test_end_to_end_cli(tmp_path):
    rng = np.random.default_rng(11)
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    header = (["image", "label", "eyeq", "predicted_stratum", "cluster", "p_temperature", "p_raw"]
              + [f"logit_member{m}" for m in range(5)] + ["total", "aleatoric", "epistemic"])
    for part, n in (("calib_T", 120), ("calib_C", 150)):
        rows = []
        for i in range(n):
            y = int(rng.random() < 0.4)
            lg = (2 * y - 1) * 1.5 + rng.normal(0, 1.2, 5)
            g = ["Good", "Usable", "Reject"][i % 3]
            rows.append([f"{part}_{i}", y, g, g, f"p{i // 2}", 0.5, 0.5, *lg.tolist(), 0, 0, 0])
        _write_csv(calib_dir / f"c__{part}.csv", header, rows)

    n = 90
    a_header = (["image", "diagnosis", "label", "status", "cluster", "predicted_stratum", "p_temperature", "half"]
                + [f"logit_member{m}" for m in range(5)] + ["set_lac_mondrian_pred", "set_lac_mondrian_pred_x_class"])
    rows, comp_rows = [], []
    for i in range(n):
        d = int(rng.integers(0, 5))
        y = int(d >= 2)
        lg = (2 * y - 1) * 1.0 + rng.normal(0, 1.5, 5)
        g = ["Good", "Usable", "Reject", "Reject"][i % 4]
        rows.append([f"apt{i:03d}", d, y, "ok", f"k{i}", g, 0.5, "calibration" if i % 2 else "evaluation",
                     *lg.tolist(), "01", "1"])
        comp_rows.append([f"apt{i:03d}", f"comp{i // 3:02d}"])
    rows[0][2] = 1 - rows[0][2]  # one label inconsistent with diagnosis
    rows[1][-1] = "maybe"  # one unparsable set cell
    rows[2][-2] = ""  # one empty set cell
    bad = list(rows[3])
    bad[0] = "apt_nologits"
    bad[8] = ""
    rows.append(bad)  # excluded row (no logits), not in components
    a_path = tmp_path / "c__aptos2019.csv"
    _write_csv(a_path, a_header, rows)
    c_path = tmp_path / "aptos_components.csv"
    _write_csv(c_path, ["image", "component"], comp_rows)

    out = tmp_path / "out" / "h4.json"
    rc = vh.main(["--aptos", str(a_path), "--calib-dir", str(calib_dir), "--components", str(c_path),
                  "--output", str(out), "--n-boot", "100"])
    assert rc == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert set(res) == {"meta", "input_checks", "temperature", "calib_C_thresholds", "side_by_side",
                        "h4_criterion", "analyses"}
    ic = res["input_checks"]
    assert ic["aptos"]["n_rows"] == 91 and ic["aptos"]["n_used"] == 90
    assert ic["aptos"]["n_excluded_unparsable_logits"] == 1
    assert ic["label_vs_diagnosis"]["n_mismatch"] == 1
    assert ic["components"]["covers_exactly"] is True
    assert ic["components"]["n_components"] == 30
    sb = res["side_by_side"]["sets_main_analysis"]
    assert sb["mondrian_pred_x_class"]["parse_kinds"] == {"ok": 89, "unparsable": 1}
    assert sb["mondrian_pred"]["parse_kinds"] == {"ok": 89, "empty": 1}
    assert sb["mondrian_pred"]["raw_value_counts"] == {"01": 89, "": 1}
    for unit in ("component", "image"):
        a = res["analyses"][unit]
        rej = a["main_calib_C"]["strata"]["Reject"]
        assert rej["n_images"] == 44
        assert rej["n_units"] == (len({i // 3 for i in range(n) if i % 4 >= 2}) if unit == "component" else 44)
        assert rej["bootstrap"]["n_units"] == rej["n_units"]
        sp = a["local_recalibration"]["split"]
        assert sp["n_calib"] <= 45 and sp["n_calib"] + sp["n_eval"] == 90
        assert sp["n_units_shared_between_halves"] == 0
        assert set(a["local_recalibration"]["thresholds"]) == {"mondrian_pred", "mondrian_pred_x_class"}
        assert "Reject|1" in a["local_recalibration"]["thresholds"]["mondrian_pred_x_class"]["n_calib"]
        assert sp["side_by_side_half"]["n_differ"] is not None
    # Point estimates do not depend on the unit; the image split takes exactly floor(n/2).
    m_c = res["analyses"]["component"]["main_calib_C"]["strata"]["Reject"]
    m_i = res["analyses"]["image"]["main_calib_C"]["strata"]["Reject"]
    assert m_c["n_missed"] == m_i["n_missed"]
    assert res["analyses"]["image"]["local_recalibration"]["split"]["n_calib"] == 45
    assert res["h4_criterion"]["n_referable"] == m_c["n_referable"]
    assert res["calib_C_thresholds"]["mondrian_pred"]["n_calib"]["Reject"] == 50
