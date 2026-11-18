"""Known-answer tests for the independent phase-4 verification script."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_phase4.py"
_spec = importlib.util.spec_from_file_location("verify_phase4", _SCRIPT)
vp = importlib.util.module_from_spec(_spec)
sys.modules["verify_phase4"] = vp
_spec.loader.exec_module(vp)


# --- ranks, AUC, Spearman ---------------------------------------------------


def test_rank_average_ties():
    r = vp.rank_average([3.0, 1.0, 3.0, 2.0, 3.0])
    assert r.tolist() == [4.0, 1.0, 4.0, 2.0, 4.0]


def test_auc_hand_example_with_ties():
    # Positives 0.4 and 0.8; negatives 0.1 and 0.4.
    # Pairs: (0.4 vs 0.1)=1, (0.4 vs 0.4)=0.5, (0.8 vs 0.1)=1, (0.8 vs 0.4)=1 -> 3.5/4.
    assert vp.auc([0.1, 0.4, 0.4, 0.8], [0, 0, 1, 1]) == pytest.approx(0.875)
    assert vp.auc([0.5, 0.5, 0.5], [0, 1, 1]) == pytest.approx(0.5)
    assert vp.auc([0.9, 0.1], [0, 1]) == pytest.approx(0.0)
    assert math.isnan(vp.auc([0.1, 0.2], [1, 1]))


def test_auc_matches_brute_force():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 60).astype(float)
    y = rng.integers(0, 2, 60)
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert vp.auc(s, y) == pytest.approx(brute)


def test_spearman_hand_examples():
    # No ties: rho = 1 - 6 sum d^2 / (n (n^2 - 1)); d = (-1, 1, -1, 1, 0) -> 0.8.
    assert vp.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)
    # With ties: Pearson on hand-computed average ranks.
    x = [10, 20, 30, 40, 50]
    y = [5, 6, 7, 8, 7]  # ranks 1, 2, 3.5, 5, 3.5
    expected = np.corrcoef([1, 2, 3, 4, 5], [1, 2, 3.5, 5, 3.5])[0, 1]
    assert vp.spearman(x, y) == pytest.approx(expected)
    assert math.isnan(vp.spearman([1, 2, 3], [1, 1, 1]))


def test_quantile_type7():
    v = [1.0, 2.0, 3.0, 4.0, float("nan")]
    assert vp.quantile(v, 0.5) == pytest.approx(2.5)
    assert vp.quantile(v, 0.0) == 1.0
    assert vp.quantile(v, 1.0) == 4.0
    assert vp.quantile(np.arange(101.0), 0.025) == pytest.approx(2.5)


# --- uncertainty and temperature ----------------------------------------------


def test_uncertainty_decomposition():
    logits = np.array([[0.0, 0.0], [5.0, -5.0]])
    u = vp.uncertainty(logits, 1.0)
    assert u["total"][0] == pytest.approx(math.log(2))
    assert u["epistemic"][0] == pytest.approx(0.0, abs=1e-12)
    q = 1 / (1 + math.exp(-5))
    h = -(q * math.log(q) + (1 - q) * math.log(1 - q))
    assert u["total"][1] == pytest.approx(math.log(2))
    assert u["aleatoric"][1] == pytest.approx(h)
    assert u["epistemic"][1] == pytest.approx(math.log(2) - h)


def test_temperature_recovers_known_T():
    rng = np.random.default_rng(1)
    n, T_true = 40000, 2.5
    z = rng.normal(0, 2.0, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    logits = np.repeat((T_true * z)[:, None], 5, axis=1)  # identical members
    fit = vp.fit_temperature(logits, y)
    assert fit["T"] == pytest.approx(T_true, rel=0.05)
    assert not fit["at_boundary"]
    # The refined point is at least as good as a fine grid.
    grid = np.exp(np.linspace(np.log(fit["T"] * 0.9), np.log(fit["T"] * 1.1), 201))
    best = min(vp.binary_nll(vp.ensemble_prob(logits, t), y) for t in grid)
    assert fit["nll"] <= best + 1e-10


# --- conformal --------------------------------------------------------------


def test_lac_rank_and_threshold():
    assert vp.lac_rank(9, 0.1) == 9  # (10)(0.9) = 9 exactly
    assert vp.lac_rank(10, 0.1) == 10  # ceil(9.9)
    assert vp.lac_rank(19, 0.1) == 18  # (20)(0.9) = 18 exactly
    assert vp.lac_rank(8, 0.1) == 9  # ceil(8.1) = 9 > 8
    scores = np.array([0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.4, 0.6, 0.8])
    assert vp.lac_threshold(scores, 0.1) == pytest.approx(0.9)
    assert vp.lac_threshold(scores[:8], 0.1) == math.inf
    assert vp.lac_threshold(np.array([]), 0.1) == math.inf
    s19 = np.arange(1, 20) / 100.0
    assert vp.lac_threshold(s19, 0.1) == pytest.approx(0.18)


def test_set_membership():
    # Exactly representable values, so that the boundary case s == threshold is tested.
    cal = {"method": "marginal", "thresholds": {"all": 0.25}, "n_calib": {"all": 1}}
    in0, in1 = vp.predict_sets(cal, np.array([0.75, 0.125, 0.5]), ["Good"] * 3, ["Good"] * 3)
    # p=0.75: s1=0.25 in (<=), s0=0.75 out; p=0.125: s0=0.125 in, s1 out; p=0.5: neither.
    assert in1.tolist() == [True, False, False]
    assert in0.tolist() == [False, True, False]


def test_per_cell_thresholds():
    # 9 Reject images with label 1 (scores 1-p), 9 with label 0 (scores p); Good tiny.
    p1 = np.linspace(0.1, 0.9, 9)  # label 1 -> scores 0.9 .. 0.1
    p0 = np.linspace(0.05, 0.45, 9)  # label 0 -> scores 0.05 .. 0.45
    p = np.concatenate([p1, p0, [0.6]])
    y = np.array([1] * 9 + [0] * 9 + [1])
    eyeq = ["Reject"] * 18 + ["Good"]
    pred = ["Reject"] * 18 + ["Good"]
    cal = vp.calibrate_conformal("mondrian_eyeq_x_class", p, y, eyeq, pred, 0.1)
    assert cal["thresholds"]["Reject|1"] == pytest.approx(0.9)
    assert cal["thresholds"]["Reject|0"] == pytest.approx(0.45)
    assert cal["thresholds"]["Good|1"] == math.inf  # n=1 -> k=2 > 1
    assert cal["thresholds"]["Usable|0"] == math.inf  # empty cell
    assert cal["n_calib"]["Reject|1"] == 9
    # Test image in Reject with p=0.5: s0=0.5 > 0.45 -> 0 out; s1=0.5 <= 0.9 -> 1 in.
    in0, in1 = vp.predict_sets(cal, np.array([0.5]), ["Reject"], ["Reject"])
    assert (bool(in0[0]), bool(in1[0])) == (False, True)
    # Images without EyeQ get the full set.
    in0, in1 = vp.predict_sets(cal, np.array([0.5]), [""], ["Reject"])
    assert (bool(in0[0]), bool(in1[0])) == (True, True)

    marg = vp.calibrate_conformal("mondrian_eyeq", p, y, eyeq, pred, 0.1)
    assert marg["n_calib"] == {"Good": 1, "Usable": 0, "Reject": 18}


def test_missed_referable_rate_and_summary():
    in0 = np.array([True, True, False, True, True, False])
    in1 = np.array([False, True, True, False, False, True])
    y = np.array([1, 1, 1, 0, 1, 0])
    eyeq = np.array(["Reject", "Reject", "Reject", "Reject", "Good", "Good"], dtype=object)
    s = vp.conformal_summary(in0, in1, y, vp.stratum_masks(eyeq))
    # Reject positives: {0}, {0,1}, {1} -> 1 missed of 3.
    assert s["missed_referable_rate"]["Reject"] == pytest.approx(1 / 3)
    assert s["missed_referable_rate"]["Good"] == pytest.approx(1.0)
    assert s["missed_referable_rate"]["all"] == pytest.approx(2 / 4)
    # Coverage in Reject: covered = [F, T, T, T] -> 0.75.
    assert s["coverage"]["Reject"] == pytest.approx(0.75)
    assert s["coverage_by_class_reject"] == {"0": 1.0, "1": pytest.approx(2 / 3)}
    assert s["mean_set_size_reject"] == pytest.approx((1 + 2 + 1 + 1) / 4)
    assert math.isnan(s["coverage"]["Usable"])


# --- bootstrap --------------------------------------------------------------


def test_bootstrap_keeps_whole_clusters():
    clusters = ["p1", "p1", "p2", "p3", "p3", "p3", "p4"]
    codes, names = vp.encode_clusters(clusters)
    assert names == ["p1", "p2", "p3", "p4"]
    rng = np.random.default_rng(777)
    for _ in range(200):
        w, counts = vp.resample_weights(rng, codes, len(names))
        assert counts.sum() == len(names)
        for k in range(len(names)):
            assert np.all(w[codes == k] == counts[k])
        idx = vp.expand(np.arange(len(clusters)), w)
        assert len(idx) == int(w.sum())
        # A cluster drawn twice contributes all its images twice.
        for k in range(len(names)):
            n_imgs = int((codes == k).sum())
            assert int(np.isin(idx, np.flatnonzero(codes == k)).sum()) == n_imgs * counts[k]


def test_bootstrap_is_reproducible():
    codes, names = vp.encode_clusters([str(i // 2) for i in range(20)])
    a = vp.resample_weights(np.random.default_rng(777), codes, len(names))[0]
    b = vp.resample_weights(np.random.default_rng(777), codes, len(names))[0]
    assert np.array_equal(a, b)


# --- end to end ---------------------------------------------------------------


def _write_csv(path: Path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _make_dataset(tmp_path: Path, corrupt_label: bool = False):
    rng = np.random.default_rng(3)
    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    header = (
        ["image", "label", "eyeq", "predicted_stratum", "cluster", "p_temperature", "p_raw"]
        + [f"logit_member{m}" for m in range(5)]
        + ["total", "aleatoric", "epistemic", "ignored_extra"]
    )
    manifest_rows = []
    parts = {"calib_T": 60, "calib_C": 60, "test": 80}
    data = {}
    for part, n in parts.items():
        imgs = []
        for i in range(n):
            patient = f"{part}_{i // 2}"
            name = f"{patient}_{'left' if i % 2 == 0 else 'right'}"
            y = int(rng.random() < 0.4)
            eyeq = ["Good", "Usable", "Reject", ""][i % 4] if part == "test" else ["Good", "Usable", "Reject"][i % 3]
            imgs.append((name, y, eyeq, patient))
            manifest_rows.append([name, 2 * y, "train", patient, "left", y, eyeq, "", "", part])
        data[part] = imgs
    good_test = [t for t in data["test"] if t[2] == "Good"]
    T_true = 1.7
    for r_i, r in enumerate(("a", "b", "c")):
        def rows_for(imgs, shift=0.0, level=0):
            rows = []
            for name, y, eyeq, cl in imgs:
                base = (2 * y - 1) * 1.5 + rng.normal(0, 1.0) - shift
                lg = base + rng.normal(0, 0.3 + 0.4 * level, 5)
                p_t = float(np.mean(1 / (1 + np.exp(-lg / T_true))))
                pred = eyeq or "Good"
                rows.append([name, y, eyeq, pred, cl, p_t, 0.5, *lg.tolist(), 0, 0, 0, "x"])
            return rows

        for part, imgs in data.items():
            rows = rows_for(imgs, shift=0.1 * r_i)
            if corrupt_label and r == "a" and part == "test":
                rows[0][1] = 1 - rows[0][1]
            _write_csv(pred_dir / f"{r}__{part}.csv", header, rows)
        for lvl_i, lvl in enumerate(("none", "mild", "moderate", "severe")):
            rows = rows_for(good_test, level=lvl_i)
            if r == "b":
                rows = rows[::-1]  # different order: must be re-aligned by image name
            _write_csv(pred_dir / f"{r}__test_good_at_{lvl}.csv", header, rows)
    manifest = tmp_path / "manifest.csv"
    _write_csv(
        manifest,
        ["image", "dr_grade", "kaggle_split", "patient", "eye", "referable", "quality",
         "eyeq_dr_grade", "eyeq_split", "partition"],
        manifest_rows,
    )
    return pred_dir, manifest


def test_end_to_end_cli(tmp_path):
    pred_dir, manifest = _make_dataset(tmp_path, corrupt_label=True)
    out = tmp_path / "out" / "verify.json"
    rc = vp.main(["--predictions", str(pred_dir), "--manifest", str(manifest),
                  "--output", str(out), "--n-boot", "50", "--seed", "777"])
    assert rc == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert set(res) == {"meta", "manifest_checks", "consistency", "regimes", "h1", "bootstrap",
                        "holm_h2_c", "messidor2"}
    assert res["messidor2"]["skipped"] is True
    holm = res["holm_h2_c"]
    assert holm["m"] == 3
    assert sorted(c["rank"] for c in holm["contrasts"].values()) == [1, 2, 3]

    mc = res["manifest_checks"]
    assert mc["a"]["test"]["n_label_mismatch"] == 1
    assert mc["b"]["test"]["n_label_mismatch"] == 0
    for r in ("a", "b", "c"):
        for t in ("calib_T", "calib_C", "test"):
            assert mc[r][t]["n_eyeq_mismatch"] == 0
            assert mc[r][t]["n_partition_mismatch"] == 0
            assert mc[r][t]["n_not_in_manifest"] == 0
        assert mc[r]["test_good_at_mild"]["n_quality_not_good"] == 0
    assert res["consistency"]["synthetic"]["b"]["test_good_at_none"]["same_order"] is False
    assert res["consistency"]["synthetic"]["b"]["test_good_at_none"]["same_image_set"] is True
    assert res["consistency"]["test_alignment_vs_a"]["b"]["n_label_diff"] == 1

    for r in ("a", "b", "c"):
        reg = res["regimes"][r]
        assert set(reg) == {"temperature", "uncertainty_check", "auc", "conformal", "h2"}
        assert reg["temperature"]["T"] > 0
        assert set(reg["auc"]) == {"all", "with_eyeq", "Good", "Usable", "Reject", "low"}
        assert reg["auc"]["all"]["n"] == 80
        assert reg["auc"]["with_eyeq"]["n"] == 60
        assert set(reg["conformal"]) == {"marginal", "mondrian_eyeq", "mondrian_pred", "mondrian_eyeq_x_class"}
        assert reg["conformal"]["marginal"]["n_calib"]["all"] == 60
        assert reg["conformal"]["mondrian_eyeq"]["n_calib"]["Reject"] == 20
        assert reg["h2"]["n_synthetic_pairs"] == 4 * 20
        assert reg["h2"]["n_with_eyeq"] == 60

    # Point estimates in the bootstrap block agree with the direct computation.
    iv = res["bootstrap"]["intervals"]
    assert iv["auc/c/low"]["estimate"] == pytest.approx(res["regimes"]["c"]["auc"]["low"]["auc"])
    assert iv["h1/b_minus_a/Good"]["estimate"] == pytest.approx(res["h1"]["b_minus_a"]["Good"])
    assert iv["coverage_reject/a/marginal"]["estimate"] == pytest.approx(
        res["regimes"]["a"]["conformal"]["marginal"]["coverage"]["Reject"])
    assert iv["h2/c/rho_synthetic_epistemic_level"]["estimate"] == pytest.approx(
        res["regimes"]["c"]["h2"]["rho_synthetic_epistemic_level"])
    for k, v in iv.items():
        if v["lo"] is not None:
            assert v["lo"] <= v["hi"], k
    assert res["bootstrap"]["n_clusters"] == 40

    # Temperature matches a direct fit of the same calib_T file.
    t = vp.Table.read(pred_dir / "a__calib_T.csv")
    assert res["regimes"]["a"]["temperature"]["T"] == pytest.approx(vp.fit_temperature(t.logits, t.label)["T"])


def test_end_to_end_reproducible(tmp_path):
    pred_dir, manifest = _make_dataset(tmp_path)
    outs = []
    for i in range(2):
        out = tmp_path / f"o{i}.json"
        vp.main(["--predictions", str(pred_dir), "--manifest", str(manifest),
                 "--output", str(out), "--n-boot", "20"])
        outs.append(json.loads(out.read_text(encoding="utf-8"))["bootstrap"])
    assert outs[0] == outs[1]


# --- Holm on confidence levels ---------------------------------------------


def test_bootstrap_p():
    assert vp.bootstrap_p([-1.0, 0.0, 1.0, 2.0]) == pytest.approx(1.0)  # 2 * 0.5
    assert vp.bootstrap_p([-1.0, 1.0, 2.0, 3.0]) == pytest.approx(0.5)  # 2 * 0.25
    assert vp.bootstrap_p([0.0, 1.0, 2.0, 3.0, 4.0]) == pytest.approx(0.4)  # 0 counts as failing
    assert vp.bootstrap_p([1.0, 2.0, float("nan")]) == 0.0
    assert vp.bootstrap_p([-1.0, -2.0, float("nan")]) == 1.0
    assert math.isnan(vp.bootstrap_p([float("nan")]))


def _draws(n_neg: int, n: int = 1000):
    """n values: n_neg of them -1, the rest spread over [1, 2]."""
    return np.concatenate([np.full(n_neg, -1.0), np.linspace(1.0, 2.0, n - n_neg)])


def test_holm_order_levels_and_acceptance():
    # p: A = 2 * 30/1000 = 0.06, B = 0, C = 2 * 10/1000 = 0.02 -> order B, C, A.
    d = {"A": _draws(30), "B": _draws(0), "C": _draws(10)}
    h = vp.holm_lower_limit(d, ["A", "B", "C"], alpha=0.05)
    assert h["order_by_p"] == ["B", "C", "A"]
    c = h["contrasts"]
    assert c["B"]["bootstrap_p"] == 0.0
    assert c["C"]["bootstrap_p"] == pytest.approx(0.02)
    assert c["A"]["bootstrap_p"] == pytest.approx(0.06)
    assert c["B"]["adjusted_level"] == pytest.approx(1 - 0.05 / 3)
    assert c["C"]["adjusted_level"] == pytest.approx(0.975)
    assert c["A"]["adjusted_level"] == pytest.approx(0.95)
    assert c["B"]["lo"] == pytest.approx(vp.quantile(d["B"], 0.05 / 3 / 2))
    assert c["C"]["lo"] == pytest.approx(vp.quantile(d["C"], 0.0125))
    assert c["A"]["hi"] == pytest.approx(vp.quantile(d["A"], 0.975))
    # B met; C: 0.0125 quantile at index 12.49 > 9 -> positive, met;
    # A: 0.025 quantile at index 24.975 < 29 -> -1, fails.
    assert [c[k]["met"] for k in ("B", "C", "A")] == [True, True, False]
    assert [c[k]["accepted"] for k in ("B", "C", "A")] == [True, True, False]
    assert [c[k]["rank"] for k in ("B", "C", "A")] == [1, 2, 3]


def test_holm_first_in_order_fails_stops_everything():
    # p: A = 0.02, B = 0.03, C = 0.04 -> order A, B, C.
    # A: q = 0.05/3/2 = 0.00833 -> index 8.3 within the 10 negatives -> fails.
    # B: q = 0.0125 -> index 12.49 within the 15 negatives -> fails.
    # C: q = 0.025 -> index 24.975 beyond the 20 negatives -> met, but not accepted.
    d = {"A": _draws(10), "B": _draws(15), "C": _draws(20)}
    h = vp.holm_lower_limit(d, ["A", "B", "C"], alpha=0.05)
    c = h["contrasts"]
    assert h["order_by_p"] == ["A", "B", "C"]
    assert [c[k]["met"] for k in ("A", "B", "C")] == [False, False, True]
    assert [c[k]["accepted"] for k in ("A", "B", "C")] == [False, False, False]


def test_holm_ties_keep_given_order():
    d = {"X": _draws(0), "Y": _draws(0), "Z": _draws(0)}
    h = vp.holm_lower_limit(d, ["Z", "X", "Y"], alpha=0.05)
    assert h["order_by_p"] == ["Z", "X", "Y"]
    assert all(v["accepted"] for v in h["contrasts"].values())


# --- Messidor-2 -------------------------------------------------------------


def _grades_file(path: Path, gradable: dict, ungradable):
    rows = [[f"{s}.png", g, 0, 1] for s, g in gradable.items()]
    rows += [[f"{s}.jpg", "", "", 0] for s in ungradable]
    _write_csv(path, ["image_id", "adjudicated_dr_grade", "adjudicated_dme", "adjudicated_gradable"], rows)


def _messidor_table(names, labels):
    n = len(names)
    return vp.Table(names, labels, [""] * n, ["Good"] * n, names, np.zeros((n, 5)), {})


def test_image_stem():
    assert vp.image_stem("20051020_43808_0100_PP.png") == "20051020_43808_0100_PP"
    assert vp.image_stem("IM000001.JPG") == "IM000001"
    assert vp.image_stem("dir/x.y.tif") == "x.y"
    assert vp.image_stem("noext") == "noext"


def test_messidor_label_checks(tmp_path):
    gradable = {"m1": 0, "m2": 1, "m3": 2, "m4": 3, "m5": 4, "m6": 2}
    ungradable = ["u1", "u2", "u3", "u4"]
    gpath = tmp_path / "grades.csv"
    _grades_file(gpath, gradable, ungradable)
    grades = vp.read_messidor_grades(gpath)

    ok = vp.check_messidor_labels(_messidor_table(list(gradable), [0, 0, 1, 1, 1, 1]), grades)
    assert ok["set_equals_gradable"] is True
    assert ok["n_not_gradable"] == 4 and ok["n_not_gradable_ok"] is True
    assert ok["n_label_mismatch"] == 0
    assert ok["n_gradable_missing_from_predictions"] == 0
    assert ok["n_not_gradable_in_predictions"] == 0

    # m6 missing, u1 (ungradable) present, m2 with a wrong label, x9 unknown.
    bad = vp.check_messidor_labels(
        _messidor_table(["m1", "m2", "m3", "m4", "m5", "u1", "x9"], [0, 1, 1, 1, 1, 0, 0]), grades)
    assert bad["set_equals_gradable"] is False
    assert bad["n_gradable_missing_from_predictions"] == 1
    assert bad["examples"]["missing"] == ["m6"]
    assert bad["n_not_gradable_in_predictions"] == 1
    assert bad["n_predictions_not_in_grades"] == 1
    assert bad["n_label_mismatch"] == 1
    assert bad["examples"]["label"] == ["m2"]

    # Five ungradable images instead of four.
    _grades_file(gpath, gradable, ungradable + ["u5"])
    five = vp.check_messidor_labels(_messidor_table(list(gradable), [0, 0, 1, 1, 1, 1]),
                                    vp.read_messidor_grades(gpath))
    assert five["n_not_gradable"] == 5 and five["n_not_gradable_ok"] is False


def test_overall_set_summary():
    in0 = np.array([True, True, False, True])
    in1 = np.array([False, True, True, False])
    y = np.array([1, 1, 1, 0])
    s = vp.overall_set_summary(in0, in1, y)
    assert s["coverage"] == pytest.approx(0.75)
    assert s["coverage_by_class"] == {"0": 1.0, "1": pytest.approx(2 / 3)}
    assert s["mean_set_size"] == pytest.approx(5 / 4)
    assert s["missed_referable_rate"] == pytest.approx(1 / 3)


def _add_messidor(tmp_path: Path, pred_dir: Path, n: int = 30):
    rng = np.random.default_rng(5)
    header = (
        ["image", "label", "eyeq", "predicted_stratum", "cluster", "p_temperature", "p_raw"]
        + [f"logit_member{m}" for m in range(5)]
        + ["total", "aleatoric", "epistemic"]
    )
    grades = {f"mes{i:03d}": int(rng.integers(0, 5)) for i in range(n)}
    for r in ("a", "b", "c"):
        rows = []
        for i, (name, g) in enumerate(grades.items()):
            y = int(g >= 2)
            lg = (2 * y - 1) * 1.2 + rng.normal(0, 1.0, 5)
            rows.append([name, y, "", ["Good", "Usable", "Reject"][i % 3], f"pat{i // 2}",
                         0.5, 0.5, *lg.tolist(), 0, 0, 0])
        _write_csv(pred_dir / f"{r}__messidor2.csv", header, rows)
    gpath = tmp_path / "messidor_grades.csv"
    _grades_file(gpath, grades, ["ung1", "ung2", "ung3", "ung4"])
    return gpath


def test_end_to_end_cli_messidor(tmp_path):
    pred_dir, manifest = _make_dataset(tmp_path)
    gpath = _add_messidor(tmp_path, pred_dir)
    out_m = tmp_path / "with.json"
    out_0 = tmp_path / "without.json"
    base = ["--predictions", str(pred_dir), "--manifest", str(manifest), "--n-boot", "40"]
    assert vp.main(base + ["--output", str(out_m), "--messidor-grades", str(gpath)]) == 0
    assert vp.main(base + ["--output", str(out_0)]) == 0
    res = json.loads(out_m.read_text(encoding="utf-8"))
    res0 = json.loads(out_0.read_text(encoding="utf-8"))

    m = res["messidor2"]
    assert m["skipped"] is False
    for r in ("a", "b", "c"):
        lc = m["label_checks"][r]
        assert lc["set_equals_gradable"] is True
        assert lc["n_not_gradable_ok"] is True
        assert lc["n_label_mismatch"] == 0
        reg = m["regimes"][r]
        assert reg["temperature_T"] == pytest.approx(res["regimes"][r]["temperature"]["T"])
        assert set(reg["conformal"]) == {"marginal", "mondrian_pred"}
        assert reg["auc"]["n"] == 30
        assert set(reg["intervals"]) == {f"messidor2/auc/{r}", f"messidor2/coverage/{r}/marginal",
                                         f"messidor2/coverage/{r}/mondrian_pred"}
        iv = res["bootstrap"]["intervals"]
        assert iv[f"messidor2/auc/{r}"]["estimate"] == pytest.approx(reg["auc"]["auc"])
        assert iv[f"messidor2/coverage/{r}/mondrian_pred"]["estimate"] == pytest.approx(
            reg["conformal"]["mondrian_pred"]["coverage"])
    iv = res["bootstrap"]["intervals"]
    assert iv["messidor2/auc_diff/c_minus_b"]["estimate"] == pytest.approx(
        m["regimes"]["c"]["auc"]["auc"] - m["regimes"]["b"]["auc"]["auc"])
    assert m["bootstrap"]["n_clusters"] == 15

    # Messidor-2 thresholds are the calib_C ones: recompute membership for regime a, marginal.
    thr = res["regimes"]["a"]["conformal"]["marginal"]["thresholds"]["all"]
    t = vp.Table.read(pred_dir / "a__messidor2.csv")
    p = vp.ensemble_prob(t.logits, res["regimes"]["a"]["temperature"]["T"])
    cal = {"method": "marginal", "thresholds": {"all": math.inf if thr == "inf" else thr}}
    in0, in1 = vp.predict_sets(cal, p, t.eyeq, t.pred)
    expected = vp.overall_set_summary(in0, in1, t.label)["coverage"]
    assert m["regimes"]["a"]["conformal"]["marginal"]["coverage"] == pytest.approx(expected)

    # Everything else is unchanged by the Messidor-2 part.
    assert res0["messidor2"]["skipped"] is True
    for k in ("regimes", "h1", "holm_h2_c", "manifest_checks", "consistency"):
        assert res[k] == res0[k], k
    test_iv = {k: v for k, v in res["bootstrap"]["intervals"].items() if not k.startswith("messidor2/")}
    assert test_iv == res0["bootstrap"]["intervals"]


def test_messidor_skipped_when_files_missing(tmp_path):
    pred_dir, manifest = _make_dataset(tmp_path)
    gpath = tmp_path / "g.csv"
    _grades_file(gpath, {"m1": 0}, ["u1", "u2", "u3", "u4"])
    out = tmp_path / "o.json"
    vp.main(["--predictions", str(pred_dir), "--manifest", str(manifest), "--output", str(out),
             "--n-boot", "5", "--messidor-grades", str(gpath)])
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["messidor2"]["skipped"] is True
    assert "missing" in res["messidor2"]["note"]
