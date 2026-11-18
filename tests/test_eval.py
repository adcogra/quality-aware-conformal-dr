"""Evaluation code against synthetic data with known answers."""

import numpy as np
import pytest

from retdx.eval.bootstrap import bootstrap, holm
from retdx.eval.calibration import binary_nll, ensemble_probability, fit_temperature, sigmoid
from retdx.eval.conformal import calibrate, coverage_report, predict_sets
from retdx.eval.metrics import aurc, brier, evaluate
from retdx.eval.uncertainty import decompose


def calibrated_data(n, rng, scale=2.0):
    """Labels drawn from the predicted probability: a perfectly calibrated model."""
    logits = rng.normal(0, scale, n)
    p = sigmoid(logits)
    return p, (rng.random(n) < p).astype(int), logits


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_marginal_coverage_is_close_to_target_with_exchangeable_data(method):
    rng = np.random.default_rng(0)
    coverages = []
    for repeat in range(40):
        p, y, _ = calibrated_data(3000, rng)
        thresholds = calibrate(method, p[:1000], y[:1000], alpha=0.10, seed=repeat)
        sets = predict_sets(method, p[1000:], thresholds, seed=repeat + 100)
        coverages.append(coverage_report(sets, y[1000:])["all"]["coverage"])
    assert np.mean(coverages) == pytest.approx(0.90, abs=0.01)
    assert np.mean(coverages) >= 0.895  # finite-sample guarantee: at least 1 - alpha on average


def test_mondrian_recovers_coverage_in_each_group():
    """Marginal conformal under-covers the hard group; Mondrian covers both."""
    rng = np.random.default_rng(1)
    n = 6000
    groups = np.where(rng.random(n) < 0.3, "Reject", "Good")
    logits = rng.normal(0, 3, n)
    p = sigmoid(logits)
    # Calibrated on Good; on Reject the model is just as confident but labels are near random.
    truth = np.where(groups == "Reject", sigmoid(logits * 0.15), p)
    y = (rng.random(n) < truth).astype(int)
    calib, evals = slice(0, 3000), slice(3000, n)
    marginal = predict_sets("lac", p[evals], calibrate("lac", p[calib], y[calib], 0.10))
    mondrian = predict_sets("lac", p[evals], calibrate("lac", p[calib], y[calib], 0.10, groups[calib]), groups[evals])
    m_report = coverage_report(marginal, y[evals], groups[evals])
    w_report = coverage_report(mondrian, y[evals], groups[evals])
    for g in ("Good", "Reject"):
        assert w_report[f"group_{g}"]["coverage"] >= 0.88
    assert min(m_report["group_Good"]["coverage"], m_report["group_Reject"]["coverage"]) < 0.88


def test_temperature_scaling_recovers_a_known_temperature():
    rng = np.random.default_rng(2)
    _, y, logits = calibrated_data(20000, rng)
    members = np.stack([logits * 2.0, logits * 2.0])  # overconfident by a factor 2
    assert fit_temperature(members, y) == pytest.approx(2.0, rel=0.05)
    assert binary_nll(y, ensemble_probability(members, 2.0)) < binary_nll(y, ensemble_probability(members, 1.0))


def test_uncertainty_decomposition():
    agree = decompose(np.array([[0.7, 0.2], [0.7, 0.2], [0.7, 0.2]]))
    assert np.allclose(agree["epistemic"], 0)
    disagree = decompose(np.array([[0.99, 0.5], [0.01, 0.5]]))
    assert disagree["epistemic"][0] > 0.5 and disagree["epistemic"][1] == pytest.approx(0)
    assert np.allclose(disagree["total"], disagree["aleatoric"] + disagree["epistemic"])


def test_cluster_bootstrap_interval_covers_the_mean_and_resamples_clusters():
    rng = np.random.default_rng(3)
    patients = np.repeat(np.arange(500), 2)
    values = np.repeat(rng.normal(1.0, 1.0, 500), 2)  # two identical eyes per patient
    ci = bootstrap(lambda index: values[index].mean(), patients, n_boot=500, seed=0)
    assert ci["low"] < 1.0 < ci["high"] or ci["low"] < values.mean() < ci["high"]
    width_cluster = ci["high"] - ci["low"]
    ci_naive = bootstrap(lambda index: values[index].mean(), np.arange(1000), n_boot=500, seed=0)
    # Treating correlated eyes as independent understates the uncertainty.
    assert width_cluster > 1.2 * (ci_naive["high"] - ci_naive["low"])


def test_bootstrap_with_calibration_resampling_runs():
    rng = np.random.default_rng(4)
    p, y, _ = calibrated_data(2000, rng)
    calib_idx, eval_idx = np.arange(1000), np.arange(1000, 2000)

    def coverage(index, calibration_index):
        t = calibrate("lac", p[calib_idx][calibration_index], y[calib_idx][calibration_index], 0.10)
        sets = predict_sets("lac", p[eval_idx][index], t)
        return coverage_report(sets, y[eval_idx][index])["all"]["coverage"]

    ci = bootstrap(coverage, np.arange(1000), n_boot=200, seed=1, calibration_clusters=np.arange(1000))
    assert ci["low"] < 0.90 < ci["high"]


def test_holm_intervals_orders_adjusts_and_stops_at_the_first_failure():
    from retdx.eval.bootstrap import holm_intervals

    rng = np.random.default_rng(5)
    samples = {"clear": rng.normal(0.05, 0.01, 4000),      # far above 0
               "borderline": rng.normal(0.021, 0.01, 8000),  # 95% interval above 0, Holm-adjusted 97.5% not
               "null": rng.normal(0.0, 0.01, 4000)}
    out = {row["contrast"]: row for row in holm_intervals(samples, {k: ("lower_gt", 0.0) for k in samples})}
    assert [out[k]["rank"] for k in ("clear", "borderline", "null")] == [1, 2, 3]
    assert out["clear"]["adjusted_level"] == pytest.approx(1 - 0.05 / 3)
    assert out["borderline"]["adjusted_level"] == pytest.approx(1 - 0.05 / 2)
    assert out["clear"]["accepted"]
    assert out["borderline"]["low_95"] > 0 and not out["borderline"]["accepted"]  # unadjusted it would pass
    assert out["null"]["accepted"] is False
    # Upper-bound criteria work the same way.
    upper = holm_intervals({"under": rng.normal(0.85, 0.01, 4000)}, {"under": ("upper_lt", 0.90)})
    assert upper[0]["accepted"] and upper[0]["adjusted_level"] == pytest.approx(0.95)


def test_bootstrap_samples_are_paired_with_the_same_seed():
    from retdx.eval.bootstrap import bootstrap_samples

    values = np.arange(100.0)
    clusters = np.arange(100)
    a = bootstrap_samples(lambda i: values[i].mean(), clusters, n_boot=50, seed=3)
    b = bootstrap_samples(lambda i: 2 * values[i].mean(), clusters, n_boot=50, seed=3)
    assert np.allclose(b, 2 * a)


def test_holm_matches_a_known_example():
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_brier_nll_aurc_known_values():
    assert brier([0, 1], [0.0, 1.0]) == 0.0
    assert brier([0, 1], [1.0, 0.0]) == 1.0
    assert binary_nll([1, 0], [0.5, 0.5]) == pytest.approx(np.log(2))
    # Errors ranked last: risk 0 for the first two, then 1/3 and 2/4 -> mean (0 + 0 + 1/3 + 1/2) / 4.
    assert aurc([1, 0, 1, 0], [0.95, 0.05, 0.4, 0.6]) == pytest.approx((0 + 0 + 1 / 3 + 2 / 4) / 4)


def test_evaluate_by_stratum():
    out = evaluate([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], strata=["Good", "Good", "Reject", None])
    assert out["all"]["n"] == 4 and out["Good"]["n"] == 2 and out["Reject"]["n"] == 1
    assert out["Good"]["auc"] == 1.0


def test_fixed_sequence_gates_later_steps_on_earlier_ones():
    from retdx.eval.bootstrap import fixed_sequence

    rng = np.random.default_rng(6)
    under = rng.normal(0.85, 0.005, 2000)    # upper limit < 0.90: passes
    covers = rng.normal(0.90, 0.005, 2000)   # lower limit ~0.89 >= 0.875: passes with delta 0.025
    short = rng.normal(0.86, 0.005, 2000)    # fails
    out = fixed_sequence([("H3a", under, "upper_lt", 0.90), ("H3b", short, "lower_ge", 0.875), ("H3c", covers, "lower_ge", 0.875)])
    assert [r["accepted"] for r in out] == [True, False, False]
    assert out[2]["met"] and not out[2]["confirmatory"]  # met, but exploratory after the failed H3b
    ok = fixed_sequence([("H3a", under, "upper_lt", 0.90), ("H3b", covers, "lower_ge", 0.875)])
    assert all(r["accepted"] for r in ok)


def test_class_conditional_mondrian_recovers_coverage_in_each_cell():
    """Stratum x class conformal: every (group, class) cell reaches the target on exchangeable data."""
    from retdx.eval.conformal import calibrate_class_conditional, missed_referable_rate, predict_sets_class_conditional

    rng = np.random.default_rng(0)

    def sample(n):
        groups = rng.choice(np.array(["Good", "Reject"], dtype=object), n)
        labels = (rng.random(n) < np.where(groups == "Good", 0.2, 0.4)).astype(int)
        noise = np.where(groups == "Good", 0.8, 2.5)  # Reject is much harder
        return sigmoid((2 * labels - 1) * 1.5 + rng.normal(0, noise)), labels, groups

    pc, yc, gc = sample(20000)
    pe, ye, ge = sample(20000)
    for method in ("lac", "aps"):
        thresholds = calibrate_class_conditional(method, pc, yc, 0.10, gc, seed=1)
        assert set(thresholds) == {(g, c) for g in ("Good", "Reject") for c in (0, 1)}
        sets = predict_sets_class_conditional(method, pe, thresholds, ge, seed=2)
        report = coverage_report(sets, ye, ge)
        for g in ("Good", "Reject"):
            for c in (0, 1):
                assert report[f"group_{g}_class_{c}"]["coverage"] == pytest.approx(0.90, abs=0.02)
    # A set {0} on a referable image is a missed referable; {0, 1} or {1} is not.
    sets = np.array([[True, False], [True, True], [False, True], [True, False]])
    assert missed_referable_rate(sets, [1, 1, 1, 0]) == pytest.approx(1 / 3)
    assert np.isnan(missed_referable_rate(sets, [0, 0, 0, 0]))


def test_class_conditional_small_cell_includes_the_class():
    from retdx.eval.conformal import calibrate_class_conditional, predict_sets_class_conditional

    thresholds = calibrate_class_conditional("lac", [0.9, 0.1, 0.2], [1, 0, 0], 0.10, ["A", "A", "A"])
    assert thresholds[("A", 1)] == float("inf")
    sets = predict_sets_class_conditional("lac", [0.01, 0.5], thresholds, ["A", "B"])
    assert sets[:, 1].all() and sets[1].all()  # tiny cell and unseen group: the class stays in the set
