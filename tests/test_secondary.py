"""Secondary analyses against known answers."""

import numpy as np
import pytest

from retdx.eval.bootstrap import bootstrap_samples, make_resamples
from retdx.eval.conformal import coverage_report
from retdx.eval.secondary import encode_sets, jonckheere_terpstra, stratum_prevalence_score


def test_jonckheere_terpstra_matches_a_hand_computed_example():
    # Groups (1, 2), (3, 4), (5, 6): every later value exceeds every earlier one, J = 3 * 4 = 12.
    result = jonckheere_terpstra([1, 2, 3, 4, 5, 6], [0, 0, 1, 1, 2, 2])
    assert result["statistic"] == pytest.approx(12.0)
    # mean = (36 - 12) / 4 = 6; variance = (36 * 15 - 3 * 4 * 7) / 72
    assert result["z"] == pytest.approx((12 - 6) / np.sqrt(456 / 72))
    assert result["p_increasing"] < 0.01
    # Ties count one half; a flat trend gives z = 0.
    assert jonckheere_terpstra([1, 1, 1, 1], [0, 0, 1, 1])["z"] == pytest.approx(0.0)
    # A decreasing trend has a one-sided p close to 1.
    assert jonckheere_terpstra([6, 5, 4, 3, 2, 1], [0, 0, 1, 1, 2, 2])["p_increasing"] > 0.99
    assert np.isnan(jonckheere_terpstra([1, 2], [0, 0])["z"])


def test_trivial_quality_score_is_the_stratum_prevalence():
    strata = np.array(["Good", "Good", "Reject", "Reject", None], dtype=object)
    score = stratum_prevalence_score(strata, [0, 1, 1, 1, 1], np.array(["Reject", "Good", None, "Usable"], dtype=object))
    assert score[0] == 1.0 and score[1] == 0.5 and np.isnan(score[2]) and np.isnan(score[3])


def test_encode_sets_and_empty_full_shares():
    sets = np.array([[False, False], [True, False], [False, True], [True, True]])
    assert encode_sets(sets).tolist() == ["", "0", "1", "01"]
    report = coverage_report(sets, [0, 0, 1, 1])["all"]
    assert report["empty"] == 0.25 and report["full"] == 0.25 and report["coverage"] == 0.75


def test_precomputed_resamples_give_the_same_bootstrap():
    rng = np.random.default_rng(0)
    clusters = rng.integers(0, 40, 200).astype(str)
    calibration = rng.integers(0, 30, 120).astype(str)
    x, c = rng.normal(size=200), rng.normal(size=120)
    plain = bootstrap_samples(lambda index: x[index].mean(), clusters, 30, 5)
    assert np.array_equal(plain, bootstrap_samples(lambda index: x[index].mean(), None, resamples=make_resamples(clusters, 30, 5)))
    both = bootstrap_samples(lambda index, ci: x[index].mean() - c[ci].mean(), clusters, 30, 5, calibration_clusters=calibration)
    again = bootstrap_samples(lambda index, ci: x[index].mean() - c[ci].mean(), None, calibration_clusters=calibration,
                              resamples=make_resamples(clusters, 30, 5, calibration))
    assert np.array_equal(both, again)
    # Every resample keeps whole clusters.
    for index in make_resamples(clusters, 5, 1):
        for name in set(clusters[index]):
            assert (clusters[index] == name).sum() % (clusters == name).sum() == 0


def test_cluster_groups_match_the_reference_grouping():
    from retdx.eval.bootstrap import _cluster_index

    clusters = np.array(["b", "a", "b", "c", "a", "b"], dtype=object)
    assert [group.tolist() for group in _cluster_index(clusters)] == [[1, 4], [0, 2, 5], [3]]
