import h3
import numpy as np
import pandas as pd
import pytest

from gapmap.signals import NeighbourIndex, own_sparse, prior_years

C = h3.latlng_to_cell(39.9, 32.85, 8)


def _q(rows):
    """rows: list of (h3, kbps, tests) -> one quarter table."""
    d = pd.DataFrame(rows, columns=["h3", "download_kbps", "tests"])
    return d.assign(upload_kbps=1.0, latency_ms=10.0, devices=1, n_tiles=1)


def test_own_sparse_leave_one_quarter_out():
    a, b, c = "a", "b", "c"
    quarters = [
        _q([(a, 2000, 2), (b, 50000, 3), (c, 9000, 1)]),   # a: sparse quarter for a training hex
        _q([(a, 20000, 4), (b, 40000, 1)]),
        _q([(a, 30000, 4)]),
        _q([]),
    ]
    o = own_sparse(quarters, min_tests=5, seed=0).set_index("h3")
    # c: 1 test in the year -> unmeasured, own = annual
    assert o.loc[c, "own_tests"] == 1 and o.loc[c, "own_kbps"] == 9000
    # b: 4 tests in the year -> unmeasured too
    assert o.loc[b, "own_tests"] == 4
    # a: 10 tests; only Q1 (2 tests) leaves >= 5 in the other quarters (Q2 and Q3 have 4 but
    # leaving them out leaves 6 -> also allowed). Whatever is chosen, label excludes it.
    own_t = o.loc[a, "own_tests"]
    assert own_t in (2, 4)
    assert o.loc[a, "label_tests"] == 10 - own_t
    if own_t == 2:
        assert o.loc[a, "own_kbps"] == 2000
        assert o.loc[a, "label_kbps"] == pytest.approx((20000 * 4 + 30000 * 4) / 8)


def test_own_sparse_no_candidate_keeps_annual_label():
    quarters = [_q([("a", 10000, 6)]), _q([("a", 20000, 4)])]
    o = own_sparse(quarters, min_tests=5).set_index("h3")
    # leaving out the 4-test quarter leaves 6 -> allowed; the 6-test quarter is not sparse
    assert o.loc["a", "own_tests"] == 4 and o.loc["a", "label_tests"] == 6
    quarters = [_q([("a", 10000, 3)]), _q([("a", 20000, 3)])]
    o = own_sparse(quarters, min_tests=5).set_index("h3")
    # leaving out either quarter leaves only 3 -> no simulated observation
    assert np.isnan(o.loc["a", "own_tests"]) and o.loc["a", "label_tests"] == 6


def test_neighbour_index_excludes_self_and_held_out():
    ring1 = sorted(h3.grid_ring(C, 1))
    n1, n2 = ring1[0], ring1[1]
    far = h3.grid_ring(C, 4)[0]
    src = pd.DataFrame({"h3": [C, n1, n2, far], "download_kbps": [1e6, 5000, 50000, 5000],
                        "tests": [10, 1, 3, 2]})
    idx = NeighbourIndex(src, [C, n1], ks=(2,))
    f = idx.features()
    # C sees n1 and n2 (self excluded, far is 4 rings away)
    assert f.loc[C, "nb2_log_tests"] == pytest.approx(np.log1p(4))
    assert f.loc[C, "nb2_slow_share"] == pytest.approx(1 / 4)
    exp = (1 * np.log1p(5000) + 3 * np.log1p(50000)) / 4
    assert f.loc[C, "nb2_log_kbps"] == pytest.approx(exp)
    # held-out n2 removed from the sources
    g = idx.features(exclude=[n2])
    assert g.loc[C, "nb2_log_kbps"] == pytest.approx(np.log1p(5000))
    assert g.loc[C, "nb2_slow_share"] == pytest.approx(1.0)
    # nothing left -> NaN speed, 0 tests
    h = idx.features(exclude=[n1, n2])
    assert np.isnan(h.loc[C, "nb2_log_kbps"]) and h.loc[C, "nb2_log_tests"] == 0


def test_prior_years_test_weighted():
    p = prior_years([_q([("a", 1000, 1)]), _q([("a", 4000, 3), ("b", 9, 2)])]).set_index("h3")
    assert p.loc["a", "prior_tests"] == 4
    assert p.loc["a", "prior_log_kbps"] == pytest.approx(np.log1p((1000 + 12000) / 4))


def test_add_signal_features_and_training_label():
    from gapmap.model import training_label
    from gapmap.signals import add_signal_features
    table = pd.DataFrame({"h3": ["a", "b", "c"], "fixed_tests": [10, 2, np.nan],
                          "fixed_download_kbps": [30000.0, 4000.0, np.nan]})
    quarters = [_q([("a", 2000, 2), ("b", 4000, 2)]), _q([("a", 35000, 8)])]
    prior = [_q([("c", 8000, 4)])]
    t = add_signal_features(table, quarters, prior, min_tests=5).set_index("h3")
    assert t.loc["a", "own_tests"] == 2 and t.loc["a", "label_tests"] == 8
    assert t.loc["b", "own_log_kbps"] == pytest.approx(np.log1p(4000))
    assert np.isnan(t.loc["c", "own_tests"]) and t.loc["c", "prior_tests"] == 4
    kbps, tests = training_label(t.loc[["a"]].reset_index(), "fixed")
    assert kbps.iloc[0] == 35000 and tests.iloc[0] == 8           # label excludes the own quarter
    kbps, _ = training_label(table, "fixed")                         # no label columns -> annual
    assert kbps.iloc[0] == 30000
    # without quarterly files: own_* only for sparse hexes, label = annual
    t2 = add_signal_features(table, [], [], min_tests=5).set_index("h3")
    assert np.isnan(t2.loc["a", "own_tests"]) and t2.loc["a", "label_kbps"] == 30000
    assert t2.loc["b", "own_tests"] == 2 and np.isnan(t2.loc["a", "prior_tests"])


def test_measurement_reasons_only_when_tests_exist():
    from gapmap.reasons import top_reasons
    X = pd.DataFrame({"own_log_kbps": [np.log1p(5400), np.nan], "own_tests": [3, np.nan],
                      "prior_log_kbps": [np.nan, np.log1p(7000)], "prior_tests": [np.nan, 53],
                      "dist_city_km": [40.0, 12.0]})
    contrib = pd.DataFrame({"own_log_kbps": [0.5, 0.9], "own_tests": [0.1, 0.2],
                            "prior_log_kbps": [0.8, 0.4], "prior_tests": [0.1, 0.0],
                            "dist_city_km": [0.3, 0.1], "bias": [-2.0, -2.0]})
    r = top_reasons(X, contrib, k=3)
    # row 0: no earlier tests -> prior_group is never a reason, even with the largest SHAP
    assert r.loc[0, "reason1_feature"] == "own_group"
    assert r.loc[0, "reason1"] == "Few speed tests here in 2025: 3 tests, mean 5.4 Mb/s"
    assert "prior_group" not in set(r.loc[0, ["reason1_feature", "reason2_feature", "reason3_feature"]])
    # row 1: no own tests -> own_group skipped; earlier measurement is reason 1
    assert r.loc[1, "reason1"] == "Earlier measurement (2023–24): mean 7.0 Mb/s from 53 tests"
    assert r.loc[1, "reason2_feature"] == "dist_city_km" and r.loc[1, "reason3_feature"] is None
