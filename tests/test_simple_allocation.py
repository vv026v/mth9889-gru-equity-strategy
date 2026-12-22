from dataclasses import replace
import numpy as np
import pytest
from equity.config import Config
from equity.simple_allocation import capped_proportions, RULES


def sectors():
    return np.repeat([f"S{i}" for i in range(10)], 10)


@pytest.mark.parametrize("rule", list(RULES.values()))
def test_flat_signal_is_equal_weight(rule):
    np.testing.assert_allclose(rule(np.zeros(100), sectors(), Config()), .01, atol=1e-10)


@pytest.mark.parametrize("rule", list(RULES.values()))
def test_rules_obey_simultaneous_stock_and_sector_caps(rule):
    sec = np.repeat(["A", "B", "C", "D"], 25)
    scores = np.r_[np.linspace(5, 10, 25), np.linspace(-4, 4, 75)]
    w = rule(scores, sec, Config())
    assert np.isclose(w.sum(), 1) and (w >= 0).all() and w.max() <= .02 + 1e-9
    for s in set(sec):
        assert w[sec == s].sum() <= .25 + 1e-9
        # A higher score in the same sector cannot receive a lower weight.
        order = np.argsort(scores[sec == s])
        assert np.diff(w[sec == s][order]).min() >= -1e-9


def test_water_filling_has_scale_and_permutation_invariance():
    rng = np.random.default_rng(5)
    raw = np.exp(rng.normal(0, 2, 100)); sec = sectors()
    w = capped_proportions(raw, sec, Config())
    np.testing.assert_allclose(w, capped_proportions(raw * 1234, sec, Config()), atol=1e-10)
    ids = rng.permutation(100)
    np.testing.assert_allclose(w[ids], capped_proportions(raw[ids], sec[ids], Config()), atol=1e-10)


def test_unconstrained_case_is_exactly_proportional():
    raw = np.arange(1, 101, dtype=float)
    w = capped_proportions(raw, sectors(), replace(Config(), sector_cap=1))
    np.testing.assert_allclose(w, raw / raw.sum(), atol=1e-10)


def test_rejects_infeasible_caps_and_nonfinite_scores():
    with pytest.raises(ValueError, match="Infeasible"):
        capped_proportions(np.ones(100), np.repeat("A", 100), Config())
    for rule in RULES.values():
        with pytest.raises(ValueError, match="finite"):
            rule(np.r_[np.nan, np.ones(99)], sectors(), Config())
