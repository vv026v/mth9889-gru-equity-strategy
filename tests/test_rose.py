"""Tests for the ablation machinery and the factor/autoencoder risk models."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from equity.ablation import (FEATURE_GROUPS, common_mask, group_columns, keep_columns,
                             permute_within_dates, random_scores, sequence_array)
from equity.config import Config
from equity.data import make_features
from equity.models import fit_neural
from equity.risk import (AuditedRisk, ConditionalAutoencoderRisk, PCAFactorRisk,
                         factor_covariance, gaussian_loglik_per_name, managed_portfolios)

T, N, P = 130, 12, 4


def feature_names():
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .02, (100, 5)), axis=0)))
    _, _, names = make_features(prices, prices.pct_change(fill_method=None),
                                rng.normal(size=(100, 5, 5)))
    return names


def synthetic_panel(seed=0, tweak_after=None):
    rng = np.random.default_rng(seed)
    market = rng.normal(0, .02, (T, 1))
    returns = market + rng.normal(0, .03, (T, N))
    if tweak_after is not None:
        returns[tweak_after + 1:] *= 50.0            # wreck everything after the signal date
    dates = pd.date_range("2016-01-01", periods=T, freq="W-FRI")
    frame = pd.DataFrame(returns, index=dates, columns=[f"S{i}" for i in range(N)])
    chars = rng.normal(size=(T, N, P)).astype(np.float32)
    return SimpleNamespace(weekly_returns=frame, x=chars, valid=np.ones((T, N), bool),
                           dates=dates, holding_returns=returns, tickers=list(frame.columns))


def test_feature_groups_partition_the_21_features():
    names = feature_names()
    groups = group_columns(names)
    assert sorted(i for cols in groups.values() for i in cols) == list(range(len(names))) == list(range(21))
    assert set(groups) == set(FEATURE_GROUPS) and all(groups.values())
    kept = keep_columns(names, drop=("factor_betas",))
    assert len(kept) == 16 and not any(names[i].startswith("beta_") for i in kept)


def test_permuted_labels_keep_each_date_distribution_but_break_the_link():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(6), 50)
    y = rng.normal(size=300)
    x = y + rng.normal(0, .1, 300)                   # a feature almost equal to the label
    shuffled = permute_within_dates(y, groups, np.random.default_rng(2))
    for g in range(6):
        np.testing.assert_allclose(np.sort(y[groups == g]), np.sort(shuffled[groups == g]))
    assert np.corrcoef(x, y)[0, 1] > .95 and abs(np.corrcoef(x, shuffled)[0, 1]) < .3


def test_sequence_and_mask_helpers_use_only_past_rows():
    panel = SimpleNamespace(x=np.random.default_rng(3).normal(size=(30, 5, 6)).astype(np.float32),
                            valid=np.ones((30, 5), bool))
    panel.valid[3, 2] = False
    seq = sequence_array(panel, 4, [0, 2, 5])
    np.testing.assert_array_equal(seq[10, 1, :, 0], panel.x[7:11, 1, 0])
    mask = common_mask(panel, 4)
    assert not mask[3, 2] and not mask[6, 2] and mask[7, 2] and not mask[2].any()


def test_random_scores_exist_only_on_eligible_names():
    common = np.zeros((20, 8), bool)
    common[:, :5] = True
    draws = random_scores(np.arange(5, 15), 8, common, draws=3)
    assert len(draws) == 3
    for arr in draws.values():
        assert np.isfinite(arr[:, :5]).all() and np.isnan(arr[:, 5:]).all()


def test_mse_loss_option_trains_and_ic_is_still_default():
    assert Config().loss == "ic"
    rng = np.random.default_rng(4)
    dates, n = 60, 20
    x = rng.normal(size=(dates * n, 3, 5)).astype(np.float32)
    y = (x[:, -1, 0] + rng.normal(0, 1, dates * n)).astype(np.float32)
    g = np.repeat(np.arange(dates), n)
    tr, va = g < 45, g >= 45
    for loss in ("ic", "mse"):
        cfg = replace(Config(), loss=loss, max_epochs=6)
        model, info = fit_neural(x[tr], y[tr], g[tr], x[va], y[va], g[va], cfg, "gru", 7)
        assert np.isfinite(info["validation_mse"]) and np.isfinite(info["validation_ic"])
        assert 1 <= info["best_epoch"] <= 6


def test_managed_portfolios_recover_a_known_slope():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(8, 200, 3))
    slope = np.array([.01, -.02, .03])
    r = z @ slope
    x = managed_portfolios(z.astype(np.float32), r, np.ones((8, 200), bool), ridge=1e-9)
    np.testing.assert_allclose(x, np.tile(slope, (8, 1)), atol=1e-4)


def test_factor_covariance_is_positive_definite_with_the_factor_structure():
    rng = np.random.default_rng(6)
    b = rng.normal(size=(10, 2))
    f = rng.normal(size=(52, 2))
    resid = rng.normal(0, .02, (52, 10))
    cov = factor_covariance(b, f, resid)
    assert np.allclose(cov, cov.T) and np.linalg.eigvalsh(cov).min() > 0
    one = factor_covariance(b[:, :1], f[:, :1], resid)
    assert one.shape == (10, 10)


def make_models(panel):
    return [PCAFactorRisk(panel, k=2, train_weeks=60, refit_weeks=13),
            ConditionalAutoencoderRisk(panel, k=2, hidden=(6,), seeds=(1, 2), train_weeks=60,
                                       validation_weeks=10, max_epochs=15, patience=5),
            ConditionalAutoencoderRisk(panel, k=2, hidden=(), seeds=(1,), train_weeks=60,
                                       validation_weeks=10, max_epochs=15, patience=5)]


def test_risk_models_are_valid_covariances():
    panel, t = synthetic_panel(), 100
    active = np.arange(N)
    past = panel.weekly_returns.iloc[t - 51:t + 1].to_numpy()
    for model in make_models(panel):
        cov = model(0, t, active, past)
        assert cov.shape == (N, N) and np.allclose(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > 0


def test_risk_models_do_not_use_returns_after_the_signal_date():
    t = 100
    active = np.arange(N)
    base, wrecked = synthetic_panel(), synthetic_panel(tweak_after=t)
    past_a = base.weekly_returns.iloc[t - 51:t + 1].to_numpy()
    past_b = wrecked.weekly_returns.iloc[t - 51:t + 1].to_numpy()
    np.testing.assert_allclose(past_a, past_b)
    for model_a, model_b in zip(make_models(base), make_models(wrecked)):
        np.testing.assert_allclose(model_a(0, t, active, past_a), model_b(0, t, active, past_b),
                                   rtol=1e-9, atol=1e-12)


def test_gaussian_loglik_matches_the_closed_form_for_a_scaled_identity():
    sigma2_weekly, n = 0.0016, 5
    realized = np.array([.02, -.01, .03, 0.0, .01])
    expected = -0.5 * (np.log(sigma2_weekly) + (realized ** 2).mean() / sigma2_weekly
                       + np.log(2 * np.pi))
    got = gaussian_loglik_per_name(np.eye(n) * sigma2_weekly * 52, realized)
    assert abs(got - expected) < 1e-9


def test_audited_risk_records_loglik_without_changing_the_estimate():
    panel, t = synthetic_panel(), 100
    active, model = np.arange(N), make_models(synthetic_panel())[0]
    past = panel.weekly_returns.iloc[t - 51:t + 1].to_numpy()
    audited = AuditedRisk(model, panel)
    np.testing.assert_allclose(audited(0, t, active, past), make_models(panel)[0](0, t, active, past))
    assert len(audited.rows) == 1 and np.isfinite(audited.rows[0]["loglik_per_name"])
