from types import SimpleNamespace
import numpy as np
import pandas as pd
from equity.config import Config
from equity.data import execution_schedule, training_dates, select_universe, cross_z, make_features
from equity.experiment import chronological_split
from equity.portfolio import (portfolio_step, covariance_annual, optimize, equal_weight,
                              expected_alpha, weight_profile)
from equity.signals import standardize_scores, score_ensemble, rank_ic_by_date, ic_summary
from equity.models import within_date_correlation, fit_classical
import torch
from equity.metrics import performance, holm_adjust


def test_execution_is_strictly_after_signal_and_handles_holiday():
    days = pd.to_datetime(["2020-01-17", "2020-01-21", "2020-01-22"])
    assert execution_schedule(pd.to_datetime(["2020-01-17"]), days)[0] == pd.Timestamp("2020-01-21")


def test_training_excludes_unmatured_labels():
    dates = pd.date_range("2018-01-05", periods=15, freq="W-FRI")
    panel = SimpleNamespace(dates=dates, exit_dates=dates + pd.Timedelta(days=10))
    used = training_dates(panel, 10, Config())
    assert used[-1] == 8
    assert np.all(panel.exit_dates[used] <= dates[10])


def test_validation_boundary_purges_unmatured_training_targets():
    dates = pd.date_range("2018-01-05", periods=15, freq="W-FRI")
    panel = SimpleNamespace(dates=dates, exit_dates=dates + pd.Timedelta(days=10))
    train, validation = chronological_split(panel, np.arange(12), 3)
    assert panel.exit_dates[train].max() <= dates[validation[0]]


def test_future_volume_cannot_change_formation_universe():
    dates = pd.bdate_range("2013-01-01", "2013-12-31")
    raw = pd.DataFrame([{"date":d,"ticker":s,"volume":v,"adj_close":10}
                        for d in dates for s,v in [("A",100),("B",200)]])
    c = Config(universe_size=1)
    original = select_universe(raw,c)
    future = pd.DataFrame([{"date":pd.Timestamp("2020-01-01"),"ticker":"A","volume":1e12,"adj_close":10}])
    pd.testing.assert_frame_equal(original, select_universe(pd.concat([raw,future]),c))


def test_future_features_do_not_change_past_features():
    rng = np.random.default_rng(4)
    prices = pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.02,(100,5)),axis=0)))
    beta = rng.normal(size=(100,5,5))
    a,valid,names = make_features(prices,prices.pct_change(fill_method=None),beta)
    changed = prices.copy(); changed.iloc[80:] *= 4
    b,_,_ = make_features(changed,changed.pct_change(fill_method=None),beta)
    np.testing.assert_allclose(a[:80],b[:80])
    assert len(names)==21


def test_full_liquidation_and_purchase_are_both_charged():
    net,gross,turnover,cost,drift,_ = portfolio_step(np.array([1.,0.]),np.array([0.,1.]),
                                                  np.array([0.,0.]),0,10)
    assert turnover == 2
    assert abs(net + .002) < 1e-12


def test_weight_drift_after_market_move():
    _,_,_,_,drift,_ = portfolio_step(np.zeros(2),np.array([.5,.5]),np.array([.1,-.1]),0,0)
    np.testing.assert_allclose(drift,[.55,.45])


def test_first_period_and_initial_drawdown_in_metrics():
    m = performance([-.1,.1],[0,0])
    assert abs(m["Total Return"] + .01)<1e-12
    assert abs(m["Max Drawdown"] + .1)<1e-12


def test_sortino_uses_all_periods():
    m=performance([-.1,.2],[0,0])
    expected=.05/np.sqrt(.01/2)*np.sqrt(52)
    assert abs(m["Sortino"]-expected)<1e-10


def test_covariance_scales_as_returns_not_prices():
    r=np.random.default_rng(1).normal(0,.02,(60,10))
    a=covariance_annual(r)-np.eye(10)*1e-8
    b=covariance_annual(2*r)-np.eye(10)*1e-8
    np.testing.assert_allclose(b,4*a,atol=1e-10)


def test_optimizer_caps_and_budget():
    c=Config()
    sectors=[str(i//20) for i in range(100)]
    w=optimize(np.arange(100),np.eye(100)*.03,sectors,.01,c)
    assert abs(w.sum()-1)<1e-8
    assert w.max()<=.020001
    assert max(w[i:i+20].sum() for i in range(0,100,20))<=.250001


def test_holm_adjustment():
    np.testing.assert_allclose(holm_adjust([.01,.04,.03]),[.03,.06,.06])


# ---- v2 checks -------------------------------------------------------------

def test_ic_scaled_alpha_matches_grinold_kahn_and_v1_is_uncalibrated():
    scores = np.array([-1.0, 0.0, 1.0])
    z = standardize_scores(scores)
    np.testing.assert_allclose(expected_alpha(scores, .03, .05), z * .05 * .03 * 52)
    np.testing.assert_allclose(expected_alpha(scores, .03, None), z * .03 * 52)


def _toy_risk_problem(n=100, seed=3):
    rng = np.random.default_rng(seed)
    vols = rng.uniform(.15, .45, n)
    corr = .3 * np.ones((n, n)) + .7 * np.eye(n)
    return rng.normal(size=n), corr * np.outer(vols, vols), [str(i // 10) for i in range(n)]


def test_uncalibrated_alpha_ignores_risk_model_but_ic_scaled_alpha_uses_it():
    scores, cov, sectors = _toy_risk_problem()
    _, cov_other, _ = _toy_risk_problem(seed=4)          # same scores, different risks
    c = Config()
    raw = optimize(scores, cov, sectors, .03, c, alpha_ic=None)
    assert weight_profile(raw, c.max_weight)["interior"] < .05   # top names at the cap
    raw_shift = np.abs(raw - optimize(scores, cov_other, sectors, .03, c, alpha_ic=None)).sum()
    scaled_shift = np.abs(optimize(scores, cov, sectors, .03, c, alpha_ic=.05) -
                          optimize(scores, cov_other, sectors, .03, c, alpha_ic=.05)).sum()
    assert raw_shift < .05          # v1: changing every stock's risk barely moves weights
    assert scaled_shift > max(.2, 5 * raw_shift)   # v2: risk estimates now move weights


def test_equal_weight_benchmark_respects_budget_and_caps():
    w = equal_weight([str(i // 20) for i in range(100)], Config())
    assert abs(w.sum() - 1) < 1e-12 and w.max() == .01


def test_constant_member_drops_out_of_standardized_ensemble():
    informative = np.array([3.0, 1.0, 2.0])
    np.testing.assert_allclose(score_ensemble([informative, np.zeros(3)]),
                               standardize_scores(informative) / 2)


def test_undefined_ic_is_counted_not_treated_as_negative():
    groups = np.repeat([0, 1], 10)
    pred = np.r_[np.arange(10.), np.ones(10)]          # date 1: constant prediction
    target = np.r_[np.arange(10.), np.arange(10.)]
    stats = ic_summary(rank_ic_by_date(pred, target, groups))
    assert stats["undefined_ic_dates"] == 1 and stats["ic_dates"] == 1
    assert stats["positive_ic_fraction"] == 1.0


def test_correlation_loss_is_within_date_and_scale_free():
    y = torch.tensor([1., 2., 3., 10., 20., 30.])
    assert abs(float(within_date_correlation(5 * y + 7, y, [3, 3])) - 1) < 1e-6
    # Pooled correlation would reward predicting the date-level shift; within-date does not.
    shifted = torch.tensor([3., 2., 1., 30., 20., 10.])
    assert float(within_date_correlation(shifted, y, [3, 3])) < -.99


def test_elasticnet_never_selects_all_zero_solution():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 5)).astype(np.float32)
    y = (rng.normal(size=2000) + .05 * x[:, 0]).astype(np.float32)
    g = np.repeat(np.arange(20), 100)
    models, info = fit_classical(x[:1500], y[:1500], g[:1500], x[1500:], y[1500:], g[1500:],
                                 Config(), x_all=x, y_all=y)
    assert info["elasticnet_nonzero_coefficients"] > 0
    assert np.std(models["elasticnet"].predict(x[:100])) > 0


def test_win_rate_counts_weeks_beating_cash():
    m = performance([.001, .003, -.01], [.002, .002, .002])
    assert abs(m["Win Rate"] - 1 / 3) < 1e-12


def test_rebalance_turnover_average_ignores_initial_build():
    m = performance([0., 0., 0.], [0., 0., 0.], [np.nan, .2, .4])
    assert abs(m["Avg Turnover"] - .3) < 1e-12


def test_terminal_exit_turnover_is_reported_separately():
    *_, exit_turnover = portfolio_step(np.array([.5, .5]), np.array([.5, .5]),
                                       np.array([.0, .0]), 0, 10, terminal=True)
    assert abs(exit_turnover - 1) < 1e-12
