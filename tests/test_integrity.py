from types import SimpleNamespace
import numpy as np
import pandas as pd
from equity.config import Config
from equity.data import execution_schedule, training_dates, select_universe, cross_z, make_features
from equity.experiment import chronological_split
from equity.portfolio import portfolio_step, covariance_annual, optimize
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
    net,gross,turnover,cost,drift = portfolio_step(np.array([1.,0.]),np.array([0.,1.]),
                                                  np.array([0.,0.]),0,10)
    assert turnover == 2
    assert abs(net + .002) < 1e-12


def test_weight_drift_after_market_move():
    _,_,_,_,drift = portfolio_step(np.zeros(2),np.array([.5,.5]),np.array([.1,-.1]),0,0)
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
