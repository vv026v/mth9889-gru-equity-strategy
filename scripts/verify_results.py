"""Fail cloud publication if common validity checks do not hold."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import nbformat

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / (sys.argv[1] if len(sys.argv)>1 else "results")
audit = pd.read_csv(out / "timing_audit.csv")
assert (pd.to_datetime(audit.train_latest_label_exit) <= pd.to_datetime(audit.validation_first_signal)).all()
assert (pd.to_datetime(audit.validation_latest_label_exit) <= pd.to_datetime(audit.refit_date)).all()
# The final refit on all matured labels must still end before the refit date.
assert (pd.to_datetime(audit.final_fit_latest_label_exit) <= pd.to_datetime(audit.refit_date)).all()
bt = pd.read_csv(out / "backtest.csv", parse_dates=["signal_date", "entry_date", "exit_date"])
assert (bt.entry_date > bt.signal_date).all()
assert (bt.exit_date > bt.entry_date).all()
assert np.isfinite(bt[["return", "rf", "turnover"]].to_numpy()).all()
assert (bt["return"] > -1).all()
assert bt.groupby("strategy").size().nunique() == 1
assert {"equal_weight", "min_variance", "market_benchmark"} <= set(bt.strategy)
weights = pd.read_csv(out / "weights.csv.gz")
assert weights.weight.min() >= -1e-8 and weights.weight.max() <= .020001
assert np.allclose(weights.groupby(["strategy", "signal_date"]).weight.sum(), 1)
universe = pd.read_csv(out / "universe.csv")
assert len(universe) == 100
w = weights.merge(universe[["ticker", "sector"]], on="ticker", validate="many_to_one")
assert w.groupby(["strategy", "signal_date", "sector"]).weight.sum().max() <= .250001
costs = pd.read_csv(out / "cost_sensitivity.csv")
perf = pd.read_csv(out / "performance.csv").set_index("strategy")
for row in costs[costs.cost_bps == 10].itertuples():
    assert abs(row.Sharpe - perf.loc[row.strategy, "Sharpe"]) < 1e-8
signal = pd.read_csv(out / "signal_metrics.csv")
assert (signal.positive_ic_fraction.between(0, 1)).all()
info = json.loads((out / "diagnostics.json").read_text())
notebook = "smoke_strategy.ipynb" if info["smoke_test"] else "systematic_equity_strategy_enhanced.ipynb"
nb = nbformat.read(ROOT / "notebooks" / notebook, as_version=4)
for cell in nb.cells:
    if cell.cell_type == "code":
        assert cell.execution_count is not None
        assert not any(o.output_type == "error" for o in cell.get("outputs", []))
print("PASS: label maturity, final-fit timing, execution timing, matched dates, caps, costs, "
      "benchmarks and executed notebook")
