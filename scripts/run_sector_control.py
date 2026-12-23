"""Reproduce the PPT's sector-matched, equal-within-sector control.

Extracted from the original local analyze_holdings.py. Uses existing 1-year GRU
rank-allocation holdings; no training, parameter search or additional experiments.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.config import Config
from equity.data import load_panel
from equity.metrics import paired_bootstrap, performance
from equity.portfolio import check_caps, portfolio_step
from equity.sector_control import equal_within_sectors

SOURCE = ROOT / "results_combinations/1y_uniform/rank_proportional"
MODEL = "gru_12w_ens"
CONTROL = "same_sector_equal_within"
NAMES = {MODEL: "GRU 1y / rank", "equal_weight": "Equal weight",
         CONTROL: "Same sector weights / equal within sector"}
SEED = 42


def replay(weights, returns, rf, dates, entries, exits, config):
    """Use the existing drift/cost engine, including initial and terminal trades."""
    previous = np.zeros(weights.shape[1])
    rows = []
    for t, target in enumerate(weights):
        net, gross, turnover, cost, drifted, terminal = portfolio_step(
            previous, target, returns[t], rf[t], config.cost_bps,
            terminal=t == len(weights) - 1)
        rows.append({"signal_date": dates[t], "entry_date": entries[t],
                     "exit_date": exits[t], "net_return": net, "gross_return": gross,
                     "rf": rf[t], "turnover": turnover, "exit_turnover": terminal,
                     "rebalance_turnover": np.nan if t == 0 else turnover - terminal,
                     "cost_fraction": cost, "effective_cost": gross - net})
        previous = drifted
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results_sector_control")
    args = parser.parse_args()
    cfg = Config()
    saved = pd.read_csv(SOURCE / "backtest.csv.gz",
                        parse_dates=["signal_date", "entry_date", "exit_date"])
    original = saved[saved.strategy == MODEL].sort_values("signal_date").reset_index(drop=True)
    dates = pd.DatetimeIndex(original.signal_date)
    if len(dates) != 107 or not dates.is_unique:
        raise ValueError("Expected the original 107 distinct test weeks")
    panel = load_panel(args.data_dir, cfg)
    ids = panel.dates.get_indexer(dates)
    if (ids < 0).any():
        raise ValueError("Saved holding dates are missing from the course-data panel")
    returns, rf = panel.holding_returns[ids], panel.rf[ids]
    sectors = np.asarray(panel.sectors)
    tickers = list(panel.tickers)
    if returns.shape != (107, 100) or not np.isfinite(returns).all() or not np.isfinite(rf).all():
        raise ValueError("Expected finite returns for the fixed 100-stock universe")
    for column, actual in [("entry_date", panel.entry_dates[ids]),
                           ("exit_date", panel.exit_dates[ids])]:
        if not pd.DatetimeIndex(original[column]).equals(pd.DatetimeIndex(actual)):
            raise ValueError(f"Saved {column} does not match the panel's execution dates")
    np.testing.assert_allclose(original.rf, rf, atol=1e-12, rtol=0)

    saved_weights = pd.read_csv(SOURCE / "weights.csv.gz", parse_dates=["signal_date"])
    selected = saved_weights[saved_weights.strategy == MODEL]
    if (set(selected.ticker) != set(tickers) or
            set(selected.signal_date) != set(dates)):
        raise ValueError("Saved weights must match the panel's dates and tickers")
    weights = selected.pivot(index="signal_date", columns="ticker", values="weight").reindex(
        index=dates, columns=tickers).to_numpy()
    controlled = equal_within_sectors(weights, sectors)
    equal = np.full_like(weights, 1 / len(tickers))
    portfolios = {MODEL: weights, "equal_weight": equal, CONTROL: controlled}
    for w in portfolios.values():
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Invalid portfolio weights")
        np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-9, rtol=0)
        for row in w:
            check_caps(row, sectors, cfg)
    sector_rows = []
    for sector in np.unique(sectors):
        mask = sectors == sector
        before, after = weights[:, mask].sum(axis=1), controlled[:, mask].sum(axis=1)
        np.testing.assert_allclose(before, after, atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.ptp(controlled[:, mask], axis=1), 0, atol=1e-12)
        sector_rows.append(pd.DataFrame({"signal_date": dates, "sector": sector,
                                        "stock_count": int(mask.sum()),
                                        "gru_weight": before, "control_weight": after}))
    backtests, rows, reproduction = {}, [], []
    for strategy, w in portfolios.items():
        bt = replay(w, returns, rf, dates, original.entry_date, original.exit_date, cfg)
        backtests[strategy] = bt
        rows.append({"strategy": strategy, "name": NAMES[strategy],
                     **performance(bt.net_return, rf, bt.rebalance_turnover)})
        if strategy in (MODEL, "equal_weight"):
            expected = saved[saved.strategy == strategy].sort_values("signal_date")
            if not pd.DatetimeIndex(expected.signal_date).equals(dates):
                raise ValueError("Saved benchmark dates do not align")
            np.testing.assert_allclose(bt.net_return, expected["return"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(bt.gross_return, expected.gross_return, atol=1e-10, rtol=0)
            np.testing.assert_allclose(bt.rebalance_turnover, expected.rebalance_turnover,
                                       atol=1e-10, rtol=0, equal_nan=True)
            reproduction.append({"strategy": strategy, "max_abs_weekly_return_difference":
                                 float(np.max(np.abs(bt.net_return.to_numpy() - expected["return"].to_numpy())))})
    metrics = pd.DataFrame(rows)
    archived = pd.read_csv(ROOT / "slides/data/additional_holdings.csv").set_index("name")
    metric_columns = [c for c in metrics if c not in ("strategy", "name")]
    for _, row in metrics.iterrows():
        np.testing.assert_allclose(row[metric_columns].to_numpy(dtype=float),
                                   archived.loc[row["name"], metric_columns].to_numpy(dtype=float),
                                   atol=1e-10, rtol=0)
    comparisons = pd.DataFrame([
        {"candidate": MODEL, "baseline": baseline,
         **paired_bootstrap(backtests[MODEL].net_return, backtests[baseline].net_return,
                            rf, cfg.bootstrap_samples, cfg.bootstrap_block_weeks, SEED)}
        for baseline in ("equal_weight", CONTROL)])

    # Write only after the input, execution, constraints and archived-result checks pass.
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "performance.csv", index=False)
    pd.concat([bt.assign(strategy=name) for name, bt in backtests.items()],
              ignore_index=True).to_csv(out / "backtest.csv", index=False)
    comparisons.to_csv(out / "paired_comparisons.csv", index=False)
    pd.concat(sector_rows, ignore_index=True).to_csv(out / "sector_weights.csv", index=False)
    pd.DataFrame({"signal_date": np.repeat(dates, len(tickers)),
                  "ticker": np.tile(tickers, len(dates)),
                  "weight": controlled.ravel()}).to_csv(
        out / "control_weights.csv.gz", index=False,
        compression={"method": "gzip", "mtime": 0})
    inputs = [SOURCE / "weights.csv.gz", SOURCE / "backtest.csv.gz",
              ROOT / "slides/data/additional_holdings.csv"]
    validation = {"test_weeks": len(dates), "stocks": len(tickers),
                  "signal_start": str(dates[0].date()), "signal_end": str(dates[-1].date()),
                  "entry_start": str(original.entry_date.iloc[0].date()),
                  "exit_end": str(original.exit_date.iloc[-1].date()),
                  "cost_bps": cfg.cost_bps, "max_weight": cfg.max_weight,
                  "sector_cap": cfg.sector_cap, "bootstrap_samples": cfg.bootstrap_samples,
                  "block_weeks": cfg.bootstrap_block_weeks, "seed": SEED,
                  "saved_portfolio_reproduction": reproduction,
                  "sector_weights_preserved": True, "equal_within_each_sector": True,
                  "weight_constraints_passed": True, "matches_archived_ppt_metrics": True,
                  "initial_and_terminal_costs_included": True,
                  "exploratory_selected_on_same_test_period": True,
                  "p_value_scope": "Unadjusted paired mean-return tests; not Sharpe p-values",
                  "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in inputs}}
    (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(metrics[["name", "CAGR", "Sharpe", "Avg Turnover"]].to_string(index=False))
    print(comparisons[["baseline", "annual_mean_difference", "mean_ci_low", "mean_ci_high",
                       "mean_p_value", "sharpe_difference"]].to_string(index=False))
    print(f"Validated results written to {out}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
