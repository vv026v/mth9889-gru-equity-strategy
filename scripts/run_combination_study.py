"""Cross saved training settings with portfolio rules, without retraining."""
from pathlib import Path
from dataclasses import replace
import json
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.config import Config
from equity.data import load_panel, make_sequences
from equity.ablation import residual_scales
from equity.experiment import backtest, summarize
from equity.metrics import paired_bootstrap, holm_adjust
from equity.simple_allocation import RULES
from run_sensitivity_study import PRIMARY, LABELS, environment, test_indices, split_metrics, format_perf

SETTINGS = {
    "1y_uniform": "results_ema_training/history_52w_uniform",
    "3y_uniform": "results_ema_training/history_156w_uniform",
    "5y_uniform": "results_training_windows/history_260w",
    "3y_half26w": "results_ema_training/history_156w_half_26w",
}
SETTING_EN = {"1y_uniform": "1 year, uniform", "3y_uniform": "3 years, uniform",
              "5y_uniform": "5 years, uniform", "3y_half26w": "3 years, 26-week half-life"}
RULE_EN = {"mean_variance": "Original optimizer", "rank_proportional": "Rank allocation",
           "shifted_score_proportional": "Score allocation"}


def series(bt, model):
    return bt[bt.strategy == model].sort_values("signal_date").set_index("signal_date")


def paired(a, b, cfg):
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a.rf, b.rf, atol=1e-12, rtol=0)
    return paired_bootstrap(a["return"], b["return"], a.rf,
                            cfg.bootstrap_samples, cfg.bootstrap_block_weeks)


def adjust(rows, family="family"):
    df = pd.DataFrame(rows)
    for _, ix in df.groupby(family).groups.items():
        df.loc[ix, "holm_p_value"] = holm_adjust(df.loc[ix, "mean_p_value"])
    return df


def main():
    started = time.perf_counter(); cfg = Config()
    out = ROOT / "results_combinations"; out.mkdir(exist_ok=True)
    (out / "environment.json").write_text(json.dumps(environment(cfg), indent=2))
    panel = load_panel(ROOT / "data", cfg); ids = test_indices(panel, cfg)
    _, common = make_sequences(panel, 26)
    scales = residual_scales(panel, replace(cfg, train_weeks=156), ids, common)
    bts, perfs, subs, controls, validations = {}, [], [], [], []
    reference_eligibility = None
    for setting, source in SETTINGS.items():
        source = ROOT / source
        saved = pd.read_csv(source / "predictions.csv.gz", parse_dates=["signal_date"])
        preds = {m: saved[saved.model == m].pivot(index="signal_date", columns="ticker", values="prediction")
                 .reindex(index=panel.dates[ids], columns=panel.tickers).to_numpy() for m in PRIMARY}
        eligible = np.isfinite(preds["ml_ensemble"])
        if reference_eligibility is None:
            reference_eligibility = eligible
        np.testing.assert_array_equal(eligible, reference_eligibility)
        for model in PRIMARY:
            np.testing.assert_array_equal(np.isfinite(preds[model]), eligible)
        signal = pd.read_csv(source / "signal_metrics.csv").set_index("model")
        for rule_name, rule in {"mean_variance": None, **RULES}.items():
            print(f"Trading {setting} / {rule_name}", flush=True)
            dest = out / setting / rule_name; dest.mkdir(parents=True, exist_ok=True)
            bt, weights, profiles, risk = backtest(panel, ids, preds, scales, cfg, PRIMARY,
                                                  record_weights=True, weight_rule=rule)
            g = weights.groupby(["strategy", "signal_date"]).weight.sum()
            np.testing.assert_allclose(g, 1, atol=1e-9, rtol=0)
            assert weights.weight.min() >= 0 and weights.weight.max() <= cfg.max_weight + 1e-6
            sectors = pd.DataFrame({"ticker": panel.tickers, "sector": panel.sectors})
            joined = weights.merge(sectors, on="ticker", validate="many_to_one")
            assert joined.groupby(["strategy", "signal_date", "sector"]).weight.sum().max() <= cfg.sector_cap + 1e-6
            ew = weights[weights.strategy == "equal_weight"][["signal_date", "ticker", "weight"]]
            joined = weights.merge(ew, on=["signal_date", "ticker"], suffixes=("", "_equal"))
            joined["overlap"] = np.minimum(joined.weight, joined.weight_equal)
            overlap = joined.groupby(["strategy", "signal_date"]).overlap.sum().groupby("strategy").mean()
            perf = summarize(bt, profiles).reset_index()
            perf["mean_rank_ic"] = perf.strategy.map(signal.mean_rank_ic)
            perf["EqualWeight Overlap"] = perf.strategy.map(overlap)
            assert (bt.groupby("strategy").size() == 107).all() and np.isfinite(bt["return"]).all()
            for benchmark in ["equal_weight", "min_variance", "market_benchmark"]:
                if bts:
                    np.testing.assert_allclose(series(bt, benchmark)["return"],
                                               series(next(iter(bts.values())), benchmark)["return"], atol=1e-12, rtol=0)
            if rule is None:
                old = pd.read_csv(source / "backtest.csv.gz", parse_dates=["signal_date"])
                for model in PRIMARY:
                    a, b = series(bt, model), series(old, model)
                    assert a.index.equals(b.index)
                    delta = float(np.max(abs(a["return"] - b["return"])))
                    assert delta < 1e-9
                    controls.append(dict(setting=setting, model=model, max_abs_return_difference=delta))
            sub = split_metrics(bt)
            for df in (perf, sub):
                df["setting"] = setting; df["allocation"] = rule_name
            bt.to_csv(dest / "backtest.csv.gz", index=False)
            weights.to_csv(dest / "weights.csv.gz", index=False)
            perf.to_csv(dest / "performance.csv", index=False)
            risk.to_csv(dest / "risk_audit.csv", index=False)
            bts[(setting, rule_name)] = bt; perfs.append(perf); subs.append(sub)
            validations.append(dict(setting=setting, allocation=rule_name, periods=107,
                                    fully_invested=True, stock_cap=True, sector_cap=True))
    perf = pd.concat(perfs, ignore_index=True); sub = pd.concat(subs, ignore_index=True)
    perf.to_csv(out / "performance.csv", index=False); sub.to_csv(out / "subperiods.csv", index=False)
    pd.DataFrame(controls).to_csv(out / "reproduction.csv", index=False)
    for (_, _), g in perf[perf.strategy.isin(PRIMARY)].groupby(["setting", "strategy"]):
        assert g.mean_rank_ic.nunique() == 1
    original = pd.read_csv(ROOT / "results" / "backtest.csv", parse_dates=["signal_date"])
    fixed_baselines = {"equal_weight": series(original, "equal_weight"),
                       "main_ml": series(original, "ml_ensemble"),
                       "main_mlp": series(original, "mlp_ens"),
                       "local_3y_ml": series(bts[("3y_uniform", "mean_variance")], "ml_ensemble"),
                       "local_3y_mlp": series(bts[("3y_uniform", "mean_variance")], "mlp_ens")}
    rows, matched, allocations, training = [], [], [], []
    for (setting, allocation), bt in bts.items():
        a = series(bt, "gru_12w_ens")
        for benchmark, b in fixed_baselines.items():
            rows.append(dict(setting=setting, allocation=allocation, baseline=benchmark,
                             family=f"All 12 GRU vs {benchmark}", **paired(a, b, cfg)))
        for model in ["ml_ensemble", "mlp_ens"]:
            matched.append(dict(setting=setting, allocation=allocation, baseline=model,
                                family="All 24 matched GRU-model comparisons", **paired(a, series(bt, model), cfg)))
        if allocation != "mean_variance":
            allocations.append(dict(setting=setting, allocation=allocation, baseline="mean_variance",
                                    family="All 8 GRU allocation comparisons",
                                    **paired(a, series(bts[(setting, "mean_variance")], "gru_12w_ens"), cfg)))
        if setting != "3y_uniform":
            training.append(dict(setting=setting, allocation=allocation, baseline="3y_uniform",
                                 family="All 9 GRU training comparisons",
                                 **paired(a, series(bts[("3y_uniform", allocation)], "gru_12w_ens"), cfg)))
    fixed, matched, allocation_tests, training_tests = map(adjust, [rows, matched, allocations, training])
    fixed.to_csv(out / "vs_fixed_baselines.csv", index=False)
    matched.to_csv(out / "vs_matched_models.csv", index=False)
    allocation_tests.to_csv(out / "allocation_effects.csv", index=False)
    training_tests.to_csv(out / "training_effects.csv", index=False)
    primary = perf[perf.strategy == "gru_12w_ens"].copy()
    primary.to_csv(out / "gru_combinations.csv", index=False)
    winners = perf[perf.strategy.isin(PRIMARY)].sort_values("Sharpe", ascending=False).groupby("strategy", sort=False).head(1)
    winners.to_csv(out / "descriptive_best_by_model.csv", index=False)
    # One common scale across all three heatmaps, with every cell reported.
    learned = perf[perf.strategy.isin(PRIMARY)]
    fig, axs = plt.subplots(1, 3, figsize=(12, 5), layout="constrained")
    rule_order = ["mean_variance", "rank_proportional", "shifted_score_proportional"]
    for ax, model in zip(axs, PRIMARY):
        matrix = learned[learned.strategy == model].pivot(index="setting", columns="allocation", values="Sharpe").reindex(index=SETTINGS, columns=rule_order)
        im = ax.imshow(matrix, cmap="viridis", vmin=learned.Sharpe.min(), vmax=learned.Sharpe.max(), aspect="auto")
        ax.set_xticks(range(3), ["Mean-var", "Rank", "Score"], rotation=30)
        ax.set_yticks(range(4), SETTINGS.keys()); ax.set_title(LABELS[model])
        for i in range(4):
            for j in range(3):
                ax.text(j, i, f"{matrix.iloc[i,j]:.3f}", ha="center", va="center", color="white" if matrix.iloc[i,j]<.3 else "black")
    fig.colorbar(im, ax=axs, label="Net Sharpe")
    fig.suptitle("Training x allocation: same universe, costs and caps; equal weight Sharpe 0.422")
    fig.savefig(out / "combination_sharpe.png", dpi=180); plt.close(fig)
    report(primary, perf, winners, fixed, matched, allocation_tests, training_tests, sub, out)
    (out / "validation_summary.json").write_text(json.dumps(dict(portfolio_runs=validations,
        benchmark_paths_identical=True, eligibility_identical=True, signal_ic_unchanged_by_allocation=True,
        original_optimizer_reproduction=controls, exploratory_post_selection=True), indent=2))
    print(primary[["setting", "allocation", "mean_rank_ic", "CAGR", "Sharpe", "Max Drawdown", "Avg Turnover"]].to_string(index=False), flush=True)
    print(f"Completed combinations in {time.perf_counter()-started:.1f}s", flush=True)


def report(primary, perf, winners, fixed, matched, allocation_tests, training_tests, sub, out):
    def display(frame):
        t = frame.copy()
        if "setting" in t: t["setting"] = t.setting.map(SETTING_EN)
        if "allocation" in t: t["allocation"] = t.allocation.map(RULE_EN)
        if "strategy" in t: t["strategy"] = t.strategy.map(LABELS)
        return format_perf(t)
    cols = ["setting", "allocation", "mean_rank_ic", "CAGR", "Sharpe", "Max Drawdown", "Avg Turnover", "EqualWeight Overlap"]
    text = "**Training setting x allocation cross experiment: results and interpretation**\n\n"
    text += "Same 107-week test period; 4 training settings x 3 allocation rules x ML/MLP/GRU, 36 learned strategies in total. Only the allocation is redone; predictions are not retrained. The settings were informed by earlier results, so this is an exploratory combination test, not confirmation on new data.\n\n"
    text += "1-year uniform represents the earlier best IC; 5-year uniform the earlier slightly higher GRU Sharpe; 3-year with a 26-week half-life tests higher IC with lower returns; 3-year uniform is the same-environment control. The original optimizer, rank allocation and shifted-score allocation all keep full investment, a 2% single-stock cap, a 25% sector cap and 10 bps costs.\n\n"
    text += "**All 12 GRU combinations**\n\n" + display(primary[cols])
    text += "\n\n**ML and MLP get the same configuration choices**\n\n"
    text += display(perf[perf.strategy.isin(["ml_ensemble", "mlp_ens"])][["setting", "allocation", "strategy", "mean_rank_ic", "CAGR", "Sharpe", "Max Drawdown", "Avg Turnover"]])
    text += "\n\n**Highest-Sharpe configuration per model, descriptive only (chosen after the fact)**\n\n"
    text += display(winners[["strategy", "setting", "allocation", "CAGR", "Sharpe", "Max Drawdown", "Avg Turnover"]])
    text += "\n\nEqual weight: Sharpe 0.422, CAGR 9.93%; zero-alpha minimum variance: Sharpe 0.355, CAGR 7.11%. The team main run has ML/MLP Sharpe 0.131/0.176; the extra same-platform 3-year control gives 0.121/0.197, so environment differences must not be counted as training gains.\n\n"
    text += "**Each GRU combination vs fixed benchmarks**\n\n"
    text += fixed[["setting", "allocation", "baseline", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "holm_p_value"]].to_markdown(index=False, floatfmt=".4f")
    text += "\n\nMean differences and intervals are annualized decimals (0.01 = 1 percentage point), not CAGR differences. Holm over 12 comparisons per fixed benchmark; both the saved main-run benchmark and the locally retrained benchmark are reported.\n\n"
    text += "**GRU vs ML/MLP with the same training and allocation**\n\n"
    text += matched[["setting", "allocation", "baseline", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "holm_p_value"]].to_markdown(index=False, floatfmt=".4f")
    text += "\n\nThese 24 comparisons are Holm-adjusted together, to separate the GRU advantage from the shared allocation improvement.\n\n"
    text += "**Allocation effect: the same GRU predictions vs the original optimizer**\n\n"
    text += allocation_tests[["setting", "allocation", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "holm_p_value"]].to_markdown(index=False, floatfmt=".4f")
    text += "\n\n**Training effect: vs the 3-year uniform GRU under the same allocation**\n\n"
    text += training_tests[["setting", "allocation", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "holm_p_value"]].to_markdown(index=False, floatfmt=".4f")
    text += "\n\nHolm is applied separately to the 8 allocation effects and the 9 training effects, with an 8-week block bootstrap and 2,000 draws. Sharpe-difference intervals are in the corresponding CSV. Correction cannot remove the selection bias from choosing these settings after seeing test results.\n\n"
    best = primary.loc[primary.Sharpe.idxmax()]
    text += f"**How to present the conclusion**\n\nThe highest-Sharpe GRU combination is {SETTING_EN[best.setting]} + {RULE_EN[best.allocation]}: Sharpe {best.Sharpe:.3f}, CAGR {best.CAGR:.2%}, max drawdown {best['Max Drawdown']:.2%}. This is only the highest point estimate among 12.\n\n"
    equal = fixed[fixed.baseline == "equal_weight"]
    text += f"Of the 12 GRU combinations, {int((primary.Sharpe>.4217391407607399).sum())} have a Sharpe above equal weight; {int(((equal.annual_mean_difference>0)&(equal.holm_p_value<.05)).sum())} have a positive mean-return difference versus equal weight that is significant after Holm correction."
    text += f"Among the 24 same-configuration comparisons with ML/MLP, {int(((matched.annual_mean_difference>0)&(matched.holm_p_value<.05)).sum())} show a significant positive mean-return advantage.\n\n"
    text += "Changing the allocation leaves the IC exactly unchanged. If simple allocation raises Sharpe and holdings are close to equal weight, the improvement may come mostly from removing the original configuration's unfavorable tilts; the near-equal-weight market return should not be credited entirely to predictive ability. If changing the training setting helps little while ML/MLP also improve under the same allocation, one cannot claim that only the GRU or a particular training window works.\n\n"
    text += "**Before and after 2020 (GRU)**\n\n" + display(sub[sub.strategy == "gru_12w_ens"][["setting", "allocation", "period", "CAGR", "Sharpe", "Weeks"]])
    text += "\n\n**Validation**\n\nAll 36 learned strategies and the shared benchmarks pass assertions for full investment, caps, 107 return periods, common valid stocks and benchmark paths; weekly return differences against the four saved original-optimizer results are below 1e-9. Predictions come from the audited training-window and EMA experiments.\n\n"
    text += "![Sharpe grid](combination_sharpe.png)\n\nReproduce with `python scripts/run_combination_study.py`. Design: see [COMBINATION_STUDY_PLAN](../docs/COMBINATION_STUDY_PLAN.md).\n"
    (out / "REPORT.md").write_text(text)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
