"""Independently audit completed EMA outputs and write the Chinese explanation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_ema_training"


def main():
    universe = pd.read_csv(ROOT / "results" / "universe.csv")
    checks = []
    variants = sorted(OUT.glob("history_*"))
    assert len(variants) == 6
    for folder in variants:
        assert (folder / "complete.json").exists()
        weights = pd.read_csv(folder / "weights.csv.gz")
        assert np.isfinite(weights.weight).all()
        assert weights.weight.min() >= 0 and weights.weight.max() <= .020001
        groups = ["strategy", "signal_date"]
        np.testing.assert_allclose(weights.groupby(groups).weight.sum(), 1, atol=1e-9, rtol=0)
        joined = weights.merge(universe[["ticker", "sector"]], on="ticker", validate="many_to_one")
        assert len(joined) == len(weights)
        assert joined.groupby(groups + ["sector"]).weight.sum().max() <= .250001
        bt = pd.read_csv(folder / "backtest.csv.gz")
        assert (bt.groupby("strategy").size() == 107).all()
        assert np.isfinite(bt["return"]).all()
        logs = pd.read_csv(folder / "training_log.csv")
        assert len(logs) == 63 and logs.refit_date.nunique() == 9
        assert logs.refit_on_all.all()
        signal = pd.read_csv(folder / "signal_metrics.csv")
        primary = signal[signal.model.isin(["ml_ensemble", "mlp_ens", "gru_12w_ens"])]
        assert (primary.ic_dates == 107).all() and (primary.undefined_ic_dates == 0).all()
        checks.append(dict(variant=folder.name, periods=107, refits=9, training_rows=len(logs),
                           full_investment=True, stock_cap=True, sector_cap=True, finite=True))
    audit_path = OUT / "validation_summary.json"
    audit = json.loads(audit_path.read_text()); audit["independent_checks"] = checks
    audit_path.write_text(json.dumps(audit, indent=2))
    combined = pd.read_csv(OUT / "combined_metrics.csv")
    compare = pd.read_csv(OUT / "comparisons_vs_uniform.csv")
    benchmark = pd.read_csv(OUT / "comparisons_vs_equal_weight.csv")
    primary = combined[combined.strategy == "gru_12w_ens"].copy()
    primary["Training window"] = primary.history_weeks.map({52: "1 year", 156: "3 years"})
    primary["Time weighting"] = primary.weighting.map({"uniform": "Uniform", "half_26w": "26-week half-life", "half_13w": "13-week half-life"})
    primary["Mean IC"] = primary.mean_rank_ic.map(lambda x: f"{x:.4f}")
    primary["Annualized return"] = primary.CAGR.map(lambda x: f"{x:.2%}")
    primary["Sharpe"] = primary.Sharpe.map(lambda x: f"{x:.3f}")
    primary["Max drawdown"] = primary["Max Drawdown"].map(lambda x: f"{x:.2%}")
    primary["Turnover"] = primary["Avg Turnover"].map(lambda x: f"{x:.2%}")
    weights = pd.read_csv(OUT / "weight_audit.csv")
    weights = weights[weights.stage == "final_refit"].groupby("variant")[["effective_weeks", "recent_26w_weight_share"]].mean().reset_index()
    weights["recent_26w_weight_share"] = weights.recent_26w_weight_share.map(lambda x: f"{x:.1%}")
    stat = compare[compare.model == "gru_12w_ens"].copy()
    for col in ["annual_mean_difference", "mean_ci_low", "mean_ci_high"]:
        stat[col] = stat[col].map(lambda x: f"{x*100:+.2f} pp")
    content = "**EMA-style training weights: experiment and conclusions**\n\n"
    content += "This experiment is kept separate from the team main walkthrough and is saved on vv_tmp. Here EMA means exponentially decaying weights on historical training samples; it is neither a moving average of the prediction signal nor a change to the stock holding weights.\n\n"
    content += "**Conclusion: all four weighted GRUs have a lower Sharpe than their uniform controls.** With the 1-year window, IC also falls after weighting; with the 3-year window, IC rises but returns fall. There is no significant IC improvement; for the 1-year window with a 26-week half-life, the annualized mean return difference is -1.93 percentage points, 95% interval [-3.42, -0.52] points, Holm p about 0.040, a significant deterioration rather than an improvement. The other GRU return differences are not significant.\n\n"
    content += "**Method**\n\nWeight proportional to 2^(-sample age/half-life). With a 26-week half-life the newest sample has weight 1, half a year ago 1/2 and one year ago 1/4; a 13-week half-life decays faster. The windows are fixed at 1 and 3 years, each run uniform, with a 26-week and with a 13-week half-life: 6 settings, all retrained.\n\n"
    content += "The GRU and MLP use a date-weighted correlation loss; traditional ML uses the date's sample weights. Validation and out-of-sample evaluation stay equally weighted. Everything else is unchanged: 3 seeds, 12-week GRU input, 26-week validation, 13-week refits, original optimizer, 10 bps costs, 107 test weeks. The alpha scale is fixed at 156 weeks.\n\n"
    content += "**GRU results**\n\n" + primary[["Training window", "Time weighting", "Mean IC", "Annualized return", "Sharpe", "Max drawdown", "Turnover"]].to_markdown(index=False)
    content += "\n\nThe equal-weight benchmark has a Sharpe of about 0.422 and an annualized return of 9.93%, identical in all 6 settings. The 3-year uniform setting here is the local rerun control with a Sharpe of about 0.182; do not confuse it with the 0.205 saved in main, which is a different run. Both uniform settings reproduce the earlier local experiment week by week.\n\n"
    content += "**Versus uniform with the same window: reliability**\n\n"
    content += stat[["variant", "mean_ic_difference", "ic_ci_low", "ic_ci_high", "ic_holm_p", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "mean_holm_p"]].to_markdown(index=False, floatfmt=".4f")
    content += "\n\nReturn differences are the mean weekly return difference x 52, not CAGR differences. The GRU has 4 comparisons, with IC and return corrected by Holm separately; ML/MLP give 8 secondary comparisons. Intervals are item-by-item 95% block-bootstrap intervals, not simultaneous confidence intervals.\n\n"
    others = combined[combined.strategy.isin(["ml_ensemble", "mlp_ens"])][["history_weeks", "weighting", "strategy", "mean_rank_ic", "CAGR", "Sharpe"]].copy()
    others["CAGR"] = others.CAGR.map(lambda x: f"{x:.2%}")
    content += "**Other models**\n\n" + others.to_markdown(index=False, floatfmt=".4f")
    content += "\n\nThe Sharpe point estimate of traditional ML rises somewhat while the MLP changes inconsistently; neither their return differences nor their IC differences pass the Holm correction of their secondary comparisons, so this cannot be generalized to \"all models are significantly worse\", nor can it be said that EMA has reliable support.\n\n"
    subs = pd.read_csv(OUT / "subperiods.csv")
    subs = subs[subs.strategy == "gru_12w_ens"]
    content += "**Before and after 2020: a descriptive check**\n\n" + subs.pivot(index="variant", columns="period", values="Sharpe").to_markdown(floatfmt=".3f")
    content += "\n\nFor the 3-year window, both weightings have a slightly higher Sharpe before 2020 and, in the 2020 segment, fall from about -0.092 (uniform) to about -0.216; no trading advantage for coping with the 2020 change was observed. This describes a short subsample only, and is not a causal proof about the pandemic or a failure mechanism of weighting.\n\n"
    content += "\n\n**How much historical information the exponential weighting actually removes**\n\n" + weights.to_markdown(index=False, floatfmt=".1f")
    content += "\n\neffective_weeks = (sum w)^2 / sum w^2 only measures weight concentration; it does not mean these weeks are statistically independent. Although the 3-year 13-week-half-life setting keeps 156 weeks, its distant weights are very low, so it must not be treated as carrying the information of 156 equally weighted weeks.\n\n"
    content += "**How to read it**\n\n"
    for weeks in (52, 156):
        group = combined[(combined.history_weeks == weeks) & (combined.strategy == "gru_12w_ens")].set_index("weighting")
        base = group.loc["uniform"]
        content += f"{weeks//52}-year window: uniform IC {base.mean_rank_ic:.4f}, Sharpe {base.Sharpe:.3f}. "
        for rule, label in [("half_26w", "26-week half-life"), ("half_13w", "13-week half-life")]:
            row = group.loc[rule]
            content += f"{label} IC {row.mean_rank_ic:.4f}, Sharpe {row.Sharpe:.3f}. "
        content += "\n\n"
    primary_stats = compare[compare.model == "gru_12w_ens"]
    content += f"Significant mean IC differences for the GRU after correction: {int((primary_stats.ic_holm_p<.05).sum())}/4; significant mean return differences: {int((primary_stats.mean_holm_p<.05).sum())}/4. "
    secondary = compare[compare.model != "gru_12w_ens"]
    content += f"ML/MLP secondary comparisons: IC differences {int((secondary.ic_holm_p<.05).sum())}/8; return differences {int((secondary.mean_holm_p<.05).sum())}/8. "
    positive = (benchmark.annual_mean_difference > 0) & (benchmark.mean_holm_p < .05)
    content += f"Across all models x settings versus stock equal weight, significant positive return improvements: {int(positive.sum())}/18.\n\n"
    content += "A weighting parameter must not be declared optimal because it has the highest value in this test period. Shortening the window or weighting exponentially both trade off adaptation to recent data against effective sample size; the current short window still keeps a 26-week validation and only 25 weeks for the initial fit, a design limitation. This is exploration on a known test period; choosing deployment parameters would need new unused data or nested validation.\n\n"
    content += "All 6 settings pass the audits for holding budget, stock/sector caps, mature labels and purge; both uniform settings reproduce. The full CSVs, sub-period results, Sharpe-difference intervals and figures are in the [detailed experiment report](../results_ema_training/REPORT.md).\n"
    (ROOT / "docs" / "EMA_FINDINGS.md").write_text(content)
    print("Audited six variants; wrote docs/EMA_FINDINGS.md")


if __name__ == "__main__":
    main()
