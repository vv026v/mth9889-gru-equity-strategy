"""Readable combination findings plus an explanation of the PPT's zero line."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_combinations"


def main():
    perf = pd.read_csv(OUT / "performance.csv")
    gru = pd.read_csv(OUT / "gru_combinations.csv")
    winners = pd.read_csv(OUT / "descriptive_best_by_model.csv")
    stats = pd.read_csv(OUT / "vs_fixed_baselines.csv")
    rules = ["mean_variance", "rank_proportional", "shifted_score_proportional"]
    settings = ["1y_uniform", "3y_uniform", "5y_uniform", "3y_half26w"]
    names = {"1y_uniform": "1 year, uniform", "3y_uniform": "3 years, uniform", "5y_uniform": "5 years, uniform", "3y_half26w": "3 years, 26-week half-life"}
    rule_names = {"mean_variance": "Original optimizer", "rank_proportional": "Rank allocation", "shifted_score_proportional": "Score allocation"}
    grid = gru.pivot(index="setting", columns="allocation", values="Sharpe").reindex(index=settings, columns=rules)
    grid.index = grid.index.map(names); grid.columns = grid.columns.map(rule_names)
    best = gru.loc[gru.Sharpe.idxmax()]
    ew = perf[perf.strategy == "equal_weight"].iloc[0]
    chosen = stats[(stats.setting == best.setting) & (stats.allocation == best.allocation) & (stats.baseline == "equal_weight")].iloc[0]
    # Independently reconstruct the selected portfolio metrics from weekly returns.
    bt = pd.read_csv(OUT / best.setting / best.allocation / "backtest.csv.gz")
    r = bt[bt.strategy == "gru_12w_ens"]["return"].to_numpy()
    rf = bt[bt.strategy == "gru_12w_ens"].rf.to_numpy()
    np.testing.assert_allclose(np.prod(1+r)**(52/len(r))-1, best.CAGR, atol=1e-12)
    np.testing.assert_allclose(np.mean(r-rf)/np.std(r-rf, ddof=1)*np.sqrt(52), best.Sharpe, atol=1e-12)
    table = []
    for row in winners.itertuples():
        table.append({"Model": {"gru_12w_ens":"GRU", "ml_ensemble":"ML", "mlp_ens":"MLP"}[row.strategy],
                      "Configuration": names[row.setting]+" + "+rule_names[row.allocation],
                      "CAGR": f"{row.CAGR:.2%}", "Sharpe": f"{row.Sharpe:.3f}"})
    table.append({"Model":"Equal weight", "Configuration":"100 stocks at about 1% each", "CAGR":f"{ew.CAGR:.2%}", "Sharpe":f"{ew.Sharpe:.3f}"})
    text = "**Training and allocation combinations: the direct answer**\n\n"
    text += "Done: 4 training settings x 3 allocation rules x 3 models, 36 learned strategies in total. All use the same 107-week test, stock universe, caps and costs; model predictions are read directly from saved results.\n\n"
    text += "**The 12 GRU combinations, after-cost Sharpe**\n\n" + grid.to_markdown(floatfmt=".3f")
    text += "\n\nThe IC is identical across the three columns for the same training setting. The IC for 1 year, 3 years, 5 years and 3-year EMA is 0.0433, 0.0214, 0.0154 and 0.0347.\n\n"
    text += "**Best-Sharpe configuration per model, after giving ML and MLP the same choices**\n\n" + pd.DataFrame(table).to_markdown(index=False)
    text += "\n\nThese are the highest values picked after seeing all 12 settings, so they cannot be treated as an ex-ante optimum. The team main-run ML/MLP Sharpe is 0.131/0.176, using the original optimizer. Once the allocation changes, traditional ML also gets close to equal weight, so comparing only against the old-allocation baseline would overstate the GRU own contribution.\n\n"
    text += "If strictly fixed to \"1-year + rank allocation\", GRU/ML/MLP Sharpe is 0.437/0.427/0.378: the gap between models is much smaller than the gap from switching the original optimizer to simple allocation. In the 24 same-configuration comparisons of GRU against ML/MLP, none shows a significant positive mean-return advantage.\n\n"
    text += f"**Best combination vs equal weight**\n\nThe GRU CAGR is {best.CAGR:.2%} against {ew.CAGR:.2%} for equal weight, about {(best.CAGR-ew.CAGR)*100:.2f} percentage points apart; the Sharpe is only {best.Sharpe-ew.Sharpe:.3f} higher."
    text += f" The annual mean-return difference is {chosen.annual_mean_difference*100:+.2f} percentage points, 95% interval [{chosen.mean_ci_low*100:+.2f}, {chosen.mean_ci_high*100:+.2f}], Holm p = {chosen.holm_p_value:.3f}: there is no reliable evidence of beating equal weight."
    text += f" Max drawdown is {best['Max Drawdown']:.2%} against {ew['Max Drawdown']:.2%} for equal weight; average turnover is {best['Avg Turnover']:.2%} against {ew['Avg Turnover']:.2%}. So it is not better on every dimension.\n\n"
    text += "**Answer to the earlier question: is the optimizer the problem?**\n\n"
    text += "Switching the same predictions to simple allocation raises the Sharpe of all three models clearly, so the holdings conversion strongly affects the point estimates; this does not prove a code error. Simple allocation overlaps heavily with equal weight, so it may mainly remove unfavorable tilts of the original configuration.\n\n"
    text += "The 3-year EMA has a higher IC than 3-year uniform, but its Sharpe is still lower in all three columns (original optimizer, rank and score allocation). So among the rules tested, the optimizer alone cannot explain the divergence between EMA IC and returns. The average residual rank IC over all stocks, the weights actually bought and the total stock returns still differ.\n\n"
    text += "1-year uniform is the training setting of the best GRU combination here, but moving from 3 years to 1 year only lifts the Sharpe from 0.423 to 0.437 under rank allocation, and from 0.423 to 0.432 under score allocation: small and not significant. The change from the allocation rule moves the point estimates more.\n\n"
    text += "\"1-year GRU + rank allocation\" can serve as the representative configuration of this round, with equal weight and same-allocation ML as controls; it cannot be used to claim a stable alpha. The same test period had already been seen, and the current Holm correction cannot remove the selection bias across rounds of research.\n\n"
    text += "**Why the equal-weight line is always zero in slide 5/18**\n\nAt each date we compute `strategy wealth / equal-weight wealth - 1`. For equal weight, numerator and denominator are the same number every time, so the result is always 0. The denominator is not the initial capital but the equal-weight account value, which changes over time. Equal weight itself can still make or lose money.\n\n"
    text += "The figure below uses the team main results: the left panel shows true cumulative wealth, where equal weight rises and falls; the right panel shows the same data relative to equal weight, which turns equal weight into the zero line. This is not the same experiment as the new combination curves.\n\n![Absolute vs relative wealth](../results_combinations/equal_weight_zero_explained.png)\n\n"
    text += "The full 36 combinations, sub-period results and all paired tests are in the [full report](../results_combinations/REPORT.md).\n"
    (ROOT / "docs" / "COMBINATION_FINDINGS.md").write_text(text)
    original = pd.read_csv(ROOT / "results" / "backtest.csv", parse_dates=["signal_date"])
    def wealth(model):
        frame = original[original.strategy == model].sort_values("signal_date")
        return pd.Series((1+frame["return"]).cumprod().to_numpy()*100, index=frame.signal_date)
    equal, model = wealth("equal_weight"), wealth("gru_12w_ens")
    fig, axs = plt.subplots(1,2,figsize=(11,4.3), layout="constrained")
    axs[0].plot(equal.index, equal, color="#E69F00", label="Equal weight")
    axs[0].plot(model.index, model, color="#0072B2", label="GRU")
    axs[0].set_title("Absolute wealth: same starting capital of 100")
    axs[0].set_ylabel("Portfolio wealth")
    axs[1].plot(equal.index,(equal/equal-1)*100,color="#E69F00",ls="--",label="Equal weight / itself - 1")
    axs[1].plot(model.index,(model/equal-1)*100,color="#0072B2",label="GRU / equal weight - 1")
    axs[1].set_title("Relative wealth: equal weight is the moving reference")
    axs[1].set_ylabel("Relative wealth (%)")
    for ax in axs:
        ax.legend(fontsize=8); ax.grid(alpha=.25); ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Existing main results: the zero line does not mean zero investment return")
    fig.savefig(OUT / "equal_weight_zero_explained.png",dpi=180); plt.close(fig)
    print("Wrote combination findings and PPT explanation; selected returns verified independently")


if __name__ == "__main__":
    main()
