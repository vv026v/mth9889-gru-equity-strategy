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
    names = {"1y_uniform": "1年不加权", "3y_uniform": "3年不加权", "5y_uniform": "5年不加权", "3y_half26w": "3年/半年半衰期"}
    rule_names = {"mean_variance": "原优化器", "rank_proportional": "排名配仓", "shifted_score_proportional": "分数配仓"}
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
        table.append({"模型": {"gru_12w_ens":"GRU", "ml_ensemble":"ML", "mlp_ens":"MLP"}[row.strategy],
                      "配置": names[row.setting]+"＋"+rule_names[row.allocation],
                      "CAGR": f"{row.CAGR:.2%}", "Sharpe": f"{row.Sharpe:.3f}"})
    table.append({"模型":"股票等权", "配置":"100只股票各约1%", "CAGR":f"{ew.CAGR:.2%}", "Sharpe":f"{ew.Sharpe:.3f}"})
    text = "**训练与配仓组合：直接回答**\n\n"
    text += "已完成4个训练设置×3种配仓×3个模型，共36个学习策略。全部使用相同107周测试、股票池、上限、成本，模型预测直接读取已保存结果。\n\n"
    text += "**GRU的12个组合，表内为扣费后Sharpe**\n\n" + grid.to_markdown(floatfmt=".3f")
    text += "\n\n相同训练设置在三列中的IC完全一样。1年、3年、5年、3年EMA的IC分别为0.0433、0.0214、0.0154、0.0347。\n\n"
    text += "**给ML、MLP同样的选择机会后，各自最高Sharpe配置**\n\n" + pd.DataFrame(table).to_markdown(index=False)
    text += "\n\n这些是看完12组后各自挑出的最高数值，不能当成事前固定的最优模型。团队原始main的ML/MLP Sharpe为0.131/0.176；它们使用原优化器。改配仓后传统ML也接近等权，因此仅与旧配仓基线比，会夸大GRU自身的贡献。\n\n"
    text += "如果严格固定为“1年＋排名配仓”，GRU/ML/MLP的Sharpe分别为0.437/0.427/0.378，模型差距远小于从原优化器切到简单配仓的差距。24项同配置GRU对ML/MLP比较，没有显著正均值收益优势。\n\n"
    text += f"**最高组合与等权**\n\nGRU的CAGR为{best.CAGR:.2%}，等权{ew.CAGR:.2%}，相差约{(best.CAGR-ew.CAGR)*100:.2f}个百分点；Sharpe只高{best.Sharpe-ew.Sharpe:.3f}。"
    text += f"年化平均收益差为{chosen.annual_mean_difference*100:+.2f}个百分点，95%区间[{chosen.mean_ci_low*100:+.2f},{chosen.mean_ci_high*100:+.2f}]，Holm p={chosen.holm_p_value:.3f}，没有可靠战胜等权的证据。"
    text += f"最大回撤{best['Max Drawdown']:.2%}，等权{ew['Max Drawdown']:.2%}；平均换手{best['Avg Turnover']:.2%}，等权{ew['Avg Turnover']:.2%}。因此不是所有维度都优于等权。\n\n"
    text += "**对之前‘是不是优化器的问题’的回答**\n\n"
    text += "同一预测换简单配仓，三个模型的Sharpe都明显上升，说明持仓转换对点估计影响很大；这不等于证明代码有错。简单配仓与等权的重合度很高，可能主要减少原配置的不利倾斜。\n\n"
    text += "三年EMA虽然IC比三年不加权高，但在原优化器、排名、分数配仓三列的Sharpe仍然全部更低。因此，在已测试的规则中，不能只用原优化器解释EMA的IC/收益背离。全股票平均残差Rank IC、实际买入权重和股票总收益之间仍有区别。\n\n"
    text += "一年不加权是此次GRU最高组合的训练设置，但从三年换一年，在排名配仓下Sharpe只从0.423到0.437；在分数配仓下从0.423到0.432，改善很小且不显著。相比之下，配仓改变带来的点估计变化更大。\n\n"
    text += "可以把“一年GRU＋排名配仓”作为本轮探索的代表配置，保留等权及同配仓ML对照；不能据此宣称发现稳定alpha。此前已看过同一测试期，当前Holm校正也无法消除跨轮研究的选择偏差。\n\n"
    text += "**PPT 5/18为什么等权始终为0**\n\n每一个时点都计算 `策略当时净值 / 等权当时净值 - 1`。等权的分子与分母每次都是同一个数，所以始终为0。分母不是初始资金，而是随时间变化的等权账户价值。它自身仍可赚钱或亏钱。\n\n"
    text += "下图使用团队main原结果：左图显示真实累计财富，等权会涨跌；右图将同一批数据改为相对等权，等权成为零线。这与本次新组合的曲线不是同一个实验。\n\n![Absolute vs relative wealth](../results_combinations/equal_weight_zero_explained.png)\n\n"
    text += "完整36组、分段表现和所有配对检验见 [完整报告](../results_combinations/REPORT_ZH.md)。\n"
    (ROOT / "docs" / "COMBINATION_FINDINGS_ZH.md").write_text(text)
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
