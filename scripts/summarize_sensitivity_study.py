"""Build a concise Chinese interpretation from the completed study outputs."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
H=ROOT/"results_training_windows"
A=ROOT/"results_simple_allocation"
hp=pd.read_csv(H/"performance.csv")
hs=pd.read_csv(H/"significance_vs_3y.csv")
sub=pd.read_csv(H/"subperiods.csv")
ap=pd.read_csv(A/"performance.csv")
asig=pd.read_csv(A/"significance_vs_mean_variance.csv")
bsig=pd.read_csv(A/"significance_vs_benchmarks.csv")

hist=[]
for weeks in [52,156,260]:
    r=hp[(hp.history_weeks==weeks)&(hp.strategy=="gru_12w_ens")].iloc[0]
    ic=pd.read_csv(H/f"history_{weeks}w"/"signal_metrics.csv").set_index("model").loc["gru_12w_ens","mean_rank_ic"]
    before=sub[(sub.history_weeks==weeks)&(sub.strategy=="gru_12w_ens")&(sub.period=="before_2020")].iloc[0]
    after=sub[(sub.history_weeks==weeks)&(sub.strategy=="gru_12w_ens")&(sub.period=="2020")].iloc[0]
    hist.append({"历史窗口":f"{weeks//52}年", "CAGR":f"{r.CAGR:.2%}","Sharpe":f"{r.Sharpe:.3f}",
                 "rank IC":f"{ic:.4f}","最大回撤":f"{r['Max Drawdown']:.2%}",
                 "2020前Sharpe":f"{before.Sharpe:.3f}","2020子样本Sharpe":f"{after.Sharpe:.3f}"})
hist_table=pd.DataFrame(hist).to_markdown(index=False)
primary_h=hs[hs.model=="gru_12w_ens"]
history_significance=[]
for _,r in primary_h.iterrows():
    history_significance.append(f"- {int(r.strategy)//52}年相对3年：年化平均收益差 {r.annual_mean_difference:+.2%}，"
      f"95%区间 [{r.mean_ci_low:+.2%}, {r.mean_ci_high:+.2%}]，Holm p={r.holm_p_value:.3f}。")
rules={"mean_variance":"原均值—方差","rank_proportional":"排名比例","shifted_score_proportional":"平移分数比例"}
alloc=[]
for key,label in rules.items():
    r=ap[(ap.allocation==key)&(ap.strategy=="gru_12w_ens")].iloc[0]
    alloc.append({"规则":label,"CAGR":f"{r.CAGR:.2%}","Sharpe":f"{r.Sharpe:.3f}",
                  "最大回撤":f"{r['Max Drawdown']:.2%}","换手":f"{r['Avg Turnover']:.2%}",
                  "等权重合":f"{r['EqualWeight Overlap']:.1%}"})
r=ap[(ap.allocation=="mean_variance")&(ap.strategy=="equal_weight")].iloc[0]
alloc.append({"规则":"等权基准","CAGR":f"{r.CAGR:.2%}","Sharpe":f"{r.Sharpe:.3f}",
              "最大回撤":f"{r['Max Drawdown']:.2%}","换手":f"{r['Avg Turnover']:.2%}","等权重合":"100%"})
alloc_table=pd.DataFrame(alloc).to_markdown(index=False)
alloc_significance=[]
for _,r in asig[asig.model=="gru_12w_ens"].iterrows():
    alloc_significance.append(f"- {rules[r.strategy]}相对原规则：年化平均收益差 {r.annual_mean_difference:+.2%}，"
      f"95%区间 [{r.mean_ci_low:+.2%}, {r.mean_ci_high:+.2%}]，Holm p={r.holm_p_value:.3f}。")
baseline=hp[(hp.history_weeks==156)&(hp.strategy=="gru_12w_ens")].Sharpe.iloc[0]
history_detected=(primary_h.holm_p_value<.05).any()
allocation_detected=(asig[asig.model=="gru_12w_ens"].holm_p_value<.05).any()
summary=f"""# 新增实验怎么讲：训练历史长度与简单配仓

分支：`vv_tmp`。基于 main `057b532`，没有改 main、lding、Rose，也没有替换原PPT。
两组都是已看过测试期之后增加的探索性分析，不是独立新样本确认。

## 一、训练历史：不是GRU输入序列长度

输入固定12周、21特征；改变用于训练与验证的成熟历史标签窗口为52/156/260周。
固定26周验证与purge，选轮数后重训全部成熟标签。每组3种子，9次更新，相同107个持有期。
五年组首个窗口只有251周，后续260周。固定156周alpha尺度和52周协方差。

{hist_table}

{chr(10).join(history_significance)}

主要GRU对照中，{'存在通过5% Holm门槛的均值差；仍需独立样本复核' if history_detected else '没有均值差通过5% Holm门槛，不能按点估计挑出已确认最优窗口'}。
2020分段用来解释结果，不能把一次短期改善当作已证明适应市场状态变化。

### 为什么三年组不是PPT中的0.205？

本实验在本机把三组模型一起重新训练，三年GRU为 {baseline:.3f}；PPT保存的main为0.205。
平台和依赖栈不同，部分验证早停轮数也不同；没有把这些差异归因为某一个因素。
比较历史长度必须以同环境三年重跑为对照，不能把新一年或五年与另一环境的旧模型直接作因果比较。
环境、早停记录与逐周差异已保存。配仓实验则直接复用main保存分数，所以原规则仍精确重现0.205。

![历史长度](../results_training_windows/training_windows.png)

## 二、同样的GRU分数，简化配仓后发生什么？

排名比例：股票从低到高排1—100，按排名比例买入；平移分数比例：标准化、截断到±3的分数加3.01后按比例分配。
若碰到上限，用比例水位分配满足单股2%、行业25%；满仓、多头和10bps成本均不变。
这两种规则不使用协方差来选择股票权重。ML、MLP也做了同样对照，完整表在详细报告。

{alloc_table}

{chr(10).join(alloc_significance)}

主要GRU配仓对照中，{'有均值差通过5% Holm门槛' if allocation_detected else '相对原规则的均值差仍未通过5% Holm门槛'}。
两种简单GRU相对等权的均值差分别只有约0.14和0.15个百分点/年，Holm p均为1.000。
提高的Sharpe点估计不等于显著战胜等权，也不能把收益增加直接称作信号预测能力增强——输入分数与IC完全没有变。

### 更接近等权，是重要线索

原GRU组合与等权的权重重合约51%；排名法约75%；平移分数法约87%。
简单规则持有100只股票，原优化器约53只；平移分数法换手从约15.7%降到7.9%。
与此同时，简单规则年化波动率升到约28.7%—28.8%（原24.6%），最大回撤从约−35.8%变为约−38.8%至−39.0%。
因此它不是在所有风险收益指标上都更好。结果与减少集中押注、更接近等权、降低成本的解释一致，但没有把各机制逐一因果分解。

![配仓比较](../results_simple_allocation/allocation_comparison.png)

## 三、对原PPT结论的影响

不能再把包括新增规则在内的全部实验概括为“没有任何模型的Sharpe高于等权”：简单GRU的点估计确实略高于等权。
可以改成：**没有获得可靠战胜等权的证据；模型表现取决于分数到权重的转换，原优化器下的弱表现不能完全归因于预测模型。**

建议新增两张备份页，先展示表格与图，再解释不确定性：

1. **Does more training history help?** 强调训练历史与输入长度不同；展示同环境对照；不要事后挑最佳年数。
2. **Does simpler allocation help?** 展示同分数的配仓差异；并列等权、回撤、换手和权重重合；不要只展示较高Sharpe。

没有修改原演示文稿；这是可供团队决定是否纳入的新增材料。

## 四、完整证据与复现

- [训练窗口详细报告](../results_training_windows/REPORT_ZH.md)
- [简单配仓详细报告](../results_simple_allocation/REPORT_ZH.md)
- [实验设计](WINDOW_ALLOCATION_STUDY_PLAN.md)
- [运行脚本](../scripts/run_sensitivity_study.py)
- [简单配仓实现](../src/equity/simple_allocation.py)

测试40项通过；完整结果另做标签成熟、purge、共同基准一致性、107周样本数、满仓、股票和行业上限核对。
原优化器按保存分数重交易与main逐周收益最大差约2.3e-13；核对文件在baseline_reproduction.csv。
所有p值针对平均收益差；区间是逐项bootstrap区间，Holm校正的是相应比较族的p值。
"""
(ROOT/"docs"/"SENSITIVITY_FINDINGS_ZH.md").write_text(summary)
print(summary)
