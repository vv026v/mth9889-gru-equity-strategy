# 更简单的配仓规则实验（vv_tmp）

基于main `057b532` 的保存分数，未重新训练，也没有从新训练窗口中挑最好模型。

## 规则

- mean_variance：原均值—方差及L2惩罚。
- rank_proportional：每周从低到高排为1到N，按排名比例分配；并列取平均排名。
- shifted_score_proportional：使用原组合代码的标准化、±3截断分数，平移+3.01后按比例分配。
- 两种简单规则均用比例水位分配满足满仓、单股2%、行业25%，不使用协方差目标或期望alpha尺度。
- 所有策略保持相同股票、时点、10bps成本和漂移换手口径，建仓清仓仍收费。等权与零alpha最小方差作为共同基准。

## 结果

| allocation                 | strategy     | CAGR   |   Sharpe | Max Drawdown   | Avg Turnover   |   Names Held |   EqualWeight Overlap |
|:---------------------------|:-------------|:-------|---------:|:---------------|:---------------|-------------:|----------------------:|
| mean_variance              | ml_ensemble  | 1.39%  |    0.131 | -40.15%        | 30.41%         |       53.523 |                 0.516 |
| mean_variance              | mlp_ens      | 2.66%  |    0.176 | -37.60%        | 28.48%         |       53.308 |                 0.516 |
| mean_variance              | gru_12w_ens  | 3.46%  |    0.205 | -35.84%        | 15.66%         |       52.935 |                 0.514 |
| mean_variance              | equal_weight | 9.93%  |    0.422 | -39.18%        | 2.78%          |      100     |                 1     |
| mean_variance              | min_variance | 7.11%  |    0.355 | -32.10%        | 8.06%          |       56.57  |                 0.531 |
| rank_proportional          | ml_ensemble  | 9.68%  |    0.412 | -40.81%        | 27.33%         |      100     |                 0.753 |
| rank_proportional          | mlp_ens      | 9.14%  |    0.398 | -40.24%        | 23.48%         |      100     |                 0.753 |
| rank_proportional          | gru_12w_ens  | 10.17% |    0.432 | -38.83%        | 13.25%         |      100     |                 0.754 |
| rank_proportional          | equal_weight | 9.93%  |    0.422 | -39.18%        | 2.78%          |      100     |                 1     |
| rank_proportional          | min_variance | 7.11%  |    0.355 | -32.10%        | 8.06%          |       56.57  |                 0.531 |
| shifted_score_proportional | ml_ensemble  | 10.23% |    0.43  | -39.97%        | 15.54%         |      100     |                 0.876 |
| shifted_score_proportional | mlp_ens      | 9.67%  |    0.415 | -39.64%        | 13.57%         |      100     |                 0.871 |
| shifted_score_proportional | gru_12w_ens  | 10.17% |    0.431 | -38.96%        | 7.91%          |      100     |                 0.866 |
| shifted_score_proportional | equal_weight | 9.93%  |    0.422 | -39.18%        | 2.78%          |      100     |                 1     |
| shifted_score_proportional | min_variance | 7.11%  |    0.355 | -32.10%        | 8.06%          |       56.57  |                 0.531 |

## 相对原配仓规则的成对比较

| model       | strategy                   | annual_mean_difference   | mean_ci_low   | mean_ci_high   |   holm_p_value |
|:------------|:---------------------------|:-------------------------|:--------------|:---------------|---------------:|
| ml_ensemble | rank_proportional          | +8.86 pp                 | +1.07 pp      | +17.63 pp      |          0.105 |
| ml_ensemble | shifted_score_proportional | +9.25 pp                 | +2.44 pp      | +16.97 pp      |          0.06  |
| mlp_ens     | rank_proportional          | +7.14 pp                 | -0.51 pp      | +15.92 pp      |          0.105 |
| mlp_ens     | shifted_score_proportional | +7.61 pp                 | +0.88 pp      | +15.53 pp      |          0.105 |
| gru_12w_ens | rank_proportional          | +7.37 pp                 | -0.58 pp      | +16.19 pp      |          0.13  |
| gru_12w_ens | shifted_score_proportional | +7.38 pp                 | -0.03 pp      | +15.65 pp      |          0.13  |

GRU的两项配仓比较构成主要Holm族；MLP和ML的四项为次要族。平均收益差区间是逐项区间，Sharpe差区间另见CSV。
对等权和零alpha组合的检验见significance_vs_benchmarks.csv，按每个基准对全部模型×规则校正。

## 怎样理解

同一分数的IC完全不变，变化来自分数到权重的转换。简单配仓通常更接近等权、持股更多；若表现改善，不能直接归因于预测能力增强。
同时检查EqualWeight Overlap、换手和相对等权的收益差；若只是更接近等权，可能主要减少了原有集中风险与交易成本。
比较同时移除了原来的协方差优化和alpha尺度，不是单一风险厌恶系数的纯效应。
这仍是同一已知测试期的探索性实验，不能按最高Sharpe事后宣布新规则最优。

## 验证

原优化器重交易与main逐周收益差小于1e-5；实际差见baseline_reproduction.csv。三套规则的等权、最小方差及市场逐周收益完全一致。
股票与行业约束、满仓、时间排序均检查；环境见environment.json。

![Allocation](allocation_comparison.png)

复现：`python scripts/run_sensitivity_study.py --part allocations`。主线results和幻灯片未更改。
