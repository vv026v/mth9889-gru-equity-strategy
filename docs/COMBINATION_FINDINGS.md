**Training and allocation combinations: the direct answer**

Done: 4 training settings x 3 allocation rules x 3 models, 36 learned strategies in total. All use the same 107-week test, stock universe, caps and costs; model predictions are read directly from saved results.

**The 12 GRU combinations, after-cost Sharpe**

| setting                    |   Original optimizer |   Rank allocation |   Score allocation |
|:---------------------------|---------------------:|------------------:|-------------------:|
| 1 year, uniform            |                0.262 |             0.437 |              0.432 |
| 3 years, uniform           |                0.182 |             0.423 |              0.423 |
| 5 years, uniform           |                0.267 |             0.417 |              0.431 |
| 3 years, 26-week half-life |                0.137 |             0.379 |              0.403 |

The IC is identical across the three columns for the same training setting. The IC for 1 year, 3 years, 5 years and 3-year EMA is 0.0433, 0.0214, 0.0154 and 0.0347.

**Best-Sharpe configuration per model, after giving ML and MLP the same choices**

| Model        | Configuration                       | CAGR   |   Sharpe |
|:-------------|:------------------------------------|:-------|---------:|
| GRU          | 1 year, uniform + Rank allocation   | 10.46% |    0.437 |
| ML           | 5 years, uniform + Score allocation | 9.99%  |    0.429 |
| MLP          | 5 years, uniform + Score allocation | 9.60%  |    0.419 |
| Equal weight | 100 stocks at about 1% each         | 9.93%  |    0.422 |

These are the highest values picked after seeing all 12 settings, so they cannot be treated as an ex-ante optimum. The team main-run ML/MLP Sharpe is 0.131/0.176, using the original optimizer. Once the allocation changes, traditional ML also gets close to equal weight, so comparing only against the old-allocation baseline would overstate the GRU own contribution.

If strictly fixed to "1-year + rank allocation", GRU/ML/MLP Sharpe is 0.437/0.427/0.378: the gap between models is much smaller than the gap from switching the original optimizer to simple allocation. In the 24 same-configuration comparisons of GRU against ML/MLP, none shows a significant positive mean-return advantage.

**Best combination vs equal weight**

The GRU CAGR is 10.46% against 9.93% for equal weight, about 0.53 percentage points apart; the Sharpe is only 0.015 higher. The annual mean-return difference is +0.66 percentage points, 95% interval [-3.38, +4.56], Holm p = 1.000: there is no reliable evidence of beating equal weight. Max drawdown is -39.95% against -39.18% for equal weight; average turnover is 12.19% against 2.78%. So it is not better on every dimension.

**Answer to the earlier question: is the optimizer the problem?**

Switching the same predictions to simple allocation raises the Sharpe of all three models clearly, so the holdings conversion strongly affects the point estimates; this does not prove a code error. Simple allocation overlaps heavily with equal weight, so it may mainly remove unfavorable tilts of the original configuration.

The 3-year EMA has a higher IC than 3-year uniform, but its Sharpe is still lower in all three columns (original optimizer, rank and score allocation). So among the rules tested, the optimizer alone cannot explain the divergence between EMA IC and returns. The average residual rank IC over all stocks, the weights actually bought and the total stock returns still differ.

1-year uniform is the training setting of the best GRU combination here, but moving from 3 years to 1 year only lifts the Sharpe from 0.423 to 0.437 under rank allocation, and from 0.423 to 0.432 under score allocation: small and not significant. The change from the allocation rule moves the point estimates more.

"1-year GRU + rank allocation" can serve as the representative configuration of this round, with equal weight and same-allocation ML as controls; it cannot be used to claim a stable alpha. The same test period had already been seen, and the current Holm correction cannot remove the selection bias across rounds of research.

**Why the equal-weight line is always zero in slide 5/18**

At each date we compute `strategy wealth / equal-weight wealth - 1`. For equal weight, numerator and denominator are the same number every time, so the result is always 0. The denominator is not the initial capital but the equal-weight account value, which changes over time. Equal weight itself can still make or lose money.

The figure below uses the team main results: the left panel shows true cumulative wealth, where equal weight rises and falls; the right panel shows the same data relative to equal weight, which turns equal weight into the zero line. This is not the same experiment as the new combination curves.

![Absolute vs relative wealth](../results_combinations/equal_weight_zero_explained.png)

The full 36 combinations, sub-period results and all paired tests are in the [full report](../results_combinations/REPORT.md).
