**Training setting x allocation method: cross-experiment design**

New results appear only on vv_tmp. This is an exploration on a test period that has already been seen. The settings were chosen with reference to earlier test results, so this is neither parameter selection on unseen data nor independent confirmation.

Four existing settings are chosen: 1-year uniform (the highest earlier GRU IC); 5-year uniform (the slightly higher earlier GRU Sharpe); 3-year with a 26-week half-life (higher IC but lower return under the original allocation); and 3-year uniform (same-platform control).
The saved ML, MLP and 3-seed GRU predictions are read directly: nothing is retrained and no prediction is changed. Each setting is crossed with three allocation rules (original mean-variance, rank-proportional, shifted-score-proportional), giving 36 learned strategies, 12 of them GRUs.

Everything uses the same 107 weeks, stock universe, 2% single-stock and 25% sector caps, 10 bps costs, and the same initial/final trade and drifted-turnover accounting.
The original mean-variance rule keeps the Ledoit-Wolf covariance and the 156-week fixed alpha-calibration scale; the simple rules have no covariance objective but keep the holding constraints. The equal-weight and zero-alpha minimum-variance paths must agree week by week.

Four kinds of comparison are made, and all results are kept rather than only the highest:

- Against the fixed benchmarks the user specified: all 12 GRUs against the team main-run saved ML, MLP and equal weight, with a Holm correction over the 12 mean-return tests per benchmark; same-platform 3-year uniform ML/MLP are listed as extra fixed benchmarks.
- A fair same-configuration comparison: each GRU against ML and MLP with the same training window, time weighting and allocation method, 24 tests in one Holm family.
- Allocation effect: the two simple allocations of the same GRU predictions against the original optimizer, 8 tests in one Holm family.
- Training effect: under each allocation, the other three GRU training settings against 3-year uniform, 9 tests in one Holm family.

Paired 8-week block bootstrap with 2,000 draws; the mean difference is the weekly mean return difference x 52, and the Sharpe difference gets its own interval. All tests are descriptive and exploratory; within-family correction cannot remove the bias from repeatedly studying and selecting configurations on the same test period.

Recorded: IC, CAGR, Sharpe, max drawdown, volatility, turnover, number of holdings, holdings overlap with equal weight, and performance before and after 2020. Checks: reproduction of the original optimizer, IC unchanged when the same predictions are allocated differently, consistent shared benchmark paths, and full investment with the caps respected. The highest-Sharpe configuration of ML/MLP is descriptive only; an after-the-fact winner is not treated as a fixed ex-ante benchmark.
