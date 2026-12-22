# Time-exponential weighting of training samples

Run separately on vv_tmp; main, lding, Rose and the original slides are not modified.

Six fixed settings: training window of 52 or 156 weeks, each with uniform weights, a 26-week half-life or a 13-week half-life.
The weight is 2^(-age_weeks / half_life), normalized to a mean of 1 over the whole training set.
A date's age comes from the continuous weekly panel index; all stocks on the same date get the same weight. The neural networks use a date-weighted correlation loss;
ElasticNet, RF and XGBoost use the corresponding date's sample_weight.
Neural-network minibatches use weights normalized over the whole training set and are not renormalized within each batch, which would cancel the date weights.
The initial fit and the final full-window refit are both weighted. The validation period stays equally weighted: the networks still choose the epoch by validation Pearson correlation,
and ElasticNet still chooses its penalty by validation rank IC. The final out-of-sample rank IC and return evaluation are equally weighted.

Kept as before: the 26-week validation, mature-label filtering, purge, 13-week refits, 12-week GRU input, 3 seeds,
107 test holding periods, the original mean-variance optimizer, 52-week covariance, 2% stock cap, 25% sector cap and 10 bps costs.
The alpha residual scale is fixed at 156 weeks and does not change with the training window or weighting rule. ML / MLP / GRU are all run;
the GRU is the primary comparison and the other models are secondary. The two uniform settings are rerun and checked against the earlier local history experiment.

Primary comparisons: each window's two weighting rules against that window's uniform setting, 4 GRU tests; ML/MLP give 8 secondary comparisons.
The mean return difference uses a paired 8-week block bootstrap with 2,000 draws and a within-family Holm correction; Sharpe differences get an interval.
The mean IC difference uses the same block bootstrap and Holm correction separately; return significance must not be mistaken for IC significance.
Performance and tests of each model against the stock equal-weight benchmark are also reported. Before/after-2020 subsamples are reported but not used to choose parameters.

This is an exploratory sensitivity experiment on a test period that has already been seen. The half-lives were fixed before the run and not optimized on test performance.
The comparison does not include simple allocation, so that training and holding rules are not changed at the same time. Time weighting is not smoothing of the prediction signal
and does not change the GRU input sequence length. Short windows still have a half-year validation and only 25 weeks of initial training, an inherited design limitation.
