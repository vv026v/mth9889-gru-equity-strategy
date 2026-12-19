# v1 reference run

The unchanged v1 pipeline (`main` branch, commit `15291d9`) re-run locally on Windows / Python 3.11
before any v2 change. It reproduces the committed v1 numbers (neural models exactly; ML baseline within
0.002 Sharpe). Kept so v2 can re-trade the saved v1 scores (`predictions.csv.gz`) for the attribution
analysis. `signal_metrics.csv` is recomputed with the v2 IC summary, which counts undefined-IC dates
separately instead of as negative.
