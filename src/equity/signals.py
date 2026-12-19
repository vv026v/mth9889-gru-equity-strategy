"""Score standardization, ensembling and information-coefficient (IC) helpers."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def standardize_scores(scores):
    """Cross-sectional z-score clipped to +/-3; a constant vector maps to zeros."""
    a = np.asarray(scores, dtype=float)
    sd = np.nanstd(a)
    if not np.isfinite(sd) or sd < 1e-10:
        return np.where(np.isfinite(a), 0.0, np.nan)
    return np.clip((a - np.nanmean(a)) / sd, -3, 3)


def score_ensemble(score_rows):
    """Average of standardized member scores for one date.

    Raw averaging weights members by their prediction dispersion, so a heavily
    regularized member (or a constant one) silently drops out or dominates.
    Standardizing first gives every informative member equal weight.
    """
    return np.mean([standardize_scores(s) for s in score_rows], axis=0)


def rank_ic_by_date(predictions, targets, groups):
    """Within-date Spearman IC; NaN where either side is constant or too small."""
    frame = pd.DataFrame({"p": predictions, "y": targets, "g": groups}).dropna()
    out = {}
    for g, d in frame.groupby("g", sort=True):
        if len(d) < 5 or d.p.nunique() < 2 or d.y.nunique() < 2:
            out[g] = np.nan
        else:
            out[g] = spearmanr(d.p, d.y).statistic
    return pd.Series(out, dtype=float)


def ic_summary(ics):
    """Summaries over dates with a defined IC; undefined dates are counted, not
    silently treated as negative."""
    ics = pd.Series(ics, dtype=float)
    valid = ics.dropna()
    n = len(valid)
    sd = valid.std(ddof=1) if n > 1 else np.nan
    return {"mean_rank_ic": valid.mean() if n else np.nan,
            "ic_std": sd,
            "ic_t_stat": valid.mean() / sd * np.sqrt(n) if n > 1 and sd > 0 else np.nan,
            "positive_ic_fraction": (valid > 0).mean() if n else np.nan,
            "ic_dates": n, "undefined_ic_dates": int(ics.isna().sum())}
