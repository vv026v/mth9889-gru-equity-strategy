"""Ablation machinery for the 12-week GRU alpha model.

Every variant changes exactly one thing relative to the "full" model and is trained, selected
and traded under the same rules: feature groups, training loss, refit-on-validation, and a
permuted-label control that must have no skill. Random-score portfolios give the null
distribution of Sharpe ratios that pure stock-picking luck produces under the same optimizer.
"""
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .data import training_dates
from .experiment import chronological_split
from .models import fit_neural, neural_predict
from .signals import score_ensemble

# Prefix rules; every one of the 21 features must land in exactly one group.
FEATURE_GROUPS = {
    "momentum": ("mom_",),
    "reversal": ("rev_",),
    "volatility": ("vol_",),
    "technical": ("return_autocorr", "rsi_", "bb_position", "macd_", "dist_ma_"),
    "factor_betas": ("beta_",),
}


def group_columns(feature_names):
    """Map group -> column indices; raises unless the groups partition the features."""
    groups = {g: [] for g in FEATURE_GROUPS}
    for i, name in enumerate(feature_names):
        hits = [g for g, prefixes in FEATURE_GROUPS.items() if name.startswith(prefixes)]
        if len(hits) != 1:
            raise ValueError(f"Feature {name!r} matches groups {hits}")
        groups[hits[0]].append(i)
    return groups


def keep_columns(feature_names, drop=()):
    groups = group_columns(feature_names)
    dropped = {i for g in drop for i in groups[g]}
    return [i for i in range(len(feature_names)) if i not in dropped]


def common_mask(panel, length):
    """Rows (date, stock) with ``length`` consecutive weeks of valid features."""
    mask = np.zeros(panel.valid.shape, dtype=bool)
    for i in range(length - 1, len(panel.valid)):
        mask[i] = panel.valid[i - length + 1:i + 1].all(axis=0)
    return mask


def sequence_array(panel, length, columns):
    """dates x stocks x length x len(columns) feature windows ending at each signal date."""
    x = panel.x[..., columns]
    t, n, f = x.shape
    out = np.zeros((t, n, length, f), dtype=np.float32)
    for i in range(length - 1, t):
        out[i] = x[i - length + 1:i + 1].transpose(1, 0, 2)
    return out


def permute_within_dates(y, groups, rng):
    """Shuffle labels across stocks inside each signal date: keeps every date's label
    distribution but severs the link between features and returns (a null control)."""
    out = y.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out[idx] = y[rng.permutation(idx)]
    return out


def residual_scales(panel, config, test_ids, common):
    """Per-step weekly residual volatility used to scale alphas (variant-independent)."""
    scales = np.zeros(len(test_ids))
    scale = None
    for step, t in enumerate(test_ids):
        if step % config.refit_weeks == 0:
            final = training_dates(panel, t, config)
            residual = panel.residual[final].copy()
            residual[~(common[final] & np.isfinite(panel.y[final]))] = np.nan
            scale = float(np.nanmedian(np.nanstd(residual, axis=1)))
        scales[step] = scale
    return scales


def train_variant(panel, config, test_ids, windows, common, seeds, loss="ic", refit=True,
                  permute=False, log=None, label=""):
    """Walk-forward training of one GRU variant; returns {seed: dates x stocks scores}.

    ``windows`` is the (possibly column-subset) dates x stocks x length x features array.
    The train/validation/refit schedule is identical to the main experiment.
    """
    cfg = replace(config, loss=loss, refit_on_validation=refit)
    n_stocks = len(panel.tickers)
    preds = {s: np.full((len(test_ids), n_stocks), np.nan) for s in seeds}
    for step, t in enumerate(test_ids):
        if step % cfg.refit_weeks == 0:
            available = training_dates(panel, t, cfg)
            train_dates, val_dates = chronological_split(panel, available, cfg.validation_weeks)
            sets = {"train": train_dates, "val": val_dates, "all": available}
            masks = {k: common[d] & np.isfinite(panel.y[d]) for k, d in sets.items()}
            ys = {k: panel.y[sets[k]][masks[k]] for k in sets}
            gs = {k: np.broadcast_to(np.asarray(sets[k])[:, None], masks[k].shape)[masks[k]]
                  for k in sets}
            if permute:
                rng = np.random.default_rng(1000 + step)
                ys = {k: permute_within_dates(ys[k], gs[k], rng) for k in sets}
            arrays = {k: windows[sets[k]][masks[k]] for k in sets}
            models = {}
            for seed in seeds:
                model, info = fit_neural(arrays["train"], ys["train"], gs["train"],
                                         arrays["val"], ys["val"], gs["val"], cfg, "gru", seed,
                                         x_all=arrays["all"], y_all=ys["all"], g_all=gs["all"])
                models[seed] = model
                info.pop("history")
                if log is not None:
                    log.append({"variant": label, "seed": seed,
                                "refit_date": str(panel.dates[t].date()), **info})
        eligible = common[t]
        for seed in seeds:
            preds[seed][step, eligible] = neural_predict(models[seed], windows[t, eligible])
    return preds


def ensemble(per_seed):
    """Average of per-seed standardized scores, as in the main experiment."""
    seeds = list(per_seed)
    steps = per_seed[seeds[0]].shape[0]
    return np.stack([score_ensemble([per_seed[s][i] for s in seeds]) for i in range(steps)])


def ic_series(panel, test_ids, scores):
    """Within-date Spearman rank IC against the standardized residual label."""
    out = []
    for step, t in enumerate(test_ids):
        ok = np.isfinite(scores[step]) & np.isfinite(panel.y[t])
        if ok.sum() < 5 or np.nanstd(scores[step][ok]) < 1e-12:
            out.append(np.nan)
        else:
            out.append(spearmanr(scores[step][ok], panel.y[t][ok]).statistic)
    return pd.Series(out, index=panel.dates[test_ids], dtype=float)


def random_scores(test_ids, n_stocks, common, draws, seed=12345):
    """Independent N(0,1) scores on the eligible names: the zero-skill stock-picking null."""
    rng = np.random.default_rng(seed)
    out = {}
    for d in range(draws):
        arr = np.full((len(test_ids), n_stocks), np.nan)
        for step, t in enumerate(test_ids):
            arr[step, common[t]] = rng.standard_normal(common[t].sum())
        out[f"random_{d:02d}"] = arr
    return out
