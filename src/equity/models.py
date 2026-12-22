"""Small, regularized models; chronological validation shared by every model.

v2 changes (see REPORT.md, "What changed from v1"):
- Neural nets minimise a within-date correlation (IC) loss on whole signal dates,
  because the portfolio only ever uses each model's within-date ranking.
  v1 minimised pooled MSE, where validation MSE stayed at ~1.000 (the error of
  predicting zero) and early stopping chased noise.
- Early stopping and ElasticNet penalty selection use validation mean IC.
- After selection, every model is refit on all matured labels, so the most
  recent 26 weeks are no longer used only for validation.
"""
import copy
import time
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from .signals import rank_ic_by_date, score_ensemble


class AlphaNet(nn.Module):
    def __init__(self, n_features, hidden=16, kind="gru"):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.encoder = nn.GRU(n_features, hidden, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))
        else:
            self.head = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(),
                                      nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, x):
        if self.kind == "gru":
            _, h = self.encoder(x)
            return self.head(h[-1]).squeeze(-1)
        return self.head(x[:, -1]).squeeze(-1)


def time_decay_weights(groups, half_life):
    """Mean-one exponential weights, using elapsed weekly panel indices.

    Same-date rows receive the same weight. Normalization is over the complete
    supplied training set, never separately within a minibatch.
    """
    g = np.asarray(groups)
    if g.ndim != 1 or not len(g) or not np.isfinite(g).all():
        raise ValueError("Training groups must be a nonempty finite vector")
    if half_life is None:
        return np.ones(len(g))
    if not np.isfinite(half_life) or half_life <= 0:
        raise ValueError("Half-life must be positive and finite")
    weights = np.exp2(-(g.max() - g).astype(float) / half_life)
    return weights / weights.mean()


def within_date_correlation(pred, target, sizes, date_weights=None):
    """Mean Pearson correlation of pred and target inside each date segment."""
    corrs = []
    for p, t in zip(torch.split(pred, sizes), torch.split(target, sizes)):
        pc, tc = p - p.mean(), t - t.mean()
        corrs.append((pc * tc).sum() / (pc.norm() * tc.norm() + 1e-8))
    values = torch.stack(corrs)
    if date_weights is not None:
        values = values * torch.as_tensor(date_weights, dtype=values.dtype, device=values.device)
    return values.mean()


def _date_index(groups):
    """Row indices for each date, in chronological order."""
    return [np.flatnonzero(groups == g) for g in np.unique(groups)]


def _batch_loss(pred, target, sizes, kind, date_weights=None):
    """Training objective: negative within-date correlation ("ic") or pooled MSE ("mse")."""
    if kind == "mse":
        if date_weights is not None:
            weights = torch.as_tensor(date_weights, dtype=pred.dtype, device=pred.device)
            rows = torch.repeat_interleave(weights, torch.as_tensor(sizes, device=pred.device))
            return ((pred - target).square() * rows).mean()
        return nn.functional.mse_loss(pred, target)
    return -within_date_correlation(pred, target, sizes, date_weights)


def _train_epochs(model, optimizer, x, y, by_date, epochs, dates_per_batch, rng,
                  after_epoch=None, loss_kind="ic", date_weights=None):
    for epoch in range(epochs):
        model.train()
        losses = []
        order = rng.permutation(len(by_date))
        for start in range(0, len(order), dates_per_batch):
            selected = order[start:start + dates_per_batch]
            chosen = [by_date[i] for i in selected]
            idx = torch.from_numpy(np.concatenate(chosen))
            optimizer.zero_grad(set_to_none=True)
            weights = None if date_weights is None else date_weights[selected]
            loss = _batch_loss(model(x[idx]), y[idx], [len(c) for c in chosen], loss_kind, weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        if after_epoch is not None and after_epoch(epoch + 1, -float(np.mean(losses))):
            break


def _evaluate(model, x, y, by_date):
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(b) for b in x.split(2048)])
        order = torch.from_numpy(np.concatenate(by_date))
        ic = float(within_date_correlation(pred[order], y[order], [len(i) for i in by_date]))
        mse = float(nn.functional.mse_loss(pred, y))
    return ic, mse


def _new_model(n_features, config, kind, seed):
    torch.manual_seed(seed)
    model = AlphaNet(n_features, config.hidden_size, kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    return model, optimizer


def fit_neural(x_train, y_train, g_train, x_val, y_val, g_val, config, kind, seed,
               x_all=None, y_all=None, g_all=None):
    """Select the epoch count on validation IC, then (optionally) refit on all
    matured rows (x_all) for exactly that many epochs with the same seed."""
    started = time.perf_counter()
    torch.set_num_threads(2)
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)
    xv, yv = torch.from_numpy(x_val), torch.from_numpy(y_val)
    train_dates, val_dates = _date_index(g_train), _date_index(g_val)
    half_life = config.time_half_life_weeks
    date_weights = None if half_life is None else time_decay_weights(np.unique(g_train), half_life)
    model, optimizer = _new_model(x_train.shape[-1], config, kind, seed)
    # "score" is the early-stopping criterion (higher is better): validation IC for the
    # IC objective, negative validation MSE for the MSE objective.
    best = {"score": -np.inf, "ic": np.nan, "epoch": 0, "state": None, "mse": np.nan}
    history, stale = [], [0]

    def track(epoch, train_ic):
        val_ic, val_mse = _evaluate(model, xv, yv, val_dates)
        history.append({"epoch": epoch, "train_ic": train_ic,
                        "validation_ic": val_ic, "validation_mse": val_mse})
        score = val_ic if config.loss == "ic" else -val_mse
        if best["state"] is None or score > best["score"] + 1e-4:
            best.update(score=score, ic=val_ic, epoch=epoch, mse=val_mse,
                        state=copy.deepcopy(model.state_dict()))
            stale[0] = 0
        else:
            stale[0] += 1
        return stale[0] >= config.patience

    _train_epochs(model, optimizer, xt, yt, train_dates, config.max_epochs,
                  config.dates_per_batch, np.random.default_rng(seed), track, config.loss, date_weights)
    model.load_state_dict(best["state"])
    refit = config.refit_on_validation and x_all is not None
    if refit:
        model, optimizer = _new_model(x_train.shape[-1], config, kind, seed)
        _train_epochs(model, optimizer, torch.from_numpy(x_all), torch.from_numpy(y_all),
                      _date_index(g_all), best["epoch"], config.dates_per_batch,
                      np.random.default_rng(seed), loss_kind=config.loss,
                      date_weights=None if half_life is None else time_decay_weights(np.unique(g_all), half_life))
    model.eval()
    return model, {"best_epoch": best["epoch"], "validation_ic": best["ic"],
                   "validation_mse": best["mse"], "refit_on_all": refit,
                   "seconds": time.perf_counter() - started, "history": history,
                   "parameters": sum(p.numel() for p in model.parameters())}


def neural_predict(model, x):
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy()


def _mean_ic(predictions, targets, groups):
    ics = rank_ic_by_date(predictions, targets, groups)
    return ics.mean() if ics.notna().any() else -np.inf


def _tree_models(seed):
    rf = RandomForestRegressor(n_estimators=64, max_depth=6, min_samples_leaf=30,
                               n_jobs=2, random_state=seed)
    xgb = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8, reg_lambda=5,
                       n_jobs=2, random_state=seed, objective="reg:squarederror")
    return rf, xgb


def fit_classical(x_train, y_train, g_train, x_val, y_val, g_val, config, seed=42,
                  x_all=None, y_all=None, g_all=None):
    """ElasticNet penalty is chosen by validation rank IC (v1 used MSE, which
    picked the all-zero solution in 5 of 9 refits). A penalty that zeroes every
    coefficient has undefined IC and can never be selected."""
    started = time.perf_counter()
    half_life = config.time_half_life_weeks
    train_kwargs = {} if half_life is None else {"sample_weight": time_decay_weights(g_train, half_life)}
    candidates = []
    for alpha in (0.0001, 0.001, 0.01, 0.1):
        m = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=5000, random_state=seed)
        m.fit(x_train, y_train, **train_kwargs)
        if np.any(m.coef_ != 0):
            candidates.append((_mean_ic(m.predict(x_val), y_val, g_val), alpha))
    val_ic, selected_alpha = max(candidates) if candidates else (np.nan, 0.0001)
    rf, xgb = _tree_models(seed)
    rf.fit(x_train, y_train, **train_kwargs)
    xgb.fit(x_train, y_train, **train_kwargs)
    validation_ic = {"random_forest": _mean_ic(rf.predict(x_val), y_val, g_val),
                     "xgboost": _mean_ic(xgb.predict(x_val), y_val, g_val)}
    refit = config.refit_on_validation and x_all is not None
    fx, fy = (x_all, y_all) if refit else (x_train, y_train)
    # Classical final-fit rows use g_all, supplied explicitly by the caller.
    final_kwargs = train_kwargs
    if half_life is not None and refit:
        if g_all is None:
            raise ValueError("Weighted final fitting requires g_all")
        final_kwargs = {"sample_weight": time_decay_weights(g_all, half_life)}
    en = ElasticNet(alpha=selected_alpha, l1_ratio=0.5, max_iter=5000, random_state=seed)
    en.fit(fx, fy, **final_kwargs)
    if refit:
        rf, xgb = _tree_models(seed)
        rf.fit(fx, fy, **final_kwargs)
        xgb.fit(fx, fy, **final_kwargs)
    return {"elasticnet": en, "random_forest": rf, "xgboost": xgb}, {
        "elasticnet_alpha": selected_alpha, "elasticnet_validation_ic": val_ic,
        "random_forest_validation_ic": validation_ic["random_forest"],
        "xgboost_validation_ic": validation_ic["xgboost"],
        "elasticnet_nonzero_coefficients": int(np.sum(en.coef_ != 0)),
        "refit_on_all": refit, "seconds": time.perf_counter() - started}


def classical_predict(models, x):
    """Predictions for one signal date; the ensemble averages standardized scores."""
    preds = {name: model.predict(x) for name, model in models.items()}
    preds["ml_ensemble"] = score_ensemble(list(preds.values()))
    return preds
