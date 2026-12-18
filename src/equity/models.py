"""Small, regularized models; chronological validation shared by every model."""
import copy
import time
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor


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


def fit_neural(x_train, y_train, x_val, y_val, config, kind, seed):
    started = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    model = AlphaNet(x_train.shape[-1], config.hidden_size, kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                   weight_decay=config.weight_decay)
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)
    xv, yv = torch.from_numpy(x_val), torch.from_numpy(y_val)
    best, state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    for epoch in range(config.max_epochs):
        model.train()
        perm = torch.randperm(len(xt))
        losses = []
        for batch in perm.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(xt[batch]), yt[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append((float(loss.detach()), len(batch)))
        model.eval()
        with torch.no_grad():
            val_prediction = torch.cat([model(batch) for batch in xv.split(1024)])
            val_loss = float(nn.functional.mse_loss(val_prediction, yv))
        train_loss = sum(loss * size for loss, size in losses) / len(xt)
        history.append({"epoch": epoch + 1, "train_mse": train_loss, "validation_mse": val_loss})
        if val_loss < best - 1e-5:
            best, best_epoch, stale = val_loss, epoch + 1, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(state)
    model.eval()
    return model, {"best_epoch": best_epoch, "validation_mse": best,
                   "seconds": time.perf_counter() - started, "history": history,
                   "parameters": sum(p.numel() for p in model.parameters())}


def neural_predict(model, x):
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy()


def fit_classical(x_train, y_train, x_val, y_val, seed=42):
    started = time.perf_counter()
    candidates = []
    for alpha in (0.001, 0.01, 0.1):
        m = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=5000, random_state=seed)
        m.fit(x_train, y_train)
        candidates.append((mean_squared_error(y_val, m.predict(x_val)), alpha, m))
    val_mse, selected_alpha, en = min(candidates, key=lambda x: x[0])
    rf = RandomForestRegressor(n_estimators=64, max_depth=6, min_samples_leaf=30,
                               n_jobs=2, random_state=seed)
    xgb = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8, reg_lambda=5,
                       n_jobs=2, random_state=seed, objective="reg:squarederror")
    rf.fit(x_train, y_train)
    xgb.fit(x_train, y_train)
    return {"elasticnet": en, "random_forest": rf, "xgboost": xgb}, {
        "elasticnet_alpha": selected_alpha, "elasticnet_validation_mse": val_mse,
        "seconds": time.perf_counter() - started}


def classical_predict(models, x):
    preds = {name: model.predict(x) for name, model in models.items()}
    preds["ml_ensemble"] = np.mean(list(preds.values()), axis=0)
    return preds
