"""Risk models for the portfolio optimizer, all estimated from information available at the
signal date: sample, Ledoit-Wolf, PCA factor model and a conditional-autoencoder factor model.

The conditional autoencoder follows Gu, Kelly & Xiu (2021), as taught in the Deep Factor
Models lecture. Stock i's exposures are a network of its characteristics z_{i,s}; factors are
a linear map of characteristic-managed portfolios x_s; the model fits next-week returns

    r_{i,s+1} ~ beta(z_{i,s}) . f_{s+1},      f_{s+1} = W x_s,
    x_s = (Z_s'Z_s + ridge)^-1 Z_s' r_{s+1}                    (managed portfolios).

The covariance used by the optimizer is the factor-model form

    Sigma_t = B_t Sigma_f B_t' + D,    B_t = beta(z_t),

with Sigma_f the covariance of the factor returns and D the diagonal of residual variances,
both over the trailing 52 weeks, and annualized by 52. A linear beta network (no hidden layer)
is the instrumented-PCA (IPCA) cousin; a static PCA factor model is the lecture's baseline.

Timing: ``covariance`` at signal index t uses returns up to row t only (row t is the return
from Friday t-1 to Friday t, known at Friday t), and the networks are refit every
``refit_weeks`` steps on weeks whose returns are already known. ``tests/test_rose.py`` checks
that changing returns after t leaves the estimate unchanged.
"""
import copy
import numpy as np
import torch
from torch import nn
from .portfolio import covariance_annual

WEEKS_PER_YEAR = 52
RIDGE = 1e-8
VAR_FLOOR = 1e-6          # weekly residual variance floor


def _finish(weekly_cov):
    """Annualize, symmetrize and add the same jitter as the Ledoit-Wolf baseline."""
    cov = (weekly_cov + weekly_cov.T) / 2 * WEEKS_PER_YEAR
    return cov + np.eye(len(cov)) * RIDGE


class SampleRisk:
    """Plain 52-week sample covariance (singular when names outnumber weeks)."""
    name = "sample"

    def __call__(self, step, t, active, past):
        return _finish(np.cov(past, rowvar=False))

    def fit_info(self):
        return {}


class LedoitWolfRisk:
    """The v2 baseline: Ledoit-Wolf shrinkage on the trailing 52 weeks."""
    name = "ledoit_wolf"

    def __call__(self, step, t, active, past):
        return covariance_annual(past)

    def fit_info(self):
        return {}


def factor_covariance(loadings, factors, residuals):
    """Sigma = B Sigma_f B' + D (weekly units). factors: weeks x K; residuals: weeks x n."""
    k = loadings.shape[1]
    sigma_f = np.atleast_2d(np.cov(factors, rowvar=False)) if k > 1 else \
        np.array([[np.var(factors, ddof=1)]])
    d = np.maximum(np.nanvar(residuals, axis=0, ddof=1), VAR_FLOOR)
    return loadings @ sigma_f @ loadings.T + np.diag(d)


class PCAFactorRisk:
    """Static statistical factor model (the lecture's PCA baseline).

    Every ``refit_weeks`` steps the top-K eigenvectors of the covariance of the trailing
    ``train_weeks`` of returns are stored as loadings. Each week the factor returns,
    their covariance and the residual variances are re-estimated on the active names over the
    latest 52 weeks, so the estimate has exactly the information the other models have.
    """

    def __init__(self, panel, k=3, train_weeks=156, refit_weeks=13):
        self.name = f"pca_k{k}"
        self.panel, self.k, self.train_weeks, self.refit_weeks = panel, k, train_weeks, refit_weeks
        self.returns = panel.weekly_returns.to_numpy()
        self.loadings = None
        self.info = []

    def refit(self, t):
        window = self.returns[max(1, t - self.train_weeks + 1): t + 1]
        centered = window - np.nanmean(window, axis=0)
        centered = np.nan_to_num(centered)
        values, vectors = np.linalg.eigh(centered.T @ centered / len(centered))
        order = np.argsort(values)[::-1][:self.k]
        self.loadings = vectors[:, order]
        self.info.append({"model": self.name, "refit_signal": str(self.panel.dates[t].date()),
                          "explained_variance": float(values[order].sum() / values.sum())})

    def __call__(self, step, t, active, past):
        if step % self.refit_weeks == 0 or self.loadings is None:
            self.refit(t)
        b = self.loadings[active]                                   # n x K
        centered = past - past.mean(axis=0)
        factors = centered @ b @ np.linalg.inv(b.T @ b)             # least-squares factor returns
        residuals = centered - factors @ b.T
        return _finish(factor_covariance(b, factors, residuals))

    def fit_info(self):
        return self.info


class _CANet(nn.Module):
    """Beta network (characteristics -> K exposures, shared by all stocks) + factor layer."""

    def __init__(self, n_chars, k, hidden=()):
        super().__init__()
        layers, width = [], n_chars
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, k))
        self.beta = nn.Sequential(*layers)
        self.factor = nn.Linear(n_chars, k, bias=False)

    def forward(self, z, x):
        beta = self.beta(z)                                          # T x N x K
        factors = self.factor(x)                                     # T x K
        return (beta * factors[:, None, :]).sum(-1), beta, factors


def managed_portfolios(chars, next_returns, valid, ridge=1e-3):
    """x_s = (Z_s'Z_s + ridge I)^-1 Z_s' r_{s+1}: P characteristic-sorted long-short returns.

    ``chars`` is dates x names x P (cross-sectionally standardized), ``next_returns`` is
    dates x names (row s holds the return of week s+1). Rows without any usable name are 0.
    """
    t_count, _, p = chars.shape
    out = np.zeros((t_count, p), dtype=np.float32)
    for s in range(t_count):
        ok = valid[s] & np.isfinite(next_returns[s])
        if ok.sum() < p:
            continue
        z = chars[s][ok].astype(np.float64)
        out[s] = np.linalg.solve(z.T @ z + ridge * np.eye(p), z.T @ next_returns[s][ok])
    return out


class ConditionalAutoencoderRisk:
    """Factor covariance from a conditional autoencoder (beta network + managed portfolios).

    ``hidden=()`` is a linear beta map (IPCA-like); ``hidden=(16, 8)`` is the nonlinear model.
    The estimate averages the covariances of ``seeds`` independently trained networks.
    """

    def __init__(self, panel, k=3, hidden=(16, 8), seeds=(42, 7, 2026), train_weeks=156,
                 validation_weeks=26, refit_weeks=13, max_epochs=300, patience=30,
                 learning_rate=0.01, weight_decay=1e-3, name=None):
        self.name = name or f"ca_k{k}_h{'-'.join(map(str, hidden)) or '0'}"
        self.panel, self.k, self.hidden, self.seeds = panel, k, tuple(hidden), tuple(seeds)
        self.train_weeks, self.validation_weeks = train_weeks, validation_weeks
        self.refit_weeks, self.max_epochs, self.patience = refit_weeks, max_epochs, patience
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.returns = panel.weekly_returns.to_numpy()                # row w = return of week w
        # Characteristics at s plus a constant column. Without the constant the cross-sectionally
        # standardized characteristics cannot span the common (market) move, which would then be
        # booked as diversifiable residual risk (the lecture's P = 94 characteristics + constant).
        ones = np.ones(panel.x.shape[:2] + (1,), dtype=panel.x.dtype)
        self.chars = np.concatenate([panel.x, ones], axis=-1)
        self.valid = panel.valid
        n_dates = self.chars.shape[0]
        # next_returns[s] = return of week s+1; the last row has no future return.
        self.next_returns = np.full_like(self.returns, np.nan)
        self.next_returns[:-1] = self.returns[1:]
        self.managed = managed_portfolios(self.chars, self.next_returns, self.valid)
        self.nets = []
        self.info = []

    def refit(self, t):
        """Train on weeks s in [t-train_weeks, t-1]: their returns r_{s+1} are known by t."""
        first = max(1, t - self.train_weeks)
        weeks = np.arange(first, t)
        split = len(weeks) - self.validation_weeks
        train, val = weeks[:split], weeks[split:]
        tensors = {}
        for label, idx in (("train", train), ("val", val)):
            ok = self.valid[idx] & np.isfinite(self.next_returns[idx])
            tensors[label] = (torch.from_numpy(self.chars[idx]),
                              torch.from_numpy(self.managed[idx]),
                              torch.from_numpy(np.nan_to_num(self.next_returns[idx]).astype(np.float32)),
                              torch.from_numpy(ok.astype(np.float32)))
        self.nets, epochs, val_losses = [], [], []
        for seed in self.seeds:
            torch.manual_seed(seed)
            net = _CANet(self.chars.shape[-1], self.k, self.hidden)
            opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate,
                                    weight_decay=self.weight_decay)
            best, state, best_epoch, stale = np.inf, None, 0, 0
            for epoch in range(1, self.max_epochs + 1):
                net.train()
                opt.zero_grad()
                loss = self._loss(net, tensors["train"])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                net.eval()
                with torch.no_grad():
                    val_loss = float(self._loss(net, tensors["val"]))
                if val_loss < best - 1e-7:
                    best, best_epoch, stale = val_loss, epoch, 0
                    state = copy.deepcopy(net.state_dict())
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
            net.load_state_dict(state)
            net.eval()
            self.nets.append(net)
            epochs.append(best_epoch)
            val_losses.append(best)
        self.info.append({"model": self.name, "refit_signal": str(self.panel.dates[t].date()),
                          "train_weeks": len(train), "validation_weeks": len(val),
                          "mean_best_epoch": float(np.mean(epochs)),
                          "mean_validation_loss": float(np.mean(val_losses))})

    @staticmethod
    def _loss(net, data):
        z, x, r, ok = data
        pred, _, _ = net(z, x)
        # Returns are ~4% a week; scale so the loss is O(1) and Adam's epsilon is irrelevant.
        return (((r - pred) * 25.0) ** 2 * ok).sum() / ok.sum().clamp(min=1.0)

    def _covariance_one(self, net, t, active, past):
        weeks = np.arange(t - len(past), t)              # s = week index - 1 for each past row
        z = torch.from_numpy(self.chars[weeks][:, active])
        x = torch.from_numpy(self.managed[weeks])
        with torch.no_grad():
            beta_past = net.beta(z).numpy()                              # 52 x n x K
            factors = net.factor(x).numpy()                              # 52 x K
            beta_now = net.beta(torch.from_numpy(self.chars[t, active])).numpy()   # n x K
        fitted = (beta_past * factors[:, None, :]).sum(-1)
        residuals = past - fitted
        return factor_covariance(beta_now, factors, residuals)

    def __call__(self, step, t, active, past):
        if step % self.refit_weeks == 0 or not self.nets:
            self.refit(t)
        covs = [self._covariance_one(net, t, active, past) for net in self.nets]
        return _finish(np.mean(covs, axis=0))

    def fit_info(self):
        return self.info


def gaussian_loglik_per_name(cov_annual, realized):
    """Mean-zero Gaussian log-likelihood of one week's realized returns, per name.

    ``cov_annual`` is the optimizer's annualized covariance; weekly covariance is /52.
    Higher is better; a risk model that understates risk or mis-states correlations is
    punished, and a singular matrix is punished heavily.
    """
    weekly = cov_annual / WEEKS_PER_YEAR
    values, vectors = np.linalg.eigh(weekly)
    values = np.maximum(values, 1e-14)
    proj = vectors.T @ realized
    n = len(realized)
    return float(-0.5 * (np.log(values).sum() + (proj ** 2 / values).sum()
                         + n * np.log(2 * np.pi)) / n)


class AuditedRisk:
    """Wraps a risk model and records, per step, the out-of-sample log-likelihood of the
    realized holding-period returns. The realized returns are used for evaluation only and
    never feed back into any estimate."""

    def __init__(self, model, panel):
        self.model, self.panel, self.rows = model, panel, []
        self.name = model.name

    def __call__(self, step, t, active, past):
        cov = self.model(step, t, active, past)
        realized = self.panel.holding_returns[t][active]
        ok = np.isfinite(realized)
        if ok.all():
            self.rows.append({"risk_model": self.name, "signal_date": self.panel.dates[t],
                              "loglik_per_name": gaussian_loglik_per_name(cov, realized)})
        return cov
