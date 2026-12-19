"""Point-in-time features and explicitly dated realized residual-return labels."""
from dataclasses import dataclass
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from .config import Config


FACTOR_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    tickers: list
    sectors: list
    feature_names: list
    x: np.ndarray                 # signal date x stock x feature
    y: np.ndarray                 # cross-sectional standardized realized FF residual
    residual: np.ndarray          # unstandardized realized holding-period residual
    valid: np.ndarray             # all feature values available, observed at signal
    weekly_returns: pd.DataFrame
    holding_returns: np.ndarray
    rf: np.ndarray
    market: np.ndarray
    entry_dates: pd.DatetimeIndex
    exit_dates: pd.DatetimeIndex
    universe: pd.DataFrame
    diagnostics: dict


def cross_z(a):
    """Same-date cross-section only; no estimation across future dates."""
    a = np.asarray(a, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        count = np.isfinite(a).sum(axis=1, keepdims=True)
        mean = np.nansum(a, axis=1, keepdims=True) / np.maximum(count, 1)
        sd = np.sqrt(np.nansum((a - mean) ** 2, axis=1, keepdims=True) /
                     np.maximum(count, 1))
        return (a - mean) / np.where(sd > 1e-10, sd, np.nan)


def select_universe(raw, config):
    """Fix the top 100 names by 2013 average share (or dollar) volume, 2013 data only.

    Share volume favours low-priced, high-share-count names; dollar volume
    (split-adjusted price x split-adjusted volume) is closer to size/liquidity.
    """
    formation = raw.loc[raw.date.between(config.universe_start, config.universe_end)].copy()
    formation["dollar_volume"] = formation.adj_close * formation.volume
    stats = formation.groupby("ticker").agg(
        average_volume=("volume", "mean"), average_dollar_volume=("dollar_volume", "mean"),
        observations=("adj_close", "count"))
    stats = stats.loc[(stats.observations >= 180) & (stats.average_volume > 0)]
    key = {"share_volume": "average_volume",
           "dollar_volume": "average_dollar_volume"}[config.universe_metric]
    stats = stats.sort_values([key, "ticker"], ascending=[False, True])
    return stats.head(config.universe_size).copy()


def execution_schedule(signals, trading_dates):
    """First trading-day close strictly after each signal (usually Monday)."""
    positions = trading_dates.searchsorted(signals, side="right")
    return pd.DatetimeIndex([trading_dates[i] if i < len(trading_dates) else pd.NaT
                             for i in positions])


def rolling_ff(returns, factors, window):
    t_count, n = returns.shape
    beta = np.full((t_count, n, 5), np.nan)
    alpha = np.full((t_count, n), np.nan)
    f = factors[FACTOR_COLS].to_numpy()
    rf = factors.RF.to_numpy()
    r = returns.to_numpy()
    for t in range(window - 1, t_count):
        ix = slice(t - window + 1, t + 1)
        design = np.column_stack([np.ones(window), f[ix]])
        if not np.isfinite(design).all():
            continue
        good = np.isfinite(r[ix]).all(axis=0)
        if good.any():
            coef = np.linalg.lstsq(design, r[ix][:, good] - rf[ix, None], rcond=None)[0]
            alpha[t, good] = coef[0]
            beta[t, good] = coef[1:].T
    return alpha, beta


def make_features(prices, returns, beta):
    f = {}
    for k in (4, 12, 26, 52):
        f[f"mom_{k}w"] = prices.pct_change(k, fill_method=None)
    f["rev_1w"] = -returns
    f["rev_2w"] = -prices.pct_change(2, fill_method=None)
    for k in (4, 12, 26):
        f[f"vol_{k}w"] = returns.rolling(k).std()
    f["vol_change"] = f["vol_4w"] / f["vol_12w"].replace(0, np.nan)
    f["return_autocorr_12w"] = returns.rolling(12).corr(returns.shift(1))
    delta = prices.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    # Inputs are weekly bars, so every window below is measured in weeks.
    f["rsi_14w"] = 100 * gain / (gain + loss).replace(0, np.nan)
    ma = prices.rolling(20).mean()
    sd = prices.rolling(20).std()
    f["bb_position_20w"] = (prices - (ma - 2 * sd)) / (4 * sd).replace(0, np.nan)
    macd = prices.ewm(span=12, adjust=False).mean() - prices.ewm(span=26, adjust=False).mean()
    f["macd_signal_w"] = (macd - macd.ewm(span=9, adjust=False).mean()) / prices
    for k in (10, 50):
        f[f"dist_ma_{k}w"] = prices / prices.rolling(k).mean() - 1
    for j, name in enumerate(FACTOR_COLS):
        f[f"beta_{name}"] = pd.DataFrame(beta[:, :, j], index=prices.index, columns=prices.columns)
    names = list(f)
    raw = np.stack([f[name].to_numpy() for name in names], axis=-1)
    raw[~np.isfinite(raw)] = np.nan
    valid = np.isfinite(raw).all(axis=-1)
    x = np.stack([cross_z(raw[:, :, k]) for k in range(len(names))], axis=-1)
    return np.nan_to_num(x, nan=0.0).clip(-5, 5).astype(np.float32), valid, names


def load_panel(data_dir: Path, config: Config) -> Panel:
    path = data_dir / "sp500_prices_with_metadata.parquet"
    if path.exists():
        raw = pd.read_parquet(path)
    else:
        archive = data_dir / "sp500_prices_with_metadata.parquet.zip"
        if not archive.exists():
            raise FileNotFoundError(f"Place the course price archive in {data_dir}; see data/README.md")
        with zipfile.ZipFile(archive) as z, z.open(path.name) as f:
            raw = pd.read_parquet(f)
    raw.date = pd.to_datetime(raw.date)
    raw = raw.drop_duplicates(["date", "ticker"]).sort_values(["date", "ticker"])
    source_tickers = int(raw.ticker.nunique())
    universe = select_universe(raw, config)
    if len(universe) != config.universe_size:
        raise ValueError("Not enough names with formation-period volume observations")
    tickers = sorted(universe.index)
    metadata = pd.read_csv(data_dir / "sp500_metadata.csv").set_index("ticker")
    sectors = metadata.reindex(tickers).sector.fillna("Unknown").tolist()
    universe["sector"] = metadata.sector.reindex(universe.index)
    ff = pd.read_csv(data_dir / "FamaFrench_5_Factors_daily_returns.csv")
    ff.index = pd.to_datetime(ff.pop("Date").astype(str), format="%Y%m%d")
    ff = ff / 100
    ff = ff.loc["2000-01-01":"2020-11-24"]
    raw = raw.loc[raw.ticker.isin(tickers) & raw.date.isin(ff.index)]
    daily = raw.pivot(index="date", columns="ticker", values="adj_close").reindex(
        index=ff.index, columns=tickers)
    if (daily.stack() <= 0).any():
        raise ValueError("Nonpositive adjusted prices")
    # Only short past-price carries are allowed. Never backward-fill or drop
    # a name based on full-period coverage.
    filled = daily.ffill(limit=5)
    weekly = filled.resample("W-FRI").last()
    weekly = weekly.loc[weekly.index <= daily.index[-1]]
    returns = weekly.pct_change(fill_method=None)
    weekly_ff = ff.resample("W-FRI").apply(lambda x: (1 + x).prod() - 1).reindex(weekly.index)
    _, beta = rolling_ff(returns, weekly_ff, config.ff_window)
    x, valid, names = make_features(weekly, returns, beta)
    entries = execution_schedule(weekly.index, daily.index)
    exits = pd.DatetimeIndex(list(entries[1:]) + [pd.NaT])
    held = np.full(returns.shape, np.nan)
    hrf = np.full(len(weekly), np.nan)
    market = np.full(len(weekly), np.nan)
    residual = np.full(returns.shape, np.nan)
    for i, (a, b) in enumerate(zip(entries, exits)):
        if pd.isna(a) or pd.isna(b):
            continue
        # Execution prices must actually exist; no stale filled executions.
        held[i] = daily.loc[b].to_numpy() / daily.loc[a].to_numpy() - 1
        fwindow = ff.loc[(ff.index > a) & (ff.index <= b)]
        fhold = (1 + fwindow).prod() - 1
        hrf[i] = fhold.RF
        market[i] = (1 + fwindow["Mkt-RF"] + fwindow.RF).prod() - 1
        residual[i] = held[i] - hrf[i] - beta[i] @ fhold[FACTOR_COLS].to_numpy()
    y = cross_z(residual).astype(np.float32)
    diagnostics = {
        "source_tickers": source_tickers, "selected_tickers": len(tickers),
        "universe_metric": config.universe_metric,
        "features": names, "formation_start": config.universe_start,
        "formation_end": config.universe_end,
        "holding_returns_abs_gt_50pct": int((np.abs(held) > 0.5).sum()),
        "survivorship_bias": "Source is a supplied constituent universe, not point-in-time membership.",
        "sector_metadata": "Static supplied metadata; historical changes unavailable."
    }
    return Panel(weekly.index, tickers, sectors, names, x, y, residual, valid,
                 returns, held, hrf, market, entries, exits, universe, diagnostics)


def make_sequences(panel, length):
    t, n, f = panel.x.shape
    out = np.zeros((t, n, length, f), dtype=np.float32)
    mask = np.zeros((t, n), dtype=bool)
    for i in range(length - 1, t):
        out[i] = panel.x[i-length+1:i+1].transpose(1, 0, 2)
        mask[i] = panel.valid[i-length+1:i+1].all(axis=0)
    return out, mask


def training_dates(panel, signal_index, config):
    """Maturity filter is applied before the trailing training window."""
    available = np.flatnonzero((panel.exit_dates <= panel.dates[signal_index]) &
                              (panel.dates < panel.dates[signal_index]) &
                              (panel.dates > pd.Timestamp(config.universe_end)))
    return available[-config.train_weeks:]
