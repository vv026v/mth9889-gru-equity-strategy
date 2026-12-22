from dataclasses import dataclass, asdict
from typing import Optional


@dataclass(frozen=True)
class Config:
    universe_start: str = "2013-01-01"
    universe_end: str = "2013-12-31"
    universe_size: int = 100
    # "share_volume" (v1 and v2 primary) or "dollar_volume" (robustness run)
    universe_metric: str = "share_volume"
    test_start: str = "2018-11-01"
    test_end: str = "2020-11-20"
    train_weeks: int = 156
    # Optional exponential weighting of training dates; validation stays uniform.
    time_half_life_weeks: Optional[float] = None
    validation_weeks: int = 26
    ff_window: int = 52
    sequence_lengths: tuple = (4, 12, 26)
    primary_sequence: int = 12
    seeds: tuple = (42, 7, 2026)
    refit_weeks: int = 13
    hidden_size: int = 16
    max_epochs: int = 20
    patience: int = 4
    # v2: neural nets train on whole signal dates with a within-date correlation
    # (IC) loss; this many dates form one minibatch (~800 stock rows).
    dates_per_batch: int = 8
    learning_rate: float = 0.001
    weight_decay: float = 0.001
    # v2: after validation picks the epoch count / ElasticNet penalty, refit on
    # every matured label (train + purge gap + validation) before predicting.
    refit_on_validation: bool = True
    # Training objective for the neural nets: "ic" (within-date correlation, v2 default)
    # or "mse" (pooled squared error, the v1 objective; used only by the loss ablation).
    loss: str = "ic"
    max_weight: float = 0.02
    sector_cap: float = 0.25
    risk_aversion: float = 5.0
    l2_penalty: float = 0.1
    # v2: Grinold-Kahn alpha = IC x residual volatility x score. None reproduces
    # v1's uncalibrated scaling (score x volatility), which saturates the caps.
    alpha_ic: Optional[float] = 0.05
    alpha_ic_sensitivity: tuple = (0.02, 0.05, 0.10, None)
    cost_bps: float = 10.0
    bootstrap_samples: int = 2000
    bootstrap_block_weeks: int = 8

    def to_dict(self):
        return asdict(self)
