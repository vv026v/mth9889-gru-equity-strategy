from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Config:
    universe_start: str = "2013-01-01"
    universe_end: str = "2013-12-31"
    universe_size: int = 100
    test_start: str = "2018-11-01"
    test_end: str = "2020-11-20"
    train_weeks: int = 156
    validation_weeks: int = 26
    ff_window: int = 52
    sequence_lengths: tuple = (4, 12, 26)
    primary_sequence: int = 12
    seeds: tuple = (42, 7, 2026)
    refit_weeks: int = 13
    hidden_size: int = 16
    max_epochs: int = 20
    patience: int = 4
    batch_size: int = 512
    learning_rate: float = 0.001
    weight_decay: float = 0.001
    max_weight: float = 0.02
    sector_cap: float = 0.25
    risk_aversion: float = 5.0
    l2_penalty: float = 0.1
    cost_bps: float = 10.0
    bootstrap_samples: int = 2000
    bootstrap_block_weeks: int = 8

    def to_dict(self):
        return asdict(self)
