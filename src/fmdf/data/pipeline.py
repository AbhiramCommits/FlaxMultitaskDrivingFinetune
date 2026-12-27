"""Windows as arrays, scaled with the training split of the pretraining data."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fmdf.data.labels import FEATURES, HISTORY


@dataclass
class Windows:
    """N windows: features (N, 32, F) and one value per task and window."""

    x: np.ndarray
    event: np.ndarray
    min_gap: np.ndarray
    hard_brake: np.ndarray
    log_id: np.ndarray

    def __len__(self) -> int:
        return len(self.x)

    def take(self, index: np.ndarray) -> "Windows":
        return Windows(*(getattr(self, name)[index] for name in self.__dataclass_fields__))

    def labels(self) -> dict[str, np.ndarray]:
        return {"event": self.event, "min_gap": self.min_gap, "hard_brake": self.hard_brake}


def read_windows(path: str, split: str, cities: list[str]) -> Windows:
    df = pd.read_parquet(path, filters=[("split", "==", split), ("city", "in", cities)])
    if df.empty:
        raise ValueError(f"no {split} windows for {cities} in {path}")
    x = np.stack([np.stack(rows) for rows in df["features"]]).astype(np.float32)
    if x.shape[1:] != (HISTORY, len(FEATURES)):
        raise ValueError(f"unexpected window shape {x.shape}")
    return Windows(
        x,
        df["event"].to_numpy(np.int32),
        df["min_gap"].to_numpy(np.float32),
        df["hard_brake"].to_numpy(np.float32),
        df["log_id"].to_numpy(str),
    )


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, windows: Windows) -> "Scaler":
        return cls(windows.x.mean((0, 1)), np.maximum(windows.x.std((0, 1)), 1e-3))

    def __call__(self, windows: Windows) -> Windows:
        scaled = np.clip((windows.x - self.mean) / self.std, -10, 10)
        return Windows(scaled, *(getattr(windows, n) for n in ("event", "min_gap", "hard_brake", "log_id")))


def batches(windows: Windows, batch_size: int, steps: int, seed: int) -> Iterator[Windows]:
    """``steps`` random batches; every window is used once before any repeats."""
    rng = np.random.default_rng(seed)
    order = np.empty(0, dtype=np.int64)
    for _ in range(steps):
        while len(order) < batch_size:
            order = np.concatenate([order, rng.permutation(len(windows))])
        yield windows.take(order[:batch_size])
        order = order[batch_size:]
