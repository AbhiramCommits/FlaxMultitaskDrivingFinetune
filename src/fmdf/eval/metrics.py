"""Scores per task, with intervals from resampling whole logs."""

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, roc_auc_score

from fmdf.data.labels import EVENTS, MAX_GAP
from fmdf.data.pipeline import Windows


def score(data: Windows, preds: dict[str, np.ndarray]) -> dict[str, float]:
    """``preds``: event (N, 4) scores, min_gap (N,), hard_brake (N,) scores."""
    has_lead = data.min_gap < 1
    out = {
        "event_macro_f1": f1_score(
            data.event, preds["event"].argmax(1), average="macro", labels=range(len(EVENTS)), zero_division=0
        ),
        "event_accuracy": (preds["event"].argmax(1) == data.event).mean(),
        "gap_mae_m": mean_absolute_error(data.min_gap[has_lead], np.clip(preds["min_gap"][has_lead], 0, 1)) * MAX_GAP,
    }
    if 0 < data.hard_brake.sum() < len(data):
        out["brake_pr_auc"] = average_precision_score(data.hard_brake, preds["hard_brake"])
        out["brake_roc_auc"] = roc_auc_score(data.hard_brake, preds["hard_brake"])
    return {k: float(v) for k, v in out.items()}


def log_interval(
    data: Windows, statistic: Callable[[np.ndarray], dict[str, float]], resamples: int = 300, seed: int = 0
) -> dict[str, list[float]]:
    """95% interval of each value ``statistic(index)`` returns, over resampled logs."""
    rng = np.random.default_rng(seed)
    logs = np.unique(data.log_id)
    rows = {log: np.flatnonzero(data.log_id == log) for log in logs}
    found: dict[str, list[float]] = {}
    for _ in range(resamples):
        index = np.concatenate([rows[log] for log in rng.choice(logs, len(logs))])
        for name, value in statistic(index).items():
            found.setdefault(name, []).append(value)
    return {k: [float(q) for q in np.percentile(v, [2.5, 97.5])] for k, v in found.items()}
