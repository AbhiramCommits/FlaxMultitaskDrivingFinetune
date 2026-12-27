"""Calibration error and temperature scaling for a yes/no score."""

import numpy as np
from scipy.optimize import minimize_scalar


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 15) -> dict[str, float]:
    """Expected calibration error over equally filled bins, and Brier score."""
    order = np.argsort(p, kind="stable")
    ece = sum(abs(y[b].mean() - p[b].mean()) * len(b) for b in np.array_split(order, bins) if len(b))
    return {"ece": float(ece / len(y)), "brier": float(np.mean((p - y) ** 2))}


def fit_scaling(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Temperature and offset with the lowest log loss on held-out data.

    The offset undoes the extra weight that hard-braking windows get in training.
    """

    def loss(temperature: float, offset: float) -> float:
        z = logits / temperature + offset
        return float(np.mean(np.logaddexp(0, z) - y * z))

    def best_offset(temperature: float) -> float:
        return float(minimize_scalar(lambda b: loss(temperature, b), bounds=(-10, 10), method="bounded").x)

    log_t = minimize_scalar(lambda t: loss(np.exp(t), best_offset(np.exp(t))), bounds=(-2, 3), method="bounded").x
    return float(np.exp(log_t)), best_offset(float(np.exp(log_t)))
