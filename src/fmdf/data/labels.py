"""Features and labels shared by the real and the synthetic data.

Data is one row per 0.1 s of a scene. Every feature at step t uses only what is
known at t; every label describes the next 2 seconds.
"""

import numpy as np
import pandas as pd

HZ = 10
HISTORY = 32  # steps in a window: 3.2 s
FUTURE = 20  # steps the labels look ahead: 2 s
MAX_GAP = 60.0  # metres; also means "nobody ahead"

FEATURES = [
    "speed",
    "accel",
    "yaw_rate",
    "curvature",
    "lead_gap",
    "lead_closing",
    "n_agents",
    "rain",
    "night",
]
EVENTS = ["steady", "turns", "slows", "speeds_up"]
TURN = np.radians(15)
SPEED_CHANGE = 1.5  # m/s over the 2 seconds
HARD_BRAKE = -2.5  # m/s2


def event_of(speed_change: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Class from the change in speed and heading over 2 seconds."""
    event = np.zeros(len(speed_change), dtype=np.int32)
    event[speed_change > SPEED_CHANGE] = 3
    event[speed_change < -SPEED_CHANGE] = 2
    event[np.abs(turn) > TURN] = 1
    return event


def add_labels(scene: pd.DataFrame, true_gap: np.ndarray) -> pd.DataFrame:
    """Add labels to one scene, whose rows are 0.1 s apart and in order.

    ``true_gap`` is the measured gap to the vehicle ahead. The ``lead_gap``
    feature can differ from it between two annotated frames.
    """
    n = len(scene)
    ahead = np.arange(n) + FUTURE
    ok = ahead < n
    ahead = np.minimum(ahead, n - 1)
    speed, accel = scene["speed"].to_numpy(), scene["accel"].to_numpy()
    heading = scene["heading"].to_numpy()

    def lowest(values: np.ndarray) -> np.ndarray:
        padded = np.concatenate([values, np.full(FUTURE, np.inf)])
        return np.lib.stride_tricks.sliding_window_view(padded[1:], FUTURE).min(axis=1)

    out = scene.copy()
    out["has_future"] = ok
    out["event"] = event_of(speed[ahead] - speed, heading[ahead] - heading)
    out["min_gap"] = np.where(ok, np.minimum(lowest(true_gap), MAX_GAP) / MAX_GAP, 1.0)
    out["hard_brake"] = (ok & (lowest(accel) < HARD_BRAKE)).astype(np.int32)
    return out
