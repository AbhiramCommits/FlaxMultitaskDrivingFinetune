"""Simple predictors that a neural network should beat."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from fmdf.data.labels import EVENTS, FEATURES, FUTURE, HZ, event_of
from fmdf.data.pipeline import Windows


def carry_on(data: Windows) -> dict[str, np.ndarray]:
    """Assume the next 2 seconds go on like the last ones. Needs unscaled features."""
    x = {name: data.x[:, :, i] for i, name in enumerate(FEATURES)}
    change = x["speed"][:, -1] - x["speed"][:, -1 - FUTURE]
    turn = x["yaw_rate"][:, -FUTURE:].sum(axis=1) / HZ
    return {
        "event": np.eye(len(EVENTS))[event_of(change, turn)],
        "min_gap": x["lead_gap"][:, -1] / 60.0,
        "hard_brake": -x["accel"][:, -5:].min(axis=1),
    }


def _summary(data: Windows) -> np.ndarray:
    x = data.x
    return np.concatenate([x[:, -1], x[:, -6], x[:, -16], x.mean(1), x.min(1), x.max(1)], axis=1)


def boosted_trees(train: Windows, test: Windows, seed: int = 0) -> dict[str, np.ndarray]:
    """Gradient boosting on a few summary numbers per feature."""
    a, b = _summary(train), _summary(test)
    event = HistGradientBoostingClassifier(random_state=seed, class_weight="balanced").fit(a, train.event)
    gap = HistGradientBoostingRegressor(random_state=seed, loss="absolute_error").fit(a, train.min_gap)
    brake = HistGradientBoostingClassifier(random_state=seed).fit(a, train.hard_brake)
    scores = np.zeros((len(b), len(EVENTS)))
    scores[:, event.classes_] = event.predict_proba(b)
    return {"event": scores, "min_gap": gap.predict(b), "hard_brake": brake.predict_proba(b)[:, -1]}
