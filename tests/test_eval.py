import numpy as np
import pytest

from fmdf.data.pipeline import read_windows
from fmdf.eval.baselines import boosted_trees, carry_on
from fmdf.eval.calibration import calibration, fit_scaling, sigmoid
from fmdf.eval.metrics import log_interval, score


def test_perfect_predictions_score_perfectly(windows_path):
    test = read_windows(windows_path, "test", ["boston", "singapore"])
    perfect = {"event": np.eye(4)[test.event], "min_gap": test.min_gap, "hard_brake": test.hard_brake}
    found = score(test, perfect)
    assert found["event_accuracy"] == 1 and found["gap_mae_m"] == 0
    if "brake_pr_auc" in found:
        assert found["brake_pr_auc"] == 1


def test_interval_contains_the_score(windows_path):
    test = read_windows(windows_path, "test", ["boston", "singapore"])
    preds = carry_on(test)
    value = score(test, preds)["event_accuracy"]
    low, high = log_interval(
        test, lambda i: {"a": score(test.take(i), {k: v[i] for k, v in preds.items()})["event_accuracy"]}, 100
    )["a"]
    assert low <= value <= high and low < high


def test_trees_beat_carrying_on(windows_path):
    train, test = (read_windows(windows_path, s, ["boston", "singapore"]) for s in ("train", "test"))
    trees = score(test, boosted_trees(train, test))
    assert trees["event_macro_f1"] > score(test, carry_on(test))["event_macro_f1"]


def test_scaling_recovers_an_overconfident_shifted_score():
    rng = np.random.default_rng(0)
    truth = rng.normal(-2, 1.5, 20000)
    y = (rng.random(20000) < sigmoid(truth)).astype(float)
    logits = 2 * (truth + 1.5)
    temperature, offset = fit_scaling(logits, y)
    assert temperature == pytest.approx(2.0, rel=0.1)
    assert offset == pytest.approx(-1.5, abs=0.15)
    fixed = calibration(y, sigmoid(logits / temperature + offset))
    assert fixed["ece"] < 0.02 < calibration(y, sigmoid(logits))["ece"]
