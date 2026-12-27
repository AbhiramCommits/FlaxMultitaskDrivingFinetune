import numpy as np
import pandas as pd

from fmdf.data.generate import generate
from fmdf.data.labels import FEATURES, FUTURE, HISTORY, MAX_GAP, add_labels
from fmdf.data.pipeline import batches, read_windows


def test_a_window_ends_at_its_label_and_appears_once(windows_path):
    raw = generate(n_scenes=120, scenes_per_log=2).set_index(["scene_id", "t"])
    windows = pd.read_parquet(windows_path)
    assert not windows.duplicated(["scene_id", "end_t"]).any()
    assert windows.groupby("scene_id").size().eq((200 - FUTURE - HISTORY) // 5 + 1).all()
    for row in windows.sample(20, random_state=0).itertuples():
        x = np.stack(row.features)
        assert x.shape == (HISTORY, len(FEATURES))
        expected = raw.loc[row.scene_id].loc[row.end_t - HISTORY + 1 : row.end_t, FEATURES]
        np.testing.assert_allclose(x, expected, rtol=1e-5, atol=1e-6)
        assert row.event == raw.loc[(row.scene_id, row.end_t), "event"]


def test_no_log_is_in_two_splits_and_every_city_is_in_all(windows_path):
    windows = pd.read_parquet(windows_path)
    assert windows.groupby("log_id")["split"].nunique().max() == 1
    assert (windows.groupby(["city", "split"]).size() > 0).sum() == 6


def test_labels_describe_the_next_two_seconds_only():
    n = 60
    scene = pd.DataFrame({"speed": np.full(n, 10.0), "accel": np.zeros(n), "heading": np.zeros(n)})
    scene.loc[30, "accel"] = -4.0
    gap = np.full(n, MAX_GAP)
    gap[45] = 12.0
    out = add_labels(scene, gap)
    assert out.index[out["hard_brake"] == 1].tolist() == list(range(10, 30))
    assert out.index[np.isclose(out["min_gap"], 12 / MAX_GAP)].tolist() == list(range(25, 40))
    assert out["has_future"].sum() == n - FUTURE


def test_batches_use_every_window_before_repeating(windows_path):
    data = read_windows(windows_path, "val", ["boston"])
    size = 16
    steps = len(data) // size
    seen = np.concatenate([b.x[:, -1, 0] for b in batches(data, size, steps, seed=0)])
    assert len(np.unique(seen)) >= 0.99 * steps * size
