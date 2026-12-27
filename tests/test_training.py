import jax
import jax.numpy as jnp
import numpy as np
import yaml

from fmdf.data.labels import FEATURES
from fmdf.data.pipeline import Scaler, read_windows
from fmdf.models.lora import count, join_params, split_params
from fmdf.models.transformer import DrivingModel
from fmdf.train.loop import init_params, predict, train
from fmdf.train.losses import combined_loss
from fmdf.train.sharded import parallel_grads

MODEL = DrivingModel(d_model=32, n_heads=2, n_layers=2, d_ff=64)
WEIGHTS = {"event": 1.0, "min_gap": 1.0, "hard_brake": 1.0, "brake_pos_weight": 5.0}
CONFIG = {
    "training": {"batch_size": 32, "learning_rate": 1e-3, "weight_decay": 0.01},
    "loss_weights": WEIGHTS,
    "lora": {"rank": 4, "alpha": 8.0},
}


def leaves_equal(a, b):
    return all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def data(path, split="train"):
    windows = read_windows(path, split, ["boston", "singapore"])
    return Scaler.fit(windows)(windows)


def test_fresh_lora_changes_nothing_then_only_query_and_value_move(windows_path):
    params = init_params(MODEL, len(FEATURES), 0)
    trainable, frozen = split_params(params, "lora", 4, jax.random.PRNGKey(1))
    assert len(trainable["lora"]) == 4  # query and value in both layers
    assert leaves_equal(join_params(trainable, frozen, 2.0), params)

    tuned, info = train(MODEL, params, data(windows_path), 5, CONFIG, 0, "lora")
    before = jax.tree_util.tree_leaves_with_path(params["trunk"])
    after = dict(jax.tree_util.tree_leaves_with_path(tuned["trunk"]))
    moved = {jax.tree_util.keystr(p) for p, v in before if not np.array_equal(v, after[p])}
    assert len(moved) == 4 and all("query" in m or "value" in m for m in moved)
    assert info["trainable_params"] == count(trainable)


def test_head_only_leaves_the_trunk_alone_and_full_does_not(windows_path):
    params = init_params(MODEL, len(FEATURES), 0)
    heads, _ = train(MODEL, params, data(windows_path), 5, CONFIG, 0, "head_only")
    full, _ = train(MODEL, params, data(windows_path), 5, CONFIG, 0, "full")
    assert leaves_equal(heads["trunk"], params["trunk"])
    assert not leaves_equal(heads["heads"], params["heads"])
    assert not leaves_equal(full["trunk"], params["trunk"])


def test_lora_share_of_the_real_model_is_small():
    config = yaml.safe_load(open("configs/base.yaml"))
    params = init_params(DrivingModel(**config["model"]), len(FEATURES), 0)
    trainable, _ = split_params(params, "lora", config["lora"]["rank"], jax.random.PRNGKey(0))
    assert count(trainable) / count(params) < 0.05


def test_training_learns_the_synthetic_task(windows_path):
    windows = data(windows_path)
    params, info = train(MODEL, init_params(MODEL, len(FEATURES), 0), windows, 150, CONFIG, 0)
    assert info["last_loss"] < 0.8 * info["first_loss"]
    accuracy = (predict(MODEL, params, windows)["event"].argmax(1) == windows.event).mean()
    assert accuracy > np.bincount(windows.event).max() / len(windows)


def test_positive_weight_only_touches_braking_windows():
    preds = {"event": jnp.zeros((2, 4)), "min_gap": jnp.zeros(2), "hard_brake": jnp.zeros(2)}
    labels = {"event": jnp.array([0, 1]), "min_gap": jnp.zeros(2), "hard_brake": jnp.array([0.0, 1.0])}
    _, parts = combined_loss(preds, labels, WEIGHTS)
    np.testing.assert_allclose(parts["hard_brake"], np.log(2) * (1 + 5) / 2, rtol=1e-6)
    np.testing.assert_allclose(parts["event"], np.log(4), rtol=1e-6)


def test_gradients_from_two_devices_match_one(windows_path):
    windows = data(windows_path).take(np.arange(32))
    params = init_params(MODEL, len(FEATURES), 0)
    batch = {"x": windows.x, "labels": windows.labels()}

    def loss(params, batch):
        return combined_loss(MODEL.apply({"params": params}, batch["x"]), batch["labels"], WEIGHTS)[0]

    assert jax.device_count() >= 2
    one, two = jax.grad(loss)(params, batch), parallel_grads(loss, params, batch, 2)
    for a, b in zip(jax.tree.leaves(one), jax.tree.leaves(two), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5)
