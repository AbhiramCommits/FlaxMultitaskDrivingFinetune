"""One training loop for pretraining and every fine-tuning mode."""

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fmdf.data.pipeline import Windows, batches
from fmdf.models.lora import count, join_params, split_params
from fmdf.models.transformer import DrivingModel
from fmdf.train.losses import combined_loss


def init_params(model: DrivingModel, n_features: int, seed: int) -> dict:
    x = jnp.zeros((1, model.seq_len, n_features))
    return model.init(jax.random.PRNGKey(seed), x)["params"]


def train(
    model: DrivingModel, params: dict, data: Windows, steps: int, config: dict, seed: int, mode: str = "full"
) -> tuple[dict, dict]:
    """Train and return (full parameters, information about the run).

    Only the trainable part goes through the optimiser, so weight decay cannot
    touch frozen weights.
    """
    cfg = config["training"]
    scale = config["lora"]["alpha"] / config["lora"]["rank"]
    key = jax.random.PRNGKey(seed + 1000)
    trainable, frozen = split_params(params, mode, config["lora"]["rank"], key)
    schedule = optax.warmup_cosine_decay_schedule(
        0.0, cfg["learning_rate"], max(1, steps // 10), steps, cfg["learning_rate"] * 0.05
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=cfg["weight_decay"]))
    state = optimizer.init(trainable)

    @jax.jit
    def update(trainable, state, frozen, x, labels, key):
        def loss_fn(p):
            preds = model.apply(
                {"params": join_params(p, frozen, scale)}, x, deterministic=False, rngs={"dropout": key}
            )
            return combined_loss(preds, labels, config["loss_weights"])[0]

        loss, grads = jax.value_and_grad(loss_fn)(trainable)
        updates, state = optimizer.update(grads, state, trainable)
        return optax.apply_updates(trainable, updates), state, loss

    losses = []
    start = 0.0
    for step, batch in enumerate(batches(data, cfg["batch_size"], steps, seed)):
        trainable, state, loss = update(
            trainable, state, frozen, batch.x, batch.labels(), jax.random.fold_in(key, step)
        )
        losses.append(loss)
        if step == 0:  # leave compiling out of the timing
            jax.block_until_ready(loss)
            start = time.perf_counter()
    losses = np.asarray(jax.block_until_ready(losses))
    seconds = time.perf_counter() - start
    info = {
        "trainable_params": count(trainable),
        "total_params": count(params),
        "steps": steps,
        "ms_per_step": round(1000 * seconds / max(steps - 1, 1), 1),
        "first_loss": float(losses[:20].mean()),
        "last_loss": float(losses[-20:].mean()),
    }
    return join_params(trainable, frozen, scale), info


def predict(model: DrivingModel, params: dict, data: Windows, batch_size: int = 512) -> dict[str, np.ndarray]:
    apply = jax.jit(lambda p, x: model.apply({"params": p}, x))
    parts = [apply(params, data.x[i : i + batch_size]) for i in range(0, len(data), batch_size)]
    return {name: np.concatenate([np.asarray(p[name]) for p in parts]) for name in parts[0]}
