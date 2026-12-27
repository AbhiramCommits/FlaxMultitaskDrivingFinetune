"""Combined loss for the three tasks."""

import jax.numpy as jnp
import optax


def combined_loss(preds: dict, labels: dict, weights: dict) -> tuple[jnp.ndarray, dict]:
    """Weighted sum of cross entropy, Huber, and binary cross entropy.

    ``brake_pos_weight`` makes the few hard-braking windows count more.
    """
    event = optax.softmax_cross_entropy_with_integer_labels(preds["event"], labels["event"]).mean()
    gap = optax.huber_loss(preds["min_gap"], labels["min_gap"], delta=0.1).mean() * 10
    brake = optax.sigmoid_binary_cross_entropy(preds["hard_brake"], labels["hard_brake"])
    brake = (brake * jnp.where(labels["hard_brake"] == 1, weights["brake_pos_weight"], 1.0)).mean()
    total = weights["event"] * event + weights["min_gap"] * gap + weights["hard_brake"] * brake
    return total, {"event": event, "min_gap": gap, "hard_brake": brake}
