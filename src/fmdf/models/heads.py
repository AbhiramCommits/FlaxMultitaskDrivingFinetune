"""One linear head per task on the pooled sequence."""

import flax.linen as nn
import jax.numpy as jnp

from fmdf.data.labels import EVENTS


class MultiTaskHeads(nn.Module):
    @nn.compact
    def __call__(self, pooled: jnp.ndarray) -> dict[str, jnp.ndarray]:
        return {
            "event": nn.Dense(len(EVENTS), name="event_head")(pooled),
            "min_gap": nn.Dense(1, name="min_gap_head")(pooled).squeeze(-1),
            "hard_brake": nn.Dense(1, name="hard_brake_head")(pooled).squeeze(-1),
        }
