"""Data-parallel gradients with ``jax.pmap``."""

from collections.abc import Callable

import jax


def shard(tree: dict, devices: int) -> dict:
    """Split the first axis of every array across devices."""
    return jax.tree_util.tree_map(lambda a: a.reshape(devices, a.shape[0] // devices, *a.shape[1:]), tree)


def parallel_grads(loss_fn: Callable, params: dict, batch: dict, devices: int) -> dict:
    """Gradient of ``loss_fn(params, batch)`` averaged over equal shards."""

    def one(batch: dict) -> dict:
        return jax.lax.pmean(jax.grad(loss_fn)(params, batch), axis_name="devices")

    out = jax.pmap(one, axis_name="devices", devices=jax.devices()[:devices])(shard(batch, devices))
    return jax.tree_util.tree_map(lambda a: a[0], out)
