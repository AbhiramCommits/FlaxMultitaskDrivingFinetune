"""LoRA for the attention query and value weights.

The pretrained weights stay as they are. For each target weight W the model uses
W + (alpha / rank) * A @ B, and only A, B and the task heads are trained.
"""

import jax
import jax.numpy as jnp
from flax.traverse_util import flatten_dict, unflatten_dict

MODES = ("lora", "full", "head_only")


def _targets(flat: dict) -> list[tuple]:
    return [k for k in sorted(flat) if k[-1] == "kernel" and k[-2] in ("query", "value")]


def init_lora(params: dict, rank: int, key: jax.Array) -> dict:
    """One (A, B) pair per target. B starts at zero, so nothing changes at first."""
    flat = flatten_dict(params)
    out = {}
    for path in _targets(flat):
        key, sub = jax.random.split(key)
        kernel = flat[path]
        a = jax.random.normal(sub, (kernel.shape[0], rank)) / jnp.sqrt(rank)
        out["/".join(path)] = {"a": a, "b": jnp.zeros((rank, *kernel.shape[1:]))}
    return out


def merge_lora(params: dict, lora: dict, scale: float) -> dict:
    flat = dict(flatten_dict(params))
    for name, pair in lora.items():
        path = tuple(name.split("/"))
        flat[path] = flat[path] + scale * jnp.tensordot(pair["a"], pair["b"], axes=1)
    return unflatten_dict(flat)


def split_params(params: dict, mode: str, rank: int, key: jax.Array) -> tuple[dict, dict]:
    """Return (trainable, frozen) for a fine-tuning mode."""
    if mode == "full":
        return params, {}
    trainable = {"heads": params["heads"]}
    if mode == "lora":
        trainable["lora"] = init_lora(params["trunk"], rank, key)
    elif mode != "head_only":
        raise ValueError(f"mode must be one of {MODES}")
    return trainable, {"trunk": params["trunk"]}


def join_params(trainable: dict, frozen: dict, scale: float) -> dict:
    """The full parameters the model runs with."""
    if not frozen:
        return trainable
    trunk = frozen["trunk"]
    if "lora" in trainable:
        trunk = merge_lora(trunk, trainable["lora"], scale)
    return {"trunk": trunk, "heads": trainable["heads"]}


def count(params: dict) -> int:
    return sum(leaf.size for leaf in jax.tree_util.tree_leaves(params))
