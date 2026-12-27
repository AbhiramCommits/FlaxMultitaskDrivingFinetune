"""Synthetic scenes with the same columns as the real ones, for tests and CI."""

import argparse

import numpy as np
import pandas as pd

from fmdf.data.labels import HZ, MAX_GAP, add_labels

CITIES = {
    "boston": {"speed": 7.0, "agents": 8, "turn": 0.10, "rain": 0.3, "night": 0.0},
    "singapore": {"speed": 5.0, "agents": 5, "turn": 0.15, "rain": 0.1, "night": 0.4},
}


def generate_scene(rng: np.random.Generator, city: str, steps: int = 200) -> pd.DataFrame:
    """A car that follows another one, brakes when it gets close, and may turn."""
    p = CITIES[city]
    speed, accel, yaw_rate, heading = p["speed"] + rng.normal(0, 1), 0.0, 0.0, 0.0
    gap, lead_speed, lead_accel = rng.uniform(8, 50), p["speed"], 0.0
    turn_at = rng.integers(steps) if rng.random() < 0.5 else -1
    side = rng.choice([-1, 1])
    # Emergency stops, often enough that every split has some hard brakes.
    stop_at = rng.integers(40, steps - 40) if rng.random() < 0.4 else -100
    rows = []
    for t in range(steps):
        lead_accel = 0.95 * lead_accel + rng.normal(0, 0.25)
        lead_speed = float(np.clip(lead_speed + lead_accel / HZ, 0, 16))
        wanted = 0.4 * (p["speed"] - speed) + 0.6 * (lead_speed - speed) * (gap < 25)
        wanted -= 40 / max(gap, 2) ** 2 * speed / 3
        if stop_at <= t < stop_at + 12:
            wanted = -5.0
        accel += (np.clip(wanted, -6, 2) - accel) * 0.3 + rng.normal(0, 0.05)
        speed = max(0.0, speed + accel / HZ)
        gap = float(np.clip(gap + (lead_speed - speed) / HZ, 2, 80))
        yaw_rate += ((side * p["turn"] * 3 if turn_at <= t < turn_at + 35 else 0.0) - yaw_rate) * 0.15
        heading += yaw_rate / HZ
        rows.append(
            {
                "t": t,
                "speed": speed,
                "accel": accel,
                "yaw_rate": yaw_rate,
                "curvature": yaw_rate / max(speed, 1.0),
                "heading": heading,
                "lead_gap": min(gap, MAX_GAP),
                "lead_closing": speed - lead_speed if gap < MAX_GAP else 0.0,
                "n_agents": int(rng.poisson(p["agents"])),
            }
        )
    scene = pd.DataFrame(rows)
    scene["rain"] = int(rng.random() < p["rain"])
    scene["night"] = int(rng.random() < p["night"])
    return add_labels(scene, scene["lead_gap"].to_numpy())


def generate(n_scenes: int = 200, scenes_per_log: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    scenes = []
    for i in range(n_scenes):
        city = list(CITIES)[(i // scenes_per_log) % 2]
        scene = generate_scene(rng, city)
        scene.insert(0, "scene_id", f"scene-{i:04d}")
        scene.insert(0, "log_id", f"log-{i // scenes_per_log:03d}")
        scene.insert(0, "city", city)
        scenes.append(scene)
    return pd.concat(scenes, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=200)
    parser.add_argument("--out", default="data/raw.parquet")
    args = parser.parse_args()
    generate(args.scenes).to_parquet(args.out)
