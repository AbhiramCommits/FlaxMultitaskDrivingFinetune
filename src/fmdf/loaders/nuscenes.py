"""Turn the nuScenes label tables into one row per 0.1 s of driving.

Only the JSON tables are needed (``v1.0-trainval_meta.tgz`` or ``v1.0-mini``), no
camera or lidar data. The ego car's position comes from the 20 Hz lidar poses.
Other road users are labelled twice a second. Between labels a feature keeps the
last label and moves it on at its last speed, so no feature sees the future.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from fmdf.data.labels import HZ, MAX_GAP, add_labels

CORRIDOR = 1.75  # metres to each side that count as "ahead of the ego"
NEARBY = 30.0


def yaw_of(q: list[float]) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def ego_signals(stamps: np.ndarray, xy: np.ndarray, yaw: np.ndarray) -> pd.DataFrame:
    """Speed, acceleration and turning at 10 Hz, from past positions only."""
    n = int((stamps[-1] - stamps[0]) * HZ) + 1
    grid = np.arange(n) / HZ
    seconds = stamps - stamps[0]
    x, y = np.interp(grid, seconds, xy[:, 0]), np.interp(grid, seconds, xy[:, 1])
    heading = np.interp(grid, seconds, np.unwrap(yaw))

    def rate(values: np.ndarray, steps: int) -> np.ndarray:
        back = np.maximum(np.arange(n) - steps, 0)
        out = (values - values[back]) * HZ / np.maximum(np.arange(n) - back, 1)
        out[0] = out[1]
        return out

    speed = np.hypot(rate(x, 2), rate(y, 2))
    yaw_rate = rate(heading, 3)
    return pd.DataFrame(
        {
            "t": np.arange(n),
            "x": x,
            "y": y,
            "heading": heading,
            "speed": speed,
            "accel": rate(speed, 5),
            "yaw_rate": yaw_rate,
            "curvature": yaw_rate / np.maximum(speed, 1.0),
        }
    )


def lead_at(ego: np.ndarray, others: list[tuple[str, float, float]]) -> tuple[str, float]:
    """Nearest vehicle straight ahead: (id, gap between centres), or ("", MAX_GAP)."""
    x, y, heading = ego
    best = ("", MAX_GAP)
    for token, ox, oy in others:
        dx, dy = ox - x, oy - y
        forward = np.cos(heading) * dx + np.sin(heading) * dy
        side = -np.sin(heading) * dx + np.cos(heading) * dy
        if 2.0 < forward < best[1] and abs(side) < CORRIDOR:
            best = (token, float(forward))
    return best


def surroundings(ego: pd.DataFrame, frames: list[dict]) -> tuple[pd.DataFrame, np.ndarray]:
    """Features about other road users, and the measured gap used for labels.

    ``frames`` holds, for each labelled moment, the seconds since the scene start,
    the vehicles as (id, x, y), and the number of road users nearby.
    """
    pose = ego[["x", "y", "heading"]].to_numpy()
    when = np.array([f["seconds"] for f in frames])
    row = np.clip(np.floor(when * HZ + 0.5).astype(int), 0, len(ego) - 1)
    leads = [lead_at(pose[r], f["vehicles"]) for r, f in zip(row, frames, strict=True)]
    closing = np.zeros(len(frames))
    for k in range(1, len(frames)):
        token, gap = leads[k]
        before = {v[0]: v for v in frames[k - 1]["vehicles"]}.get(token)
        if before is not None:
            x, y, heading = pose[row[k - 1]]
            old = np.cos(heading) * (before[1] - x) + np.sin(heading) * (before[2] - y)
            closing[k] = (old - gap) / max(when[k] - when[k - 1], 0.1)
    gaps = np.array([gap for _, gap in leads])

    grid = ego["t"].to_numpy() / HZ
    last = np.clip(np.searchsorted(when, grid + 1e-6, side="right") - 1, 0, None)
    moved = np.where(gaps[last] < MAX_GAP, gaps[last] - closing[last] * (grid - when[last]), MAX_GAP)
    features = pd.DataFrame(
        {
            "lead_gap": np.clip(moved, 0.0, MAX_GAP),
            "lead_closing": closing[last],
            "n_agents": np.array([f["nearby"] for f in frames])[last],
        }
    )
    # For labels, hold each measured gap from its own moment to the next one.
    return features, gaps[last]


def load(root: str | Path, version: str) -> pd.DataFrame:
    tables = Path(root) / version

    def read(name: str) -> list[dict]:
        return json.loads((tables / f"{name}.json").read_text())

    logs = {r["token"]: r for r in read("log")}
    scenes = {r["token"]: r for r in read("scene")}
    samples = {r["token"]: (r["scene_token"], r["timestamp"] / 1e6) for r in read("sample")}
    kinds = {r["token"]: r["name"] for r in read("category")}
    kind_of = {r["token"]: kinds[r["category_token"]] for r in read("instance")}

    pose_scene = {
        r["ego_pose_token"]: samples[r["sample_token"]][0]
        for r in read("sample_data")
        if "/LIDAR_TOP/" in r["filename"]
    }
    poses: dict[str, list] = defaultdict(list)
    for r in read("ego_pose"):
        scene = pose_scene.get(r["token"])
        if scene is not None:
            poses[scene].append((r["timestamp"] / 1e6, *r["translation"][:2], yaw_of(r["rotation"])))

    around: dict[str, list] = defaultdict(list)
    for r in read("sample_annotation"):
        kind = kind_of[r["instance_token"]]
        if kind.startswith(("vehicle.", "human.")):
            around[r["sample_token"]].append((kind, r["instance_token"], *r["translation"][:2]))
    moments: dict[str, list] = defaultdict(list)
    for token, (scene, stamp) in samples.items():
        moments[scene].append((stamp, token))

    out = []
    for token, scene in sorted(scenes.items(), key=lambda item: item[1]["name"]):
        track = np.array(sorted(poses[token]))
        ego = ego_signals(track[:, 0], track[:, 1:3], track[:, 3])
        frames = []
        for stamp, sample in sorted(moments[token]):
            seconds = stamp - track[0, 0]
            r = min(max(int(seconds * HZ + 0.5), 0), len(ego) - 1)
            x, y = ego["x"].iloc[r], ego["y"].iloc[r]
            seen = around[sample]
            frames.append(
                {
                    "seconds": seconds,
                    "vehicles": [(i, ox, oy) for kind, i, ox, oy in seen if kind.startswith("vehicle.")],
                    "nearby": sum(np.hypot(ox - x, oy - y) < NEARBY for _, _, ox, oy in seen),
                }
            )
        features, true_gap = surroundings(ego, frames)
        rows = pd.concat([ego, features], axis=1)
        text = scene["description"].lower()
        rows["rain"] = int("rain" in text)
        rows["night"] = int("night" in text)
        rows = add_labels(rows, true_gap).drop(columns=["x", "y"])
        log = logs[scene["log_token"]]
        rows.insert(0, "scene_id", scene["name"])
        rows.insert(0, "log_id", log["logfile"])
        rows.insert(0, "city", log["location"].split("-")[0])
        out.append(rows)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="folder that holds the version folder")
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--out", default="data/raw.parquet")
    args = parser.parse_args()
    table = load(args.root, args.version)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out)
    print(f"{table['scene_id'].nunique()} scenes, {table['log_id'].nunique()} logs, {len(table)} rows")
