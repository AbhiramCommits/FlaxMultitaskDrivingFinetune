"""The loader on small hand-made tables in the nuScenes layout."""

import json
import math

import numpy as np
import pytest

from fmdf.data.labels import FEATURES, MAX_GAP
from fmdf.data.sql import build
from fmdf.loaders.nuscenes import ego_signals, load


def quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


@pytest.fixture
def tables(tmp_path):
    """Two 10 s scenes. The ego drives north at 8 m/s behind a car that starts 30 m
    ahead at 6 m/s. A walker, a car in the next lane and a traffic cone stand near."""
    out = tmp_path / "v1.0-test"
    out.mkdir()
    rows = {name: [] for name in ("log", "scene", "sample", "sample_data", "ego_pose", "sample_annotation", "instance")}
    kinds = {
        "lead": "vehicle.car",
        "side": "vehicle.truck",
        "walker": "human.pedestrian.adult",
        "cone": "movable_object.trafficcone",
    }
    rows["category"] = [{"token": c, "name": c} for c in kinds.values()]
    for s, (place, text) in enumerate([("boston-seaport", "Rain, turn"), ("singapore-onenorth", "Night, parked cars")]):
        rows["log"].append({"token": f"l{s}", "logfile": f"log{s}", "location": place})
        rows["scene"].append({"token": f"s{s}", "name": f"scene-{s}", "log_token": f"l{s}", "description": text})
        for name, kind in kinds.items():
            rows["instance"].append({"token": f"{name}{s}", "category_token": kind})
        base = 1e9 + 1000 * s
        for k in range(201):
            t = 0.05 * k
            sample = f"s{s}k{k // 10}"
            pose = {
                "timestamp": round((base + t) * 1e6),
                "translation": [100.0, 8 * t, 0],
                "rotation": quat(math.pi / 2),
            }
            for channel in ("LIDAR_TOP", "CAM_FRONT"):
                token = f"{s}-{k}-{channel}"
                rows["ego_pose"].append({"token": token, **pose})
                rows["sample_data"].append(
                    {"ego_pose_token": token, "sample_token": sample, "filename": f"sweeps/{channel}/{token}"}
                )
            if k % 10 == 0:
                rows["sample"].append({"token": sample, "scene_token": f"s{s}", "timestamp": pose["timestamp"]})
                where = {
                    "lead": (100, 30 + 6 * t),
                    "side": (104, 8 * t + 5),
                    "walker": (95, 8 * t),
                    "cone": (100, 8 * t + 3),
                }
                for name, xy in where.items():
                    rows["sample_annotation"].append(
                        {"sample_token": sample, "instance_token": f"{name}{s}", "translation": [*xy, 0]}
                    )
    for name, table in rows.items():
        (out / f"{name}.json").write_text(json.dumps(table))
    return tmp_path


def test_loader_reads_the_drive(tables):
    df = load(tables, "v1.0-test")
    assert set(df["city"]) == {"boston", "singapore"}
    boston, singapore = (df[df["city"] == c] for c in ("boston", "singapore"))
    assert boston["rain"].all() and not boston["night"].any()
    assert singapore["night"].all() and not singapore["rain"].any()
    np.testing.assert_allclose(boston["speed"], 8.0, atol=1e-3)
    np.testing.assert_allclose(boston["accel"], 0.0, atol=1e-3)
    assert (boston["n_agents"] == 3).sum() > 0 and boston["n_agents"].max() == 3  # not the cone


def test_gap_to_the_car_ahead_moves_on_between_labels(tables):
    df = load(tables, "v1.0-test")
    scene = df[df["city"] == "boston"].set_index("t")
    # The gap shrinks by 2 m/s. The first label has no speed yet.
    for t in (12, 20, 37, 60):
        assert scene.loc[t, "lead_gap"] == pytest.approx(30 - 0.2 * t, abs=0.05)
        assert scene.loc[t, "lead_closing"] == pytest.approx(2.0, abs=0.05)
    assert scene.loc[30, "min_gap"] * MAX_GAP == pytest.approx(30 - 0.2 * 50, abs=0.05)


def test_features_never_see_the_future(tables):
    before = load(tables, "v1.0-test")
    folder = tables / "v1.0-test"
    cut = (1e9 + 5.0) * 1e6
    poses = json.loads((folder / "ego_pose.json").read_text())
    for p in poses:
        if p["timestamp"] > cut:
            p["translation"][1] += 50.0
    (folder / "ego_pose.json").write_text(json.dumps(poses))
    late = {s["token"] for s in json.loads((folder / "sample.json").read_text()) if s["timestamp"] > cut}
    boxes = json.loads((folder / "sample_annotation.json").read_text())
    for b in boxes:
        if b["sample_token"] in late:
            b["translation"][0] += 30.0
    (folder / "sample_annotation.json").write_text(json.dumps(boxes))
    after = load(tables, "v1.0-test")
    early = (before["city"] == "boston") & (before["t"] <= 50)
    np.testing.assert_allclose(before.loc[early, FEATURES], after.loc[early, FEATURES], atol=1e-9)
    assert not np.allclose(before.loc[early, "min_gap"], after.loc[early, "min_gap"])


def test_braking_is_seen():
    t = np.arange(0, 10, 0.05)
    speed = np.where(t < 5, 10.0, np.maximum(10 - 4 * (t - 5), 0))
    y = np.cumsum(speed) * 0.05
    out = ego_signals(t, np.column_stack([0 * t, y]), np.full_like(t, np.pi / 2))
    assert out.loc[out["t"] == 62, "accel"].item() == pytest.approx(-4.0, abs=0.3)
    assert abs(out.loc[out["t"] < 45, "accel"]).max() < 0.1


def test_windows_can_be_built_from_the_loader(tables, tmp_path):
    load(tables, "v1.0-test").to_parquet(tmp_path / "raw.parquet")
    counts = build(str(tmp_path / "raw.parquet"), str(tmp_path / "windows.parquet"))
    assert sum(c["windows"] for c in counts) == 2 * ((101 - 20 - 32) // 5 + 1)
