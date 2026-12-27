"""Two CPU devices for the sharding test, and a small synthetic dataset."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")

import pytest

from fmdf.data.generate import generate
from fmdf.data.sql import build


@pytest.fixture(scope="session")
def windows_path(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    generate(n_scenes=120, scenes_per_log=2).to_parquet(out / "raw.parquet")
    build(str(out / "raw.parquet"), str(out / "windows.parquet"))
    return str(out / "windows.parquet")
