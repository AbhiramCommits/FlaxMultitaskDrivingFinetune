setup:
	python3 -m venv .venv
	.venv/bin/pip install -e ".[dev]"

data:  # synthetic; see README.md for nuScenes
	mkdir -p data
	python -m fmdf.data.generate --out data/raw.parquet
	python -m fmdf.data.sql --counts data/counts.json

train:
	python -m fmdf.experiments.run

test:
	pytest -q
