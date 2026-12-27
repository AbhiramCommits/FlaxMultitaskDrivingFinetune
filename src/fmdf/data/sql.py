"""Cut rows into windows and split them by log, in DuckDB."""

import argparse
import json
from pathlib import Path

import duckdb

QUERIES = Path(__file__).resolve().parents[3] / "queries"


def build(raw: str, out: str) -> dict:
    """Write one Parquet file of windows and return what is in each split."""
    con = duckdb.connect()
    con.execute("CREATE TABLE raw AS SELECT * FROM read_parquet(?)", [raw])
    for name in ("assemble_windows", "split_by_log"):
        con.execute((QUERIES / f"{name}.sql").read_text())
    con.execute(f"COPY (SELECT * FROM windows_split ORDER BY scene_id, end_t) TO '{out}' (FORMAT parquet)")
    counts = con.execute(
        """
        SELECT city, split, count(DISTINCT log_id) AS logs, count(DISTINCT scene_id) AS scenes,
               count(*) AS windows, round(avg(hard_brake), 4) AS hard_brake,
               round(avg((min_gap < 1)::INT), 3) AS has_lead,
               round(avg((event = 0)::INT), 3) AS steady, round(avg((event = 1)::INT), 3) AS turns,
               round(avg((event = 2)::INT), 3) AS slows, round(avg((event = 3)::INT), 3) AS speeds_up
        FROM windows_split GROUP BY city, split ORDER BY city, split
        """
    ).fetchdf()
    print(counts.to_string())
    return counts.to_dict("records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw.parquet")
    parser.add_argument("--out", default="data/windows.parquet")
    parser.add_argument("--counts", default="results/data.json")
    args = parser.parse_args()
    found = build(args.raw, args.out)
    Path(args.counts).parent.mkdir(parents=True, exist_ok=True)
    Path(args.counts).write_text(json.dumps(found, indent=1) + "\n")
