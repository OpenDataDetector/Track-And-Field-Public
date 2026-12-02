"""One-shot regenerator for baselines/acorn/tests/fixtures/colliderml_mini_hf/.

Slices the first N event_ids from a full ttbar_pu0 shard and writes them
back out in the same nested HF layout acorn's ColliderMLReader expects
(<data_dir>/<config_id>_{tracker_hits,particles}/data/<config_id>_*/*.parquet).

Uses pyarrow directly (not polars/pandas writers) to preserve the source
file's exact arrow schema -- acorn's colliderml_utils.validate_file_schema
does a strict schema comparison, and generic parquet writers emit
`large_list` for these list columns where the source uses plain `list`,
which fails that check.

Consumed by baselines/acorn/tests/fixtures/colliderml_mini_hf/ as well as
packages/tracking_core/tests/{test_report,test_colliderml_eval}.py.

Usage:
    uv run --no-sync python baselines/acorn/scripts/build_mini_fixture.py \\
        <colliderml_data_dir> [n_events]

    <colliderml_data_dir> is the HF-layout root containing
    ttbar_pu0_tracker_hits/ and ttbar_pu0_particles/ (see baselines/acorn/README.md's
    "Data" section).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DST = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "colliderml_mini_hf"
CONFIG_ID = "ttbar_pu0"


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(f"usage: {sys.argv[0]} <colliderml_data_dir> [n_events]")
    data_dir = Path(sys.argv[1])
    n_events = int(sys.argv[2]) if len(sys.argv) == 3 else 5

    for kind in ("tracker_hits", "particles"):
        src_path = data_dir / f"{CONFIG_ID}_{kind}" / "data" / f"{CONFIG_ID}_{kind}" / "train-00000-of-01000.parquet"
        table = pq.read_table(src_path)
        event_ids = sorted(table["event_id"].unique().to_pylist())[:n_events]
        sliced = table.filter(pc.is_in(table["event_id"], value_set=pa.array(event_ids)))

        dst_dir = DST / f"{CONFIG_ID}_{kind}" / "data" / f"{CONFIG_ID}_{kind}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / "train-00000-of-00001.parquet"
        pq.write_table(sliced, dst_path)
        print(f"{kind}: {sliced.num_rows} rows, {len(event_ids)} events -> {dst_path}")


if __name__ == "__main__":
    main()
