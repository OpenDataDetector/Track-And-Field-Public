"""Collect one GNN track builder's sufficient statistics on the paper cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
import zstandard
from tracking_core import summary


def add_batch_rates(counts, record):
    if record["provenance"]["fake_rate_matching"] != "all_particles" or record["working_points"][
        record["default_working_point"]
    ] != [0.5, True]:
        raise ValueError("Expected very-loose double matching and all-particle fakes")
    for stage in ("proto", "kf"):
        for suffix, level, metrics in (
            ("", stage + "@tight", ("efficiency", "fake_rate")),
            ("@very_loose", stage, ("efficiency", "fake_rate", "duplicate_rate")),
        ):
            rates = summary.rates(record, level, selection="physics")
            for metric in metrics:
                pair = counts.setdefault(stage + suffix + "/" + metric, [0, 0])
                pair[0] += int(rates[metric]["accepted"])
                pair[1] += int(rates[metric]["total"])


def collect(directory, cohort, bin_stage="kf"):
    counts = {}
    bins = {}
    seen = []
    settings = None
    for batch in sorted(directory.glob("eval-*")):
        config = json.loads((batch / "meta.json").read_text())["config"]
        if settings is None:
            settings = config
        elif config != settings:
            raise ValueError(f"Builder settings differ in {batch}")
        record = summary.load(batch)
        seen.extend(record["events"])
        add_batch_rates(counts, record)
        bundle = summary.load_bundle(batch)
        for axis in ("eta", "LogPt"):
            hist = summary.binned(bundle, bin_stage + "@tight", "trackeff_vs_" + axis, selection="physics")
            edges = [*hist["lo"], hist["hi"][-1]]
            row = bins.setdefault(
                axis,
                dict(
                    edges=edges, accepted=np.zeros(len(edges) - 1, dtype=int), total=np.zeros(len(edges) - 1, dtype=int)
                ),
            )
            np.testing.assert_array_equal(row["edges"], edges)
            for field in ("accepted", "total"):
                values = np.asarray(hist[field])
                np.testing.assert_array_equal(values, values.astype(int))
                row[field] += values.astype(int)
        del bundle
    if seen != cohort or len(set(seen)) != 1000:
        raise ValueError("Builder report events differ from the ordered 1000-event paper cohort")
    return dict(run=directory.name, settings=settings, bin_stage=bin_stage, events=len(seen), rates=counts, bins=bins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bin-stage", choices=("proto", "kf"), default="kf")
    args = parser.parse_args()
    path = Path(__file__).parent / "results/pattern-recognition/counts.json.zst"
    with zstandard.open(path, "rt") as stream:
        events = json.load(stream)["events"]
    result = collect(args.run, events, args.bin_stage)
    args.output.write_text(json.dumps(result, default=lambda value: value.tolist()) + "\n")
