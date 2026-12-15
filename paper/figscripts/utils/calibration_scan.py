"""Read the technical calibration counts and resolve the chosen cuts."""

import csv
from pathlib import Path

import yaml

from figscripts.utils.report_data import load_snapshot

RESULTS = Path(__file__).resolve().parents[2] / "results"
DATA = RESULTS / "calibration"


def figure_settings():
    return yaml.safe_load((DATA / "figures.yaml").read_text())


def load_points():
    points = {}
    with (DATA / "points.csv").open() as stream:
        for row in csv.DictReader(stream):
            point = {k: row.pop(k) for k in ("id", "model", "decoder")}
            point.update((k, float(v)) for k, v in row.items() if v)
            if point["id"] in points:
                raise ValueError(f"Duplicate cut {point['id']}")
            points[point["id"]] = point
    return points


def load_scan(name, points):
    scan = load_snapshot(DATA / f"{name}.json")
    rows = []
    with (DATA / f"{name}.csv").open() as stream:
        for row in csv.DictReader(stream):
            counts = {}
            for stage in ("proto", "kf"):
                for match in ("very_loose", "tight"):
                    level = stage if match == "very_loose" else stage + "@tight"
                    prefix = f"{stage}_{match}"
                    counts[level + "/efficiency"] = [int(row[prefix + "_matched"]), int(row["truth"])]
                    counts[level + "/fake_ratio"] = [int(row[prefix + "_fakes"]), int(row[stage + "_tracks"])]
            rows.append({"point": points[row["point"]], "counts": counts})
    scan["results"] = rows
    return scan


def chosen_points(scan, evaluated_models):
    """Match evaluation checkpoints and numerical thresholds across hit assignments."""
    chosen = set()
    for model in evaluated_models:
        if model["family"] == "reference":
            continue
        inference = model["inference_settings"]
        if model["family"] == "acorn":
            thresholds = dict(
                decoder=inference["builder"],
                score_cut_cc=inference["score_cut_cc"],
                walk_min=inference["score_cut_walk"]["min"],
                walk_add=inference["score_cut_walk"]["add"],
            )
        else:
            thresholds = dict(
                decoder="maskformer",
                object_threshold=inference["object_threshold"],
                mask_threshold=inference["mask_threshold"],
            )
        names = [k for k, v in scan["models"].items() if v == [model["artifact_id"], model["checkpoint_sha256"]]]
        if len(names) != 1:
            raise ValueError(f"Missing or ambiguous evaluation checkpoint {model['artifact_id']}")
        (name,) = names
        matches = [
            r["point"]["id"]
            for r in scan["results"]
            if r["point"]["model"] == name and all(r["point"].get(k) == v for k, v in thresholds.items())
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one scanned point for {name} at {thresholds}")
        chosen.add(matches[0])
    return chosen
