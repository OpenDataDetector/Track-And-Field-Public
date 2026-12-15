import csv

import pytest
from figscripts.utils.calibration_scan import DATA, RESULTS, chosen_points, load_points, load_scan
from figscripts.utils.report_data import load_snapshot


def test_count_tables_use_the_same_schema_and_cover_the_catalog():
    points = load_points()
    ids = set()
    headers = []
    for name, size, truth in (("inclusive", 329, 78837), ("highpt", 329, 1895)):
        with (DATA / f"{name}.csv").open() as stream:
            reader = csv.DictReader(stream)
            headers.append(reader.fieldnames)
            rows = list(reader)
        assert len(rows) == len({r["point"] for r in rows}) == size
        assert {int(r["truth"]) for r in rows} == {truth}
        gnn = [points[r["point"]] for r in rows if points[r["point"]]["model"] == "acorn"]
        decoders = [p["decoder"] for p in gnn]
        assert decoders.count("fastwalk") == 80
        assert decoders.count("ccjr") == 12
        assert decoders.count("cc") == 12
        cc = {p["score_cut_cc"] for p in gnn if p["decoder"] == "cc"}
        ccjr = {p["score_cut_cc"] for p in gnn if p["decoder"] == "ccjr"}
        assert cc == ccjr
        ids.update(r["point"] for r in rows)
    assert headers[0] == headers[1]
    assert ids == set(points)


def test_chosen_points_follow_evaluated_thresholds_across_hit_assignments():
    scan = load_scan("inclusive", load_points())
    current = load_snapshot(RESULTS / "pattern-recognition/counts.json.zst")["models"]
    models = [m for m in current if m["family"] in ("acorn", "window")]
    window = next(m for m in models if m["family"] == "window")
    window["artifact_id"], window["checkpoint_sha256"] = scan["models"]["window2048_continued"]
    acorn = next(m for m in models if m["family"] == "acorn")
    walk = acorn["inference_settings"]["score_cut_walk"]
    walk["min"] = 0.1
    original = chosen_points(scan, models)
    walk["min"] = 0.2
    updated = chosen_points(scan, models)
    assert len(original - updated) == len(updated - original) == 1
    walk["min"] = 0.1234
    with pytest.raises(ValueError, match="one scanned point"):
        chosen_points(scan, models)
    walk["min"] = 0.1
    model = next(m for m in models if m["family"] == "window")
    model["inference_settings"]["assignment_policy"] = "shared"
    shared = chosen_points(scan, models)
    model["inference_settings"]["assignment_policy"] = "legacy"
    exclusive = chosen_points(scan, models)
    assert shared == exclusive
    model["inference_settings"]["object_threshold"] = 0.7
    (point,) = exclusive - chosen_points(scan, models)
    assert load_points()[point]["model"] == next(k for k, v in scan["models"].items() if v[0] == model["artifact_id"])
    model["checkpoint_sha256"] = "different"
    with pytest.raises(ValueError, match="checkpoint"):
        chosen_points(scan, models)
