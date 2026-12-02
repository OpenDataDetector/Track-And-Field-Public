import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results/compute-performance"


def read(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def test_maskformer_histories_share_the_gnn_cohort_and_match_their_counts():
    rows = read("training-histories-pu200.csv")
    gnn = read("gnn128-training-history.csv")
    assert len(rows) == 57
    endpoint, = [r for r in rows if r["model"] == "EdgeGeo + dynamic kNN (84k)"]
    assert endpoint["global_step"] == "84000"
    assert endpoint["cumulative_a100_gpu_hours"] == ""
    assert {int(r["targets_all_pt"]) for r in rows} == {103146}
    assert {int(r["targets_pt_ge_10_gev"]) for r in rows} == {653}
    assert {(int(r["n_events"]), int(r["eligible_all_pt"]), int(r["eligible_pt_ge_10_gev"])) for r in gnn} == {(128, 103146, 653)}
    for row in rows:
        for metric, matched, targets in (("tight_eff_all_pt_pct", "tight_matched_all_pt", "targets_all_pt"),
                                         ("tight_eff_pt_ge_10_gev_pct", "tight_matched_pt_ge_10_gev",
                                          "targets_pt_ge_10_gev")):
            assert row[metric] == f"{100 * int(row[matched]) / int(row[targets]):.2f}"
        assert len(row["checkpoint_sha256"]) == 64


def test_training_time_boundaries_cover_every_timed_history():
    rows = read("training-histories-pu200.csv")
    times = read("training-time-pu200.csv")
    for model in {r["model"] for r in rows if r["cumulative_a100_gpu_hours"]}:
        bounds = {int(t["global_step"]): float(t["cumulative_a100_gpu_hours"]) for t in times if t["model"] == model}
        own = [r for r in rows if r["model"] == model]
        assert bounds[0] == 0
        last = max(bounds)
        assert int(own[-1]["global_step"]) == last
        assert abs(float(own[-1]["cumulative_a100_gpu_hours"]) - bounds[last]) < .051
        hours = [float(r["cumulative_a100_gpu_hours"]) for r in own]
        assert hours == sorted(hours)
