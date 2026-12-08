import csv

import pytest
from figscripts.figures.compute_headline import (
    RESULTS,
    STAGES,
    compute_table,
    footer,
    highpt_efficiencies,
    load_results,
)


def test_headline_joins_measured_stages_to_manuscript_pipelines():
    latency, metrics = load_results()
    assert STAGES["EdgeGeo, no filter"] == ("modulemap", "edgegeo_nofilter")
    assert STAGES["FlexGeo, no filter"] == ("flexgeo_nofilter",)
    totals = {name: round(sum(latency[key] for key in stages), 1)
              for name, stages in STAGES.items()}
    assert totals == {"GNN": 100.3, "EdgeGeo": 168.2, "EdgeGeo + dynKNN": 275.2,
                      "EdgeGeo, no filter": 331.9, "FlexGeo": 286.7, "FlexGeo, no filter": 350.7,
                      "MaskFormer": 150.2}
    # Efficiency and fake-rate panels are the technical tight efficiency and loose fake rate of tab:selection_metrics.
    table = {"EdgeGeo + dynKNN": (93.31, 0.38), "GNN": (92.73, 1.29), "MaskFormer": (66.36, 3.20), "CKF": (82.92, 3.28)}
    for name, values in table.items():
        assert metrics[name] == pytest.approx(values, abs=0.006)
    assert set(metrics) == {"GNN", "MaskFormer", "EdgeGeo", "EdgeGeo + dynKNN", "FlexGeo", "CKF",
                            "EdgeGeo, no filter", "FlexGeo, no filter"}
    # Trackers without a hit filter: tab:filter_swap on the 9,881 test events.
    assert metrics["EdgeGeo, no filter"] == pytest.approx((80.48, 1.34), abs=0.006)
    assert metrics["FlexGeo, no filter"] == pytest.approx((87.29, 1.17), abs=0.006)


def test_highpt_uses_prefit_tight_paper_cuts_on_the_common_cohort():
    counts = {"GNN": 1606, "EdgeGeo": 1613, "EdgeGeo + dynKNN": 1708, "FlexGeo": 1506, "MaskFormer": 1234, "CKF": 1741}
    expected = {key: 100 * n / 1895 for key, n in counts.items()}
    expected.update({"EdgeGeo, no filter": 100 * 31997 / 44275, "FlexGeo, no filter": 100 * 36130 / 44275})
    assert highpt_efficiencies() == pytest.approx(expected)


def test_component_table_has_three_latency_columns_and_one_memory_column():
    rows = [line for line in compute_table().splitlines() if " & " in line]
    assert len(rows) == 16
    assert rows[0].startswith("Component & H100 NVL & A100 SXM4 & RTX 5000 Ada")
    assert rows[1].startswith("ModuleMap & 43 [38, 64] &  & 117 [98, 161]")
    assert any(row.startswith("GraphMF-kNN tracker & 144 [98, 207] & 244 [199, 365] & 268 [203, 423] & 6.28") for row in rows)
    assert any(row.startswith("GraphMF tracker, no filter & 289 [244, 313] &  &  &") for row in rows)
    assert any(row.startswith("RopeMF tracker, no filter & 351 [302, 439] &  &  &") for row in rows)
    # 2026-12-07 (Daniel): the A100-only row of the RopeMF tracker behind the GraphMF filter is dropped
    assert not any(row.startswith("RopeMF tracker, GraphMF filter") for row in rows)
    assert all(row.replace(r"\&", "").count("&") == 4 for row in rows)
    assert "Peak [GiB]" in rows[0]
    with (RESULTS / "compute-performance/memory-h100-nvl.csv").open() as stream:
        memory = list(csv.DictReader(stream))
    assert len(memory) == len(rows) - 1
    for entry in memory:
        assert int(entry["peak_allocated_bytes"]) > 0
        assert entry["allocation_backend"] == ("nativecuda" if entry["component"] == "modulemap" else "pytorch")
    native = next(entry for entry in memory if entry["component"] == "modulemap")
    assert rows[1].split("&")[-1].strip().startswith(f"{int(native['peak_allocated_bytes']) / 2**30:.2f}")
    assert next(row for row in rows if row.startswith("GNN &")).split("&")[-1].strip().startswith("5.93")


def test_footer_names_evaluated_and_timed_checkpoints_separately():
    assert footer() == ("Performance columns: GraphMF, RopeMF and VanillaMF, window 2048 at 84k updates; GNN at "
                        "2.424M updates, CC threshold 0.075. Latency: the same architectures at 69k and 1.616M "
                        "updates, CC threshold 0.03.")


def test_component_table_rejects_a_missing_measurement(monkeypatch):
    import figscripts.figures.compute_headline as headline

    original = headline.timings

    def drop_edgegeo(device):
        rows = original(device)
        rows.pop("edgegeo")
        return rows

    monkeypatch.setattr(headline, "timings", drop_edgegeo)
    with pytest.raises(ValueError, match="edgegeo"):
        headline.compute_table()
