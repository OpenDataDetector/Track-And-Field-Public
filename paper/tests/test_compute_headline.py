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
    assert metrics["EdgeGeo + dynKNN"] == pytest.approx((100 * 73670 / 78837, 100 * 206 / 89259))
    assert metrics["GNN"] == pytest.approx((100 * 73030 / 78837, 100 * 1566 / 138084))
    assert metrics["MaskFormer"] == pytest.approx((100 * 52628 / 78837, 100 * 2134 / 85983))
    assert metrics["CKF"] == pytest.approx((100 * 667651 / 804351, 100 * 48558 / 1504475))
    assert set(metrics) == {"GNN", "MaskFormer", "EdgeGeo", "EdgeGeo + dynKNN", "FlexGeo", "CKF"}


def test_highpt_uses_prefit_tight_paper_cuts_on_the_common_cohort():
    counts = {"GNN": 1606, "EdgeGeo": 1613, "EdgeGeo + dynKNN": 1704, "FlexGeo": 1506, "MaskFormer": 1234, "CKF": 1741}
    assert highpt_efficiencies() == pytest.approx({key: 100 * n / 1895 for key, n in counts.items()})


def test_component_table_has_three_latency_columns_and_one_memory_column():
    rows = [line for line in compute_table().splitlines() if " & " in line]
    assert len(rows) == 17
    assert rows[0].startswith("Component & H100 NVL & A100 SXM4 & RTX 5000 Ada")
    assert rows[1].startswith("ModuleMap & 43 [38, 64] &  & 117 [98, 161]")
    assert any(row.startswith("EdgeGeo tracker + dynKNN & 144 [98, 207] &  & 268 [203, 423] & 6.28") for row in rows)
    assert any(row.startswith("EdgeGeo tracker, no filter & 289 [244, 313] &  &  &") for row in rows)
    assert any(row.startswith("FlexGeo tracker, no filter & 351 [302, 439] &  &  &") for row in rows)
    edge = next(row for row in rows if row.startswith("FlexGeo tracker, edge-aware filter"))
    assert edge == r"FlexGeo tracker, edge-aware filter &  & 83 [70, 103] &  &  \\"
    assert all(row.count("&") == 4 for row in rows)
    assert "Peak [GiB]" in rows[0]
    with (RESULTS / "compute-performance/memory-h100-nvl.csv").open() as stream:
        memory = list(csv.DictReader(stream))
    assert len(memory) == len(rows) - 2
    for entry in memory:
        assert int(entry["peak_allocated_bytes"]) > 0
        assert entry["allocation_backend"] == ("nativecuda" if entry["component"] == "modulemap" else "pytorch")
    native = next(entry for entry in memory if entry["component"] == "modulemap")
    assert rows[1].split("&")[-1].strip().startswith(f"{int(native['peak_allocated_bytes']) / 2**30:.2f}")
    assert next(row for row in rows if row.startswith("GNN &")).split("&")[-1].strip().startswith("5.93")


def test_footer_names_evaluated_and_timed_checkpoints_separately():
    assert footer() == ("Performance columns: EdgeGeo, FlexGeo and Window-2,048 MaskFormer at 84k updates; GNN at "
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
