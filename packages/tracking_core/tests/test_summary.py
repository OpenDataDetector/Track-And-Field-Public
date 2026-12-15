"""summary.json from an ACTS histogram bundle, and its readers (both schema versions)."""

import json

import numpy as np
import pytest
from tracking_core import summary as acts

bh = pytest.importorskip("boost_histogram", reason="evaluation histogram extra not installed")


def test_binned_keeps_empty_bins_with_undefined_efficiency():
    hist = efficiency_hist([-1], [-1, -1])
    data = {"hists": {"input": {"proto": {"trackeff_vs_eta": hist}}}}
    result = acts.binned(data, "proto", "trackeff_vs_eta", selection="technical")
    assert result["total"].tolist() == [2, 0]
    assert result["accepted"].tolist() == [1, 0]
    assert result["lo"].tolist() == [-3, 0]
    assert result["eff"][0] == 0.5
    assert np.isnan(result["eff"][1]) and np.isnan(result["err"][1])


def efficiency_hist(accepted, total, edges=(-3, 0, 3)):
    """An ACTS Efficiency1 as dumped: {accepted, total} histograms, filled at the given x values."""
    out = {}
    for key, values in (("accepted", accepted), ("total", total)):
        histogram = bh.Histogram(bh.axis.Variable(edges))
        histogram.fill(values)
        out[key] = histogram
    return out


def level(eff_accepted, eff_total, fake=((), ()), duplicate=((), ())):
    return {
        "trackeff_vs_eta": efficiency_hist(eff_accepted, eff_total),
        "fakeRatio_vs_phi": efficiency_hist(*fake),
        "duplicationRatio_vs_phi": efficiency_hist(*duplicate),
    }


def bundle():
    classification = {
        "tracks": 9,
        "matched": 3,
        "duplicate": 1,
        "fake": 2,
        "unassociated": 3,
        "fake_rate": 2 / 9,
        "duplicate_rate": 1 / 9,
        "fake_rate_associated": 2 / 6,
        "duplicate_rate_associated": 1 / 6,
    }
    return {
        "eval_kwargs": {"num_events": 2, "pt_min_gev": 1.0, "eta_max": 3.0, "min_measurements": 7},
        "provenance": {
            "event_id_remap": [(1, 40), (0, 75)],
            "prediction_event_ids": [40, 75],
            "working_points": {"very_loose": [0.5, True], "tight": [0.9, True]},
            "default_working_point": "very_loose",
        },
        "levels": {"proto": "very_loose", "proto@tight": "tight", "kf": "very_loose"},
        "track_stats": {"input": {"prototracks": 9.0}},
        "prefit_classification": {"input": {"proto": classification}},
        "hists": {
            "input": {
                "proto": level([-1, 1, 1], [-1, 1, 1, 2]),
                "proto@tight": level([1], [-1, 1, 1, 2]),
                "kf": level([-1, 1], [-1, 1, 1, 2], fake=([1], [1, 1, 2, -2]), duplicate=([], [1, 1, 2, -2])),
                "fit": {"res_d0": bh.Histogram(bh.axis.Regular(2, -1, 1))},
            }
        },
    }


def test_summarize_layout_and_counts(tmp_path):
    summary = acts.write_summary(bundle(), tmp_path, scope="test")
    assert json.loads((tmp_path / "summary.json").read_text()) == json.loads(json.dumps(summary))
    assert summary["schema_version"] == 3 and summary["events"] == [75, 40] and summary["min_measurements"] == 7
    assert summary["levels"]["proto"] == "very_loose" and summary["default_working_point"] == "very_loose"
    proto = summary["inclusive_metrics"]["input"]["proto"]
    assert proto["trackeff_vs_eta"] == {"accepted": 3.0, "total": 4.0}
    assert proto["fakeRatio_vs_phi"] == {"accepted": 0.0, "total": 0.0}  # ACTS leaves proto track-side histograms empty
    assert summary["metrics"]["input"]["proto@tight"]["trackeff_vs_eta"]["fraction"] == 0.25
    assert "fit" not in summary["inclusive_metrics"]["input"]


def test_readers_resolve_the_default_working_point_both_ways(tmp_path):
    summary = acts.summarize(bundle())
    for name in ("proto", "proto@very_loose"):
        result = acts.efficiency(summary, name, selection="technical")
        assert result["eff"] == 0.75 and result["err"] == pytest.approx((0.75 * 0.25 / 4) ** 0.5)
    assert acts.efficiency(summary, "proto@perfect", selection="technical") is None
    # A version-1 summary (no schema_version) that recorded the default matcher twice.
    old = {"inclusive_metrics": {"input": {"proto@very_loose": summary["inclusive_metrics"]["input"]["proto"]}}}
    (tmp_path / "summary.json").write_text(json.dumps(old))
    assert acts.schema_version(tmp_path) == 1
    assert acts.efficiency(tmp_path, "proto", selection="technical")["accepted"] == 3.0
    assert acts.efficiency(tmp_path, "proto") is None  # an old summary has no physics selection
    assert list(acts.selections(tmp_path)) == ["technical"]


def test_summary_preserves_quality_coordinate_provenance():
    data = bundle()
    data['provenance']['quality_coordinates'] = 'truth'
    data['provenance']['proto_seed_selection'] = {'required_for_prefit': False}
    assert acts.summarize(data)['provenance']['quality_coordinates'] == 'truth'
    assert acts.summarize(data)['provenance']['proto_seed_selection'] == {'required_for_prefit': False}


def test_rates_take_proto_fake_and_duplicate_from_the_classification():
    summary = acts.summarize(bundle())
    proto = acts.rates(summary, "proto", selection="technical")
    assert proto["fake_rate"] == {"accepted": 2.0, "total": 6.0}
    assert proto["duplicate_rate"] == {"accepted": 1.0, "total": 6.0}
    assert acts.rates(summary, "proto@tight", selection="technical")["fake_rate"]["total"] == 0.0  # none stored
    kf = acts.rates(summary, "kf", selection="technical")
    assert kf["fake_rate"] == {"accepted": 1.0, "total": 4.0} and kf["efficiency"]["accepted"] == 2.0
    assert acts.classification(summary, "proto@very_loose", selection="technical")["unassociated"] == 3


def test_binned_reads_the_bundle():
    result = acts.binned(bundle(), "proto@very_loose", "trackeff_vs_eta", selection="technical")
    assert list(result["eff"]) == pytest.approx([1.0, 2 / 3]) and list(result["total"]) == [1.0, 3.0]
    assert acts.binned(bundle(), "proto", "missing", selection="technical") is None


def selection_bundle():
    """A schema-3 bundle: physics, physics_hs and technical levels side by side."""
    out = bundle()
    out["selections"] = {"physics": {"ptMin": 1.0}, "physics_hs": {"ptMin": 1.0}, "technical": {"ptMin": 1.0}}
    out["default_selection"] = "physics"
    out["hists"]["input"]["proto[physics]"] = level([1, 1], [-1, 1, 1, 2, 2])
    out["hists"]["input"]["proto[physics]@tight"] = level([1], [-1, 1, 1, 2, 2])
    out["hists"]["input"]["proto[physics_hs]"] = level([1], [1, 2])
    out["prefit_classification"]["input"]["proto[physics]"] = {
        "tracks": 9,
        "matched": 2,
        "duplicate": 0,
        "fake": 1,
        "unassociated": 6,
    }
    return out


def test_selections_default_to_physics_and_name_their_levels():
    summary = acts.summarize(selection_bundle())
    assert summary["default_selection"] == "physics" and list(summary["selections"]) == [
        "physics",
        "physics_hs",
        "technical",
    ]
    assert acts.efficiency(summary)["accepted"] == 2.0 and acts.efficiency(summary)["total"] == 5.0
    assert acts.efficiency(summary, "proto@very_loose")["total"] == 5.0
    assert acts.efficiency(summary, "proto@tight")["accepted"] == 1.0
    assert acts.efficiency(summary, selection="physics_hs")["eff"] == 0.5
    assert acts.efficiency(summary, selection="technical")["total"] == 4.0
    assert acts.efficiency(summary, "proto[physics_hs]", selection="technical")["eff"] == 0.5  # bracket wins
    assert acts.rates(summary)["fake_rate"] == {"accepted": 1.0, "total": 3.0}
    assert acts.split_level("kf[physics_hs]@tight") == ("kf", "physics_hs", "tight")
    assert acts.level_key("proto", "technical", "tight") == "proto@tight"


@pytest.mark.parametrize(
    "remap,skip,expected",
    [
        ([(0, 75), (1, 40), (2, 90)], 1, [40]),
        ([], 1, [1]),
    ],
)
def test_summary_lists_only_evaluated_events(remap, skip, expected):
    data = bundle()
    data["eval_kwargs"]["num_events"] = 1
    data["provenance"].update(event_id_remap=remap, skip_events=skip, prediction_event_ids=[0, 1, 2])
    assert acts.summarize(data)["events"] == expected


def test_summary_prefers_recorded_evaluated_event_order():
    data = bundle()
    data["provenance"]["evaluated_event_ids"] = [40, 75]
    assert acts.summarize(data)["events"] == [40, 75]


def test_empty_selection_and_missing_physics_are_not_zero_efficiency():
    data = bundle()
    data["hists"]["input"]["proto"] = level([], [])
    summary = acts.summarize(data)
    assert acts.efficiency(summary, selection="technical") is None
    assert acts.efficiency(summary, selection="physics") is None
