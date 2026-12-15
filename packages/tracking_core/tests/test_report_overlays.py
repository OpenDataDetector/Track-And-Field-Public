"""Synthetic multi-pipeline report tests, independent of ACTS and ColliderML."""

import copy
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from tracking_core import report
from tracking_core.eval_helpers import SampleWriters

bh = pytest.importorskip("boost_histogram")
np = pytest.importorskip("numpy")
pytest.importorskip("matplotlib")
pytest.importorskip("mplhep")


def histogram(value=10):
    h = bh.Histogram(bh.axis.Regular(3, 0, 3, metadata="eta"), storage=bh.storage.Weight())
    h.view().value[:] = value
    h.view().variance[:] = 1
    return h


def bundle():
    perf = {
        f"{prefix}_vs_{axis}": {"accepted": histogram(8), "total": histogram()}
        for _, prefix in report._RATIO_METRICS
        for axis in ("eta", "pT")
    }
    for region in report._SUBREGIONS:
        for prefix, _ in report._QUALITY_METRICS:
            for axis in ("eta", "pT"):
                key = f"{prefix}_vs_{axis}" if region == "full" else f"{region}_{prefix}_vs_{axis}"
                perf[key] = histogram()
    fit = {
        key: histogram()
        for param, _ in report._RESOLUTION_PARAMS
        for key in (f"res_{param}", f"reswidth_{param}_vs_eta")
    }
    return {
        "meta": {
            "implementation": "baselines:acorn",
            "run_id": "run",
            "wrote_at": "today",
            "config": {"gnn_mode": "full"},
        },
        "eval_kwargs": {"num_events": 2, "pt_min_gev": 1.0, "eta_max": 3.0, "min_measurements": 5},
        "provenance": {
            "version": 1,
            "hits_dir": "/hits",
            "particles_dir": "/particles",
            "tracks_dir": "/tracks",
            "geoid_map": "/map",
            "odd_json": "/geometry",
            "material_map": None,
            "bfield_tesla": 3.0,
            "skip_events": 0,
            "event_id_remap": [],
            "prediction_event_ids": [0, 1],
            "reco_pt_cut": 1.0,
            "truth_matching_ratio": 0.5,
        },
        "samples": ["truth", "input", "reference"],
        "track_stats": {
            s: {"prototracks_per_event": 10.0, "selected_fitted_tracks_per_event": 8.0}
            for s in ("truth", "input", "reference")
        },
        "hists": {s: copy.deepcopy({"proto": perf, "kf": perf, "fit": fit}) for s in ("truth", "input", "reference")},
        "prefit_classification": {
            s: {
                "proto": {
                    "tracks": 20,
                    "matched": 15,
                    "duplicate": 1,
                    "fake": 2,
                    "unassociated": 2,
                    "fake_rate": 0.1,
                    "duplicate_rate": 0.05,
                    "fake_rate_associated": 2 / 18,
                    "duplicate_rate_associated": 1 / 18,
                }
            }
            for s in ("truth", "input", "reference")
        },
    }


def write_bundle(tmp_path, name, data):
    path = tmp_path / f"{name}.pkl"
    path.write_bytes(pickle.dumps(data))
    return path


def test_read_compressed_resolution_window(tmp_path):
    import zstandard
    from tracking_core.report_inputs import load_report_inputs

    data = bundle()
    profile = histogram()
    data['resolution_windows'] = {'input': {'1-2': {'hists': {'reswidth_d0_vs_eta': profile}}}}
    path = tmp_path / 'histograms.pkl.zst'
    path.write_bytes(zstandard.ZstdCompressor().compress(pickle.dumps(data)))
    loaded, _, _ = load_report_inputs(path)
    assert loaded['hists']['input']['window:1-2']['reswidth_d0_vs_eta'] == profile


def test_overlay_rejects_different_selection_definitions(tmp_path):
    from tracking_core.report_inputs import load_report_inputs

    data = bundle()
    data["selections"] = {"technical": {"ptMin": 1.0}}
    first = write_bundle(tmp_path, "first", data)
    data["selections"]["technical"]["ptMin"] = 2.0
    second = write_bundle(tmp_path, "second", data)
    with pytest.raises(ValueError, match="selection"):
        load_report_inputs({"first": first, "second": second})


def test_overlay_rejects_mixing_seed_and_truth_quality(tmp_path):
    from tracking_core.report_inputs import load_report_inputs

    data = bundle()
    old = write_bundle(tmp_path, "old", data)
    data["provenance"]["quality_coordinates"] = "truth"
    new = write_bundle(tmp_path, "new", data)
    with pytest.raises(ValueError, match="provenance"):
        load_report_inputs({"old": old, "new": new})


@pytest.mark.parametrize("field", ["native_statistics", "inclusive_native_statistics"])
def test_native_statistics_follow_merged_and_selected_samples(tmp_path, field):
    from tracking_core.report_inputs import load_report_inputs, select_report_samples

    data = bundle()
    data[field] = {sample: {'proto': {'nTotalTracks': 20, 'meanPurity': 0.9}} for sample in data['samples']}
    first = write_bundle(tmp_path, 'first', data)
    data[field]['input']['proto']['nTotalTracks'] = 30
    data[field]['truth']['proto']['meanPurity'] += 1e-15
    second = write_bundle(tmp_path, 'second', data)
    merged, labels, colors = load_report_inputs({'First': first, 'Second': second})
    assert merged[field]['pipeline:1']['proto']['nTotalTracks'] == 30
    selected, _, _ = select_report_samples(merged, labels, colors, reference_label='Second', include_baselines=False)
    assert selected[field]['reference']['proto']['nTotalTracks'] == 30
    assert set(selected[field]) == {'pipeline:0', 'reference'}
    data[field]['truth']['proto']['nTotalTracks'] = 99
    changed = write_bundle(tmp_path, 'changed', data)
    with pytest.raises(ValueError, match='native statistics'):
        load_report_inputs({'First': first, 'Changed': changed})


def test_three_pipelines_keep_baselines_once(tmp_path):
    from tracking_core.report_inputs import load_report_inputs

    data = bundle()
    first = write_bundle(tmp_path, "full", data)
    data["meta"]["config"]["gnn_mode"] = "truth"
    data["hists"]["input"]["proto"]["trackeff_vs_eta"]["accepted"].view().value[:] = 9
    second = write_bundle(tmp_path, "truth", data)
    inputs = {"Acorn full GNN": first, "Acorn truth GNN": second, "Another pipeline": first}
    merged, labels, colors = load_report_inputs(inputs)
    assert merged["samples"] == ["truth", "reference", "pipeline:0", "pipeline:1", "pipeline:2"]
    assert [labels[f"pipeline:{i}"] for i in range(3)] == list(inputs)
    assert len({colors[s] for s in merged["samples"]}) == 5
    np.testing.assert_array_equal(merged["hists"]["pipeline:1"]["proto"]["trackeff_vs_eta"]["accepted"].values(), 9)
    assert len(merged["pipelines"]) == 3
    assert set(merged["prefit_classification"]) == {"truth", "reference", "pipeline:0", "pipeline:1", "pipeline:2"}


@pytest.mark.parametrize(
    "change,match",
    [
        ("legacy", "regenerate"),
        ("partial", "regenerate"),
        ("events", "provenance"),
        ("field", "provenance"),
        ("cuts", "evaluation"),
        ("axes", "axes"),
        ("truth", "shared"),
        ("reference", "samples"),
    ],
)
def test_reject_incomparable_runs(tmp_path, change, match):
    from tracking_core.report_inputs import load_report_inputs

    data = bundle()
    first = write_bundle(tmp_path, "first", data)
    if change == "legacy":
        del data["provenance"]
    elif change == "partial":
        del data["provenance"]["hits_dir"]
    elif change == "events":
        data["provenance"]["prediction_event_ids"] = [1, 2]
    elif change == "field":
        data["provenance"]["bfield_tesla"] = 2.0
    elif change == "cuts":
        data["eval_kwargs"]["min_measurements"] = 7
    elif change == "axes":
        data["hists"]["input"]["fit"]["res_d0"] = bh.Histogram(bh.axis.Regular(4, 0, 3))
    elif change == "truth":
        data["hists"]["truth"]["fit"]["res_d0"].view().value[0] += 1
    elif change == "reference":
        del data["hists"]["reference"]
        data["samples"].remove("reference")
    second = write_bundle(tmp_path, "second", data)
    with pytest.raises(ValueError, match=match):
        load_report_inputs({"a": first, "b": second})


@pytest.mark.parametrize("multiple,reference", [(False, True), (True, True), (True, False)])
def test_render_without_acts(tmp_path, multiple, reference):
    data = bundle()
    if not reference:
        del data["hists"]["reference"]
        del data["track_stats"]["reference"]
        data["samples"].remove("reference")
        data["provenance"]["tracks_dir"] = None
    if not multiple:
        del data["provenance"]
    path = write_bundle(tmp_path, "input", data)
    inputs = {"Acorn full GNN": str(path), "Acorn truth GNN": str(path), "Third": str(path)} if multiple else str(path)
    output = tmp_path / "report.pdf"
    probe = tmp_path / "render.py"
    probe.write_text(
        "import sys\nfrom tracking_core.report import render_report\n"
        f"render_report({inputs!r}, {str(output)!r})\n"
        "assert 'acts' not in sys.modules\n"
    )
    subprocess.run([sys.executable, str(probe)], check=True, capture_output=True, text=True)
    assert output.read_bytes().startswith(b"%PDF-")
    assert output.stat().st_size > 10_000


def test_custom_reference_omits_baselines_and_preserves_inputs(tmp_path):
    from tracking_core.report_inputs import load_report_inputs, select_report_samples

    inputs = {name: write_bundle(tmp_path, name, bundle()) for name in ('FastWalk', 'EdgeGeo', 'FlexGeo')}
    merged, labels, colors = load_report_inputs(inputs)
    selected, selected_labels, _ = select_report_samples(
        merged, labels, colors, reference_label='FastWalk', include_baselines=False
    )
    assert selected['samples'] == ['reference', 'pipeline:1', 'pipeline:2']
    assert list(selected_labels.values()) == ['FastWalk', 'EdgeGeo', 'FlexGeo']
    for field in ('hists', 'track_stats', 'prefit_classification'):
        assert set(selected[field]) == set(selected['samples'])
        assert selected[field]['reference'] is merged[field]['pipeline:0']
    assert 'truth' in merged['samples'] and merged['hists']['reference'] is not selected['hists']['reference']


def test_custom_reference_keeps_published_baseline_when_requested(tmp_path):
    from tracking_core.report_inputs import load_report_inputs, select_report_samples

    loaded = load_report_inputs({'FastWalk': write_bundle(tmp_path, 'fw', bundle())})
    selected, labels, _ = select_report_samples(*loaded, reference_label='FastWalk')
    assert labels['reference'] == 'FastWalk'
    assert labels['published_reference'] == 'ColliderML reference'
    assert 'truth' in selected['samples']
    with pytest.raises(ValueError, match='Unknown reference'):
        select_report_samples(*loaded, reference_label='missing')


def test_cli_custom_reference_and_baseline_options(tmp_path, monkeypatch):
    import importlib.util

    script = Path(__file__).parents[1] / 'scripts/make_report.py'
    spec = importlib.util.spec_from_file_location('make_report_custom_cli', script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    calls = []

    def render(inputs, output, **kwargs):
        calls.append((inputs, kwargs))
        return output

    monkeypatch.setattr(report, 'render_report', render)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            str(script),
            '--input',
            'fw.pkl',
            'FastWalk',
            '--input',
            'edge.pkl',
            'EdgeGeo',
            '--reference-label',
            'FastWalk',
            '--omit-baselines',
            '--selection',
            'physics-hs',
            '--working-point',
            'tight',
            '--output-pdf',
            str(tmp_path / 'out.pdf'),
        ],
    )
    cli.main()
    assert calls == [
        (
            [(Path('fw.pkl'), 'FastWalk'), (Path('edge.pkl'), 'EdgeGeo')],
            {
                'selection': 'physics_hs',
                'working_point': 'tight',
                'reference_label': 'FastWalk',
                'include_baselines': False,
            },
        )
    ]


def test_ratio_always_uses_colliderml_reference(monkeypatch):
    import matplotlib.pyplot as plt
    import mplhep as hep

    calls = []
    monkeypatch.setattr(hep.comp, "comparison", lambda first, second, *a, **kw: calls.append(second))
    hists = {"reference": histogram(), "pipeline:0": histogram(8), "pipeline:1": histogram(9)}
    fig, ax = plt.subplots()
    report._plot_ratio_panel(ax, hists, {}, "eta")
    assert len(calls) == 2
    assert all(h is hists["reference"] for h in calls)
    plt.close(fig)


def test_ratio_range_uses_only_visible_residual_bins():
    reference = bh.Histogram(bh.axis.Variable([-2, -1, 1, 2]), storage=bh.storage.Weight())
    reference.view().value[:] = [1, 10, 1]
    reference.view().variance[:] = 1
    prediction = reference.copy()
    prediction.view().value[:] = [100, 10, 100]
    histograms = {'reference': reference, 'input': prediction}
    assert report._adaptive_ratio_ylim(histograms)[1] > 100
    assert report._adaptive_ratio_ylim(histograms, xlim=(-1, 1))[1] < 2


def test_ratio_reference_threshold_masks_only_ratio_and_preserves_inputs(monkeypatch):
    import matplotlib.pyplot as plt
    import mplhep as hep
    import numpy as np

    reference = bh.Histogram(bh.axis.Variable([-3, -1, 1, 3]), storage=bh.storage.Weight())
    reference.view().value[:] = [0.01, 4, 0.01]
    reference.view().variance[:] = 0.0001
    prediction = reference.copy()
    prediction.view().value[:] = [0.2, 4.2, 0.2]
    calls = []
    monkeypatch.setattr(hep.comp, 'comparison', lambda first, second, *a, **kw: calls.append((first, second, kw)))
    fig, ax = plt.subplots()
    report._plot_ratio_panel(ax, {'reference': reference, 'input': prediction}, {}, 'eta', reference_min=1)
    first, second, kwargs = calls[0]
    assert np.isnan(first.values()[[0, 2]]).all()
    assert np.isnan(second.values()[[0, 2]]).all()
    assert first.values()[1] == 4.2
    assert kwargs['comparison_ylim'][1] < 1.2
    np.testing.assert_allclose(reference.values(), [0.01, 4, 0.01])
    np.testing.assert_allclose(prediction.values(), [0.2, 4.2, 0.2])
    plt.close(fig)


def test_title_uses_recorded_matching_and_reco_cuts():
    data = bundle()
    data["provenance"].update(reco_pt_cut=0.7, truth_matching_ratio=0.6)
    pages = []
    pdf = SimpleNamespace(savefig=lambda fig: pages.extend(text.get_text() for ax in fig.axes for text in ax.texts))
    report._add_title_page(
        pdf, data["meta"], data["eval_kwargs"], data["samples"], data["track_stats"], {}, provenance=data["provenance"]
    )
    assert "fitted pT > 0.7 GeV" in "\n".join(pages)
    assert "matchingRatio=0.6" in "\n".join(pages)


def test_title_page_shortens_long_event_lists():
    data = bundle()
    event_ids = list(range(35, 35 + 10 * 1000, 10))
    data["provenance"].update(event_id_remap=list(enumerate(event_ids)), prediction_event_ids=event_ids)
    pages = []
    pdf = SimpleNamespace(savefig=lambda fig: pages.extend(text.get_text() for ax in fig.axes for text in ax.texts))
    report._add_title_page(
        pdf, data["meta"], data["eval_kwargs"], data["samples"], data["track_stats"], {}, provenance=data["provenance"]
    )
    assert len(pages) == 1
    text = pages[0]
    assert "prediction_event_ids: [1000 items: 35, 45, 55, ..., 10025]" in text
    assert "event_id_remap: [1000 items: (0, 35), (1, 45), (2, 55), ..., (999, 10025)]" in text


def test_plot_without_reference_keeps_x_labels():
    import matplotlib.pyplot as plt

    fig, pairs = report._grid_axes(1)
    main, ratio = pairs[0]
    report._plot_efficiency_overlay(
        main, ratio, {"input": {"accepted": histogram(8), "total": histogram()}}, {"input": "Pipeline"}, "Proto"
    )
    assert not ratio.axison
    assert main.get_xlabel() == "eta"
    assert main.get_xticklabels()
    plt.close(fig)


def test_dump_records_provenance_and_prediction_config(tmp_path, monkeypatch):
    from test_native_stats import stats
    from tracking_core import eval as evaluation
    from tracking_core.report_inputs import PROVENANCE_FIELDS
    from tracking_core.schema import RunMeta

    predictions_dir = tmp_path / "predictions"
    meta = RunMeta(run_id="oracle", implementation="baselines:acorn", config={"gnn_mode": "truth"}, wrote_at="today")
    monkeypatch.setattr(
        evaluation,
        "_run_perf_writers",
        lambda **kwargs: (
            {"input": SampleWriters(performance={"kf": SimpleNamespace(histograms=lambda: {}, stats=stats)})},
            {},
            meta,
            [2, 5],
        ),
    )

    def no_reread(path):
        raise AssertionError("predictions re-read after the eval run")

    monkeypatch.setattr(evaluation, "read_predictions", no_reread)
    output = evaluation.dump_eval_histograms(
        predictions_dir,
        tmp_path / "hits",
        tmp_path / "particles",
        tmp_path / "map",
        tmp_path / "odd",
        tmp_path / "hists.pkl",
        num_events=2,
        bfield_tesla=2.0,
        skip_events=2,
        event_id_remap={3: 5, 2: 2},
    )
    data = pickle.loads(output.read_bytes())
    assert data["meta"]["config"] == {"gnn_mode": "truth"}
    assert data["provenance"].keys() >= PROVENANCE_FIELDS
    assert data["provenance"]["prediction_event_ids"] == [2, 5]
    assert data["provenance"]["event_id_remap"] == [(2, 2), (3, 5)]
    assert data["provenance"]["evaluated_event_ids"] == [2, 5]
    assert data["provenance"]["bfield_tesla"] == 2.0
    assert data["provenance"]["skip_events"] == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ["--input"],
        ["--input", "a", "label", "extra"],
        ["--input", "a", " "],
    ],
)
def test_cli_rejects_ambiguous_inputs(tmp_path, arguments):
    script = Path(__file__).parents[1] / "scripts/make_report.py"
    result = subprocess.run(
        [sys.executable, str(script), *arguments, "--output-pdf", str(tmp_path / "out.pdf")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2


@pytest.mark.parametrize("multiple,explicit", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("selection", [None, "physics-hs"])
def test_cli_repeatable_inputs_with_optional_labels(tmp_path, monkeypatch, multiple, explicit, selection):
    import importlib.util

    from tracking_core.report_inputs import load_report_inputs

    data = bundle()
    if not multiple:
        del data["provenance"]
    first = write_bundle(tmp_path, "first", data)
    data["meta"]["implementation"] = "another:implementation"
    second = write_bundle(tmp_path, "second", data)
    arguments = ["--input", str(first)] + (["Custom label"] if explicit else [])
    expected = ["Custom label" if explicit else "baselines:acorn"]
    if multiple:
        arguments += ["--input", str(second)]
        expected += ["another:implementation"]
    if selection:
        arguments += ["--selection", selection]
    script = Path(__file__).parents[1] / "scripts/make_report.py"
    spec = importlib.util.spec_from_file_location("make_report_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    seen = []

    expected_selection = selection.replace("-", "_") if selection else "technical"

    def render(inputs, output, *, selection, reference_label, include_baselines, working_point):
        assert selection == expected_selection
        assert working_point == 'very_loose'
        assert reference_label is None and include_baselines
        merged, labels, _ = load_report_inputs(inputs)
        seen.extend(labels[s] for s in merged["samples"] if s not in ("truth", "reference"))
        return output

    monkeypatch.setattr(report, "render_report", render)
    monkeypatch.setattr(sys, "argv", [str(script), *arguments, "--output-pdf", str(tmp_path / "out.pdf")])
    cli.main()
    assert seen == expected


@pytest.mark.parametrize("labels", [(None, None), ("Same", "Same")])
def test_cli_rejects_duplicate_resolved_labels(tmp_path, labels):
    first = write_bundle(tmp_path, "first", bundle())
    second = write_bundle(tmp_path, "second", bundle())
    arguments = []
    for path, label in zip((first, second), labels, strict=True):
        arguments += ["--input", str(path)] + ([label] if label is not None else [])
    script = Path(__file__).parents[1] / "scripts/make_report.py"
    result = subprocess.run(
        [sys.executable, str(script), *arguments, "--output-pdf", str(tmp_path / "out.pdf")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "unique" in result.stderr
