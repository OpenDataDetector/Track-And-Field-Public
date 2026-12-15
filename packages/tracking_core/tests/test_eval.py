"""ACTS chain smoke and defaults: fails clearly when pyacts is missing or inputs are bogus."""

from __future__ import annotations

import polars as pl
import pytest
from tracking_core import eval as evaluation
from tracking_core.eval import dump_eval_histograms
from tracking_core.eval_helpers import SampleWriters
from tracking_core.schema import RunMeta, write_predictions


@pytest.mark.parametrize('name', ['pt_min_gev', 'reco_pt_min_gev'])
@pytest.mark.parametrize('value', [0, -1, 100, float('nan'), float('inf')])
def test_pt_axis_minimum_must_be_positive_and_below_upper_edge(tmp_path, name, value):
    with pytest.raises(ValueError, match='pT minima'):
        dump_eval_histograms(tmp_path, 'h', 'p', 'g', 'o', tmp_path / 'histograms.pkl', num_events=1, **{name: value})


def _seed_predictions(tmp_path):
    df = pl.DataFrame(
        {
            "event_id": [0],
            "hit_id": [1],
            "predicted_track_id": [1],
            "score": [0.9],
        }
    )
    write_predictions(
        df,
        tmp_path,
        RunMeta(
            run_id="r",
            implementation="tracking_core:test",
            config={},
            wrote_at="2026-05-08T00:00:00Z",
        ),
    )


def test_dump_missing_pyacts_or_bad_dirs(tmp_path):
    """dump_eval_histograms fails clearly on bogus directory/geometry paths: RuntimeError without pyacts, otherwise
    our own event-range check (ValueError) or an OS-level error from ACTS loading nonexistent geometry files."""
    _seed_predictions(tmp_path)
    with pytest.raises((RuntimeError, OSError, ValueError)):
        dump_eval_histograms(
            tmp_path,
            hits_dir="nonexistent_hits_dir",
            particles_dir="nonexistent_particles_dir",
            geoid_map="nonexistent_geoid_map.csv",
            odd_json="nonexistent_odd.json.gz",
            output_pickle=tmp_path / "histograms.pkl",
            num_events=1,
        )


def test_num_events_is_required(tmp_path):
    with pytest.raises(TypeError, match="num_events"):
        dump_eval_histograms(tmp_path, "h", "p", "g", "o", tmp_path / "histograms.pkl")


@pytest.mark.parametrize("selection", ["technical", "physics", "physics_hs"])
def test_native_quality_and_statistics_are_exported(tmp_path, monkeypatch, selection):
    import pickle
    from types import SimpleNamespace

    bh = pytest.importorskip('boost_histogram')
    plain = bh.Histogram(bh.axis.Regular(2, -3, 3, metadata=r'Truth $\eta$'), storage=bh.storage.Mean())
    plain.fill([0], sample=[0.8])
    from test_native_stats import stats

    native = stats()
    keys = [f'{metric}_vs_{axis}' for metric in ('purity', 'completeness') for axis in ('eta', 'pT')]
    level = evaluation.level_key('proto', selection)
    writers = SampleWriters(
        performance={level: SimpleNamespace(histograms=lambda: {key: plain for key in keys}, stats=lambda: native)},
    )
    monkeypatch.setattr(
        evaluation,
        '_run_perf_writers',
        lambda **kwargs: ({'input': writers}, {'input': {'prototracks': 7}}, RunMeta('r', 'test', {}, 'today'), [0]),
    )
    path = dump_eval_histograms(tmp_path, 'h', 'p', 'g', 'o', tmp_path / 'histograms.pkl', num_events=1)
    bundle = pickle.loads(path.read_bytes())
    assert set(bundle['hists']['input']) == {level}
    for metric in ('purity', 'completeness'):
        profiles = bundle['hists']['input'][level]
        assert profiles[f'{metric}_vs_eta'].counts().sum() == 1
        assert profiles[f'{metric}_vs_pT'].counts().sum() == 1
        assert profiles[f'{metric}_vs_eta'].axes[0].metadata == r'Truth $\eta$'
    assert bundle['provenance']['proto_seed_selection']['min_measurements'] == 7
    assert bundle['provenance']['quality_coordinates'] == 'truth'
    assert bundle['native_statistics']['input'][level] == native
    assert bundle['prefit_classification']['input'][level]['matched'] == 2


def test_defaults_and_single_default_matcher(tmp_path, monkeypatch):
    """7 measurements, every working point, threads passed through; very_loose is matched once (as proto/kf)."""
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(evaluation, "_run_perf_writers", fake)
    with pytest.raises(RuntimeError, match="stop"):
        dump_eval_histograms(tmp_path, "h", "p", "g", "o", tmp_path / "histograms.pkl", num_events=3, num_threads=6)
    assert {
        name: seen[name] for name in ("num_events", "pt_min_gev", "eta_max", "min_measurements", "num_threads")
    } == {"num_events": 3, "pt_min_gev": 1.0, "eta_max": 3.0, "min_measurements": 7, "num_threads": 6}
    assert set(seen["working_points"]) == {"loose", "tight", "perfect"}
    assert list(seen["selections"]) == ["physics", "physics_hs", "technical"]
    assert evaluation.extra_working_points({"same": (0.5, True), "purity": (0.5, False)}) == {"purity": (0.5, False)}
    assert evaluation.level_working_points(["proto", "kf@tight", "proto[physics]@loose", "fit"]) == {
        "proto": "very_loose",
        "kf@tight": "tight",
        "proto[physics]@loose": "loose",
    }


def test_extra_working_points_use_complete_default(monkeypatch):
    from tracking_core.definitions import DEFAULT_WORKING_POINT, WORKING_POINTS

    monkeypatch.setitem(WORKING_POINTS, DEFAULT_WORKING_POINT, (0.6, False))
    assert evaluation.extra_working_points({"same": (0.6, False), "double": (0.6, True)}) == {"double": (0.6, True)}


def test_selection_cuts_are_native_particle_selector_options():
    """physics: charged, primary, prompt (rho < 2 mm, |z| < 200 mm), no measurements; physics_hs: vertex 1 only;
    technical: physics plus 7 measurements. Every key is a ParticleSelector.Config field."""
    physics = evaluation.selection_cuts("physics")
    assert evaluation.selection_cuts("technical") == {**physics, "measurementsMin": 7}
    assert evaluation.selection_cuts("technical", 2.0, 2.5, 9) == {
        **evaluation.selection_cuts("physics", 2.0, 2.5, 9),
        "measurementsMin": 9,
    }
    assert physics == {
        "ptMin": 1.0,
        "absEtaMax": 3.0,
        "removeNeutral": True,
        "removeSecondaries": True,
        "rhoMax": 2.0,
        "absZMax": 200.0,
        "measurementsMin": 0,
    }
    hard_scatter = evaluation.selection_cuts("physics_hs")
    assert hard_scatter == {**physics, "minPrimaryVertexId": 1, "maxPrimaryVertexId": 2}
    with pytest.raises(ValueError):
        evaluation.selection_cuts("loose")
    acts_examples = pytest.importorskip("acts.examples")
    fields = set(dir(acts_examples.ParticleSelector.Config()))
    assert set(hard_scatter) | set(evaluation.selection_cuts("technical")) <= fields
