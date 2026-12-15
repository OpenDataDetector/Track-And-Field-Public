import json
import subprocess
import sys

import polars as pl
import pytest
import torch
from tracking_core.benchmarking import eval_numeric_stability, tracking


def test_same_outputs_feed_existing_evaluator_and_count_weighted_summary(tmp_path, monkeypatch):
    from tracking_core import eval as evaluation
    from tracking_core import summary

    calls = []

    def evaluate(predictions_dir, **kwargs):
        frame = pl.read_parquet(predictions_dir / 'predictions.parquet')
        calls.append((frame['event_id'][0], kwargs))
        accepted = frame.filter(pl.col('predicted_track_id') >= 0).height
        zero = {'accepted': 0, 'total': frame.height}
        return {
            'inclusive_metrics': {
                'input': {
                    'proto[physics]': {
                        'trackeff_vs_eta': {'accepted': accepted, 'total': frame.height},
                        'fakeRatio_vs_phi': zero,
                        'duplicationRatio_vs_phi': zero,
                    }
                }
            }
        }

    monkeypatch.setattr(evaluation, 'dump_eval_histograms', evaluate)
    monkeypatch.setattr(summary, 'summarize', lambda bundle, **kwargs: bundle)

    class Model(torch.nn.Module):
        def __init__(self, delta):
            super().__init__()
            self.delta, self.calls = delta, 0

        def forward(self, graph):
            self.calls += 1
            return graph['x'] + self.delta

    converted = []

    def to_tracks(output, graph):
        converted.append(output.clone())
        assert output.device.type == graph['x'].device.type == 'cpu'
        labels = torch.where(output > 0, 0, -1).tolist()
        graph['x'].zero_()
        return pl.DataFrame(
            {
                'event_id': [graph['event_id']] * len(labels),
                'hit_id': list(range(len(labels))),
                'predicted_track_id': labels,
            }
        )

    events = [{'event_id': 35, 'x': torch.arange(2.0)}, {'event_id': 72, 'x': torch.arange(4.0)}]
    eager, compiled = Model(0), Model(1)
    report = eval_numeric_stability(
        eager,
        compiled,
        events,
        device='cpu',
        repeats=2,
        output_to_tracks=to_tracks,
        evaluation_output=tmp_path / 'quality',
        evaluation_config={
            'hits_dir': 'hits',
            'particles_dir': 'particles',
            'geoid_map': 'map',
            'odd_json': 'odd',
            'event_id_remap': {7: 35, 9: 72},
        },
    )
    assert eager.calls == compiled.calls == 4
    assert len(converted) == len(calls) == 8
    assert {kwargs['skip_events'] for _, kwargs in calls} == {7, 9}
    assert all(kwargs['num_events'] == 1 for _, kwargs in calls)
    assert torch.equal(events[0]['x'], torch.arange(2.0))
    counts = report['summary']['tracking']['eager'][0]['proto[physics]']['efficiency']
    assert counts == {'accepted': 4.0, 'total': 6.0, 'fraction': 4 / 6}
    difference = report['summary']['tracking']['difference_pp'][0]['proto[physics]']['efficiency']
    assert difference == pytest.approx(100 / 3)
    assert report['events'][0]['numerics']['eager_vs_compiled'][0]['output']['max_abs_error'] == 1
    json.dumps(report, allow_nan=False)


def test_tracking_configuration_rejects_overriding_managed_event_range(tmp_path):
    with pytest.raises(ValueError, match='managed'):
        tracking.TrackingEvaluation({'num_events': 2}, tmp_path / 'out', None, [1])


def test_negative_truth_position_is_rejected(tmp_path):
    config = dict(hits_dir='hits', particles_dir='particles', geoid_map='map', odd_json='odd', event_id_remap={-1: 5})
    with pytest.raises(ValueError, match='nonnegative'):
        tracking.TrackingEvaluation(config, tmp_path / 'out', None, [5])


@pytest.mark.parametrize('labels', [[None, 0], [-2, 0]])
def test_invalid_canonical_track_ids_are_rejected(tmp_path, labels):
    config = dict(hits_dir='hits', particles_dir='particles', geoid_map='map', odd_json='odd')
    evaluator = tracking.TrackingEvaluation(config, tmp_path / 'out', None, [1])
    frame = pl.DataFrame({'event_id': [1, 1], 'hit_id': [0, 1], 'predicted_track_id': labels})
    with pytest.raises(ValueError, match='Track IDs'):
        evaluator.evaluate(frame, 1, 'eager', 0)


def test_tracking_worker_import_does_not_require_torch(tmp_path):
    probe = tmp_path / 'probe.py'
    probe.write_text("import sys\nfrom tracking_core.benchmarking import tracking\nassert 'torch' not in sys.modules\n")
    subprocess.run([sys.executable, str(probe)], check=True)
