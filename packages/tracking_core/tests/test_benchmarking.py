import json
from types import SimpleNamespace

import pytest
import torch
from tracking_core.benchmarking import benchmark_latency, eval_numeric_stability, latency
from tracking_core.benchmarking.inputs import prepare_events


class Graph:
    def __init__(self, event_id, x):
        self.event_id, self.x, self.hit_x = event_id, x, x.clone()

    def to(self, device):
        self.x = self.x.to(device)
        self.hit_x = self.hit_x.to(device)
        return self


class Model(torch.nn.Module):
    def __init__(self, offset=0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.offset = offset
        self.calls = []

    def forward(self, graph):
        self.calls.append((graph.event_id, self.training, torch.is_grad_enabled(), graph.x.device.type))
        return graph.x * self.weight + self.offset


def graphs():
    return [Graph(i, torch.arange(i + 2, dtype=torch.float32)) for i in (1, 2, 3)]


def test_gpu_uuid_fallback_for_older_torch_does_not_guess_on_multiple_gpus(monkeypatch):
    monkeypatch.setattr(latency, 'query_gpu_uuids', lambda: ['GPU-123'])
    assert latency.device_uuid(SimpleNamespace()) == '123'
    assert latency.device_uuid(SimpleNamespace(uuid='123')) == '123'
    monkeypatch.setattr(latency, 'query_gpu_uuids', lambda: ['GPU-123', 'GPU-456'])
    assert latency.device_uuid(SimpleNamespace()) == 'unavailable'


def test_preparation_preserves_original_graphs_and_nested_tensors():
    events = graphs()
    prepared = prepare_events(events, torch.device('cpu'))
    prepared[0].x.zero_()
    assert torch.equal(events[0].x, torch.arange(3, dtype=torch.float32))
    nested = prepare_events([{'x': (torch.ones(2),), 'label': 'event'}], torch.device('cpu'))
    assert isinstance(nested[0]['x'], tuple)
    assert nested[0]['label'] == 'event'


def test_explicit_event_ids_support_graph_metadata_strings():
    events = [Graph('35', torch.ones(2))]
    report = eval_numeric_stability(Model(), Model(), events, device='cpu', event_ids=[35])
    assert report['events'][0]['event_id'] == 35


def test_shuffled_sweeps_and_measurement_boundary(monkeypatch):
    model, events = Model(), graphs()
    measured = []
    monkeypatch.setattr(latency, 'cuda_device', lambda device: torch.device('cpu'))
    monkeypatch.setattr(latency, 'synchronize', lambda device: None)
    monkeypatch.setattr(latency, 'memory_start', lambda device: 0)
    monkeypatch.setattr(latency, 'memory_end', lambda device, baseline: {})
    monkeypatch.setattr(latency, 'device_name', lambda device: 'test GPU')

    def timed(run, device, **kwargs):
        before = len(model.calls)
        output = run()
        measured.append(model.calls[-1][0])
        assert len(model.calls) == before + 1
        del output
        return 1.0, 2.0

    monkeypatch.setattr(latency, 'timed_forward', timed)
    report = benchmark_latency(model, events, warmup=2, repeats=3, shuffle_seed=7)
    assert len(model.calls) == 15 and len(measured) == 9
    for start in range(0, 15, 3):
        assert sorted(call[0] for call in model.calls[start : start + 3]) == [1, 2, 3]
    assert all(not training and not grad for _, training, grad, _ in model.calls)
    assert model.training
    assert all(len(event['cuda_ms']) == 3 for event in report['events'])
    assert report['measurement_order'] == measured
    assert report['config']['num_threads'] == torch.get_num_threads()
    assert report['config']['cuda_build'] == torch.version.cuda
    assert report['wall_summary']['median_ms'] == 2.0
    assert len({tuple(measured[i : i + 3]) for i in range(0, 9, 3)}) > 1
    json.dumps(report, allow_nan=False)
    repeated = benchmark_latency(model, events, warmup=2, repeats=3, shuffle_seed=7)
    assert repeated['measurement_order'] == report['measurement_order']

    counts = {'unique_graphs': 0, 'calls_captured': 0}
    monkeypatch.setattr(latency, 'compiler_counts', lambda: counts.copy())

    def compiling(run, device, **kwargs):
        result = timed(run, device, **kwargs)
        counts['unique_graphs'] += 1
        return result

    monkeypatch.setattr(latency, 'timed_forward', compiling)
    with pytest.warns(UserWarning, match='Compilation was observed'):
        report = benchmark_latency(model, events, warmup=1, repeats=1)
    assert report['compilation_observed']
    assert report['compiler_counter_delta']['unique_graphs'] == 3


def test_native_empty_output_validated_only_in_warmup(monkeypatch):
    model = Model()
    monkeypatch.setattr(model, 'forward', lambda graph: {'cc': [], 'walk': []})
    monkeypatch.setattr(latency, 'cuda_device', lambda device: torch.device('cpu'))
    monkeypatch.setattr(latency, 'synchronize', lambda device: None)
    monkeypatch.setattr(latency, 'memory_start', lambda device: 0)
    monkeypatch.setattr(latency, 'memory_end', lambda device, baseline: {})
    monkeypatch.setattr(latency, 'device_name', lambda device: 'test')
    monkeypatch.setattr(latency, 'timed_forward', lambda run, device, events: (1.0, 2.0) if run() else None)
    checked = []
    report = benchmark_latency(
        model,
        graphs(),
        input_device='cpu',
        warmup=1,
        repeats=2,
        validate_output=lambda eid, output: checked.append((eid, output)),
    )
    assert sorted(eid for eid, _ in checked) == [1, 2, 3]
    assert all(not out['walk'] for _, out in checked)
    assert len(report['measurement_order']) == 6
    with pytest.raises(ValueError, match='resident'):
        benchmark_latency(model, graphs(), warmup=1, repeats=1)


def test_numeric_comparisons_repeats_and_shape_mismatch():
    model, candidate = Model(), Model(0.1)
    report = eval_numeric_stability(model, candidate, graphs(), device='cpu', repeats=3, atol=0.01, rtol=0)
    values = report['events'][0]['numerics']
    assert values['eager_vs_compiled'][0]['output']['fraction_exceeding_tolerance'] == 1
    assert values['eager_repeat'][0]['output']['max_abs_error'] == 0
    assert len(model.calls) == len(candidate.calls) == 9
    assert model.training and candidate.training
    assert 'tracking' not in report['summary']
    json.dumps(report, allow_nan=False)


def test_snapshot_is_independent_of_reused_output_storage():
    class Buffered(Model):
        def __init__(self):
            super().__init__()
            self.buffer = torch.zeros(3)

        def forward(self, graph):
            self.buffer.add_(1)
            return self.buffer

    report = eval_numeric_stability(Buffered(), Buffered(), graphs()[:1], device='cpu', repeats=3)
    assert report['events'][0]['numerics']['eager_repeat'][0]['output']['max_abs_error'] == 1


def test_modes_restore_on_failure():
    class Broken(Model):
        def forward(self, graph):
            raise RuntimeError('broken')

    model = Model()
    broken = Broken().eval()
    model.child = torch.nn.Dropout().eval()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    with pytest.raises(RuntimeError, match='broken'):
        eval_numeric_stability(model, broken, graphs(), device='cpu', allow_tf32=not flags[0])
    assert model.training and not model.child.training and not broken.training
    assert flags == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)


def test_nonfinite_shape_and_element_weighted_diagnostics():
    from tracking_core.benchmarking.numerics import compare_outputs, summarize_comparisons

    a = compare_outputs(torch.zeros(1), torch.ones(1), 0.1, 0)
    b = compare_outputs(torch.zeros(3), torch.zeros(3), 0.1, 0)
    summary = summarize_comparisons([a, b])['output']
    assert summary['mean_abs_error'] == 0.25
    assert summary['fraction_exceeding_tolerance'] == 0.25
    mismatch = compare_outputs(torch.zeros(2), torch.zeros(3), 0.1, 0)['output']
    assert not mismatch['shape_matches'] and not mismatch['within_tolerance']
    invalid = compare_outputs(torch.tensor([float('nan')]), torch.tensor([float('nan')]), 0.1, 0)
    assert invalid['output']['exceeding_tolerance'] == 1
    json.dumps(invalid, allow_nan=False)


def test_large_finite_masks_do_not_allocate_coordinate_tables():
    from torch.profiler import ProfilerActivity, profile
    from tracking_core.benchmarking.numerics import compare_outputs

    reference = torch.zeros(128, 128, 128).transpose(0, 2)
    candidate = reference + 0.25
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as recorded:
        result = compare_outputs(reference, candidate, 0.1, 0)['output']
    assert result['mean_abs_error'] == 0.25
    assert result['fraction_exceeding_tolerance'] == 1
    assert max(event.cpu_memory_usage for event in recorded.events()) <= reference.numel() * 16


@pytest.mark.parametrize('warmup,repeats', [(0, 1), (1, 0), (1.5, 2), (True, 2)])
def test_invalid_sweep_counts(warmup, repeats):
    with pytest.raises(ValueError, match='positive integers'):
        benchmark_latency(Model(), graphs(), warmup=warmup, repeats=repeats)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA preparation and compiled smoke')
def test_cuda_graph_preparation_and_compiled_latency():
    events = graphs()

    class PureModel(torch.nn.Module):
        def forward(self, graph):
            return graph.x.sin() * 2

    compiled = torch.compile(PureModel(), dynamic=True)
    report = benchmark_latency(compiled, events, warmup=2, repeats=2)
    assert all(event.x.device.type == 'cpu' for event in events)
    assert not report['compilation_observed']
    assert all(t > 0 for event in report['events'] for t in event['cuda_ms'])
    assert report['config']['device'] == 'cuda:0'
