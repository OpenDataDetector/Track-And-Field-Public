"""Paired numerical diagnostics and optional shared ACTS tracking evaluation."""

import math
from collections.abc import Mapping

import torch

from .execution import forward, inference_models, precision_config
from .inputs import event_ids as identify_events
from .inputs import move_copy, prepare_events


def output_tensors(value, path='output'):
    if isinstance(value, torch.Tensor):
        return {path: value}
    result = {}
    if isinstance(value, Mapping):
        children = [(str(k).replace('~', '~0').replace('/', '~1'), v) for k, v in value.items()]
    elif isinstance(value, (list, tuple)):
        children = list(enumerate(value))
    else:
        children = []
    for key, child in children:
        result.update(output_tensors(child, f'{path}/{key}'))
    return result


def compare_outputs(reference, candidate, atol, rtol):
    left, right = output_tensors(reference), output_tensors(candidate)
    if not left and not right:
        raise ValueError('No output tensors found; provide an output_selector.')
    result = {}
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key), right.get(key)
        matching = a is not None and b is not None and a.shape == b.shape
        row = {
            'shape_matches': matching,
            'reference_shape': list(a.shape) if a is not None else None,
            'candidate_shape': list(b.shape) if b is not None else None,
            'reference_nonfinite': int((~torch.isfinite(a)).sum()) if a is not None else None,
            'candidate_nonfinite': int((~torch.isfinite(b)).sum()) if b is not None else None,
            'elements': a.numel() if matching else 0,
            'finite_pairs': 0,
            'max_abs_error': None,
            'mean_abs_error': None,
            'exceeding_tolerance': 0,
            'fraction_exceeding_tolerance': None,
            'within_tolerance': False,
        }
        if matching:
            a, b = (
                a.to(torch.complex128 if a.is_complex() else torch.float64),
                b.to(torch.complex128 if b.is_complex() else torch.float64),
            )
            all_finite = row['reference_nonfinite'] == 0 and row['candidate_nonfinite'] == 0
            finite = None if all_finite else torch.isfinite(a) & torch.isfinite(b)
            error = (a - b).abs()
            count = a.numel() if all_finite else int(finite.sum())
            outside = error > atol + rtol * a.abs()
            violations = int(outside.sum()) if all_finite else int((outside | ~finite).sum())
            finite_errors = error if all_finite else error[finite]
            row.update(
                finite_pairs=count,
                max_abs_error=float(finite_errors.max()) if count else None,
                mean_abs_error=float(finite_errors.mean()) if count else None,
                exceeding_tolerance=violations,
                fraction_exceeding_tolerance=violations / a.numel() if a.numel() else None,
                within_tolerance=violations == 0,
            )
        result[key] = row
    return result


def summarize_comparisons(comparisons):
    result = {}
    for key in sorted({key for comparison in comparisons for key in comparison}):
        rows = [comparison[key] for comparison in comparisons if key in comparison]
        finite = sum(row['finite_pairs'] for row in rows)
        elements = sum(row['elements'] for row in rows)
        violations = sum(row['exceeding_tolerance'] for row in rows)
        maxima = [row['max_abs_error'] for row in rows if row['max_abs_error'] is not None]
        result[key] = {
            'comparisons': len(rows),
            'shape_mismatches': sum(not r['shape_matches'] for r in rows),
            'reference_nonfinite': sum(r['reference_nonfinite'] or 0 for r in rows),
            'candidate_nonfinite': sum(r['candidate_nonfinite'] or 0 for r in rows),
            'elements': elements,
            'finite_pairs': finite,
            'exceeding_tolerance': violations,
            'fraction_exceeding_tolerance': violations / elements if elements else None,
            'max_abs_error': max(maxima) if maxima else None,
            'mean_abs_error': sum((r['mean_abs_error'] or 0) * r['finite_pairs'] for r in rows) / finite
            if finite
            else None,
            'within_tolerance': all(r['within_tolerance'] for r in rows),
        }
    return result


def eval_numeric_stability(
    eager_model,
    compiled_model,
    events,
    *,
    device='cuda:0',
    repeats=3,
    atol=1e-5,
    rtol=1e-4,
    autocast_dtype=None,
    allow_tf32=None,
    event_ids=None,
    output_selector=None,
    output_to_tracks=None,
    evaluation_config=None,
    evaluation_output=None,
    evaluation_python=None,
):
    """Compare the same forward outputs numerically and, optionally, as tracks.

    output_to_tracks(cpu_output, cpu_graph) returns canonical prediction rows
    (a Polars DataFrame). evaluation_config supplies the existing ACTS evaluator's
    truth/geometry paths and cuts; no evaluator callback is required. Repeats use
    ordinary RNG progression, exposing each model's actual repeat variability.
    """
    if repeats < 2 or any(not math.isfinite(v) or v < 0 for v in (atol, rtol)):
        raise ValueError('Require at least two repeats and finite nonnegative tolerances.')
    precision_config(autocast_dtype)
    device = torch.device(device)
    if device.type == 'cuda':
        from .latency import cuda_device

        device = cuda_device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Numerical evaluation supports CPU or CUDA.')
    ids = identify_events(events, event_ids, required=output_to_tracks is not None)
    tracking = None
    if output_to_tracks is not None:
        from .tracking import TrackingEvaluation

        tracking = TrackingEvaluation(evaluation_config, evaluation_output, evaluation_python, ids)
    elif any(value is not None for value in (evaluation_config, evaluation_output, evaluation_python)):
        raise ValueError('Tracking evaluation options require output_to_tracks.')
    report = {
        'schema_version': 1,
        'config': {
            'device': str(device),
            'torch': torch.__version__,
            'repeats': repeats,
            'atol': atol,
            'rtol': rtol,
            'reference_model': type(eager_model).__qualname__,
            'candidate_model': type(compiled_model).__qualname__,
            'reference_parameter_dtypes': sorted({str(p.dtype) for p in eager_model.parameters()}),
            'candidate_parameter_dtypes': sorted({str(p.dtype) for p in compiled_model.parameters()}),
        },
        'events': [],
    }
    with inference_models([eager_model, compiled_model], device, allow_tf32):
        report['config'].update(precision_config(autocast_dtype))
        prepared = prepare_events(events, device)
        for index, event in enumerate(prepared):
            first = {}
            comparisons = {'eager_vs_compiled': [], 'eager_repeat': [], 'compiled_repeat': []}
            tracking_runs = {'eager': [], 'compiled': []}
            for repeat in range(repeats):
                pair = {}
                for name, model in (('eager', eager_model), ('compiled', compiled_model)):
                    output = forward(model, event, device, autocast_dtype)
                    cpu_output = move_copy(output, torch.device('cpu'))
                    del output
                    selected = output_selector(cpu_output) if output_selector is not None else cpu_output
                    pair[name] = move_copy(selected, torch.device('cpu'))
                    if tracking is not None:
                        if any(not torch.isfinite(t).all() for t in output_tensors(cpu_output).values()):
                            raise ValueError('Nonfinite predictions cannot be passed to tracking evaluation.')
                        frame = output_to_tracks(cpu_output, move_copy(events[index], torch.device('cpu')))
                        tracking_runs[name].append(tracking.evaluate(frame, ids[index], name, repeat))
                    del cpu_output, selected
                    if repeat == 0:
                        first[name] = pair[name]
                    else:
                        comparisons[f'{name}_repeat'].append(compare_outputs(first[name], pair[name], atol, rtol))
                comparisons['eager_vs_compiled'].append(compare_outputs(pair['eager'], pair['compiled'], atol, rtol))
            row = {'event_id': ids[index], 'numerics': comparisons}
            if tracking is not None:
                row['tracking'] = tracking.compare(tracking_runs)
            report['events'].append(row)
    report['summary'] = {
        'numerics': {
            key: summarize_comparisons([comparison for row in report['events'] for comparison in row['numerics'][key]])
            for key in ('eager_vs_compiled', 'eager_repeat', 'compiled_repeat')
        }
    }
    if tracking is not None:
        report['config']['tracking'] = tracking.config_record()
        report['summary']['tracking'] = tracking.aggregate([row['tracking'] for row in report['events']])
    return report
