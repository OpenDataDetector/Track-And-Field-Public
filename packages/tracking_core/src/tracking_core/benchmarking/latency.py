"""Shuffled, device-resident PyTorch inference latency."""

import random
import statistics
import subprocess
import time
import warnings
from importlib.metadata import PackageNotFoundError, version

import torch

from .execution import forward, inference_models, precision_config
from .inputs import event_ids as identify_events
from .inputs import prepare_events, tensors


def cuda_device(device):
    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('Latency benchmarking requires a CUDA device.')
    return torch.device('cuda', torch.cuda.current_device() if device.index is None else device.index)


def synchronize(device):
    torch.cuda.synchronize(device)


def device_name(device):
    return torch.cuda.get_device_name(device)


def memory_start(device):
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    return baseline


def memory_end(device, baseline):
    return {
        'resident_torch_bytes': baseline,
        'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_torch_reserved_bytes': torch.cuda.max_memory_reserved(device),
    }


def timer_events(device):
    if device.type != 'cuda':
        return None
    with torch.cuda.device(device):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        end.record()
        end.synchronize()
    return start, end


def timed_forward(run, device, *, events):
    with torch.cuda.device(device):
        elapsed, wall = timed_current_stream(run, events)
    return elapsed, wall


def timed_current_stream(run, events):
    start, end = events
    tick = time.perf_counter()
    start.record()
    output = run()
    end.record()
    end.synchronize()
    wall = (time.perf_counter() - tick) * 1000
    elapsed = start.elapsed_time(end)
    del output
    return elapsed, wall


def compiler_counts():
    from torch._dynamo.utils import counters

    return {key: int(counters['stats'].get(key, 0)) for key in ('unique_graphs', 'calls_captured')}


def quantile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low = int(position)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (position - low)


def timing_summary(samples):
    return {'median_ms': statistics.median(samples), 'p95_ms': quantile(samples, 0.95)}


def query_gpu_uuids():
    try:
        return subprocess.check_output(
            ['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True, timeout=5
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def device_uuid(properties):
    identity = getattr(properties, 'uuid', None)
    if identity is None:
        identities = query_gpu_uuids()
        if len(identities) != 1:
            return 'unavailable'
        identity = identities[0].strip()
    return str(identity).removeprefix('GPU-')


def runtime_metadata(device):
    try:
        triton = version('triton')
    except PackageNotFoundError:
        triton = None
    metadata = {
        'cuda_build': torch.version.cuda,
        'triton': triton,
        'num_threads': torch.get_num_threads(),
        'num_interop_threads': torch.get_num_interop_threads(),
        'cudnn': torch.backends.cudnn.version(),
        'execution_policy': {
            'num_interop_threads': torch.get_num_interop_threads(),
            'fp16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            'bf16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'sdpa_flash': torch.backends.cuda.flash_sdp_enabled(),
            'sdpa_math': torch.backends.cuda.math_sdp_enabled(),
            'sdpa_mem_efficient': torch.backends.cuda.mem_efficient_sdp_enabled(),
            'sdpa_cudnn': getattr(torch.backends.cuda, 'cudnn_sdp_enabled', lambda: None)(),
        },
    }
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        metadata.update(
            gpu_uuid=device_uuid(properties),
            gpu_total_memory=properties.total_memory,
            compute_capability=[properties.major, properties.minor],
        )
    return metadata


def event_spread(values):
    return {
        'median_ms': statistics.median(values),
        'p16_ms': quantile(values, 0.16),
        'p84_ms': quantile(values, 0.84),
        'interval': 'Event spread of per-event medians; not a confidence interval.',
    }


def benchmark_latency(
    model,
    events,
    *,
    device='cuda:0',
    warmup=3,
    repeats=20,
    shuffle_seed=42,
    autocast_dtype=None,
    allow_tf32=None,
    event_ids=None,
    input_device=None,
    validate_output=None,
):
    """Move copies of a graph list to GPU; warm all shapes, then time shuffled sweeps.

    Each event is one positional model argument. Caller ensures model/input
    compatibility. The model remains on device; original training flags and
    TF32 settings are restored. Forward must not mutate its input between calls.
    """
    if any(type(value) is not int or value < 1 for value in (warmup, repeats)):
        raise ValueError('warmup and repeats must be positive integers.')
    precision_config(autocast_dtype)
    device = cuda_device(device)
    ids = identify_events(events, event_ids)
    warm_order, order = [], []
    rows = [{'event_id': identity, 'cuda_ms': [], 'wall_ms': [], 'compilation_observed': []} for identity in ids]
    started = time.perf_counter()
    with inference_models([model], device, allow_tf32):
        prepared = prepare_events(events, torch.device(input_device) if input_device else device)
        synchronize(device)
        preparation = time.perf_counter() - started
        settings = precision_config(autocast_dtype)
        warm_counts = compiler_counts()
        started = time.perf_counter()
        rng = random.Random(shuffle_seed)
        for _ in range(warmup):
            for index in rng.sample(range(len(prepared)), len(prepared)):
                output = forward(model, prepared[index], device, autocast_dtype)
                if validate_output is None:
                    leaves = list(tensors(output))
                    if not leaves or any(t.device != device for t in leaves):
                        raise ValueError('Latency outputs must contain tensors resident on the benchmark device.')
                    del leaves
                else:
                    validate_output(ids[index], output)
                del output
                warm_order.append(ids[index])
        synchronize(device)
        warm_seconds = time.perf_counter() - started
        warm_delta = {key: value - warm_counts[key] for key, value in compiler_counts().items()}
        clock = timer_events(device)
        baseline = memory_start(device)
        before = compiler_counts()
        rng = random.Random(shuffle_seed + 1)
        for _ in range(repeats):
            for index in rng.sample(range(len(prepared)), len(prepared)):
                counts = compiler_counts()
                cuda_ms, wall_ms = timed_forward(
                    lambda index=index: forward(model, prepared[index], device, autocast_dtype), device, events=clock
                )
                rows[index]['cuda_ms'].append(cuda_ms)
                rows[index]['wall_ms'].append(wall_ms)
                rows[index]['compilation_observed'].append(compiler_counts() != counts)
                order.append(ids[index])
        memory = memory_end(device, baseline)
        changed = {key: value - before[key] for key, value in compiler_counts().items()}
    for row in rows:
        row.update(timing_summary(row['cuda_ms']))
        row['wall_summary'] = timing_summary(row['wall_ms'])
    medians = [row['median_ms'] for row in rows]
    compiled = any(changed.values())
    if compiled:
        warnings.warn(
            'Compilation was observed during measurement; timings are not purely warmed inference.', stacklevel=2
        )
    return {
        'schema_version': 1,
        'config': {
            'device': str(device),
            'gpu': device_name(device),
            'torch': torch.__version__,
            'warmup_sweeps': warmup,
            'measured_sweeps': repeats,
            'model': type(model).__qualname__,
            'parameter_dtypes': sorted({str(p.dtype) for p in model.parameters()}),
            'shuffle_seed': shuffle_seed,
            **settings,
            **runtime_metadata(device),
        },
        'preparation_seconds': preparation,
        'warmup_seconds': warm_seconds,
        'warmup_order': warm_order,
        'measurement_order': order,
        'events': rows,
        'compiler_counter_delta': changed,
        'compilation_observed': compiled,
        'memory': memory,
        'warmup_compiler_counter_delta': warm_delta,
        'scope': 'Resident model forward; preparation, payload transfers and warmup excluded. Internal CPU work and synchronization remain.',
        'summary': event_spread(medians),
        'wall_summary': event_spread([row['wall_summary']['median_ms'] for row in rows]),
    }
