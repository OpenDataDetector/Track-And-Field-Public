"""Optional PyTorch benchmarks; the tracking-evaluation worker remains torch-free."""

from importlib import import_module

__all__ = ['benchmark_latency', 'eval_numeric_stability']


def __getattr__(name):
    modules = {'benchmark_latency': 'latency', 'eval_numeric_stability': 'numerics'}
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(f'.{modules[name]}', __name__), name)
