"""Device preparation for tensors, containers and graph objects with .to(device)."""

import copy
from collections.abc import Mapping

import torch


def move_copy(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device, copy=True)
    if isinstance(value, Mapping):
        return {key: move_copy(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        items = [move_copy(item, device) for item in value]
        return type(value)(*items) if hasattr(value, '_fields') else tuple(items)
    if isinstance(value, list):
        return [move_copy(item, device) for item in value]
    if hasattr(value, 'to'):
        return copy.deepcopy(value).to(device)
    return copy.deepcopy(value)


def tensors(value, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        yield value
    else:
        if hasattr(value, 'to_dict'):
            value = value.to_dict()
        elif not isinstance(value, (Mapping, tuple, list)) and hasattr(value, '__dict__'):
            value = vars(value)
        items = value.values() if isinstance(value, Mapping) else value if isinstance(value, (tuple, list)) else ()
        for item in items:
            yield from tensors(item, seen)


def prepare_events(events, device):
    if not isinstance(events, list) or not events:
        raise ValueError('Provide a nonempty list of events.')
    try:
        prepared = [move_copy(event, device) for event in events]
        for event in prepared:
            leaves = list(tensors(event))
            if not leaves or any(t.device != device for t in leaves):
                raise ValueError('Each event must contain tensors, all moved to the requested device.')
        return prepared
    except torch.cuda.OutOfMemoryError as error:
        raise torch.cuda.OutOfMemoryError(
            'The resident event cohort does not fit on the GPU; use a smaller cohort.'
        ) from error


def event_ids(events, supplied=None, *, required=False):
    if not isinstance(events, list) or not events:
        raise ValueError('Provide a nonempty list of events.')
    result = []
    for index, event in enumerate(events):
        value = event.get('event_id') if isinstance(event, Mapping) else getattr(event, 'event_id', None)
        if supplied is not None:
            if len(supplied) != len(events):
                raise ValueError('Event IDs must cover the complete cohort.')
            value = supplied[index]
        if value is None:
            if required:
                raise ValueError('Tracking evaluation requires event IDs on the graphs or explicit event_ids.')
            value = index
        if isinstance(value, torch.Tensor):
            value = value.item()
        if isinstance(value, bool) or int(value) != value or value < 0:
            raise ValueError('Event IDs must be nonnegative integers.')
        result.append(int(value))
    if len(set(result)) != len(result):
        raise ValueError('Event IDs must be unique.')
    return result
