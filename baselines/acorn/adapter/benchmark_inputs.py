"""Checkpoint-independent manifest and graph loading for Acorn benchmarks."""
import gzip
import hashlib
import io
import math
from pathlib import Path

import torch


def config_metadata(value):
    """Preserve unbounded checkpoint cuts as explicit strings in JSON metadata."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: config_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [config_metadata(item) for item in value]
    return value


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def select_events(manifest, split, count):
    entries = manifest['splits'][split][:count]
    if len(entries) != count:
        raise ValueError('Manifest has fewer events than requested.')
    if len({entry['event_id'] for entry in entries}) != count:
        raise ValueError('Manifest contains duplicate event IDs.')
    return entries


def load_graph(entry, root):
    from torch_geometric.data import Data

    path = Path(entry['path'])
    if not path.is_absolute():
        path = root / entry['source_split'] / path.name
    if entry.get('graph_sha256') and digest(path) != entry['graph_sha256']:
        raise ValueError('Graph checksum differs from manifest.')
    with gzip.open(path, 'rb') as stream:
        graph = torch.load(io.BytesIO(stream.read()), map_location='cpu', weights_only=False)
    graph = Data(**graph) if isinstance(graph, dict) else graph
    if int(graph.event_id) != entry['event_id']:
        raise ValueError('Graph and manifest event IDs disagree.')
    return graph
