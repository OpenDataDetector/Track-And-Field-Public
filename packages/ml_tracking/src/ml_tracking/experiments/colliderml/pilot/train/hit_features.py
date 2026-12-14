"""Per-hit cluster features as an extra input of the hit embedding (plan key `hit_features`, mode "added").

    "hit_features": {"set": "D1nocharge", "mode": "added", "hidden": 64, "unmatched": "zero",
                     "sidecars": [<dir>, ...], "norm": <norm.json>}

The two PU200 cluster-feature trackers (pl_fg_pu200_ft_clusterfeat, pl_eg_pu200_dynknn_cf_ft63k84k) add to the hit
embedding a side MLP over 15 cluster columns, Linear(15, hidden) - GELU - Linear(hidden, dim) (`ClusterAdapter`). Its
last Linear starts at zero, so the model computes exactly the parent checkpoint's function before the first update;
the first Linear is drawn from a generator seeded with the plan seed + 1 and the global RNG is left as it was. The new
parameters are input_nets.0.cluster_adapter.*; a restart with `restart_input_change` adds them to the parent
checkpoint (pilot.train.restart.add_new_parameters).

Columns ("D1nocharge"): cluster size in local x and y and the cell count (log1p), the measurement's local standard
deviations (log(sd / 10 um); sd1 = 0 for 1D strip measurements), whether it is 2D, and the axes u, v, n of the
surface frame. Each is standardised with the training-set mean and standard deviation of `norm`
(configs/hit_features/pu200_d1_norm.json). The sidecars, <dir>/event<id>.npz with one row per raw hit id, come from a
re-run of the ColliderML digitisation with cluster output (code record code.clusterinfo.pu200_sidecars of the model
release); they are not part of the released data. With "unmatched": "zero" the few hits without a cluster row get the
standardised mean, 0.

The PU0 plans (configs/pu0_ablation: feat_d1nc_eg, feat_size_eg, composite_eg) use the widened input net instead (no
`mode`): {"set": "D1nocharge" | "D2", "sidecars": [...], "norm": <norm.json>}. `widen_input_net` replaces the first
Linear of the hit input net with a wider one whose first input columns are the model's own weights (bias too); only
the new columns are drawn, from a generator seeded with the plan seed + 1, with the default Linear bound of the wider
fan-in, so every other parameter equals that of the same-seed model without features. "D2" is the three cluster-size
columns.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

BASE = ('size0', 'size1', 'ncells')
MODEL = ('sd0', 'sd1', 'is_2d', 'u_x', 'u_y', 'u_z', 'v_x', 'v_y', 'v_z', 'n_x', 'n_y', 'n_z')
SETS = {'D1nocharge': BASE + MODEL, 'D2': BASE}
HIT_FEATURE_KEYS = frozenset({'set', 'mode', 'hidden', 'unmatched', 'sidecars', 'norm'})
WIDEN_KEYS = frozenset({'set', 'sidecars', 'norm'})


def check_spec(spec):
    """Raise unless `spec` is a hit_features value this trainer applies."""
    unknown = set(spec) - HIT_FEATURE_KEYS
    if unknown:
        raise ValueError(f'Unknown hit_features keys {sorted(unknown)}.')
    if 'mode' not in spec and set(spec) - WIDEN_KEYS:
        raise ValueError(f'hit_features without mode (widened input net) takes only {sorted(WIDEN_KEYS)}.')
    if spec.get('mode') not in (None, 'added'):
        raise ValueError(f"hit_features mode {spec.get('mode')!r}: this trainer applies mode 'added' or no mode "
                         '(widened input net).')
    if spec.get('set') not in SETS:
        raise ValueError(f"hit_features set {spec.get('set')!r}: expected one of {sorted(SETS)}.")
    if spec.get('unmatched', 'error') not in ('error', 'zero'):
        raise ValueError("hit_features.unmatched must be 'error' or 'zero'.")


def columns_from(side):
    """Transformed cluster columns of one sidecar (float32 numpy arrays, one value per raw hit)."""
    out = {name: np.log1p(side[name].astype(np.float32)) for name in BASE}
    two = side['meas_dim'] == 2
    out['sd0'] = np.log(np.sqrt(np.maximum(side['var0'], 1e-12)) / 0.01).astype(np.float32)
    out['sd1'] = np.where(two, np.log(np.sqrt(np.maximum(side['var1'], 1e-12)) / 0.01), 0.0).astype(np.float32)
    out['is_2d'] = two.astype(np.float32)
    for axis in ('u', 'v', 'n'):
        for i, c in enumerate('xyz'):
            out[f'{axis}_{c}'] = side[axis][:, i].astype(np.float32)
    return out


class Sidecars:
    """Standardised columns of the plan's set for an event's cached hits (sihit_original_hit_id)."""

    def __init__(self, spec):
        check_spec(spec)
        self.names = SETS[spec['set']]
        dirs = spec['sidecars']
        self.dirs = [Path(d) for d in ([dirs] if isinstance(dirs, str) else dirs)]
        norm = json.loads(Path(spec['norm']).read_text())
        self.mean = np.array([norm[n]['mean'] for n in self.names], dtype=np.float32)
        self.std = np.array([norm[n]['std'] for n in self.names], dtype=np.float32)
        self.unmatched_zero = spec.get('unmatched', 'error') == 'zero'

    def inputs(self, event_id, hit_ids):
        path = next((d / f'event{event_id}.npz' for d in self.dirs if (d / f'event{event_id}.npz').exists()), None)
        if path is None:
            raise FileNotFoundError(f'No cluster sidecar for event {event_id} in {self.dirs}.')
        side = np.load(path)
        hit_ids = np.asarray(hit_ids, dtype=np.int64)
        if not len(side['matched']) > (hit_ids.max() if len(hit_ids) else -1):
            raise ValueError(f'event {event_id}: sidecar shorter than the cached hit ids.')
        matched = side['matched'][hit_ids].astype(bool)
        if not matched.all() and not self.unmatched_zero:
            raise ValueError(f'event {event_id}: cached hits without a matched measurement.')
        columns = columns_from(side)
        values = (np.stack([columns[n][hit_ids] for n in self.names], 1) - self.mean) / self.std
        if not matched.all():
            values[~matched] = 0.0
        return {f'sihit_{n}': torch.from_numpy(values[:, i].copy())[None] for i, n in enumerate(self.names)}


def attach(inputs, targets, sidecars):
    """inputs with the extra sihit_<name> columns of this event."""
    event_id = int(targets['event_id'].reshape(-1)[0])
    hit_ids = inputs['sihit_original_hit_id'][0].numpy()
    return {**inputs, **sidecars.inputs(event_id, hit_ids)}


class ClusterAdapter(torch.nn.Module):
    """Side MLP over the cluster columns of one input net; zero output until its last Linear moves."""

    def __init__(self, names, dim, hidden, seed):
        super().__init__()
        self.names = tuple(names)
        with torch.random.fork_rng(devices=[]):  # construction draws from the global RNG; keep it as it was
            self.mlp = torch.nn.Sequential(torch.nn.Linear(len(names), hidden), torch.nn.GELU(),
                                           torch.nn.Linear(hidden, dim))
        generator = torch.Generator().manual_seed(int(seed) + 1)
        bound = 1.0 / math.sqrt(len(names))
        with torch.no_grad():
            self.mlp[0].weight.copy_(torch.empty(hidden, len(names)).uniform_(-bound, bound, generator=generator))
            self.mlp[0].bias.copy_(torch.empty(hidden).uniform_(-bound, bound, generator=generator))
            self.mlp[2].weight.zero_()
            self.mlp[2].bias.zero_()

    def forward(self, inputs, input_name):
        columns = torch.stack([inputs[f'{input_name}_{name}'] for name in self.names], -1)
        return self.mlp(columns.to(self.mlp[0].weight.dtype))


_ADDED_CLASSES = {}


def _added_class(base):
    """Subclass of the input net's class whose forward adds the cluster adapter's output to the embedding."""
    if base not in _ADDED_CLASSES:
        def forward(self, inputs):
            x = base.forward(self, inputs)
            return x + self.cluster_adapter(inputs, self.input_name).to(x.dtype)
        _ADDED_CLASSES[base] = type(f'ClusterAdded{base.__name__}', (base,), {'forward': forward})
    return _ADDED_CLASSES[base]


def widen_input_net(model, spec, seed):
    """Add the plan's columns to the first Linear of the hit input net, keeping every existing parameter (module
    docstring: the PU0 plans)."""
    names = SETS[spec['set']]
    nets = list(model.input_nets)
    if len(nets) != 1:
        raise ValueError('Expected the single sihit input net.')
    net = nets[0]
    first = next(m for m in net.net.modules() if isinstance(m, torch.nn.Linear))
    old_in = first.in_features
    if len(net.fields) != old_in:
        raise ValueError('Input net fields and first Linear width disagree.')
    wide = torch.nn.Linear(old_in + len(names), first.out_features, bias=first.bias is not None)
    generator = torch.Generator().manual_seed(int(seed) + 1)
    bound = 1.0 / math.sqrt(wide.in_features)
    with torch.no_grad():
        wide.weight[:, :old_in] = first.weight
        wide.weight[:, old_in:] = torch.empty(first.out_features, len(names)).uniform_(-bound, bound,
                                                                                         generator=generator)
        if first.bias is not None:
            wide.bias.copy_(first.bias)
    replaced = False
    for parent in net.net.modules():
        for key, child in parent.named_children():
            if child is first:
                setattr(parent, key, wide)
                replaced = True
                break
        if replaced:
            break
    if not replaced:
        raise ValueError('Could not replace the first Linear of the input net.')
    net.fields = list(net.fields) + list(names)
    return model


def apply(model, spec, seed, dim):
    """Add the cluster columns to the single hit input net: the cluster adapter (mode "added"; every existing
    parameter, name and field kept) or the widened first Linear (no mode, the PU0 plans)."""
    check_spec(spec)
    if spec.get('mode') is None:
        return widen_input_net(model, spec, seed)
    nets = list(model.input_nets)
    if len(nets) != 1:
        raise ValueError('Expected the single sihit input net.')
    net = nets[0]
    net.cluster_adapter = ClusterAdapter(SETS[spec['set']], dim, int(spec.get('hidden', 64)), seed)
    net.__class__ = _added_class(type(net))
    return model
