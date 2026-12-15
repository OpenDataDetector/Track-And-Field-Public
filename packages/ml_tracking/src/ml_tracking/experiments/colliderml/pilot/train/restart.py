"""Restart of a plan from a parent checkpoint (plan key `restart_from`, mltr-train --restart-from).

Nineteen of the released PU200 plans continue an earlier run: a fine-tune behind another hit filter or with another
encoder window from update 63000 of a from-scratch run, a longer run, or a WSD decay branch. Their `restart_from` is
the record the training wrote: the parent run, its update count and the sha256 of the checkpoint file. For a run that
was later continued from its own checkpoint (contiguous decoder masks switched on mid-run, which leaves the model,
loss and matching unchanged), the record names that continuation; configs/restart_parents.json follows
every released plan back to the checkpoint its run started from (`expected_parent`). Such a plan also accepts the
run's own checkpoint of that continuation update, as a run of its stage-1 plan (configs/maskformer/stage1) writes it
(`accepted_parents`): the two-stage route of the released run.

mltr-train --restart-from takes that checkpoint: a file, or a models/manifest.json asset id. The checkpoint's saved
plan must name the expected parent run and update count. Its sha256 is compared with the released one and recorded
(a parent trained again with mltr-train has other bytes and is accepted; config.json says which). Model, Lion state,
LR scheduler state, update count, RNG state and spike-guard state are restored from it; from there the plan's own
schedule, guard settings and data apply. The parent's plan must agree with this one in every key that sets the
model or the recipe, except the keys a restart note of the plan frees: `restart_window_change` (encoder window
size), `restart_data_change` (cache, hit filter: other hits in front of the tracker, same events in the same order),
`restart_input_change` (hit_features: new zero-initialised input parameters, `add_new_parameters`) and
`restart_memory_change` (contiguous decoder masks). Steps, schedule, `restart_warmup`, the spike guard and the
checkpoint cadence may differ if the LR up to the parent's update is the same (`same_lr_until`).
"""

import hashlib
import json
import math
from pathlib import Path

import torch

from .. import paths

PARENTS = paths.REPO / 'configs' / 'restart_parents.json'
# Plan keys that set the model or the recipe: a restart keeps them unless a restart note frees them.
KEPT_KEYS = (
    'mode',
    'encoder_layers',
    'decoder_layers',
    'sparse_matching_costs',
    'assignment_solver',
    'encoder_mask',
    'repair',
    'maskformer',
    'blocks',
    'lr_scale',
    'seed',
    'events',
    'world_size',
    'optimizer',
    'switches',
    'hit_features',
    'contiguous_decoder_masks',
)
FREED_BY = {
    'restart_window_change': ('encoder_mask',),
    'restart_input_change': ('hit_features',),
    'restart_memory_change': ('contiguous_decoder_masks',),
}
RESTART_NOTES = frozenset(
    {'restart_window_change', 'restart_data_change', 'restart_input_change', 'restart_memory_change'}
)


def expected_parent(plan, table=PARENTS):
    """{'run', 'step', 'checkpoint_sha256', 'asset', ...} of the checkpoint a plan with restart_from starts from:
    the released table's entry for a released plan, else the plan's own restart_from record."""
    record = plan.get('restart_from')
    if not record:
        return None
    parents = json.loads(Path(table).read_text())['parents'] if Path(table).exists() else {}
    if plan.get('name') in parents:
        return dict(parents[plan['name']])
    return {
        'run': record['run'],
        'step': int(record['step']),
        'checkpoint_sha256': record.get('checkpoint_sha256'),
        'asset': None,
    }


def accepted_parents(plan, table=PARENTS):
    """Every checkpoint a plan with restart_from may start from: the earlier parent (`expected_parent`) and, for a
    released run that was continued from its own checkpoint at update N (`continued_at` in the table), that own
    checkpoint as a run of the stage-1 plan (configs/maskformer/stage1/<name>.json) gives it: run = the plan's name,
    update N, and a saved restart_from record naming the earlier parent."""
    expected = expected_parent(plan, table)
    if not expected:
        return []
    accepted = [expected]
    later = expected.get('continued_at')
    if later and (plan.get('restart_from') or {}).get('run') == plan.get('name'):  # not for the stage-1 plan itself
        accepted.append(
            {
                'run': plan['name'],
                'step': int(later['step']),
                'checkpoint_sha256': later.get('checkpoint_sha256'),
                'asset': None,
                'stage1_plan': f"configs/maskformer/stage1/{plan['name']}.json",
                'started_from': {'run': expected['run'], 'step': int(expected['step'])},
            }
        )
    return accepted


def locate(source):
    """Path of --restart-from: an existing file, or a models/manifest.json asset id (verified local copy)."""
    path = Path(source)
    if path.is_file():
        return path
    from tracking_core.released_models import Manifest

    manifest = Manifest()
    if str(source) in manifest.artifacts:
        return manifest.resolve(str(source))
    raise FileNotFoundError(f'--restart-from {source}: no such file and no such models/manifest.json asset.')


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def same_lr_until(schedule_for, old, new, step):
    """True when the two configs' per-update LR schedules agree at every update index up to `step`."""

    def curve(config):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        scheduler, _ = schedule_for(optimizer, config)
        values = []
        for _ in range(step + 1):
            values.append(optimizer.param_groups[0]['lr'])
            optimizer.step()
            scheduler.step()
        return values

    return all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15) for a, b in zip(curve(old), curve(new), strict=True))


def differing_keys(parent, plan):
    """KEPT_KEYS on which the parent's plan and this plan differ, after the plan's restart notes."""
    free = {key for note, keys in FREED_BY.items() if plan.get(note) for key in keys}
    differing = []
    for key in KEPT_KEYS:
        if key in free:
            continue
        a, b = parent.get(key), plan.get(key)
        if key == 'repair' and plan.get('restart_memory_change'):  # memory-only repair option may differ
            a = {k: v for k, v in (a or {}).items() if k != 'mask_loss_views'}
            b = {k: v for k, v in (b or {}).items() if k != 'mask_loss_views'}
        if key == 'contiguous_decoder_masks':
            a, b = bool(a), bool(b)
        if a != b:
            differing.append(key)
    if plan.get('restart_window_change'):
        a, b = parent.get('encoder_mask') or {}, plan.get('encoder_mask') or {}
        if a.get('kind') != 'window' or b.get('kind') != 'window' or set(a) != set(b):
            raise ValueError('restart_window_change needs window encoder masks on both sides.')
    if plan.get('restart_input_change') and (
        (plan.get('hit_features') or {}).get('mode') != 'added' or parent.get('hit_features')
    ):
        raise ValueError('restart_input_change needs hit_features mode "added" on a parent without them.')
    return differing


def train_event_ids(cache, events):
    return [entry['event_id'] for entry in json.loads(Path(cache).read_text())['splits']['train'][:events]]


def parent_record(path, expected, config, schedule_for):
    """Check a parent checkpoint against the plan; returns the restart record written to config.json. `expected` is
    one accepted parent or a list of them (`accepted_parents`); the checkpoint's run and update choose the entry."""
    pilot = torch.load(path, map_location='cpu', weights_only=False, mmap=True)['pilot']
    parent = pilot['config']
    accepted = expected if isinstance(expected, list) else [expected]
    found = [
        entry for entry in accepted if parent.get('name') == entry['run'] and int(pilot['step']) == int(entry['step'])
    ]
    if not found:
        names = ' or '.join(f"{entry['run']}@{entry['step']}" for entry in accepted)
        raise ValueError(
            f"--restart-from {path} is {parent.get('name')}@{pilot['step']}; the plan starts from {names}."
        )
    expected = found[0]
    if expected.get('started_from'):  # the run's own checkpoint: its first stage must have started from the parent
        first = parent.get('restart_from') or {}
        if (first.get('run'), first.get('step')) != (expected['started_from']['run'], expected['started_from']['step']):
            raise ValueError(
                f"--restart-from {path}: its run started from {first.get('run')}@{first.get('step')}, not "
                f"from {expected['started_from']['run']}@{expected['started_from']['step']} "
                f"({expected['stage1_plan']})."
            )
    differing = differing_keys(parent, config)
    if differing:
        raise ValueError(f'The parent checkpoint was trained with other {differing}; a restart keeps them.')
    upto = int(pilot['step']) - (1 if config.get('restart_warmup') else 0)
    if not same_lr_until(schedule_for, parent, config, upto):
        raise ValueError('A restart needs the same LR schedule as the parent up to the parent checkpoint.')
    if (
        config.get('restart_data_change')
        and Path(parent.get('cache', '')).exists()
        and train_event_ids(parent['cache'], config['events']) != train_event_ids(config['cache'], config['events'])
    ):
        raise ValueError('restart_data_change needs the same training events in the same order.')
    sha256 = file_sha256(path)
    return {
        'checkpoint': str(Path(path).resolve()),
        'checkpoint_sha256': sha256,
        'step': int(pilot['step']),
        'run': parent['name'],
        'job_id': parent.get('job_id'),
        'plan_sha256': parent.get('plan_sha256'),
        'training_code_sha256': parent.get('training_code_sha256'),
        'released_checkpoint_sha256': expected.get('checkpoint_sha256'),
        'released_checkpoint': sha256 == expected.get('checkpoint_sha256'),
    }


def add_new_parameters(checkpoint, module, config, groups):
    """restart_input_change: put the parameters that the parent checkpoint lacks (only the zero-initialised cluster
    adapter of hit_features mode "added") into its state dict at their initial values, and re-index its optimizer
    state so every old parameter keeps its Lion momentum and the new ones start without state. `groups` are the
    optimizer parameter groups of `module.model`. Returns the new names ([] when nothing is missing)."""
    state_dict = checkpoint['state_dict']
    params = dict(module.named_parameters())
    new = [name for name in params if name not in state_dict]
    if not new:
        return []
    if not config.get('restart_input_change') or any('.cluster_adapter.' not in name for name in new):
        raise ValueError(
            f'Checkpoint lacks parameters {new[:8]}; only the cluster adapter may be new, with '
            'restart_input_change in the plan.'
        )
    if int(checkpoint['pilot']['step']) != int((config.get('restart_from') or {}).get('step', -1)):
        raise ValueError('New parameters are only allowed at the restart source step.')
    for name in new:
        state_dict[name] = params[name].detach().clone()
    if checkpoint.get('optimizer_states'):
        names = {id(p): n for n, p in module.named_parameters()}
        old = checkpoint['optimizer_states'][0]
        if len(old['param_groups']) != len(groups):
            raise ValueError('restart_input_change: optimizer groups differ from the parent checkpoint.')
        new_state, new_groups, index = {}, [], 0
        for group, saved in zip(groups, old['param_groups'], strict=True):
            old_ids, members = iter(saved['params']), []
            for parameter in group['params']:
                if names[id(parameter)] not in new:
                    old_id = next(old_ids)
                    if old_id in old['state']:
                        new_state[index] = old['state'][old_id]
                members.append(index)
                index += 1
            if next(old_ids, None) is not None:
                raise ValueError('restart_input_change: parent optimizer group has more parameters than the model.')
            new_groups.append({**{k: v for k, v in saved.items() if k != 'params'}, 'params': members})
        checkpoint['optimizer_states'][0] = {'state': new_state, 'param_groups': new_groups}
    return new
