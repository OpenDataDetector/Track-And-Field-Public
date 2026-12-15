"""Update guard of the released trainings (plan key `spike_guard`): skip non-finite and spiking updates, and roll
back to an earlier checkpoint when the skips do not stop.

Skip. An update is skipped on every rank when, on any rank, the loss or a matching cost is non-finite, the pre-clip
gradient norm is non-finite, or the norm is a spike: finite and above `factor` times the median of the last `window`
norms of applied updates, once `min_history` norms are known (the guard stays armed from then on). A skipped update
drops the gradients before Lion's step, so the parameters, their momentum and the weight decay are left as they are;
the LR schedule and the event order still advance.

Scale changes. Norms of skipped updates are kept apart from the median. After `max_consecutive` spikes in a row whose
norms lie within `factor` of each other (a steady new scale, not a burst), the guard adopts them as its history and
applies the update, unless the largest of them exceeds `adopt_ceiling` times the reference median (the median after
`window` applied updates without an adoption, else the median when the skip run began).

Rollback. The trainer asks for a rollback after `rollback_after` updates skipped in a row, or once at least
`rollback_fraction` of the last `rollback_window` attempted updates were skipped. The run then stops; its
training_state.json names the newest checkpoint at least `rollback_margin` updates before the trouble began and not
used before (ring checkpoints every `rollback_every` updates, the newest `rollback_keep` kept, written outside skip
runs; then the permanent step-*.ckpt; the restart source last), and the run continues with --resume from it. With
`rollback_momentum_reset` the Lion momentum is zeroed once when resuming from a rollback target; with
`rollback_reshuffle` the event order of the remaining updates is drawn with seed + 7919 k after k rollbacks. After
`max_rollbacks` rollbacks the run stops as failed. The guard state is saved in every checkpoint.
"""

import json
import math
import time
from pathlib import Path

import torch

GUARD_KEYS = frozenset(
    {
        'factor',
        'window',
        'min_history',
        'max_consecutive',
        'adopt_ceiling',
        'rollback_after',
        'rollback_every',
        'rollback_keep',
        'rollback_margin',
        'max_rollbacks',
        'rollback_fraction',
        'rollback_window',
        'rollback_reshuffle',
        'rollback_momentum_reset',
    }
)
DEFAULTS = {'factor': 20.0, 'window': 500, 'min_history': 100, 'max_consecutive': 500}
SKIP_REASONS = ('loss', 'matching_cost', 'gradient_norm', 'gradient_spike')
RESHUFFLE_PRIME = 7919


def plan_guard(plan):
    """The plan's spike_guard with the trainer defaults filled in; unknown keys raise."""
    guard = plan.get('spike_guard') or {}
    unknown = set(guard) - GUARD_KEYS
    if unknown:
        raise ValueError(f'Unknown spike_guard keys {sorted(unknown)}.')
    return {**DEFAULTS, **guard}


class SpikeGuard:
    """Spike detection and the skip and rollback counters (see the module docstring)."""

    def __init__(
        self,
        factor=20.0,
        window=500,
        min_history=100,
        max_consecutive=500,
        adopt_ceiling=0.0,
        rollback_after=0,
        rollback_fraction=0.0,
        rollback_window=200,
    ):
        self.factor, self.window, self.min_history = float(factor), int(window), int(min_history)
        self.max_consecutive, self.consecutive = int(max_consecutive), 0
        self.adopt_ceiling, self.rollback_after = float(adopt_ceiling), int(rollback_after)
        self.rollback_fraction, self.rollback_window = float(rollback_fraction), int(rollback_window)
        self.history, self.skipped = [], []  # norms of applied updates / of the current skip run
        self.armed = False
        self.adoptions, self.refused_adoptions = 0, 0
        self.burst_median = None  # median when the current skip run began
        self.anchor_median = None  # median after `window` applied updates without an adoption
        self.since_adoption = 0
        self.recent = []  # skip flags (any reason) of the last rollback_window attempts
        self.consecutive_skips = 0  # updates skipped in a row for any reason

    @classmethod
    def from_plan(cls, guard):
        return cls(
            guard['factor'],
            guard['window'],
            guard['min_history'],
            guard['max_consecutive'],
            guard.get('adopt_ceiling', 0.0),
            guard.get('rollback_after', 0),
            guard.get('rollback_fraction', 0.0),
            guard.get('rollback_window', 200),
        )

    def median(self):
        if not self.history:
            return None
        ordered = sorted(self.history)
        middle = len(ordered) // 2
        return ordered[middle] if len(ordered) % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])

    def is_spike(self, norm):
        """Decide this update (once per update, before record)."""
        norm = float(norm)
        self.armed = self.armed or len(self.history) >= self.min_history
        spike = (
            self.factor > 0
            and math.isfinite(norm)
            and self.armed
            and bool(self.history)
            and norm > self.factor * self.median()
        )
        if spike and not self.consecutive:
            self.burst_median = self.median()
        if spike and self.consecutive >= self.max_consecutive and self.steady(norm):  # adopt the new scale
            if self.within_ceiling(norm):
                self.history, self.skipped, spike = self.skipped[-min(self.max_consecutive, self.window) :], [], False
                self.adoptions += 1
                self.since_adoption = 0
            else:
                self.refused_adoptions += 1
        if not spike:
            self.skipped = []
            self.burst_median = None
        self.consecutive = self.consecutive + 1 if spike else 0
        return spike

    def steady(self, norm):
        """True when the last `max_consecutive` skipped norms (at most `window`) and `norm` span at most `factor`."""
        count = min(self.max_consecutive, self.window)
        recent = self.skipped[-count:] + [norm]
        return len(recent) > count and min(recent) > 0 and max(recent) <= self.factor * min(recent)

    def within_ceiling(self, norm):
        """True when adopting the skipped run's scale keeps every norm within adopt_ceiling x the reference median."""
        reference = self.anchor_median if self.anchor_median is not None else self.burst_median
        if self.adopt_ceiling <= 0 or reference is None:
            return True
        count = min(self.max_consecutive, self.window)
        return max(self.skipped[-count:] + [norm]) <= self.adopt_ceiling * reference

    def record(self, norm, applied=None):
        """After is_spike for the same update: a spike's norm goes to `skipped`, an applied one to `history`.
        `applied` is the final decision over all reasons and ranks; the norm of an update skipped for another reason
        goes to neither. None: applied unless this guard called it a spike."""
        norm = float(norm)
        skipped = bool(self.consecutive) or not math.isfinite(norm) or (applied is not None and not applied)
        self.consecutive_skips = self.consecutive_skips + 1 if skipped else 0
        self.recent.append(skipped)
        del self.recent[: -self.rollback_window]
        if not math.isfinite(norm):
            return
        if self.consecutive:
            target = self.skipped
        elif applied is None or applied:
            target = self.history
        else:
            return
        target.append(norm)
        del target[: -self.window]
        if target is self.history:
            self.since_adoption += 1
            if self.since_adoption >= self.window:
                self.anchor_median = self.median()

    def trouble_length(self):
        """Attempts since the first skip of the run or window that makes a rollback due (0 if none is due)."""
        if self.rollback_after > 0 and self.consecutive_skips >= self.rollback_after:
            return self.consecutive_skips
        if (
            self.rollback_fraction > 0
            and len(self.recent) >= self.rollback_window
            and sum(self.recent) >= self.rollback_fraction * self.rollback_window
        ):
            return len(self.recent) - self.recent.index(True)
        return 0

    def rollback_due(self):
        return self.trouble_length() > 0

    def state(self):
        return {
            'factor': self.factor,
            'window': self.window,
            'min_history': self.min_history,
            'max_consecutive': self.max_consecutive,
            'consecutive': self.consecutive,
            'history': list(self.history),
            'skipped': list(self.skipped),
            'armed': self.armed,
            'adoptions': self.adoptions,
            'adopt_ceiling': self.adopt_ceiling,
            'rollback_after': self.rollback_after,
            'burst_median': self.burst_median,
            'refused_adoptions': self.refused_adoptions,
            'recent': list(self.recent),
            'consecutive_skips': self.consecutive_skips,
            'anchor_median': self.anchor_median,
            'since_adoption': self.since_adoption,
        }

    def restore(self, saved):
        """Continue from a checkpoint's guard state (the settings stay this plan's)."""
        self.history = list(saved.get('history', []))
        self.consecutive = int(saved.get('consecutive', 0))
        self.skipped = list(saved.get('skipped', []))
        self.armed = bool(saved.get('armed', False)) or len(self.history) >= self.min_history
        self.adoptions = int(saved.get('adoptions', 0))
        self.burst_median = saved.get('burst_median')
        self.refused_adoptions = int(saved.get('refused_adoptions', 0))
        self.recent = [bool(x) for x in saved.get('recent', [])][-self.rollback_window :]
        self.consecutive_skips = int(saved.get('consecutive_skips', 0))
        self.anchor_median = saved.get('anchor_median')
        self.since_adoption = int(saved.get('since_adoption', 0))


def distributed():
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )


def skip_flags(loss_nonfinite, cost_nonfinite, gradient_norm, spike=False):
    """Flags of this update in SKIP_REASONS order, MAX-reduced over DDP ranks so every rank takes the same decision."""
    norm = torch.as_tensor(gradient_norm)
    flags = torch.stack(
        [
            norm.new_tensor(float(bool(loss_nonfinite)), dtype=torch.float32),
            norm.new_tensor(float(bool(cost_nonfinite)), dtype=torch.float32),
            (~torch.isfinite(norm.float())).float(),
            norm.new_tensor(float(bool(spike)), dtype=torch.float32),
        ]
    )
    if distributed():
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
    return flags.bool()


def gather_rows(row):
    """One row per DDP rank (rank order); the row itself without DDP."""
    if not distributed():
        return row[None]
    rows = [torch.empty_like(row) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(rows, row)
    return torch.stack(rows)


def skip_update(parameters):
    """Drop the gradients: Lion leaves parameters without .grad (and their momentum) unchanged, weight decay too."""
    for parameter in parameters:
        parameter.grad = None


def zero_momentum(optimizer_state):
    """Lion exp_avg of every parameter set to zero in a saved optimizer state dict (in place); returns the count."""
    count = 0
    for state in optimizer_state.get('state', {}).values():
        if 'exp_avg' in state:
            state['exp_avg'].zero_()
            count += 1
    return count


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class Rollbacks:
    """Ring checkpoints, rollback targets and their records in a run directory (rollbacks.jsonl,
    momentum_resets.jsonl, checkpoints/ring/)."""

    def __init__(self, out, guard):
        self.out = Path(out)
        self.ring_every = int(guard.get('rollback_every', 0)) if guard.get('rollback_after') else 0
        self.keep = int(guard.get('rollback_keep', 4))
        self.margin = int(guard.get('rollback_margin', 500))
        self.max_rollbacks = int(guard.get('max_rollbacks', 20))
        self.reshuffle = bool(guard.get('rollback_reshuffle'))
        self.momentum_reset = bool(guard.get('rollback_momentum_reset'))

    def previous(self):
        return read_rows(self.out / 'rollbacks.jsonl')

    def count(self):
        """Rollbacks done so far."""
        return sum(row.get('outcome') == 'rollback' for row in self.previous())

    def salt(self):
        """Event-order salt: the rollbacks so far when the plan reshuffles after a rollback, else 0."""
        return self.count() if self.reshuffle else 0

    def replay(self):
        """After a rollback, the updates up to the abandoned window's last update are replays (None otherwise)."""
        previous = self.previous()
        if previous and previous[-1].get('outcome') == 'rollback':
            return {'index': len(previous), 'until': int(previous[-1]['step']), 'from': previous[-1]['target_step']}
        return None

    def ring(self):
        """(step, path) of ring and permanent checkpoints, newest first."""
        found = []
        for path in list((self.out / 'checkpoints' / 'ring').glob('step-*.ckpt')) + list(
            (self.out / 'checkpoints').glob('step-*.ckpt')
        ):
            try:
                found.append((int(path.stem.split('-')[1]), path))
            except (IndexError, ValueError):
                continue
        return sorted(found, reverse=True)

    def ring_due(self, step, total, guard):
        """Ring checkpoint at this step: every `rollback_every` updates, never inside a skip run or a burst."""
        return (
            bool(self.ring_every)
            and step % self.ring_every == 0
            and not guard.consecutive
            and step < total
            and sum(guard.recent[-100:]) < 10
        )

    def save_ring(self, trainer, step):
        directory = self.out / 'checkpoints' / 'ring'
        directory.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(directory / f'step-{step:06d}.ckpt')
        if trainer.is_global_zero:
            for path in sorted(directory.glob('step-*.ckpt'))[: -self.keep]:
                path.unlink(missing_ok=True)

    def choose(self, request, restart=None):
        """Newest checkpoint at least `rollback_margin` updates before the trouble began and not used before; the
        restart source of the run (restart_from) is the last candidate."""
        used = {row.get('target_step') for row in self.previous()}
        limit = request['streak_start'] - 1 - self.margin
        candidates = self.ring()
        if restart and Path(restart.get('checkpoint', '')).exists():
            candidates.append((int(restart['step']), Path(restart['checkpoint'])))
        for step, path in candidates:
            if step not in used and (step <= limit or (restart and step == int(restart['step']))):
                return step, path
        return None, None

    def decide(self, trainer, request, restart):
        """Record the rollback (or the failure) for a guard request; returns the row."""
        target_step, target = self.choose(request, restart)
        previous = self.previous()
        row = {
            **request,
            'target_step': target_step,
            'target': None if target is None else str(target),
            'rollbacks_before': len(previous),
            'time': time.time(),
        }
        if target is None:
            row['outcome'] = 'no checkpoint left'
        elif len(previous) >= self.max_rollbacks:
            row['outcome'] = f'more than {self.max_rollbacks} rollbacks'
        else:
            row['outcome'] = 'rollback'
        if trainer.is_global_zero:
            with (self.out / 'rollbacks.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            print(f'mltr-train: guard rollback at update {request["step"]}: {json.dumps(row)}', flush=True)
            if row['outcome'] == 'rollback':  # ring checkpoints after the target belong to the abandoned trajectory
                for old_step, path in self.ring():
                    if old_step > target_step and path.parent.name == 'ring':
                        path.unlink(missing_ok=True)
        return row

    def reset_momentum(self, checkpoint, step, is_global_zero):
        """Zero the Lion momentum once when resuming from the latest rollback target (rollback_momentum_reset)."""
        if not self.momentum_reset or not checkpoint.get('optimizer_states'):
            return 0
        rows = self.previous()
        done_path = self.out / 'momentum_resets.jsonl'
        done = {row['rollback'] for row in read_rows(done_path)}
        if (
            not rows
            or rows[-1].get('outcome') != 'rollback'
            or int(rows[-1].get('target_step', -1)) != step
            or len(rows) in done
        ):
            return 0
        count = zero_momentum(checkpoint['optimizer_states'][0])
        if is_global_zero:
            with done_path.open('a') as stream:
                stream.write(
                    json.dumps({'rollback': len(rows), 'step': step, 'tensors': count, 'time': time.time()}) + '\n'
                )
        print(f'mltr-train: rollback {len(rows)}: Lion momentum of {count} tensors reset at {step}', flush=True)
        return count
