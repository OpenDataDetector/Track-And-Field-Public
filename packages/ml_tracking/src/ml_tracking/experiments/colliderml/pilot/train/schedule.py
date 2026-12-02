"""Pinned paper learning-rate schedule and reproducible epoch ordering."""
import random

import torch

from ml_tracking.experiments.colliderml.paper_model import reference_config


def paper_scheduler(optimizer, total_steps, experiment, scale=1.0):
    """OneCycle schedule with the lrs_config of the vendored author config `<experiment>.yaml`.

    `scale` multiplies the whole curve (initial, peak and final LR; the ratios are unchanged), e.g. for
    data-parallel runs that take fewer, larger-batch updates."""
    config = dict(reference_config(f"{experiment}.yaml")["model"]["lrs_config"])
    if scale != 1.0:
        config.update({key: float(config[key]) * scale for key in ("initial", "max", "end")}, scale=scale)
    # Identical arguments to the pinned ModelWrapper.configure_optimizers.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=float(config["max"]), total_steps=total_steps,
        div_factor=float(config["max"]) / float(config["initial"]),
        final_div_factor=float(config["initial"]) / float(config["end"]),
        pct_start=float(config["pct_start"]),
    )
    return scheduler, config


def wsd_scheduler(optimizer, total_steps, experiment, scale=1.0, warmup_fraction=0.015, decay_fraction=0.2,
                  warmup_steps=None, decay_start=None):
    """Warmup-stable-decay: linear warmup initial -> max, constant max, linear decay max -> end over the last
    `decay_fraction` of `total_steps` (0 = no decay: a stable run whose checkpoints can be branched). The paper's
    initial/max/end LRs (times `scale`) are kept. `warmup_steps` / `decay_start` override the fractions (branches)."""
    config = dict(reference_config(f"{experiment}.yaml")["model"]["lrs_config"])
    initial, peak, end = (float(config[key]) * scale for key in ("initial", "max", "end"))
    warmup = int(warmup_steps if warmup_steps is not None else round(warmup_fraction * total_steps))
    start = int(decay_start if decay_start is not None else round(total_steps * (1 - decay_fraction)))
    if not 0 <= warmup <= start <= total_steps:
        raise ValueError('WSD needs 0 <= warmup <= decay start <= total steps.')

    def lr(step):
        if step < warmup:
            return initial + (peak - initial) * step / max(warmup, 1)
        if step < start or start == total_steps:
            return peak
        return peak + (end - peak) * min(step - start, total_steps - start) / (total_steps - start)

    for group in optimizer.param_groups:
        group["lr"] = peak
        group["initial_lr"] = peak
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr(step) / peak)
    return scheduler, {"kind": "wsd", "initial": initial, "max": peak, "end": end, "warmup_steps": warmup,
                       "decay_start": start, "total_steps": total_steps, "scale": scale}


def event_index(step, count, seed):
    """Resume-independent shuffled order, identical for paired models."""
    epoch, offset = divmod(step, count)
    order = list(range(count))
    random.Random(seed + epoch).shuffle(order)
    return order[offset]


def rng_state():
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    torch.set_rng_state(state["cpu"].cpu())
    torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
