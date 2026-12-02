"""Switchable changes to the published (pinned) MaskFormer, for one-at-a-time ablations.

Each option reproduces one change from later hepattn work (upstream after the pinned commit 7cfdeeb, and the
2606.17631 dynamic-query paper); with no options the model is exactly the published one. Options are applied
after `paper_model.build_model` / `configure_repair`, so every weight that both models share is initialised
identically. Plan key: `"maskformer": {...}`.

  bidirectional_ca: false   no hit-side update in the decoder layers (upstream config key `bidirectional_ca`,
                            present at the pin; used by the 2606.17631 models). Removes kv_ca and kv_dense.
  loss_weights: {name: w}   overrides a task loss AND its matching cost (e.g. {"mask_focal": 25.0}, the
                            2606.17631 Pix1.0 value; the pin uses 50).
"""
KNOWN = {'bidirectional_ca', 'loss_weights'}


def apply(model, options):
    """Apply `options` in place; returns a short description of what changed (for the run config)."""
    options = options or {}
    unknown = set(options) - KNOWN
    if unknown:
        raise ValueError(f'Unknown maskformer options: {sorted(unknown)}')
    changed = []
    if options.get('bidirectional_ca', True) is False:
        for layer in model.decoder.decoder_layers:
            if layer.bidirectional_ca:
                layer.bidirectional_ca = False
                del layer.kv_ca, layer.kv_dense
        changed.append('decoder layers without bidirectional cross-attention')
    for name, weight in (options.get('loss_weights') or {}).items():
        tasks = [task for task in model.tasks if name in getattr(task, 'losses', {})]
        if not tasks:
            raise ValueError(f'No task has a loss named {name}.')
        for task in tasks:
            task.losses[name] = float(weight)
            if name in getattr(task, 'costs', {}):
                task.costs[name] = float(weight)
        changed.append(f'{name} loss and cost weight {float(weight):g}')
    return changed
