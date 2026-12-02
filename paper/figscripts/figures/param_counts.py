"""Trainable parameter counts of every model in the baselines table, written to tables/param_counts.json.

MaskFormer variants: built on CPU from their plan exactly as pilot.train.lightning_fresh.build_tracker does (no
weights loaded, no GPU). Hit filters: paper_model.build_filter with the encoder recorded in the plan's filter
calibration. Object condensation: the edgegeo input net + encoder (as built for its plan) plus gnn_tracking's MLP
heads from the OC branch's vendored copy, sized as object_condensation.ObjectCondensationModel builds them.
Acorn and HEPTv2: summed over the tensors of their trained checkpoints.

  bash scripts/pilot_python.sh paper/plot.py param_counts
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
from ml_tracking.experiments.colliderml.paper_model import build_filter  # noqa: E402
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker  # noqa: E402

from figscripts.utils import plans  # noqa: E402
from figscripts.utils.baseline_sources import (  # noqa: E402
    ACORN_PROVENANCE,
    HEPTV2_CHECKPOINT,
    MASKFORMER,
    OC,
    OC_WORKTREE,
)
from figscripts.utils.paper_paths import PAPER

OUT = PAPER / 'tables' / 'param_counts.json'
HEPTV2_FROZEN = ('e2lsh', 'regions', 'gauss_B')


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def tracker_config(p):
    """The config lightning_fresh.main builds from a plan before build_tracker (model keys only)."""
    ref = plans.reference_model()
    return {**p, 'cache_config': plans.cache_config(p['cache']), 'dim': int(ref['dim']),
            'encoder_layers': int(p.get('encoder_layers', ref['encoder']['init_args']['num_layers'])),
            'decoder_layers': int(p.get('decoder_layers', ref['decoder']['num_decoder_layers']))}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def state_count(state):
    return sum(v.numel() for v in state.values() if torch.is_tensor(v) and v.is_floating_point())


def main():
    torch.set_num_threads(4)
    out = {}
    filters = {}
    for key, (study, name) in MASKFORMER.items():
        p = plans.plan(study, name)
        model = build_tracker(tracker_config(p))
        calib = plans.calibration(p['calibration'])
        encoder = calib.get('training_config', {}).get('encoder', 'window')
        if encoder not in filters:
            filters[encoder] = count(build_filter(window_size=calib['window_size'], encoder=encoder))
        out[key] = {'total': count(model), 'input_net': count(model.input_nets), 'encoder': count(model.encoder),
                    'decoder': count(model.decoder), 'tasks': count(model.tasks), 'filter': filters[encoder],
                    'filter_encoder': encoder, 'plan': p['_path']}
        print(key, out[key]['total'], flush=True)

    # Object condensation: shared input net + encoder, gnn_tracking heads.
    study, name = OC
    p = plans.plan(study, name)
    model = build_tracker(tracker_config(p))
    spec = importlib.util.spec_from_file_location(
        'gnt_mlp', OC_WORKTREE / 'packages/ml_tracking/src/ml_tracking/third_party/gnn_tracking/src/gnn_tracking/models/mlp.py')
    mlp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mlp)
    head = p['head']
    dim = int(plans.reference_model()['dim'])
    beta = mlp.MLP(dim, 1, head.get('hidden_dim'), L=3)
    cluster = mlp.MLP(dim, int(head['h_outdim']), head.get('hidden_dim'), L=3)
    heads = count(beta) + count(cluster) + 1  # + the learned latent normalisation
    calib = plans.calibration(p['calibration'])
    encoder = calib.get('training_config', {}).get('encoder', 'window')
    out['oc'] = {'total': count(model.input_nets) + count(model.encoder) + heads, 'input_net': count(model.input_nets),
                 'encoder': count(model.encoder), 'heads': heads,
                 'filter': filters.get(encoder) or count(build_filter(window_size=calib['window_size'], encoder=encoder)),
                 'filter_encoder': encoder, 'plan': p['_path'], 'heads_source': spec.origin}
    print('oc', out['oc']['total'], flush=True)

    provenance = json.loads(Path(ACORN_PROVENANCE).read_text())
    checkpoint = provenance['checkpoint']
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
    out['acorn'] = {'total': state_count(state), 'checkpoint': checkpoint, 'checkpoint_sha256': sha256(checkpoint)}
    print('acorn', out['acorn']['total'], flush=True)

    state = torch.load(HEPTV2_CHECKPOINT, map_location='cpu', weights_only=False)
    weights = state['model_state_dict']
    # Upstream buffers and frozen tensors (heptv2/model: the LSH projections e2lsh / e2lsh_new are buffers,
    # `regions` has requires_grad=False, pos_emb gauss_B is a buffer).
    frozen = {k for k in weights if any(tag in k for tag in HEPTV2_FROZEN)}
    out['heptv2'] = {'total': state_count({k: v for k, v in weights.items() if k not in frozen}),
                     'frozen_tensors': state_count({k: weights[k] for k in frozen}),
                     'checkpoint': str(HEPTV2_CHECKPOINT), 'checkpoint_sha256': sha256(HEPTV2_CHECKPOINT)}
    print('heptv2', out['heptv2']['total'], flush=True)
    OUT.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
