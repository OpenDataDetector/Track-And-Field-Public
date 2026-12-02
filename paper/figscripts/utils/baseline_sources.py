"""Where each model of the baselines table is configured: plan JSONs, configs and checkpoints."""
import os
from pathlib import Path

from figscripts.utils.plans import REPO, RUNS

# MaskFormer variants at a pileup of 50 (pareto-v1, eight decoder layers, seed 42).
MASKFORMER = {
    'window': ('pareto-v1', 'pu50_window512_dec8_s42'),
    'window_rope': ('pareto-v1', 'pu50_window512rope_dec8_s42'),
    'box': ('pareto-v1', 'pu50_flexgeo15eta30_dec8_s42'),
    'edgegeo': ('pareto-v1', 'pu50_edgegeo_dec8_s42'),
}
# Object condensation head on the edgegeo encoder: plan and the branch that holds object_condensation.py.
OC = ('oc-v1', 'pu50_edgegeo_gnt_rep400_q0p1_cow1_noi0p1_5k_s42')
OC_BRANCH = 'worktree-agent-a1cbf094f9a4d8afd'
OC_WORKTREE = REPO.parents[0] / 'agent-a1cbf094f9a4d8afd' if REPO.parent.name == 'worktrees' else \
    REPO / '.claude/worktrees/agent-a1cbf094f9a4d8afd'

# Acorn (GNN4ITk): checkpoint provenance (resolved training hyperparameters), stage configs, PU200 runs.
ACORN_PROVENANCE = RUNS / 'reports/sprint-low-pileup-2026-09-13/results/acorn-provenance.json'
ACORN_CONFIGS = REPO / 'baselines/acorn/configs'
ACORN_RUNS = RUNS / 'runs/acorn-pu200-validation128'
ACORN_SWEEP = ('predictions-cut0.9', 'predictions-cut0.8', 'predictions-cut0.7')
ACORN_WALK = 'predictions-fastwalk'
# The PU200 cache whose training graphs are Acorn's graph_construction trainset.
PU200_SOURCE = Path(os.path.expandvars('$DATA_ROOT/prepared/pu200-full-v1/source.json'))

# HEPTv2: resolved upstream config and checkpoint of the completed smoke (same model_kwargs as the PU50 run),
# the converted PU50 training manifest and the PU50 training command record.
HEPTV2_SMOKE = RUNS / 'runs/heptv2-v1/smoke-3/train/logs/10_01-14_20_42.8661_trans_hept_42_colliderml'
HEPTV2_CONFIG = HEPTV2_SMOKE / 'resolved_config.yaml'
HEPTV2_CHECKPOINT = HEPTV2_SMOKE / 'best_checkpoint.pt'
HEPTV2_TRAIN_MANIFEST = Path(os.path.expandvars('$DATA_ROOT/heptv2/pu50-fresh-v1/train/'
                             'manifest_00000_10000.json'))
HEPTV2_CHAIN_LOG = RUNS / 'runs/heptv2-v1/pu50.chain.log'
HEPTV2_OVERRIDES = REPO / 'baselines/heptv2/configs/colliderml.yaml'
