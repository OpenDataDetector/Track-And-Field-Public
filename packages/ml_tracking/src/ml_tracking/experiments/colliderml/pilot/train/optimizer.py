"""Lion parameter groups for the plan key `optimizer`.

    "optimizer": {"weight_decay": 1.0, "decay": "blocks"}

Lion's step multiplies every decayed parameter by (1 - lr * weight_decay). With `decay` "all" (and without the key:
weight decay 1e-5, the recipe of train.fresh) every parameter is decayed. With "blocks" (every released tracker) only
the 2-D weights of the encoder and decoder dense and attention blocks are decayed; biases, norm gains, the values
and edge-bias projections of the EdgeGeo attention, the edge MLP, the geometry projections, the initial queries, the
input nets and the task heads are not. With "matrices" (the PU0 Refiner runs) every trainable parameter with two or
more dimensions is decayed. The groups are [decayed, others] in model.named_parameters() order, which is the order of
the optimizer state saved in the released checkpoints. Frozen parameters (requires_grad False: the frozen tracker of
a Refiner run) are in no group. `kind` may only be "lion" (the optimizer of every released run).
"""

import re

# First match wins: the EdgeGeo attention's values / edge-bias projections are matched before the attention block.
BLOCK_PATTERNS = (
    ('enc_dense', re.compile(r'^encoder\.(?:encoder\.)?layers\.\d+(\.layer)?\.dense\.fn\.')),
    ('enc_values', re.compile(r'^encoder\.(?:encoder\.)?layers\.\d+\.attn\.fn\.(values|bias)\.')),
    ('enc_attn', re.compile(r'^encoder\.(?:encoder\.)?layers\.\d+(\.layer)?\.attn\.fn\.')),
    ('dec_dense', re.compile(r'^decoder\.decoder_layers\.\d+\.(q|kv)_dense\.fn\.')),
    ('dec_attn', re.compile(r'^decoder\.decoder_layers\.\d+\.(q_ca|q_sa|kv_ca)\.fn\.')),
)
DECAYED_BLOCKS = frozenset({'enc_dense', 'enc_attn', 'dec_dense', 'dec_attn'})
DEFAULT_WEIGHT_DECAY = 1e-5
OPTIMIZER_KEYS = frozenset({'weight_decay', 'decay', 'kind'})
DECAY_SCOPES = ('all', 'blocks', 'matrices')


def block_of(name):
    """Block of a parameter name (relative to the network), or None."""
    return next((block for block, pattern in BLOCK_PATTERNS if pattern.search(name)), None)


def parameter_groups(model, options):
    """Lion parameter groups of `model` for the plan's `optimizer` value (None: one group, weight decay 1e-5)."""
    options = options or {}
    unknown = set(options) - OPTIMIZER_KEYS
    if unknown:
        raise ValueError(f'Unknown optimizer keys {sorted(unknown)}.')
    if options.get('kind', 'lion') != 'lion':
        raise ValueError(f"optimizer.kind must be 'lion', got {options['kind']!r}.")
    decay = float(options.get('weight_decay', DEFAULT_WEIGHT_DECAY))
    scope = options.get('decay', 'all')
    if scope == 'all':
        return [{'params': [p for p in model.parameters() if p.requires_grad], 'weight_decay': decay}]
    if scope not in DECAY_SCOPES:
        raise ValueError(f'optimizer.decay must be one of {DECAY_SCOPES}, got {scope!r}.')
    decayed, others = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            take = parameter.ndim >= 2 and (scope == 'matrices' or block_of(name) in DECAYED_BLOCKS)
            (decayed if take else others).append(parameter)
    return [{'params': decayed, 'weight_decay': decay}, {'params': others, 'weight_decay': 0.0}]
