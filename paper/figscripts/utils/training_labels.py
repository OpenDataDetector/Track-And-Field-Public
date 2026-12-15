"""Training labels for the audited PU200 checkpoints in the current figures.

Current identities: results/pattern-recognition/artifacts.json.
Historical labels retain their original study metadata.
"""

from figscripts.utils.model_names import CKF_TRACKS, DEFAULT_MASKFORMER, GNN, WINDOW_2048, display
from figscripts.utils.paper_requirements import load_requirements


def _compact_count(value):
    if value >= 1_000_000:
        return f'{value / 1_000_000:.1f}M'
    if value >= 1_000:
        return f'{value / 1_000:g}k'
    return str(value)


def format_training_label(name, steps, events):
    return f'{display_label(name)}\n{_compact_count(steps)} updates; {_compact_count(events)} train events'


def display_label(label):
    name, sep, detail = label.partition('\n')
    names = {'MaskFormer': DEFAULT_MASKFORMER, 'GNN hidden128': GNN, 'Published tracks': CKF_TRACKS}
    label = display(names.get(name, name)) + sep + detail
    label = label.replace('GNN, new cuts', 'GNN').replace('GNN new cuts', 'GNN').replace('new-cut GNN', 'GNN')
    return label.replace(' steps; ', ' updates; ')  # the paper counts optimiser updates


_CHECKPOINTS = [
    (GNN, 2424000, 80000, ('GNN hidden128, step 2,424,000',)),
    (GNN, 1616000, 80000, ('GNN hidden128, step 1,616,000',)),
    (
        'GNN, MeanRMS4',
        1840000,
        80000,
        (
            'GNN, MeanRMS4 (80k)',
            'GNN MeanRMS4, step 1,840,000',
            'Fixed RMS=4 map, original cuts\nGNN: 80k training events',
        ),
    ),
    (
        'GNN, new cuts',
        2768000,
        8000,
        ('GNN, new cuts (8k)', 'GNN new cuts, step 2,768,000', 'Flexible RMS, new cuts\nGNN: 8k training events'),
    ),
    ('MaskFormer', 27000, 80000, ('MaskFormer (step 27000)', 'MaskFormer, step 27,000')),
    ('MaskFormer', 57500, 80000, ('MaskFormer, step 57,500',)),
    ('MaskFormer', 69000, 80000, ('MaskFormer, step 69,000',)),
    (
        WINDOW_2048,
        84000,
        80000,
        (
            'MaskFormer, step 84,000',
            'MaskFormer\n84k steps; 80k train events',
            'Default MaskFormer\n84k steps; 80k train events',
        ),
    ),
    ('EdgeGeo', 35000, 80000, ('EdgeGeo, step 35,000',)),
    ('EdgeGeo', 69000, 80000, ('EdgeGeo, step 69,000',)),
    ('EdgeGeo', 84000, 80000, ('EdgeGeo, step 84,000',)),
    ('EdgeGeo', 15000, 10000, ('EdgeGeo, step 15,000',)),
    ('FlexGeo', 15000, 10000, ('FlexGeo, step 15,000',)),
    ('FlexGeo', 69250, 80000, ('FlexGeo, step 69,250',)),
    ('FlexGeo', 69000, 80000, ('FlexGeo, step 69,000',)),
    ('FlexGeo', 84000, 80000, ('FlexGeo, step 84,000',)),
    ('FlexGeo, edge-aware filter', 84000, 80000, ('FlexGeo with edge-aware filter, step 84,000',)),
]


def training_label(label):
    if label == 'Published tracks':
        return CKF_TRACKS
    for name, steps, events, aliases in _CHECKPOINTS:
        formatted = format_training_label(name, steps, events)
        if label in aliases or display_label(label) == formatted:
            return formatted
    raise ValueError(f'No audited training metadata for label: {label!r}')


MODELS = tuple((m['source_label'], m['label'], m['family'], m['tag']) for m in load_requirements()['models'])
