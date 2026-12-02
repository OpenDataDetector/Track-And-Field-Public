"""Which training runs (plan names) appear in which results table (shared by make_tables.py and
figscripts/ablation_axes.py), and readable names for the pareto-v1 run names (label, decoders)."""
import re

# PU20 neighbourhood x RoPE (Table tab:pu20): label, then the arms of the four cells
# (about 141 hits without / with RoPE, about 513 hits without / with RoPE); None is an empty cell.
PU20_ROWS = (
    ('Rank window', ('pu20_window140_dec8_s42', 'pu20_window140rope_dec8_s42',
                     'pu20_window512_dec8_s42', 'pu20_window512rope_dec8_s42')),
    ('Band in $\\phi$', ('pu20_band141norope_dec8_s42', 'pu20_band141rope_dec8_s42',
                         'pu20_band513norope_dec8_s42', 'pu20_band513rope_dec8_s42')),
    ('Box in $(\\phi,\\eta)$', (None, None, 'pu20_flexgeo15eta30norope_dec8_s42', 'pu20_flexgeo15eta30_dec8_s42')),
)

# PU50 frontier (Table tab:pu50): label, arm, decoder layers.
PU50_ROWS = (
    ('edge-aware', 'pu50_edgegeo_dec8_s42', 8),
    ('box $15\\times30$ + RoPE', 'pu50_flexgeo15eta30_dec8_s42', 8),
    ('box $21\\times42$ + RoPE', 'pu50_flexgeo21eta42_dec8_s42', 8),
    ('box $15\\times30$, no RoPE', 'pu50_flexgeo15eta30norope_dec8_s42', 8),
    ('window 512 + RoPE', 'pu50_window512rope_dec8_s42', 8),
    ('window 268 + RoPE', 'pu50_window268rope_dec8_s42', 8),
    ('window 512 (published)', 'pu50_window512_dec8_s42', 8),
    ('edge-aware', 'pu50_edgegeo_dec3_s42', 3),
    ('box $15\\times30$ + RoPE', 'pu50_flexgeo15eta30_dec3_s42', 3),
    ('window 512 + RoPE', 'pu50_window512rope_dec3_s42', 3),
    ('window 512 + RoPE, 6 enc.\\ layers', 'pu50_window512rope_enc6_dec3_s42', 3),
    ('window 512 (published)', 'pu50_window512_dec3_s42', 3),
)

# PU200 against Acorn (Table tab:pu200): label, directory under reports/acts-wp/pu200/min7.
PU200_ROWS = (
    ('MaskFormer, edgegeo (WSD, 60k events)', 'pu200_edgegeo_wsd_decay60k'),
    ('MaskFormer, box + RoPE (WSD, 60k events)', 'pu200_flexgeo15eta30_wsd_decay60k'),
    ('MaskFormer, window 512 (WSD, 60k events)', 'pu200_window512_wsd_decay60k'),
    ('Acorn, connected components, cut 0.9', 'acorn_cc0.9'),
    ('Acorn, connected components, cut 0.8', 'acorn_cc0.8'),
    ('Acorn, connected components, cut 0.7', 'acorn_cc0.7'),
    ('Acorn, walkthrough', 'acorn_fastwalk'),
    ('Truth, all hits', 'oracle_truth_all'),
    ('Truth, hits kept by our filter', 'oracle_truth_kept97'),
)

# Training plans shown in each results table: label -> (study, plan names).
TABLE_PLANS = {
    'tab:pu20': ('pareto-v1', tuple(arm for _, arms in PU20_ROWS for arm in arms if arm)),
    'tab:pu50': ('pareto-v1', tuple(arm for _, arm, _ in PU50_ROWS)),
    'tab:pu200': ('pu200-v1', tuple(name for _, name in PU200_ROWS if name.startswith('pu200_'))),
}


def decoders(arm):
    """Number of decoder layers of a run."""
    return int(re.search(r'dec(\d+)', arm)[1])


def label(arm):
    """Short readable name of a run: encoder neighbourhood, RoPE, encoder and decoder layers."""
    name = re.sub(r'^pu\d+_', '', arm).removesuffix('_s42')
    parts = []
    if name.startswith('edgegeo'):
        parts.append('edge-aware')
    elif m := re.match(r'flexgeo(\d+)eta(\d+)(norope)?', name):
        parts.append(f'box {m[1]}\u00d7{m[2]}' + (' no RoPE' if m[3] else ''))
    elif m := re.match(r'band(\d+)(norope|rope)?', name):
        parts.append(f'band {m[1]}' + (' + RoPE' if m[2] == 'rope' else ''))
    elif m := re.match(r'window(\d+)(rope)?', name):
        parts.append(f'window {m[1]}' + (' + RoPE' if m[2] else ''))
    if m := re.search(r'enc(\d+)', name):
        parts.append(f'{m[1]} enc.')
    parts.append(f'{decoders(arm)} dec.')
    return ', '.join(parts)
