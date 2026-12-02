"""The main PU50 frontier arms shared by eff_vs_pt_eta_pu50.py and working_points_pu50.py. The published window
uses eight decoder layers when that run has been scored, otherwise the three-layer run."""
from figscripts.utils import common

PUBLISHED_DEC8, PUBLISHED_DEC3 = 'pu50_window512_dec8_s42', 'pu50_window512_dec3_s42'


def arms():
    published = PUBLISHED_DEC8 if common.pareto_dir(PUBLISHED_DEC8) else PUBLISHED_DEC3
    dec = 8 if published == PUBLISHED_DEC8 else 3
    rows = [
        ('edge-aware', 'pu50_edgegeo_dec8_s42', 'edgegeo', False),
        (r'box $15\times30$ + RoPE', 'pu50_flexgeo15eta30_dec8_s42', 'box', False),
        ('window 512 + RoPE', 'pu50_window512rope_dec8_s42', 'window_rope', False),
        (f'window 512 (published{"" if dec == 8 else ", 3 dec. layers"})', published, 'window', False),
        (r'box $15\times30$, no RoPE', 'pu50_flexgeo15eta30norope_dec8_s42', 'box', True),
    ]
    out = [{'label': label, 'arm': arm, 'dir': common.pareto_dir(arm) or str(common.REPORTS / 'pareto-v1/not-scored' / arm), 'fam': fam,
            'hollow': hollow, 'pending': f'pareto-v1 {arm}'} for label, arm, fam, hollow in rows]
    return out, dec
