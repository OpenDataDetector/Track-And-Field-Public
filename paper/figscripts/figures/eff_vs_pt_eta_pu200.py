"""Track efficiency against pT and eta at a pileup of 200: MaskFormer (three encoders, WSD 60k) and Acorn.
Reads reports/acts-wp/pu200/min7/<set>/histograms.pkl."""
from figscripts.utils import common, diffeff

NAME = 'eff_vs_pt_eta_pu200'
W = common.PU200
SERIES = [
    {'label': 'edge-aware', 'dir': f'{W}/pu200_edgegeo_wsd_decay60k', 'fam': 'edgegeo',
     'pending': 'acts-wp pu200_edgegeo_wsd_decay60k'},
    {'label': 'box + RoPE', 'dir': f'{W}/pu200_flexgeo15eta30_wsd_decay60k', 'fam': 'box',
     'pending': 'acts-wp pu200_flexgeo15eta30_wsd_decay60k'},
    {'label': 'window 512 (published)', 'dir': f'{W}/pu200_window512_wsd_decay60k', 'fam': 'window',
     'pending': 'acts-wp pu200_window512_wsd_decay60k'},
    {'label': 'Acorn, CC 0.9', 'dir': f'{W}/acorn_cc0.9', 'fam': 'acorn', 'pending': 'acts-wp acorn_cc0.9'},
    {'label': 'Acorn, walkthrough', 'dir': f'{W}/acorn_fastwalk', 'fam': 'acorn_alt',
     'pending': 'acts-wp acorn_fastwalk'},
]


def caption(meta, missing):
    sel = (f"Selected particles have $\\pT > {meta.get('pt_min_gev', 1.0):g}$\\,GeV, "
           f"$|\\eta| < {meta.get('eta_max', 3.0):g}$ and at least {meta.get('min_measurements', 7)} measurements, "
           f"on {meta.get('num_events', 'the same')} events." if meta else '')
    text = (r'Track efficiency against \pT (left) and $\eta$ (right) at a pileup of 200, at very loose (top) and'
            r' tight (bottom) matching. MaskFormer with the edge-aware, box ($15\times30$, RoPE) and rank-window'
            r' (512 hits) encoders, trained with a warmup-stable-decay (WSD) learning-rate schedule on 60k events'
            r' (one training run each), and the'
            r' Acorn tracks from connected components at an edge-score cut of 0.9 and from the walkthrough'
            f' track builder. {sel} Bands show the binomial uncertainty.')
    if missing:
        text += ' Grey boxes mark sets not yet evaluated.'
    return text


if __name__ == '__main__':
    meta, missing = diffeff.draw(NAME, SERIES, caption, 'fig:eff_pu200')
    print(f'{NAME}: {len(SERIES) - len(missing)} sets plotted, {len(missing)} missing')
