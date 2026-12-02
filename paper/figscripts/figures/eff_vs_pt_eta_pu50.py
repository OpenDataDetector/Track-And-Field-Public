"""Track efficiency against pT and eta at a pileup of 50 for the main frontier arms (eight decoder layers).
Reads reports/pareto-v1/batch*/acts/min7/<arm>/histograms.pkl."""
from figscripts.utils import diffeff, pu50_arms

NAME = 'eff_vs_pt_eta_pu50'


def caption_for(dec):
    def caption(meta, missing):
        sel = (f"Selected particles have $\\pT > {meta.get('pt_min_gev', 1.0):g}$\\,GeV, "
               f"$|\\eta| < {meta.get('eta_max', 3.0):g}$ and at least {meta.get('min_measurements', 7)} "
               f"measurements, on {meta.get('num_events', 'the same')} events." if meta else '')
        text = (r'Track efficiency against \pT (left) and $\eta$ (right) at a pileup of 50, at very loose (top)'
                r' and tight (bottom) matching, for the edge-aware, box and rank-window encoders with eight decoder'
                r' layers.')
        if dec != 8:
            text += f' The published window configuration is shown with {dec} decoder layers.'
        text += f' One training run each. {sel} Bands show the binomial uncertainty.'
        if missing:
            text += ' Grey boxes mark arms not yet evaluated.'
        return text
    return caption


if __name__ == '__main__':
    series, dec = pu50_arms.arms()
    series = [s for s in series if not s['hollow']]  # the box without RoPE is in working_points_pu50
    meta, missing = diffeff.draw(NAME, series, caption_for(dec), 'fig:eff_pu50')
    print(f'{NAME}: {len(series) - len(missing)} arms plotted, {len(missing)} missing; published window dec{dec}')
