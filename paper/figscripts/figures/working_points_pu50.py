"""Inclusive pre-fit efficiency at the four matching tolerances for the main PU50 arms, as grouped bars.
Reads reports/pareto-v1/batch*/acts/min7/<arm>/summary.json (the numbers of Table pu50_frontier)."""
import numpy as np

from figscripts.utils import common, pu50_arms, style

NAME = 'working_points_pu50'


def main():
    plt = style.setup()
    series, dec = pu50_arms.arms()
    fig, ax = plt.subplots(figsize=(style.PAGE, 2.5))
    prov = common.Provenance(NAME)
    tols = list(common.LEVELS)
    handles, missing = [], []
    for s in series:
        colour, marker = style.COLOURS[s['fam']], style.MARKERS[s['fam']]
        vals = []
        for tol in tols:
            r = common.inclusive(s['dir'], common.LEVELS[tol])
            vals.append(np.nan if r is None else r['eff'])
            if r is not None:
                prov.add(r['source'], series=s['label'], arm=s['arm'], level=common.LEVELS[tol],
                         accepted=r['accepted'], total=r['total'])
        if all(np.isnan(vals)):
            missing.append(s)
        face = 'white' if s['hollow'] else colour
        ls = (0, (3, 2)) if s['hollow'] else '-'
        line, = ax.plot(np.arange(len(tols)), vals, color=colour, marker=marker, mfc=face, mec=colour, mew=1.2,
                        ls=ls, lw=1.4, ms=5, label=s['label'])
        handles.append(line)
    ax.set_xticks(np.arange(len(tols)), tols)
    ax.set_xlim(-0.25, len(tols) - 0.75)
    ax.set_xlabel('Matching tolerance')
    ax.set_ylabel('Efficiency [%]')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='x', visible=False)
    style.percent_axis(ax)
    if missing:
        ax.text(0.98, 0.97, '\n'.join(f"placeholder: {s['label']}, pending {s['pending']}" for s in missing),
                transform=ax.transAxes, ha='right', va='top', fontsize=6, color='#444444',
                bbox={'facecolor': '#eeeeee', 'edgecolor': 'none'})
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5), handlelength=2.4)
    fig.tight_layout()
    common.FIG.mkdir(exist_ok=True)
    fig.savefig(common.FIG / f'{NAME}.pdf')
    prov.write()

    kw = common.eval_kwargs(series[0]['dir']) or {}
    caption = (r'Track efficiency at a pileup of 50 at the four matching tolerances, for the edge-aware, box and'
               r' rank-window encoders with eight decoder layers. Dashed line and open markers: box without RoPE.')
    if dec != 8:
        caption += f' The published window configuration is shown with {dec} decoder layers.'
    caption += ' One training run each'
    caption += f", on {kw['num_events']} events." if kw.get('num_events') else '.'
    caption += ' The binomial uncertainty is smaller than the markers.'
    if missing:
        caption += ' Grey boxes mark arms not yet evaluated.'
    common.write_tex(NAME, caption, 'fig:wp_pu50', wide=False)
    print(f'{NAME}: {len(series) - len(missing)} arms plotted, published window dec{dec}')


if __name__ == '__main__':
    main()
