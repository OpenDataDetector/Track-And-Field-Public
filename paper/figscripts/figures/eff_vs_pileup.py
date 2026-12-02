"""Inclusive pre-fit efficiency against pileup (0, 5, 10, 20, 50 from the pileup ladder; 200 from the WSD runs) at
very loose and tight matching. Seed 42 is the marker; the band spans the seeds where two exist.

Ladder: reports/acts-wp/ladder/<group>/min7/<arm>/summary.json (working-point re-score, all four levels) when it
holds the level, else reports/acts48/<group>/min7/<arm>/summary.json for very loose only; tight without the re-score
is a placeholder. In both roots the first group in LADDER that holds the arm is used (the latest re-inference). PU200: reports/acts-wp/pu200/min7/<set>/summary.json. Training recipe in the caption is
read from runs/pileup-ladder-v1/plans/<arm>.json."""
import json

import numpy as np
from matplotlib.lines import Line2D

from figscripts.utils import common, style

NAME = 'eff_vs_pileup'
LEVELS = (0, 5, 10, 20, 50)
SEEDS = (42, 43)
LADDER = {0: ['pileup-ladder-v1-pu0-pu5'], 5: ['pileup-ladder-v1-pu0-pu5'],
          10: ['pileup-ladder-v1-pu10-fused', 'pileup-ladder-v1-pu10-flexwide', 'pileup-ladder-v1-pu10'],
          20: ['pileup-ladder-v1-pu20-fused-final', 'pileup-ladder-v1-pu20-fused', 'pileup-ladder-v1-pu20'],
          50: ['pileup-ladder-v1-pu50']}
ARMS = (('window 512 (published)', 'window512', 'window', 'pu200_window512_wsd_decay60k'),
        ('window 512 + RoPE', 'window512rope', 'window_rope', None),
        (r'box $15\times30$ + RoPE', 'flexgeo15eta30', 'box', 'pu200_flexgeo15eta30_wsd_decay60k'),
        ('edge-aware', 'edgegeo', 'edgegeo', 'pu200_edgegeo_wsd_decay60k'))
PANELS = (('very loose', 'proto'), ('tight', 'proto@tight'))
PLANS = common.RUNS / 'runs/pileup-ladder-v1/plans'
WP, A48 = 'acts-wp/ladder', 'acts48'


def ladder_dir(root, pu, variant, seed):
    """First group in LADDER that holds the arm under root (acts48 or acts-wp/ladder)."""
    names = [f'pu{pu}_{variant}_s{seed}'] + ([f'{variant}_s{seed}'] if pu == 0 else [])
    for group in LADDER[pu]:
        for name in names:
            d = common.REPORTS / root / group / 'min7' / name
            if (d / 'summary.json').exists():
                return d, name
    return None, None


def ladder_result(pu, variant, seed, level):
    """Working-point re-score (acts-wp/ladder) when it holds the level; acts48 as the fallback for the default
    (very loose) level only. Returns (result or None, directory, name); directory None means no such run."""
    d, name = ladder_dir(WP, pu, variant, seed)
    if d is not None:
        r = common.inclusive(d, level)
        if r is not None:
            return r, d, name
    d48, name48 = ladder_dir(A48, pu, variant, seed)
    if d48 is not None and level == 'proto':
        return common.inclusive(d48, level), d48, name48
    return None, d or d48, name or name48


def main():
    plt = style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(style.PAGE, 2.6))
    prov = common.Provenance(NAME)
    xs = np.append(np.arange(len(LEVELS)), len(LEVELS) + 0.6)  # a gap before the PU200 point (different recipe)
    recipes, n_events, missing_ladder, two_seed = set(), set(), {}, set()
    max_err = 0.0
    handles = []
    for k, (label, variant, fam, pu200) in enumerate(ARMS):
        colour, marker = style.COLOURS[fam], style.MARKERS[fam]
        dx = (k - 1.5) * 0.06
        for ax, (tol, level) in zip(axes, PANELS, strict=True):
            val, lo, hi = (np.full(len(LEVELS), np.nan) for _ in range(3))
            for i, pu in enumerate(LEVELS):
                seeds = {}
                for seed in SEEDS:
                    r, d, name = ladder_result(pu, variant, seed, level)
                    if d is None:
                        continue
                    if r is None:
                        missing_ladder.setdefault(tol, set()).add(pu)
                        continue
                    seeds[seed] = r
                    prov.add(r['source'], series=label, pileup=pu, seed=seed, level=level,
                             accepted=r['accepted'], total=r['total'])
                    plan = PLANS / f'{name}.json'
                    if not plan.exists():
                        plan = PLANS / f'pu{pu}_{variant}_s{seed}.json'
                    if plan.exists():
                        p = json.loads(plan.read_text())
                        recipes.add((p.get('events'), p.get('steps')))
                    kw = common.eval_kwargs(d) or common.eval_kwargs(ladder_dir(A48, pu, variant, seed)[0] or d) or {}
                    if kw.get('num_events'):
                        n_events.add(kw['num_events'])
                if 42 in seeds:
                    val[i] = seeds[42]['eff']
                    max_err = max(max_err, seeds[42]['err'])
                    lo[i] = min(s['eff'] for s in seeds.values())
                    hi[i] = max(s['eff'] for s in seeds.values())
                    if len(seeds) > 1:
                        two_seed.add((label, pu))
            x = xs[:-1] + dx
            ax.plot(x, val, color=colour, marker=marker, ls='-', ms=4.5, lw=1.4, mec=colour, zorder=3)
            spread = hi > lo
            ax.vlines(x[spread], lo[spread], hi[spread], color=colour, lw=2.4, alpha=0.45, zorder=2)
            if pu200:
                r = common.inclusive(common.PU200 / pu200, level)
                if r is not None:
                    prov.add(r['source'], series=label, pileup=200, seed=42, level=level, accepted=r['accepted'],
                             total=r['total'])
                    max_err = max(max_err, r['err'])
                    ax.plot(xs[-1] + dx, r['eff'], color=colour, marker=marker, mfc='white', mec=colour, mew=1.2,
                            ls='none', ms=4.8, zorder=3)
        handles.append(Line2D([], [], color=colour, marker=marker, ls='-', ms=4.5, label=label))
    for ax, (tol, _) in zip(axes, PANELS, strict=True):
        ax.axvline(len(LEVELS) - 0.2, color='#9aa0aa', lw=0.8, ls=(0, (2, 2)), zorder=0)
        ax.set_ylabel(f'Efficiency, {tol} [%]')
        ax.set_xticks(xs, [str(p) for p in LEVELS] + ['200'])
        ax.set_xlim(-0.4, xs[-1] + 0.4)
        ax.set_xlabel('Pileup')
        ax.grid(axis='x', visible=False)
        style.percent_axis(ax)
        if missing_ladder.get(tol):
            levels = sorted(missing_ladder[tol])
            ax.text(0.02, 0.04, f'placeholder: {tol} efficiency at pileup {", ".join(map(str, levels))},\n'
                    'pending working-point evaluation of the ladder runs (acts-wp)', transform=ax.transAxes,
                    fontsize=6, color='#444444', bbox={'facecolor': '#eeeeee', 'edgecolor': 'none'})
    axes[0].set_ylim(0.6, 1.0)
    axes[1].set_ylim(0.0, 0.9)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.99), ncol=len(handles),
               columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(w_pad=1.5)
    common.FIG.mkdir(exist_ok=True)
    fig.savefig(common.FIG / f'{NAME}.pdf')
    prov.write()

    recipe = ''
    if len(recipes) == 1:
        events, steps = recipes.pop()
        recipe = f' trained on {events:,} events for {steps:,} steps'.replace(',', '{,}')
    evts = n_events.pop() if len(n_events) == 1 else None
    caption = (r'Track efficiency at very loose (left) and tight (right) matching against the pileup of the'
               f' training and test events{f", on {evts} events per pileup" if evts else ""}. Pileup 0 to 50: one'
               f' recipe{recipe}, filled markers for seed 42. The shaded bars span seeds 42 and 43 where both were'
               r' trained. Pileup 200 (open markers): the runs of Sec.~\ref{sec:pu200}, trained with a'
               r' warmup-stable-decay learning-rate schedule on 60k events; there is no window + RoPE run at this'
               r' pileup.'
               f' The binomial uncertainty of every point is below {100 * max_err:.1f} percentage points.')
    if missing_ladder:
        caption += ' Grey boxes mark levels not yet evaluated at that tolerance.'
    common.write_tex(NAME, caption, 'fig:eff_pileup', wide=True)
    print(f'{NAME}: two-seed points {sorted(two_seed)}; missing ladder levels {missing_ladder}; '
          f'recipe {recipe!r}; events {evts}')


if __name__ == '__main__':
    main()
