"""Rotary position encoding on (phi, eta) as rotary_window implements it.

The frequencies are read from rotary_window.py (PHI_FREQUENCIES, ETA_FREQUENCIES, without importing torch). The
head width is twice the number of frequencies, which RotaryWindowEncoder and GeometricFlexEncoder require; it is
checked to divide the reference model width. Panels: (a) one rotated pair of a query and a key, (b) the frequency
of each pair of a head, (c) the mean of cos(f * delta) over the phi pairs and over the eta pairs, the part of q.k
that depends on the separation when every pair of q and k is the same unit vector.

  PAPER_OUTPUT=<out> python paper/plot.py rope_diagram [preview.png]   ->   <out>/fig/rope_diagram.{pdf,json}
"""

import json
import sys

import numpy as np

from figscripts.utils import (
    plans,  # noqa: E402
    style,  # noqa: E402
)
from figscripts.utils.paper_paths import PAPER

FIG = PAPER / 'fig'


def main():
    plt = style.setup()
    phi_f, eta_f = plans.rotary_frequencies()
    pairs = len(phi_f) + len(eta_f)
    head_dim = 2 * pairs  # RotaryWindowEncoder requires head_dim == 2 * (number of frequencies)
    if plans.reference_model()['dim'] % head_dim:
        raise ValueError('Head width does not match the rotary frequencies.')
    c_phi, c_eta = '#4c566a', '#c27c5a'
    c_q, c_k, c_ref = '#2f6f8f', '#b5532f', '#9aa0aa'
    fig = plt.figure(figsize=(style.PAGE, 2.7))
    grid = fig.add_gridspec(
        2, 3, width_ratios=(1.0, 0.95, 1.2), wspace=0.55, hspace=0.18, left=0.01, right=0.99, top=0.9, bottom=0.17
    )

    # (a) one pair: q and k start along the same direction (dashed); q is rotated by f*phi_i and k by f*phi_j, so the
    # angle between them, and their dot product, depend on f*(phi_j - phi_i) only.
    ax = fig.add_subplot(grid[:, 0])
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), c='#d5d8de', lw=0.8)
    a_q, a_k = 0.5, 1.75
    ax.plot([0, 1], [0, 0], c=c_ref, lw=0.9, ls=(0, (3, 2)))
    ax.text(1.06, 0.0, r'$q,\,k$', fontsize=8, ha='left', va='center', color=c_ref)
    arrow = {'arrowstyle': '-|>', 'lw': 1.4, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 9}
    ax.annotate('', xy=(np.cos(a_q), np.sin(a_q)), xytext=(0, 0), arrowprops={**arrow, 'color': c_q})
    ax.annotate('', xy=(np.cos(a_k), np.sin(a_k)), xytext=(0, 0), arrowprops={**arrow, 'color': c_k})
    ax.text(
        1.06 * np.cos(a_q), 1.06 * np.sin(a_q) + 0.04, r'$R(f\phi_i)\,q$', fontsize=9, ha='left', va='bottom', color=c_q
    )
    ax.text(1.05 * np.cos(a_k), 1.08 * np.sin(a_k), r'$R(f\phi_j)\,k$', color=c_k, fontsize=9, ha='center', va='bottom')
    arc = np.linspace(a_q, a_k, 50)
    ax.plot(0.55 * np.cos(arc), 0.55 * np.sin(arc), c='#222222', lw=1.1)
    middle = (a_q + a_k) / 2
    ax.annotate(
        r'$f\,(\phi_j-\phi_i)$',
        xy=(0.55 * np.cos(middle), 0.55 * np.sin(middle)),
        xytext=(0.0, -1.3),
        fontsize=9,
        ha='center',
        va='top',
        arrowprops={'arrowstyle': '-', 'lw': 0.6, 'color': '#222222', 'shrinkB': 1},
    )
    ax.set_aspect('equal')
    ax.set_xlim(-1.15, 1.95)
    ax.set_ylim(-1.7, 1.45)
    ax.axis('off')
    ax.set_title('(a) One rotated pair', fontsize=9, loc='left', x=0.04)

    # (b) the pair frequencies of one head.
    ax = fig.add_subplot(grid[:, 1])
    ax.plot(np.arange(len(phi_f)), phi_f, marker='o', ms=4, lw=1.2, color=c_phi, label=r'$\phi$')
    ax.plot(np.arange(len(eta_f)), eta_f, marker='s', ms=4, lw=1.2, color=c_eta, label=r'$\eta$')
    ax.set_yscale('log')
    ax.set_xticks(np.arange(max(len(phi_f), len(eta_f))))
    ax.set_xlabel('Pair')
    ax.set_ylabel('Frequency $f$')
    ax.legend(loc='upper left')
    ax.set_title('(b) Frequencies of a head', fontsize=9, loc='left')

    # (c) the mean of cos(f * delta) over the pairs of each angle: the part of q.k that depends on the separation of
    # two hits when every pair of q and k is the same unit vector.
    delta = np.logspace(-4, np.log10(np.pi), 6000)
    rows = ((phi_f, c_phi, r'$\Delta\phi$'), (eta_f, c_eta, r'$\Delta\eta$'))
    for row, (freqs, colour, label) in enumerate(rows):
        ax = fig.add_subplot(grid[row, 2])
        ax.plot(delta, np.cos(np.outer(delta, np.asarray(freqs, dtype=float))).mean(axis=1), color=colour, lw=0.8)
        ax.axhline(0, c='#c3c7cf', lw=0.6, zorder=0)
        ax.set_xscale('log')
        ax.set_xlim(1e-4, np.pi)
        ax.set_ylim(-0.75, 1.1)
        ax.set_yticks([-0.5, 0, 0.5, 1])
        ax.text(0.97, 0.9, label, transform=ax.transAxes, ha='right', va='top', fontsize=9, color=colour)
        if row == 0:
            ax.set_title(r'(c) Mean of $\cos(f\,\Delta)$ over the pairs', fontsize=9, loc='left')
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r'Separation $\Delta$ of two hits')

    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / 'rope_diagram.pdf')
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1], dpi=200)
    (FIG / 'rope_diagram.json').write_text(
        json.dumps(
            {
                'source': str(plans.COLLIDERML / 'rotary_window.py'),
                'phi_frequencies': list(phi_f),
                'eta_frequencies': list(eta_f),
                'head_dim': head_dim,
            },
            indent=1,
        )
        + '\n'
    )


if __name__ == '__main__':
    main()
