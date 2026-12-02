"""Rotary position encoding on (phi, eta) as rotary_window implements it.

The frequencies are read from rotary_window.py (PHI_FREQUENCIES, ETA_FREQUENCIES, without importing torch). The
head width is twice the number of frequencies, which RotaryWindowEncoder and GeometricFlexEncoder require; it is
checked to divide the reference model width. Panels: (a) one rotated pair of a query and a key, (b) the frequency
of each pair of a head, (c) the mean of cos(f * delta) over the phi pairs and over the eta pairs, the part of q.k
that depends on the separation when every pair of q and k is the same unit vector.

  bash scripts/pilot_python.sh paper/plot.py rope_diagram [preview.png]   ->   fig/rope_diagram.{pdf,json}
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
    fig = plt.figure(figsize=(style.PAGE * 0.85, 2.5))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.15), wspace=0.35)

    # (a) one pair: q rotated by f*phi_i, k by f*phi_j; their dot product depends on f*(phi_j - phi_i).
    ax = fig.add_subplot(grid[0])
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), c='#c3c7cf', lw=0.8)
    a_q, a_k = -0.25, 1.35
    arrow = {'arrowstyle': '-|>', 'lw': 1.3, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 9}
    ax.annotate('', xy=(np.cos(a_q), np.sin(a_q)), xytext=(0, 0), arrowprops={**arrow, 'color': c_phi})
    ax.annotate('', xy=(np.cos(a_k), np.sin(a_k)), xytext=(0, 0), arrowprops={**arrow, 'color': c_eta})
    ax.text(1.12 * np.cos(a_q), 1.12 * np.sin(a_q) - 0.05, r'$R(f\phi_i)\,q$', fontsize=9, ha='left', va='top',
            color=c_phi)
    ax.text(1.05 * np.cos(a_k), 1.08 * np.sin(a_k), r'$R(f\phi_j)\,k$', color=c_eta, fontsize=9, ha='center',
            va='bottom')
    arc = np.linspace(a_q, a_k, 50)
    ax.plot(0.42 * np.cos(arc), 0.42 * np.sin(arc), c='#6b7280', lw=0.9)
    middle = (a_q + a_k) / 2
    ax.text(0.5 * np.cos(middle), 0.5 * np.sin(middle), r'$f\,(\phi_j-\phi_i)$', fontsize=9, ha='left',
            va='bottom')
    ax.set_aspect('equal')
    ax.set_xlim(-1.2, 2.1)
    ax.set_ylim(-1.25, 1.55)
    ax.axis('off')
    ax.set_title('(a)', fontsize=9, loc='left')

    # (b) the pair frequencies of one head.
    ax = fig.add_subplot(grid[1])
    ax.plot(np.arange(len(phi_f)), phi_f, marker='o', ms=4.5, lw=1.2, color=c_phi, label=r'$\phi$ pairs')
    ax.plot(np.arange(len(eta_f)), eta_f, marker='s', ms=4.5, lw=1.2, color=c_eta, label=r'$\eta$ pairs')
    ax.set_yscale('log')
    ax.set_xticks(np.arange(max(len(phi_f), len(eta_f))))
    ax.set_xlabel('Pair index within the angle')
    ax.set_ylabel('Frequency $f$')
    ax.legend(loc='upper left')
    ax.set_title('(b)', fontsize=9, loc='left')

    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / 'rope_diagram.pdf')
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1], dpi=200)
    (FIG / 'rope_diagram.json').write_text(json.dumps({
        'source': str(plans.COLLIDERML / 'rotary_window.py'), 'phi_frequencies': list(phi_f),
        'eta_frequencies': list(eta_f), 'head_dim': head_dim}, indent=1) + '\n')


if __name__ == '__main__':
    main()
