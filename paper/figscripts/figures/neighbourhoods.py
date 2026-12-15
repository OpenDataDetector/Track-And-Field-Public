"""The four encoder neighbourhoods of one query hit in a real PU20 validation event, in the (phi, eta) plane.

Event: the first validation event of the PU20 filtered cache (the model's own input: hits kept by the hit filter
and the module-map edges). Query: the middle hit (in r) of the first selected particle with the median number of
hits. Each neighbourhood is evaluated with the model code:

  rank window   hits sorted by phi (the MaskFormer input_sort_field), the pinned flash window of (size // 2,
                size // 2) ranks around the query on the wrapped sequence (hepattn Encoder, window_wrap);
  band, box     geometric_flex.geometric_block_mask's element rule (mask_mod) on the geometric_order sequence,
                with the plan's dphi / deta;
  graph         graph_attention.khop_edges (attention_edges for one hop) of the cached module-map edges.

  PAPER_OUTPUT=<out> python paper/plot.py neighbourhoods   ->   <out>/fig/neighbourhoods.{pdf,json}
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from ml_tracking.experiments.colliderml.geometric_flex import (  # noqa: E402
    PAD_ETA,
    geometric_block_mask,
    geometric_order,
    padded_length,
)
from ml_tracking.experiments.colliderml.graph_attention import khop_edges  # noqa: E402

from figscripts.utils import (
    plans,  # noqa: E402
    style,  # noqa: E402
)
from figscripts.utils.paper_paths import PAPER

FIG = PAPER / 'fig'
ETA_VIEW = 0.8  # half height of the drawn eta range around the query
PLANS = {
    'window': ('pareto-v1', 'pu20_window512rope_dec8_s42'),
    'band': ('pareto-v1', 'pu20_band513rope_dec8_s42'),
    'box': ('pareto-v1', 'pu20_flexgeo15eta30_dec8_s42'),
    'graph': ('pileup-ladder-v1', 'pu20_edgegeo_s42'),
}


def flex_neighbours(phi, eta, query, flex):
    """Keys allowed for `query` by the geometric flex mask (sorted, padded exactly as GeometricFlexEncoder)."""
    order = geometric_order(phi, eta, int(flex['bands']))
    hits = phi.shape[0]
    pad = padded_length(hits) - hits
    phi_s = torch.cat([phi[order], phi.new_zeros(pad)]).contiguous()
    eta_s = torch.cat([eta[order], eta.new_full((pad,), PAD_ETA)]).contiguous()
    mask = geometric_block_mask(phi_s, eta_s, float(flex['dphi']), float(flex['deta']))
    position = int((order == query).nonzero())
    keys = torch.arange(hits + pad)
    allowed = mask.mask_mod(torch.zeros(()), torch.zeros(()), torch.tensor(position), keys)[:hits]
    return order[allowed]


def window_neighbours(phi, query, size):
    """Keys of the pinned flash sliding window (size // 2 on each side) on the phi-sorted, wrapped sequence."""
    order = torch.argsort(phi)
    rank = int((order == query).nonzero())
    offsets = torch.arange(-(size // 2), size // 2 + 1)
    return order[(rank + offsets) % phi.shape[0]]


def graph_neighbours(edges, hits, query, hops):
    edges = khop_edges(edges, hits, hops=hops)
    return edges[1][edges[0] == query]


def main():
    plt = style.setup()
    # printed at \textwidth: text at 7.5 to 8 pt
    plt.rcParams.update({'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 8})
    described = {key: plans.plan(*value) for key, value in PLANS.items()}
    index = json.loads(Path(described['box']['cache']).read_text())
    entry = index['splits']['validation'][0]
    inputs, targets = torch.load(entry['path'], map_location='cpu', weights_only=True)
    r, phi, z = (inputs[f'sihit_{f}'][0].float() for f in ('r', 'phi', 'z'))
    eta = torch.asinh(z / r.clamp_min(1e-8))  # as geometric_flex and rotary_window compute it
    hits = phi.shape[0]

    indptr, indices = targets['particle_sihit_indptr'], targets['particle_sihit_indices']
    valid = targets['particle_valid'][0]
    lengths = indptr[1:] - indptr[:-1]
    slots = torch.nonzero(valid).flatten()
    median = int(lengths[slots].median())  # torch median: the lower of the two middle values
    particle = int(slots[lengths[slots] == median][0])
    track = indices[indptr[particle] : indptr[particle + 1]]
    track = track[torch.argsort(r[track])]
    query = int(track[len(track) // 2])

    repair = {key: p['repair'] for key, p in described.items()}
    hoods = {
        'window': window_neighbours(phi, query, int(described['window']['encoder_mask']['size'])),
        'band': flex_neighbours(phi, eta, query, repair['band']['geometric_flex']),
        'box': flex_neighbours(phi, eta, query, repair['box']['geometric_flex']),
        'graph': graph_neighbours(
            inputs['graph_edge_index'], hits, query, int(described['graph']['encoder_mask']['hops'])
        ),
    }
    d = {key: plans.describe(p) for key, p in described.items()}
    titles = {
        'window': f"(a) rank window $k={d['window']['size']['keys']}$",
        'band': f"(b) band $|\\Delta\\phi|<{plans.number(d['band']['size']['dphi'])}$",
        'box': (f"(c) box ${plans.number(d['box']['size']['dphi'])}\\times{plans.number(d['box']['size']['deta'])}$"),
        'graph': f"(d) graph, {d['graph']['size']['hops']} hop",
    }
    colours = {
        'window': style.COLOURS['window'],
        'band': style.COLOURS['band'],
        'box': style.COLOURS['box'],
        'graph': style.COLOURS['edgegeo'],
    }

    phi_q, eta_q = float(phi[query]), float(eta[query])

    def dphi(values):
        return np.remainder(np.asarray(values) - phi_q + math.pi, 2 * math.pi) - math.pi

    half = 1.4 * max(float(d['box']['size']['dphi']), float(d['band']['size']['dphi']))
    view = np.abs(dphi(phi.numpy())) < half
    fig, axes = plt.subplots(1, 4, figsize=(style.PAGE, 2.45), sharey=True)
    record = {
        'event_id': int(entry['event_id']),
        'cache_entry': entry['path'],
        'hits': hits,
        'query_hit': query,
        'query_phi': phi_q,
        'query_eta': eta_q,
        'particle_slot': particle,
        'track_hits': len(track),
        'plans': {key: p['_path'] for key, p in described.items()},
        'neighbourhoods': {},
    }
    track_set = set(track.tolist())
    for ax, key in zip(axes, ('window', 'band', 'box', 'graph'), strict=True):
        keys = hoods[key]
        inside = sorted(track_set & set(keys.tolist()))
        record['neighbourhoods'][key] = {'keys': int(len(keys)), 'track_hits_inside': len(inside)}
        colour = colours[key]
        # Region of the neighbourhood: the phi slice covered by the attended hits (window, band), the box, or none.
        if key in ('window', 'band'):
            extent = dphi(phi[keys].numpy())
            ax.axvspan(extent.min(), extent.max(), color=colour, alpha=0.10, lw=0, zorder=0)
        elif key == 'box':
            a, b = float(d['box']['size']['dphi']), float(d['box']['size']['deta'])
            ax.add_patch(plt.Rectangle((-a, eta_q - b), 2 * a, 2 * b, facecolor=colour, alpha=0.10, lw=0, zorder=0))
        ax.scatter(dphi(phi[view].numpy()), eta[view].numpy(), s=1.0, c='#c3c7cf', lw=0, rasterized=True, zorder=1)
        ax.scatter(
            dphi(phi[keys].numpy()),
            eta[keys].numpy(),
            s=4 if key != 'graph' else 16,
            c=colour,
            lw=0,
            rasterized=True,
            label='attended hits',
            zorder=2,
        )
        if key == 'graph':  # the module-map edges from the query
            for k in keys.tolist():
                ax.plot([0, dphi(float(phi[k]))], [eta_q, float(eta[k])], c=colour, lw=0.8, zorder=1)
        ax.scatter(
            dphi(phi[track].numpy()),
            eta[track].numpy(),
            s=16,
            facecolors='none',
            edgecolors='#111418',
            lw=0.8,
            label="query's track",
            zorder=3,
        )
        ax.scatter([0], [eta_q], s=60, marker='*', c='#111418', lw=0, label='query hit', zorder=5)
        ax.set_title(titles[key], fontsize=7.5, loc='left', pad=3)
        ax.text(
            0.03,
            0.03,
            f"{len(keys)} hits attended\n{len(inside)} of {len(track)} track hits",
            transform=ax.transAxes,
            fontsize=7.5,
            va='bottom',
            ha='left',
            color='#111418',
            bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.85, 'pad': 1.5},
        )
        ax.grid(False)
        ax.set_xlim(-half, half)
        ax.set_xlabel(r'$\phi-\phi_\mathrm{query}$')
    axes[0].set_ylabel(r'$\eta$')
    axes[0].set_ylim(eta_q - ETA_VIEW, eta_q + ETA_VIEW)
    record['view'] = {'dphi': half, 'deta': ETA_VIEW}
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], ls='none', marker='o', ms=4, color='#6b7280', label='attended hits'),
        Line2D([], [], ls='none', marker='o', ms=5, mfc='none', mec='#111418', label="query's track"),
        Line2D([], [], ls='none', marker='*', ms=9, color='#111418', label='query hit'),
    ]
    fig.legend(
        handles=handles,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.04),
        ncol=3,
        markerscale=1.1,
        handletextpad=0.3,
        columnspacing=1.6,
    )
    fig.tight_layout(w_pad=0.9)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / 'neighbourhoods.pdf', dpi=300)
    if len(sys.argv) > 1:  # optional PNG preview path
        fig.savefig(sys.argv[1], dpi=200)
    (FIG / 'neighbourhoods.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps(record['neighbourhoods']), record['track_hits'], phi_q, eta_q)


if __name__ == '__main__':
    main()
