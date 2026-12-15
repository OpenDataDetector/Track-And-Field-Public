"""Receptive-field diagnostic, no model needed.

For hits on selected particles: the fraction of their same-particle hits reachable within k hops of the
symmetrised module-map graph (k = 1..12, one hop per encoder layer) versus within the phi window
(+-W/2 ranks, one layer). Also the k-hop neighbourhood size (how many hits, and how many wrong-particle
hits, the encoder mixes in).

Usage: mltr-reach <cache.json> [--events 16] [--window 512]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch


def load_event(path):
    inputs, targets = torch.load(path, mmap=True, weights_only=True)
    n = int(inputs["sihit_valid"].shape[1])
    edges = inputs["graph_edge_index"].numpy()
    phi = inputs["sihit_phi"][0].numpy()
    indptr, indices = targets["particle_sihit_indptr"].numpy(), targets["particle_sihit_indices"].numpy()
    hit_particle = np.full(n, -1, dtype=np.int64)
    for p in range(len(indptr) - 1):
        hit_particle[indices[indptr[p] : indptr[p + 1]]] = p
    return n, edges, phi, hit_particle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--events", type=int, default=16)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--hops", type=int, default=12)
    args = ap.parse_args()
    entries = json.loads(Path(args.cache).read_text())["splits"]["validation"][: args.events]
    reach = np.zeros(args.hops + 1)  # index k: mean fraction of same-particle hits reachable within k hops
    size = np.zeros(args.hops + 1)
    wrong = np.zeros(args.hops + 1)
    window_reach, window_size = np.zeros(args.hops + 1), np.zeros(args.hops + 1)
    n_queries, edge_ratio = 0, []
    for e in entries:
        n, edges, phi, hp = load_event(e["path"])
        edge_ratio.append(edges.shape[1] / n)
        a = sp.coo_matrix((np.ones(edges.shape[1]), (edges[0], edges[1])), shape=(n, n)).tocsr()
        a = ((a + a.T) > 0).astype(np.float32) + sp.eye(n, dtype=np.float32, format="csr")
        on = np.nonzero(hp >= 0)[0]
        same = hp[on][:, None] == hp[None, :]
        same[np.arange(len(on)), on] = False
        n_same = same.sum(1)
        keep = n_same > 0
        on, same, n_same = on[keep], same[keep], n_same[keep]
        frontier = sp.csr_matrix((np.ones(len(on)), (np.arange(len(on)), on)), shape=(len(on), n))
        for k in range(1, args.hops + 1):
            frontier = ((frontier @ a) > 0).astype(np.float32)
            dense = frontier.toarray().astype(bool)
            reach[k] += ((dense & same).sum(1) / n_same).sum()
            size[k] += dense.sum(1).sum()
            wrong[k] += (dense & ~same & (np.arange(n)[None, :] != on[:, None])).sum(1).sum()
        rank = np.argsort(np.argsort(phi))
        d = np.abs(rank[on][:, None] - rank[None, :])
        d = np.minimum(d, n - d)  # periodic
        for k in range(1, args.hops + 1):  # k stacked window layers reach +-k*W/2 ranks
            win = d <= k * (args.window // 2)
            window_reach[k] += ((win & same).sum(1) / n_same).sum()
            window_size[k] += win.sum(1).sum()
        n_queries += len(on)
    reach, size, wrong = reach / n_queries, size / n_queries, wrong / n_queries
    window_reach, window_size = window_reach / n_queries, window_size / n_queries
    print(
        f"{len(entries)} events, {n_queries} on-track query hits, edges/hits = {np.mean(edge_ratio):.2f}, "
        f"hits/event = {n_queries and np.mean([entry['hits'] for entry in entries]):.0f}"
    )
    print(
        "k = hops / stacked layers. reach = fraction of a hit's own-track hits inside its receptive field; size = hits in that field"
    )
    print(f"   k | graph reach | graph size | graph wrong-particle | window(+-{args.window // 2}) reach | window size")
    for k in range(1, args.hops + 1):
        print(
            f"  {k:2d} | {reach[k]:.3f} | {size[k]:7.1f} | {wrong[k]:7.1f} | {window_reach[k]:.3f} | {window_size[k]:7.0f}"
        )


if __name__ == "__main__":
    main()
