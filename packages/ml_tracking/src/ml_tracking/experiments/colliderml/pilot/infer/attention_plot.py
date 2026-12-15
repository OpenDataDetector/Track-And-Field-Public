"""Plot the attention dumps written by infer/attention_dump.py.

Usage: python -m ml_tracking.experiments.colliderml.pilot.infer.attention_plot <dump dir>
Writes fig_*.png and summary.md into the same directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

# fixed categorical order: (file stem, short label, color, line style)
SERIES = [
    ("pu0_nullmask_80k", "MaskFormer null-mask 80k, PU0", "#1f5fbf", "-"),
    ("maskformer_control_54k", "MaskFormer control 54k, PU0", "#7aa6e0", "-"),
    ("hybrid_control_54k", "Hybrid graph-only 54k, PU0", "#d95f02", "--"),
    ("hybrid_window_54k", "Hybrid graph6+union6 54k, PU0", "#e8a15c", "--"),
    ("pu5_graph_27k", "Hybrid graph-only 27k, PU5 (other cache)", "#6b6b6b", ":"),
]
CMAP = "Blues"
MATRIX_ROWS = ["pu0_nullmask_80k", "hybrid_control_54k", "hybrid_window_54k"]
SHOW_LAYERS = [0, 5, 11]


def load(d: Path):
    out = {}
    for stem, *_ in SERIES:
        f = d / f"{stem}.npz"
        if f.exists():
            out[stem] = np.load(f, allow_pickle=False)
    return out


def label_of(stem):
    return next(s[1] for s in SERIES if s[0] == stem)


def fig_overview(data, d: Path):
    rows = [r for r in MATRIX_ROWS if r in data]
    fig, axes = plt.subplots(
        len(rows),
        1 + len(SHOW_LAYERS),
        figsize=(3.6 * (1 + len(SHOW_LAYERS)), 3.4 * len(rows)),
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    norm = LogNorm(vmin=1e-6, vmax=1e-1)
    for r, stem in enumerate(rows):
        z = data[stem]
        n = int(z["n_hits"])
        ax = axes[r, 0]
        im0 = ax.imshow(z["allowed_binned"], cmap=CMAP, vmin=0, vmax=1, interpolation="nearest", extent=[0, n, n, 0])
        ax.set_title(f"{label_of(stem)}\nallowed pairs (block density), {n} hits", fontsize=9)
        ax.set_ylabel("query hit (phi rank)")
        for c, layer in enumerate(SHOW_LAYERS, start=1):
            ax = axes[r, c]
            im = ax.imshow(
                np.maximum(z["binned"][layer], 1e-7), cmap=CMAP, norm=norm, interpolation="nearest", extent=[0, n, n, 0]
            )
            kind = str(z["kinds"][layer])
            ax.set_title(f"layer {layer} ({kind}), head-mean attention", fontsize=9)
        for ax in axes[r]:
            ax.set_xlabel("key hit (phi rank)")
    fig.colorbar(im0, ax=axes[:, 0].tolist(), shrink=0.6, label="fraction of allowed pairs in block")
    fig.colorbar(im, ax=axes[:, 1:].ravel().tolist(), shrink=0.6, label="block-mean attention weight (log)")
    fig.suptitle("Encoder attention, event 75936, hits sorted by phi (block-averaged to 512x512)", fontsize=11)
    fig.savefig(d / "fig_attention_overview.png", dpi=130)
    plt.close(fig)


def fig_zoom(data, d: Path, half=120, layer=11):
    rows = [r for r in MATRIX_ROWS if r in data]
    fig, axes = plt.subplots(1, len(rows), figsize=(5.2 * len(rows), 5.2), constrained_layout=True)
    axes = np.atleast_1d(axes)
    norm = LogNorm(vmin=1e-4, vmax=1)
    for ax, stem in zip(axes, rows, strict=False):
        z = data[stem]
        n = int(z["n_hits"])
        q = int(z["query_ranks"][0])
        lo, hi = max(0, q - half), min(n, q + half)
        full = z[f"full_layer{layer}"].astype(np.float32)[lo:hi, lo:hi]
        im = ax.imshow(np.maximum(full, 1e-5), cmap=CMAP, norm=norm, interpolation="nearest", extent=[lo, hi, hi, lo])
        hp = z["hit_particle"][lo:hi]
        same = (hp[:, None] == hp[None, :]) & (hp[:, None] >= 0)
        np.fill_diagonal(same, False)
        ii, jj = np.nonzero(same)
        ax.scatter(
            jj + lo + 0.5,
            ii + lo + 0.5,
            s=9,
            facecolors="none",
            edgecolors="#c0392b",
            linewidths=0.5,
            label="same-particle pair",
        )
        ax.axhline(q + 0.5, color="#222", lw=0.5, ls=":")
        ax.set_title(f"{label_of(stem)}\nlayer {layer}, ranks {lo}-{hi} around query hit {q}", fontsize=9)
        ax.set_xlabel("key hit (phi rank)")
        ax.set_ylabel("query hit (phi rank)")
        ax.legend(loc="upper right", fontsize=7)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.7, label="head-mean attention weight (log)")
    fig.savefig(d / "fig_attention_zoom.png", dpi=130)
    plt.close(fig)


def fig_stats(data, d: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    panels = [
        ("stat_eff_keys", "effective keys per query, exp(entropy)", True),
        ("stat_self", "attention on self", False),
        ("stat_same_particle", "attention on same-particle hits (on-track queries)", False),
        ("stat_near8", "attention within +-8 phi ranks (excl. self)", False),
    ]
    for ax, (key, title, logy) in zip(axes.flat, panels, strict=False):
        for stem, lab, color, ls in SERIES:
            if stem not in data:
                continue
            z = data[stem]
            y = z[key]
            ax.plot(range(len(y)), y, color=color, ls=ls, lw=2, marker="o", ms=4, label=lab)
            if key == "stat_same_particle":
                ax.plot(range(len(y)), z["stat_same_particle_baseline"], color=color, ls=ls, lw=0.8, alpha=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("encoder layer")
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes[1, 0].text(
        0.02, 0.98, "thin line: uniform-over-allowed baseline", transform=axes[1, 0].transAxes, va="top", fontsize=8
    )
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("Per-layer attention statistics (head-mean), event 75936", fontsize=11)
    fig.savefig(d / "fig_attention_stats.png", dpi=130)
    plt.close(fig)


def fig_physical(data, d: Path, layer=11, qi=0):
    rows = [r for r in ["pu0_nullmask_80k", "hybrid_control_54k"] if r in data]
    fig, axes = plt.subplots(len(rows), 2, figsize=(12, 5.2 * len(rows)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    norm = LogNorm(vmin=1e-4, vmax=1)
    for r, stem in enumerate(rows):
        z = data[stem]
        q = int(z["query_ranks"][qi])
        w = z["query_rows"][layer, qi]
        hp = z["hit_particle"]
        track = np.nonzero((hp == hp[q]) & (hp >= 0))[0]
        x, y, zz, rr = (z[f"geo_{k}"] * 100.0 for k in ["x", "y", "z", "r"])  # cache stores mm * 0.01
        for c, (a, b, xl, yl) in enumerate([(x, y, "x", "y"), (zz, rr, "z", "r")]):
            ax = axes[r, c]
            ax.scatter(a, b, s=2, color="#d0d0d0", label="all hits")
            sel = w > 1e-4
            sc = ax.scatter(
                a[sel],
                b[sel],
                s=8 + 120 * w[sel] / w.max(),
                c=w[sel],
                cmap=CMAP,
                norm=norm,
                label="attended hits (size, color = weight)",
            )
            ax.scatter(
                a[track],
                b[track],
                s=60,
                facecolors="none",
                edgecolors="#c0392b",
                linewidths=0.8,
                label="true track of query",
            )
            ax.scatter(a[q], b[q], s=140, marker="*", color="#222", label="query hit")
            ax.set_xlabel(f"{xl} [mm]")
            ax.set_ylabel(f"{yl} [mm]")
            ax.set_title(f"{label_of(stem)}, layer {layer}: where query hit {q} attends", fontsize=9)
            if c == 0:
                ax.set_aspect("equal")
            ax.legend(fontsize=7, loc="upper right")
        fig.colorbar(sc, ax=axes[r].tolist(), shrink=0.8, label="attention weight (log)")
    fig.savefig(d / "fig_attention_physical.png", dpi=130)
    plt.close(fig)


def fig_degree(data, d: Path):
    graph = [s for s in ["hybrid_control_54k", "pu5_graph_27k"] if s in data]
    fig, axes = plt.subplots(1, len(graph), figsize=(5.5 * len(graph), 4), constrained_layout=True, squeeze=False)
    for ax, stem in zip(axes[0], graph, strict=False):
        z = data[stem]
        deg = z["allowed_rowsum"]
        on = z["on_valid"].astype(bool)
        bins = np.arange(0.5, max(deg.max(), 10) + 1.5)
        ax.hist(deg[on], bins=bins, color="#d95f02", alpha=0.85, label="hits on selected particles")
        ax.hist(deg[~on], bins=bins, color="#b0b0b0", alpha=0.85, label="other hits")
        ax.set_xlabel("keys a hit may attend to (self + symmetrised module-map edges)")
        ax.set_ylabel("hits")
        ax.set_title(f"{label_of(stem)}: graph degree", fontsize=9)
        ax.legend(fontsize=8)
    fig.savefig(d / "fig_graph_degree.png", dpi=130)
    plt.close(fig)


def summary(data, d: Path):
    lines = [
        "# Attention matrix summary, event 75936 (validation-0000)",
        "",
        "| model | hits | allowed keys / query | eff. keys L0 / L5 / L11 | self L0 / L11 | same-particle mass L0 / L11 (baseline) | within +-8 ranks L11 |",
        "|---|---|---|---|---|---|---|",
    ]
    for stem, lab, *_ in SERIES:
        if stem not in data:
            continue
        z = data[stem]
        e, s, sp, b, n8 = (
            z["stat_eff_keys"],
            z["stat_self"],
            z["stat_same_particle"],
            z["stat_same_particle_baseline"],
            z["stat_near8"],
        )
        lines.append(
            f"| {lab} | {int(z['n_hits'])} | {float(z['allowed_per_row']):.1f} | {e[0]:.0f} / {e[5]:.0f} / {e[11]:.0f} | {s[0]:.3f} / {s[11]:.3f} | {sp[0]:.3f} / {sp[11]:.3f} ({b[11]:.3f}) | {n8[11]:.3f} |"
        )
    lines.append("")
    for stem in ["hybrid_control_54k", "pu5_graph_27k"]:
        if stem not in data:
            continue
        z = data[stem]
        deg, on = z["allowed_rowsum"], z["on_valid"].astype(bool)
        same = z["allowed_same_rowsum"]
        lines.append(
            f"- {label_of(stem)}: graph degree incl. self, on-track hits mean {deg[on].mean():.2f} (isolated {np.mean(deg[on] == 1):.1%}), "
            f"other hits mean {deg[~on].mean():.2f} (isolated {np.mean(deg[~on] == 1):.1%}); "
            f"same-particle keys per on-track hit {same[on].mean():.2f} of {deg[on].mean() - 1:.2f} non-self keys."
        )
    lines.append("")
    lines.append("Per-head, layer 11 (effective keys / same-particle mass for on-track queries):")
    lines.append("")
    for stem, lab, *_ in SERIES:
        if stem not in data:
            continue
        z = data[stem]
        e, sp = z["head_eff_keys"][11], z["head_same_particle"][11]
        lines.append(f"- {lab}: " + ", ".join(f"h{h} {e[h]:.0f}/{sp[h]:.2f}" for h in range(len(e))))
    lines.append("")
    lines.append(
        "Layers: window = phi sliding window +-256 ranks with periodic wrap (flash semantics); graph = symmetrised module-map edges plus self; union = one softmax over graph and window."
    )
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    d = Path(sys.argv[1])
    data = load(d)
    fig_overview(data, d)
    fig_zoom(data, d)
    fig_stats(data, d)
    fig_physical(data, d)
    fig_degree(data, d)
    summary(data, d)


if __name__ == "__main__":
    main()
