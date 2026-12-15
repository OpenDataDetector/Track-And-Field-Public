"""PDF eval report — renders per-bin histograms from :mod:`tracking_core.eval`.

Running the ODD KF chain (`tracking_core.eval._run_perf_writers`) is the
expensive part; rendering a PDF from its histograms is not. So the two are
split:

1. :func:`tracking_core.eval.dump_eval_histograms` runs the chain once and
   pickles its histograms (plain `boost_histogram.Histogram` objects --
   see that function's docstring for how ACTS's histogram wrappers convert).
2. :func:`render_report` loads that pickle and renders the PDF -- no
   ACTS/pyacts import, so replotting to iterate on styling is fast.

Renders one A4 page per headline (two plots stack; larger grids use two columns): pattern-
recognition metrics for prototracks (efficiency only: ACTS fills its fake and
duplication histograms only for fitted tracks, so the prototrack fake and
duplicate counts are printed on the title page from the bundle's
`prefit_classification`) and for KF-fitted tracks, a residual-
distribution page, a resolution (per-eta-bin fit sigma) page, and one
track-quality page per recorded detector region, including the innermost pixel barrel layer.
When pile-up counts are available, a shared 2x2 multiplicity page precedes the
prototrack section and then the fitted-track section. Truth eta/pT quality
profiles follow each track level's efficiency page. Bundles with seed-coordinate
quality profiles combine prototrack efficiency and eta-only quality in a 2x2 page.
Efficiency pT axes start at the particle-selection cut.
Bundles with measurement counts also get a page of total, subdetector and
innermost-pixel-layer measurement distributions for the evaluated prototracks.
Shared-seed bundles include eta-only measurement profiles and selection coverage.
Per-event pile-up counts add a page of prototrack and fitted-track multiplicity
versus pile-up, excluding the hard-scatter vertex from the horizontal axis.
See `_RATIO_METRICS`/`_QUALITY_METRICS`/`_RESOLUTION_PARAMS`/`_SUBREGIONS`
below for exactly what each page plots.

Every page suptitle names its track type (Proto / KF); each subplot's
legend entries repeat it per sample (redundant with the suptitle, but
keeps a single extracted page unambiguous). Each subplot is itself a
HEP-style pair: a main panel plus a smaller ratio-to-reference panel
below it, drawn via `mplhep.comp.comparison` (see `_plot_ratio_panel`).

Install the optional pyacts + plotting dependencies::

    uv pip install -e "packages/tracking_core[eval]"
"""

from __future__ import annotations

from pathlib import Path

from .eval import RECO_PT_CUT, TRUTH_MATCHING_RATIO
from .report_inputs import ReportInputs
from .summary import level_key

#: A4 portrait in inches.
_PAGE_SIZE = (8.27, 11.69)

_TRACK_TYPE_LABELS = {"proto": "Prototracks", "kf": "Fitted tracks (KF)"}
#: Short form for per-subplot titles -- the full label above is too wide
#: for a multi-column A4 grid (titles overflow into the neighboring column).
_TRACK_TYPE_SHORT = {"proto": "Proto", "kf": "KF"}

#: Subplot title font size, small enough that even the longest title fits
#: one A4 grid column without overflowing into its neighbor.
_SUBPLOT_TITLE_FONTSIZE = 8

#: Global rcParams for every page -- sized for a dense 2-column A4 grid
#: (up to 4 rows of main+ratio pairs per page), where matplotlib's default
#: sizes read oversized relative to each subplot's actual footprint and
#: made legends span the full panel width.
_RCPARAMS = {
    "font.size": 7,
    "axes.titlesize": _SUBPLOT_TITLE_FONTSIZE,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "figure.titlesize": 11,
}

# Defaults for the plotting helpers; render_report supplies per-run colors.
_SAMPLE_COLORS = {"truth": "tab:green", "reference": "tab:orange", "input": "tab:blue"}

# (metric label, histogram-name prefix) -- each pattern-recognition page is
# a 3 (these) x 2 (vs eta / vs pT) grid, for one track type.
_RATIO_METRICS = [
    ("Efficiency", "trackeff"),
    ("Fake rate", "fakeRatio"),
    ("Duplication rate", "duplicationRatio"),
]

# (histogram-name prefix, label) -- each track-quality page (one per
# detector region) is a 3 (these) x 2 (vs eta / vs pT) grid. From
# PythonPatternRecognitionPerformanceWriter's trackSummaryPlotToolConfig --
# KF-fitted tracks only, since holes/outliers only exist post-fit.
_QUALITY_METRICS = [
    ("nMeasurements", "Measurements per track"),
    ("nHoles", "Holes per track"),
    ("nOutliers", "Outliers per track"),
]

#: Detector regions, one report page each -- "full" reads the writer's
#: default (unsuffixed) histograms; the subregions read the
#: `<region>_`-prefixed ones added by `subDetectorTrackSummaryVolumes`
#: (see `eval.py`).
_SUBREGIONS = ["full", "pixel", "innermost_pixel", "shortstrip", "longstrip"]
_SUBREGION_LABELS = {
    "full": "Full",
    "pixel": "Pixel",
    "innermost_pixel": "Innermost pixel barrel layer",
    "shortstrip": "Short strip",
    "longstrip": "Long strip",
}

# (histogram-param, label) -- res_<param>/reswidth_<param>_vs_eta come from
# PythonTrackFitterPerformanceWriter (see eval.py's widened Residual_* axes).
# "qopt" (absolute q/pT) excluded: its residual diverges at high |eta|,
# making the per-eta Gaussian fit numerically unstable.
_RESOLUTION_PARAMS = [
    ("d0", "d0"),
    ("z0", "z0"),
    ("phi", "phi"),
    ("theta", "theta"),
    ("qop", "q/p"),
    ("qopt_rel", "q/pT (rel)"),
]

#: (param -> unit) for the resolution page's y-axis -- reswidth_* histograms
#: carry no axis label of their own, unlike the raw res_* residuals.
_RESOLUTION_UNITS = {
    "d0": "mm",
    "z0": "mm",
    "phi": "rad",
    "theta": "rad",
    "qop": "c/GeV",
    "qopt_rel": "fraction",
}

#: (param -> (xmin, xmax)) view limits for the residual-distribution page --
#: eval.py's Residual_* axes are widened well beyond any sample's true
#: spread so the fit never starves; this crops the *display* only. Units
#: match _RESOLUTION_UNITS.
_RESIDUAL_XLIM = {
    "d0": (-1.0, 1.0),
    "z0": (-5.0, 5.0),
    "phi": (-0.02, 0.02),
    "theta": (-0.02, 0.02),
    "qop": (-0.01, 0.01),
    "qopt_rel": (-0.1, 0.1),
}

#: (metric histogram-name prefix -> (ymin, ymax)) ratio-panel view limits --
#: fake/duplication rates are near zero with low stats, so their
#: ratio-to-reference panel can swing far past the generic 0-2 default;
#: crops the *display* only, same spirit as _RESIDUAL_XLIM above.
_RATIO_PANEL_YLIM = {
    "fakeRatio": (-4.0, 4.0),
    "duplicationRatio": (-4.0, 4.0),
}


#: Sample the ratio panels divide by -- ColliderML's own native tracks, the
#: fixed point every implementation (lego pipeline or baseline image) is
#: compared against.
_REFERENCE_SAMPLE = "reference"


def _bh_weight_hist(values, edges, err):
    """Wrap a (values, err) per-bin array pair as a Weight-storage
    `boost_histogram.Histogram` -- the shape `mplhep.comp.comparison` needs
    (`_check_counting_histogram` requires `Kind.COUNT`, which Weight storage
    satisfies but e.g. a Mean-storage histogram does not).
    """
    import boost_histogram as bh

    h = bh.Histogram(bh.axis.Variable(edges), storage=bh.storage.Weight())
    view = h.view()
    view["value"] = values
    view["variance"] = err**2
    return h


def _adaptive_ratio_ylim(
    bh_hists_by_sample: dict[str, object],
    pad_frac: float = 0.15,
    min_half_range: float = 0.05,
    *,
    xlim: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """y-range for a ratio panel, zoomed to the actual *ratio* points (sample /
    reference, +/- propagated error) instead of `hep.comp.comparison`'s fixed
    0-2 default -- that default reads as flat whenever a ratio's true spread
    (e.g. an efficiency curve sitting at 0.85-1.0) is much narrower than
    [0, 2]. Computes the ratio itself here (approximate independent-sample
    error propagation -- close enough for an axis range, doesn't need to
    match `hep.comp.comparison`'s internal `get_comparison` bin-for-bin) since
    `bh_hists_by_sample` holds the pre-ratio value histograms (raw counts,
    resolution sigma, ...), not the ratio. Always includes 1.0 (the reference
    line) and falls back to a small fixed window around it when there's no
    finite ratio (e.g. an all-zero sample) so the panel doesn't collapse to a
    degenerate range.
    """
    import numpy as np

    ref = bh_hists_by_sample.get(_REFERENCE_SAMPLE)
    lo = hi = 1.0
    found = False
    if ref is not None:
        ref_view = ref.view()
        ref_val, ref_var = ref_view["value"], ref_view["variance"]
        for sample, h in bh_hists_by_sample.items():
            if sample == _REFERENCE_SAMPLE:
                continue
            view = h.view()
            val, var = view["value"], view["variance"]
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = np.where(ref_val > 0, val / ref_val, np.nan)
                rel_var = np.where(val > 0, var / val**2, 0) + np.where(ref_val > 0, ref_var / ref_val**2, 0)
                err = np.abs(ratio) * np.sqrt(rel_var)
            finite = np.isfinite(ratio) & np.isfinite(err)
            if xlim is not None:
                centers = np.asarray(h.axes[0].centers)
                finite &= (centers >= xlim[0]) & (centers <= xlim[1])
            if not finite.any():
                continue
            found = True
            lo = min(lo, float(np.min((ratio - err)[finite])))
            hi = max(hi, float(np.max((ratio + err)[finite])))
    if not found or (hi - lo) < 2 * min_half_range:
        lo, hi = 1.0 - min_half_range, 1.0 + min_half_range
    pad = (hi - lo) * pad_frac
    return lo - pad, hi + pad


def _plot_ratio_panel(
    ax,
    bh_hists_by_sample: dict[str, object],
    sample_labels: dict[str, str],
    xlabel: str,
    sample_colors: dict | None = None,
    main_ax=None,
    *,
    reference_min: float | None = None,
) -> None:
    """Ratio-to-reference panel below a main plot, one `mplhep.comp.comparison`
    trace per non-reference sample stacked on the same axis (pre-configured
    HEP-style ratio styling: dashed line at 1, adaptive y-range zoomed to the
    data -- see `_adaptive_ratio_ylim` -- black errorbar style overridden per
    sample to match the main panel's `_SAMPLE_COLORS`).
    """
    import mplhep as hep
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    class RatioLocator(MaxNLocator):
        def tick_values(self, vmin, vmax):
            ticks = super().tick_values(vmin, vmax)
            if vmin <= 1.01 <= vmax:
                spacing = 0.2 * (vmax - vmin)
                ticks = np.sort(np.append(ticks[np.abs(ticks - 1.01) > spacing], 1.01))
            return ticks

    sample_colors = sample_colors or _SAMPLE_COLORS
    xlabel = (xlabel or '').replace('#eta', r'$\eta$').replace('p_{T}', r'$p_T$').replace('pT', r'$p_T$')
    ref_hist = bh_hists_by_sample.get(_REFERENCE_SAMPLE)
    if ref_hist is None:
        ax.axis("off")
        if main_ax is not None:
            main_ax.tick_params(labelbottom=True)
            main_ax.set_xlabel(xlabel)
        return
    if reference_min is not None:
        excluded = ~(ref_hist.values() >= reference_min)
        bh_hists_by_sample = {sample: h.copy() for sample, h in bh_hists_by_sample.items()}
        for h in bh_hists_by_sample.values():
            h.view().value[excluded] = np.nan
            h.view().variance[excluded] = np.nan
        ref_hist = bh_hists_by_sample[_REFERENCE_SAMPLE]
    for sample, h in bh_hists_by_sample.items():
        if sample == _REFERENCE_SAMPLE:
            continue
        hep.comp.comparison(
            h,
            ref_hist,
            ax,
            xlabel=xlabel,
            h1_label=sample_labels.get(sample, sample),
            h2_label=sample_labels.get(_REFERENCE_SAMPLE, "reference"),
            color=sample_colors.get(sample),
            markersize=3,
            capsize=2,
            comparison_ylim=_adaptive_ratio_ylim(bh_hists_by_sample),
        )
    ax.set_ylabel("ratio to ref", fontsize=8)
    ax.yaxis.set_major_locator(RatioLocator(3))
    ax.yaxis.set_major_formatter(lambda value, _: f'{value:g}' if abs(value) >= 100 else f'{value:.2f}')
    ax.tick_params(labelsize=8)


def _plot_efficiency_overlay(
    ax,
    ax_ratio,
    effs: dict[str, dict],
    sample_labels: dict[str, str],
    track_label: str,
    xlabel: str | None = None,
    sample_colors: dict | None = None,
) -> None:
    """Overlay several efficiency histograms (accepted/total ratio + binomial
    error) on one axis. Each `effs[sample]` is `{"accepted": bh.Histogram,
    "total": bh.Histogram}` -- see `eval_helpers._to_bh`'s `Efficiency1` handling.

    There's no single bh histogram to delegate the whole axis to (unlike
    `mplhep.comp.comparison`, built for exactly one pair) and this needs to
    stack multiple samples -- so this computes the ratio directly from
    `accepted`/`total` instead. The per-sample ratio (not accepted/total
    again) is what `ax_ratio` compares to the reference sample, via a
    Weight-storage rewrap (see `_bh_weight_hist`).
    """
    import numpy as np

    sample_colors = sample_colors or _SAMPLE_COLORS
    bh_hists = {}
    for sample, eff in effs.items():
        edges = np.asarray(eff["total"].axes[0].edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        accepted = eff["accepted"].values()
        total = eff["total"].values()
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(total > 0, accepted / total, np.nan)
            err = np.where(total > 0, np.sqrt(ratio * (1 - ratio) / total), np.nan)
        ax.errorbar(
            centers,
            ratio,
            xerr=0.5 * np.diff(edges),
            yerr=err,
            fmt="none",
            capsize=2,
            label=f"{sample_labels.get(sample, sample)} ({track_label})",
            color=sample_colors.get(sample),
        )
        bh_hists[sample] = _bh_weight_hist(ratio, edges, err)
    if xlabel is None:
        xlabel = effs[next(iter(effs))]["total"].axes[0].metadata
    ax.legend()
    _plot_ratio_panel(ax_ratio, bh_hists, sample_labels, xlabel, sample_colors, main_ax=ax)


def _plot_profile_overlay(
    ax,
    ax_ratio,
    profiles: dict[str, object],
    sample_labels: dict[str, str],
    track_label: str,
    title: str,
    sample_colors: dict | None = None,
) -> None:
    """Overlay several per-eta-bin `bh.Histogram`s as dot + error bar, one
    point per bin.

    Two storage kinds reach this function: Mean (nMeasurements/nHoles/
    nOutliers -- ACTS's `ProfileHistogram1`, a per-bin mean) and Weight
    (the resolution sigmas -- ACTS's `Histogram1`, already `value +/-
    error` per bin). `mplhep.histplot` draws a step/bar histogram from
    either and isn't built for stacking multiple samples on one axis --
    so this reads `.values()`/`.variances()` directly instead, matching
    `_plot_efficiency_overlay`'s dot + error-bar style so every plot in
    the report reads the same way. `ax_ratio` gets the same values
    rewrapped as Weight-storage histograms (see `_bh_weight_hist`) --
    Mean-storage histograms can't go through `mplhep.comp.comparison`
    directly (its `Kind` isn't `COUNT`).
    """
    import numpy as np

    sample_colors = sample_colors or _SAMPLE_COLORS
    edges = xlabel = sample_axis_title = None
    bh_hists = {}
    for sample, h in profiles.items():
        edges = np.asarray(h.axes[0].edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        # For MEAN kind, bh's variances() is already divide(view.variance,
        # count, where=count>1) = (sum_of_deltas_sq/(count-1))/count -- the
        # squared standard error of the mean, matching the original
        # sum_of_deltas_sq/(counts-1)/counts computation exactly (NaN where
        # count <= 1, same as the manual np.errstate guard used to give).
        values = h.values().copy()
        err = np.sqrt(h.variances())
        if h.kind == 'MEAN':
            values[h.counts() == 0] = np.nan
        ax.errorbar(
            centers,
            values,
            xerr=0.5 * np.diff(edges),
            yerr=err,
            fmt="none",
            capsize=2,
            label=f"{sample_labels.get(sample, sample)} ({track_label})",
            color=sample_colors.get(sample),
        )
        bh_hists[sample] = _bh_weight_hist(values, edges, err)
        xlabel = h.axes[0].metadata
        sample_axis_title = (h.metadata or {}).get("sample_axis_title")
    if sample_axis_title:
        ax.set_ylabel(sample_axis_title)
    ax.set_title(title, fontsize=_SUBPLOT_TITLE_FONTSIZE)
    ax.legend()
    _plot_ratio_panel(ax_ratio, bh_hists, sample_labels, xlabel, sample_colors, main_ax=ax)


def _plot_residual_overlay(
    ax,
    ax_ratio,
    hists: dict[str, object],
    sample_labels: dict[str, str],
    track_label: str,
    title: str,
    sample_colors: dict | None = None,
) -> None:
    """Overlay several raw 1D `res_<param>` residual histograms as step
    outlines -- unlike `_plot_profile_overlay`'s per-eta-bin dots, hundreds
    of residual bins read better as a step histogram than as a scatter of
    error bars. `ax_ratio` reads the same per-sample histograms directly --
    already Weight storage, so no manual rewrap is needed here, unlike
    `_plot_profile_overlay`.
    """
    import numpy as np

    sample_colors = sample_colors or _SAMPLE_COLORS
    xlabel = None
    bh_hists = {}
    for sample, h in hists.items():
        edges = np.asarray(h.axes[0].edges)
        ax.stairs(
            h.values(),
            edges,
            label=f"{sample_labels.get(sample, sample)} ({track_label})",
            color=sample_colors.get(sample),
        )
        bh_hists[sample] = h
        xlabel = h.axes[0].metadata
    ax.set_ylabel("tracks")
    ax.set_title(title, fontsize=_SUBPLOT_TITLE_FONTSIZE)
    ax.legend()
    _plot_ratio_panel(ax_ratio, bh_hists, sample_labels, xlabel, sample_colors, main_ax=ax)


def _grid_axes(n_cells: int, *, multiplicity: bool = False) -> tuple:
    """A4 grid with two plots stacked, or two columns for larger sets
    (trailing odd cell hidden). Each cell is itself a HEP-style (main, ratio)
    axis pair -- a taller main panel on top of a shorter ratio-to-reference
    panel, `mplhep.utils.subplots`' height-ratio convention (~4:1) applied
    per cell instead of per page since every subplot gets its own ratio.
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    compact_counts = multiplicity and n_cells == 2
    grid_cells = n_cells + int(compact_counts)
    ncols = 1 if grid_cells <= 2 else 2
    nrows = -(-grid_cells // ncols)
    full_width_counts = multiplicity and not compact_counts
    fig = plt.figure(figsize=_PAGE_SIZE)
    outer = fig.add_gridspec(
        nrows + int(full_width_counts),
        ncols,
        hspace=0.55,
        wspace=0.28,
        left=0.09,
        right=0.97,
        top=0.93,
        bottom=0.05,
    )
    pairs = [(fig.add_subplot(outer[0, :]), None)] if full_width_counts else []
    for i in range(nrows * ncols):
        row, col = divmod(i, ncols)
        row += int(full_width_counts)
        if compact_counts and i == 0:
            pairs.append((fig.add_subplot(outer[row, col]), None))
            continue
        if i >= grid_cells:
            ax_off = fig.add_subplot(outer[row, col])
            ax_off.axis("off")
            pairs.append(None)
            continue
        inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[row, col], height_ratios=[4, 1], hspace=0.15)
        ax_main = fig.add_subplot(inner[0])
        ax_ratio = fig.add_subplot(inner[1], sharex=ax_main)
        ax_main.tick_params(labelbottom=False)
        pairs.append((ax_main, ax_ratio))
    return fig, pairs


def _short_value(value, head: int = 3, max_items: int = 10):
    """Long lists (e.g. 1000 event ids) as count, first items and last item; the pickle keeps them in full."""
    if isinstance(value, (list, tuple)) and len(value) > max_items:
        items = ", ".join(str(item) for item in value[:head])
        return f"[{len(value)} items: {items}, ..., {value[-1]}]"
    return value


def _add_title_page(
    pdf,
    meta: dict,
    eval_kwargs: dict,
    samples: list[str],
    track_stats: dict[str, dict[str, object]],
    sample_labels: dict[str, str],
    pipelines: list[dict] | None = None,
    provenance: dict | None = None,
    prefit_classification: dict | None = None,
    selection: str = "technical",
    particle_caption: str | None = None,
    omitted_fit: bool = False,
    matching: tuple[float, bool] | None = None,
) -> None:
    import textwrap

    import matplotlib.pyplot as plt

    recorded_cuts = provenance or {}
    ratio, double = matching or (recorded_cuts.get('truth_matching_ratio', TRUTH_MATCHING_RATIO), True)
    lines = [
        "Tracking eval report",
        "",
        f"implementation: {meta['implementation']}",
        f"run_id: {meta['run_id']}",
        f"wrote_at: {meta['wrote_at']}",
        "",
        f"samples: {', '.join(sample_labels.get(s, s) for s in samples)}",
        f"num_events: {eval_kwargs['num_events']}",
        "",
        f"Plot selection: {selection.replace('_', '-')} (efficiency denominator):",
        particle_caption
        or f"  pT > {eval_kwargs['pt_min_gev']} GeV; |eta| < {eval_kwargs['eta_max']}; "
        f">= {eval_kwargs['min_measurements']} measurements",
        "",
        "Fitted track selection:",
        f"  fitted pT > {recorded_cuts.get('reco_pt_cut', RECO_PT_CUT)} GeV",
        f"  >= {eval_kwargs['min_measurements']} measurements",
        "",
        "Truth matching: ACTS hit matching",
        f"  (matchingRatio={ratio}, doubleMatching={double})",
        f"Ratio reference: {sample_labels.get('reference', 'none')}",
        "Quality profiles: matched tracks, including duplicates.",
        "  Completeness = shared hits / particle measurements.",
        "  Purity = shared hits / (track measurements + outliers).",
        (
            "  Quality coordinates: truth eta and pT (proto and fitted tracks)."
            if recorded_cuts.get('quality_coordinates') == 'truth'
            else "  Prototrack quality coordinates: seed eta only; no seed momentum plots."
        ),
        "Caption nHits counts measurement entries, not coordinate dimensions.",
        "",
        "Evaluated track statistics (avg/event):",
        f"  {'sample':<24} {'prototracks':>12} {'selected+fitted':>16}",
    ]
    seed_selection = recorded_cuts.get('proto_seed_selection', {})
    proto_cut = seed_selection.get('min_measurements')
    if proto_cut is not None:
        lines[12:12] = [
            f"Prototrack selection: >= {proto_cut} measurements before seeding.",
            'No prototrack momentum cut.',
            '',
        ]
    for sample in samples:
        stats = track_stats[sample]
        lines.append(
            f"  {sample_labels.get(sample, sample):<24} "
            f"{stats['prototracks_per_event']:>12.1f} "
            f"{stats['selected_fitted_tracks_per_event']:>16.1f}"
        )
    if seed_selection:
        lines.extend(
            [
                '',
                f"Seed algorithm: {seed_selection.get('algorithm', 'not recorded')}; "
                f"minimum transverse separation: {seed_selection.get('min_transverse_distance_mm', 'not recorded')} mm.",
                (
                    "Seed parameters used only for Kalman fitting."
                    if seed_selection.get('shared_with_kf') is False
                    else f"Seeds shared with Kalman fitting: {seed_selection.get('shared_with_kf', 'not recorded')}."
                ),
            ]
        )
    if prefit_classification:
        lines.extend(
            [
                "",
                "Pre-fit classification, selected particles, all events:",
                f"  {'sample':<24} {'tracks':>8} {'matched':>8} {'dup.':>6} {'fake':>6} "
                f"{'fake/assoc.':>11} {'dup./assoc.':>11}",
            ]
        )
        for sample in samples:
            for counts in (prefit_classification.get(sample) or {}).values():
                rates = [counts.get(key) for key in ("fake_rate_associated", "duplicate_rate_associated")]
                lines.append(
                    f"  {sample_labels.get(sample, sample):<24} {counts['tracks']:>8} "
                    f"{counts['matched']:>8} {counts['duplicate']:>6} {counts['fake']:>6} "
                    + " ".join("        n/a" if r is None else f"{r:>11.4f}" for r in rates)
                )
    if pipelines:
        lines[2:5] = ["Multiple pipelines; details below."]
        lines.extend(["", "Pipelines:"])
        for pipeline in pipelines:
            lines.extend(
                [
                    f"  {pipeline['label']}",
                    f"    implementation: {pipeline['implementation']}",
                    f"    run_id: {pipeline['run_id']}",
                    f"    wrote_at: {pipeline['wrote_at']}",
                    f"    GNN mode: {pipeline.get('config', {}).get('gnn_mode', 'n/a')}",
                ]
            )
    elif meta.get("config"):
        config_summary = {key: _short_value(value) for key, value in meta["config"].items() if key != "stage_configs"}
        if isinstance(config_summary.get('training_config'), dict):
            training = config_summary['training_config']
            config_summary['training_config'] = {
                key: training[key] for key in ('name', 'mode', 'steps') if key in training
            }
        lines.extend(["", f"Prediction config: {config_summary}"])
    if provenance:
        lines.extend(["", "Common evaluation provenance:"])
        lines.extend(f"  {key}: {_short_value(value)}" for key, value in provenance.items())
    if omitted_fit:
        lines[2:2] = ["Residual/resolution pages omitted: no fit histograms for this selection.", ""]
    wrapped = [
        part
        for line in lines
        for paragraph in line.split('\n')
        for part in (textwrap.wrap(paragraph, width=92) or [""])
    ]
    for start in range(0, len(wrapped), 55):
        fig, ax = plt.subplots(figsize=_PAGE_SIZE)
        ax.axis("off")
        ax.text(0, 1, "\n".join(wrapped[start : start + 55]), va="top", ha="left", fontsize=8, family="monospace")
        pdf.savefig(fig)
        plt.close(fig)


def _pt_key(hists, samples, prefix):
    logarithmic = f"{prefix}_vs_LogPt"
    return logarithmic if all(logarithmic in hists[s] for s in samples) else f"{prefix}_vs_pT"


def _log_pt_axis(ax, histogram):
    import numpy as np

    if isinstance(histogram, dict):
        histogram = histogram["total"]
    edges = np.asarray(histogram.axes[0].edges)
    positive = edges[edges > 0]
    ax.set_xscale("log")
    if len(positive):
        ax.set_xlim(positive[0] if edges[0] > 0 else positive[0] / 10, edges[-1])


def _add_ratio_page(
    pdf,
    hists_by_sample: dict,
    samples: list[str],
    level: str,
    headline: str,
    sample_labels: dict[str, str],
    sample_colors: dict | None = None,
    metrics=_RATIO_METRICS,
    caption: str = "",
    multiplicity=None,
    efficiency_pt_min=None,
    matching_quality=None,
) -> None:
    import matplotlib.pyplot as plt

    track_label = _TRACK_TYPE_SHORT[level]
    fig, pairs = _grid_axes(
        len(metrics) * 2 + (2 if matching_quality is not None else 0), multiplicity=multiplicity is not None
    )
    offset = int(multiplicity is not None)
    if multiplicity is not None:
        stats, count_samples, count_caption = multiplicity
        field = "n_prototracks" if level == "proto" else "n_selected_fitted_tracks"
        label = "Prototracks per event" if level == "proto" else "Selected fitted tracks per event"
        _plot_multiplicity(pairs[0][0], stats, count_samples, sample_labels, sample_colors, field, label)
    for row, (metric_label, prefix) in enumerate(metrics):
        for col, axis_var in enumerate(("eta", "pT")):
            ax, ax_ratio = pairs[offset + row * 2 + col]
            key = _pt_key(hists_by_sample, samples, prefix) if axis_var == "pT" else f"{prefix}_vs_{axis_var}"
            # trackeff/fakeRatio/duplicationRatio are all efficiency
            # (accepted/total ratio) records -- see
            # _plot_efficiency_overlay's docstring for why none of them
            # can go through mplhep's own comparison() directly.
            _plot_efficiency_overlay(
                ax,
                ax_ratio,
                {s: hists_by_sample[s][key] for s in samples},
                sample_labels,
                track_label,
                sample_colors=sample_colors,
            )
            ax.set_ylabel(metric_label)
            if axis_var == "pT":
                _log_pt_axis(ax, hists_by_sample[samples[0]][key])
                if prefix == "trackeff" and efficiency_pt_min is not None and efficiency_pt_min > 0:
                    ax.set_xlim(left=efficiency_pt_min)
            ax.set_title(f"{metric_label} vs {axis_var}", fontsize=_SUBPLOT_TITLE_FONTSIZE)
            if prefix in _RATIO_PANEL_YLIM:
                ax_ratio.set_ylim(*_RATIO_PANEL_YLIM[prefix])
    fig.suptitle(f"{headline} — {_TRACK_TYPE_LABELS[level]}")
    captions = [count_caption] + [caption] * (len(pairs) - 1) if multiplicity is not None else caption
    if matching_quality is not None:
        for (ax, ratio), metric in zip(pairs[-2:], ('completeness', 'purity'), strict=True):
            _plot_profile_overlay(
                ax,
                ratio,
                {s: h[f'{metric}_vs_eta'] for s, h in matching_quality.items()},
                sample_labels,
                track_label,
                metric.capitalize(),
                sample_colors,
            )
            ax.set_ylabel('Mean ' + metric)
        captions = [caption] * len(pairs) if isinstance(captions, str) else captions
        captions[-2:] = [caption + '\nMatched tracks, including duplicates'] * 2
    _save_plot_page(pdf, fig, pairs, captions)
    plt.close(fig)


def _add_quality_page(
    pdf,
    kf_hists: dict,
    samples: list[str],
    region: str,
    sample_labels: dict[str, str],
    sample_colors: dict | None = None,
    caption: str = "",
) -> None:
    import matplotlib.pyplot as plt

    track_label = _TRACK_TYPE_SHORT["kf"]
    region_label = _SUBREGION_LABELS[region]
    fig, pairs = _grid_axes(len(_QUALITY_METRICS) * 2)
    for row, (prefix, label) in enumerate(_QUALITY_METRICS):
        for col, axis_var in enumerate(("eta", "pT")):
            ax, ax_ratio = pairs[row * 2 + col]
            region_prefix = prefix if region == "full" else f"{region}_{prefix}"
            key = _pt_key(kf_hists, samples, region_prefix) if axis_var == "pT" else f"{region_prefix}_vs_{axis_var}"
            _plot_profile_overlay(
                ax,
                ax_ratio,
                {s: kf_hists[s][key] for s in samples},
                sample_labels,
                track_label,
                f"{label} vs {axis_var} ({region_label})",
                sample_colors,
            )
            if axis_var == "pT":
                _log_pt_axis(ax, kf_hists[samples[0]][key])
            ax.set_ylabel('Mean ' + label.lower())
            ax.set_ylim(bottom=0)
    fig.suptitle(f"Track quality — {region_label} — {_TRACK_TYPE_LABELS['kf']}")
    _save_plot_page(pdf, fig, pairs, caption)
    plt.close(fig)


def _add_residual_page(
    pdf,
    fit_hists: dict,
    samples: list[str],
    headline: str,
    sample_labels: dict[str, str],
    sample_colors: dict | None = None,
    caption: str = "",
) -> None:
    """Raw 1D residual distributions -- the histograms the next page's
    per-eta-bin Gaussian-fit widths are fitted from (see eval.py's widened
    Residual_* axes: without this page, a wrong or NaN reswidth_* is
    unreadable in isolation)."""
    import matplotlib.pyplot as plt

    track_label = _TRACK_TYPE_SHORT["kf"]
    fig, pairs = _grid_axes(len(_RESOLUTION_PARAMS))
    for (ax, ax_ratio), (param, label) in zip(pairs, _RESOLUTION_PARAMS, strict=False):
        res_key = f"res_{param}"
        _plot_residual_overlay(
            ax,
            ax_ratio,
            {s: fit_hists[s][res_key] for s in samples},
            sample_labels,
            track_label,
            f"{label} residual",
            sample_colors,
        )
        if param in _RESIDUAL_XLIM:
            ax.set_xlim(*_RESIDUAL_XLIM[param])  # ax_ratio shares ax's x-axis, so this covers both
            ax_ratio.set_ylim(
                *_adaptive_ratio_ylim({s: fit_hists[s][res_key] for s in samples}, xlim=_RESIDUAL_XLIM[param])
            )
        symbols = {'d0': r'd_0', 'z0': r'z_0', 'phi': r'\phi', 'theta': r'\theta', 'qop': r'q/p'}
        xlabel = (
            r'$\Delta(q/p_T)/|(q/p_T)_{\mathrm{truth}}|$'
            if param == 'qopt_rel'
            else rf'$\Delta {symbols[param]}$ [{_RESOLUTION_UNITS[param]}]'
        )
        (ax_ratio if ax_ratio.axison else ax).set_xlabel(xlabel)
    fig.suptitle(f"{headline} — {_TRACK_TYPE_LABELS['kf']}")
    _save_plot_page(pdf, fig, pairs, caption)
    plt.close(fig)


def _add_resolution_page(
    pdf,
    fit_hists: dict,
    samples: list[str],
    headline: str,
    sample_labels: dict[str, str],
    sample_colors: dict | None = None,
    caption: str = "",
) -> None:
    import matplotlib.pyplot as plt

    track_label = _TRACK_TYPE_SHORT["kf"]
    fig, pairs = _grid_axes(len(_RESOLUTION_PARAMS))
    for (ax, ax_ratio), (param, label) in zip(pairs, _RESOLUTION_PARAMS, strict=False):
        res_key = f"reswidth_{param}_vs_eta"
        unit = _RESOLUTION_UNITS[param]
        _plot_profile_overlay(
            ax,
            ax_ratio,
            {s: fit_hists[s][res_key] for s in samples},
            sample_labels,
            track_label,
            f"{label} resolution [{unit}]",
            sample_colors,
        )
        ax.set_ylabel(f"{label} sigma [{unit}]")
    fig.suptitle(f"{headline} — {_TRACK_TYPE_LABELS['kf']}")
    _save_plot_page(pdf, fig, pairs, caption)
    plt.close(fig)


def _save_plot_page(pdf, fig, pairs, caption):
    from atlasify import atlasify

    upper_bounds = {}
    for index, pair in enumerate(pairs):
        if pair is None:
            continue
        ax, _ = pair
        upper_bounds[ax] = ax.get_ylim()[1]
        if ax.get_legend() is not None:
            ax.legend(loc="upper right", fontsize=6)
        atlasify(
            "Internal",
            brand="ColliderML",
            subtext=caption if isinstance(caption, str) else caption[index],
            axes=ax,
            outside=False,
            enlarge=1.65,
            font_size=9,
            label_font_size=8,
            sub_font_size=6,
        )
        ax.set_title("")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, original_top in upper_bounds.items():
        legend = ax.get_legend()
        if legend is None:
            continue
        text_boxes = [text.get_window_extent(renderer) for text in ax.texts if text.get_visible()]
        legend_box = legend.get_window_extent(renderer)
        if any(legend_box.overlaps(box) for box in text_boxes):
            bottom = min(ax.transAxes.inverted().transform((box.x0, box.y0))[1] for box in text_boxes)
            legend.set_bbox_to_anchor((1, bottom - 0.02))
            legend_box = legend.get_window_extent(renderer)
        available = ax.transAxes.inverted().transform((legend_box.x0, legend_box.y0))[1] - 0.03
        if available > 0:
            low, high = ax.get_ylim()
            ax.set_ylim(low, max(high, low + (original_top - low) / available))
    pdf.savefig(fig)


def _plot_multiplicity(ax, track_stats, samples, sample_labels, sample_colors, field, label):
    import numpy as np

    values = {s: [event[field] for event in track_stats[s]["per_event"]] for s in samples}
    combined = [value for counts in values.values() for value in counts]
    low, high = min(combined), max(combined)
    edges = np.linspace(low - 0.5, high + 0.5, min(40, high - low + 1) + 1)
    for sample, counts in values.items():
        frequencies, _ = np.histogram(counts, bins=edges)
        ax.stairs(frequencies, edges, label=sample_labels[sample], color=(sample_colors or {}).get(sample))
    ax.set_xlabel(label)
    ax.set_ylabel("Events")
    ax.set_ylim(bottom=0)
    ax.legend()


def _pileup_profile(records, field, edges):
    import boost_histogram as bh

    histogram = bh.Histogram(bh.axis.Variable(edges), storage=bh.storage.Mean())
    histogram.fill([r['n_pileup'] for r in records], sample=[r[field] for r in records])
    return histogram


def _add_pileup_page(pdf, track_stats, samples, sample_labels, sample_colors, proto_caption, kf_caption):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=_PAGE_SIZE)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.07, top=0.93, hspace=0.35, wspace=0.32)
    pileup = [r['n_pileup'] for s in samples for r in track_stats[s]['per_event']]
    edges = np.arange(5 * (min(pileup) // 5) - 0.5, 5 * (max(pileup) // 5 + 2) - 0.5, 5)
    centers = 0.5 * (edges[1:] + edges[:-1])
    for (counts_ax, ax), field, label in zip(
        axes,
        ('n_prototracks', 'n_selected_fitted_tracks'),
        ('Prototracks per event', 'Selected fitted tracks per event'),
        strict=True,
    ):
        _plot_multiplicity(counts_ax, track_stats, samples, sample_labels, sample_colors, field, label)
        ax.set_xlabel('Pile-up interactions per event')
        for sample in samples:
            histogram = _pileup_profile(track_stats[sample]['per_event'], field, edges)
            populated = histogram.counts() > 0
            error = np.sqrt(histogram.variances())
            ax.errorbar(
                centers[populated],
                histogram.values()[populated],
                xerr=2.5,
                yerr=error[populated],
                fmt='none',
                capsize=2,
                label=sample_labels[sample],
                color=sample_colors[sample],
            )
        ax.set_ylabel('Mean ' + label.lower())
        ax.set_ylim(bottom=0)
        ax.legend()
    fig.suptitle('Track multiplicity — Prototracks and fitted tracks')
    caption = 'Collection counts; no truth-match requirement\n'
    captions = [caption + cut for cut in (proto_caption, proto_caption, kf_caption, kf_caption)]
    for index in (1, 3):
        captions[index] += '\nPile-up excludes hard scatter; bin width 5; errors: SEM'
    _save_plot_page(pdf, fig, [(ax, None) for ax in axes.flat], captions)
    plt.close(fig)


def _particle_caption(bundle, selection):
    from .eval import selection_cuts

    kwargs = bundle["eval_kwargs"]
    cuts = bundle.get("selections", {}).get(selection)
    if not cuts:
        # Bundles predating stored selections used only kinematics and hits for technical.
        cuts = (
            {
                "ptMin": kwargs["pt_min_gev"],
                "absEtaMax": kwargs["eta_max"],
                "measurementsMin": kwargs["min_measurements"],
            }
            if selection == "technical"
            else selection_cuts(selection, kwargs["pt_min_gev"], kwargs["eta_max"], kwargs["min_measurements"])
        )
    lines = [
        f"Particles: {selection.replace('_', '-')}; "
        rf"$p_T > {cuts['ptMin']:g}$ GeV, $|\eta| < {cuts['absEtaMax']:g}$"
    ]
    if selection == "technical":
        lines[-1] += rf", nHits $\geq {cuts['measurementsMin']}$"
    if cuts.get("removeNeutral") and cuts.get("removeSecondaries"):
        lines.append(rf"Charged primary; $\rho < {cuts['rhoMax']:g}$ mm, $|z| < {cuts['absZMax']:g}$ mm")
        if selection == "physics_hs":
            lines[-1] += "; hard scatter"
    return "\n".join(lines)


_MEASUREMENT_LABELS = {
    'total': 'Total measurements per prototrack',
    'pixel': 'Pixel measurements per prototrack',
    'shortstrip': 'Short-strip measurements per prototrack',
    'longstrip': 'Long-strip measurements per prototrack',
    'innermost_pixel': 'Innermost pixel barrel layer measurements per prototrack',
}


def _plot_measurement_histogram(ax, track_stats, samples, sample_labels, sample_colors, group):
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    counts = {s: {int(n): count for n, count in track_stats[s]['proto_measurements'][group].items()} for s in samples}
    maximum = max((n for hist in counts.values() for n in hist), default=0)
    bulk_maximum = 0
    for hist in counts.values():
        if hist:
            ns = sorted(hist)
            cumulative = np.cumsum([hist[n] for n in ns])
            bulk_maximum = max(bulk_maximum, ns[np.searchsorted(cumulative, 0.999 * cumulative[-1])] + 1)
    overflow = bulk_maximum if maximum > 1.5 * bulk_maximum else None
    if overflow is not None:
        maximum = overflow
    edges = np.arange(maximum + 2) - 0.5
    for sample, hist in counts.items():
        frequencies = [hist.get(n, 0) for n in range(maximum + 1)]
        if overflow is not None:
            frequencies[-1] = sum(count for n, count in hist.items() if n >= overflow)
        ax.stairs(frequencies, edges, label=sample_labels[sample], color=sample_colors[sample])
    ax.set_xlabel(_MEASUREMENT_LABELS[group])
    ax.set_ylabel('Prototracks')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if overflow is not None:
        regular_ticks = ax.get_xticks()
        spacing = np.min(np.diff(regular_ticks))
        ticks = [tick for tick in regular_ticks if 0 <= tick <= overflow - spacing] + [overflow]
        ax.set_xticks(ticks, [str(int(tick)) for tick in ticks[:-1]] + [rf'$\geq{overflow}$'])
    ax.set_ylim(bottom=0)
    ax.legend()
    return overflow


def _add_measurement_page(pdf, track_stats, samples, sample_labels, sample_colors, caption):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=_PAGE_SIZE)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.06, hspace=0.45, wspace=0.3)
    pairs = []
    captions = []
    for ax, group in zip(axes.flat, _MEASUREMENT_LABELS, strict=False):
        overflow = _plot_measurement_histogram(ax, track_stats, samples, sample_labels, sample_colors, group)
        captions.append(caption + (f'\nLast bin includes all counts >= {overflow}' if overflow is not None else ''))
        pairs.append((ax, None))
    axes.flat[-1].axis('off')
    fig.suptitle('Measurements per prototrack')
    _save_plot_page(pdf, fig, pairs, captions)
    plt.close(fig)


def _add_matching_quality_page(pdf, hists, samples, sample_labels, sample_colors, level, caption, *, variables=None):
    import matplotlib.pyplot as plt

    if variables is None:
        variables = ('eta',) if level == 'proto' else ('eta', 'pT')
    fig, pairs = _grid_axes(2 * len(variables))
    for (ax, ratio), (metric, variable) in zip(
        pairs, ((m, v) for m in ('completeness', 'purity') for v in variables), strict=True
    ):
        key = f'{metric}_vs_{variable}'
        _plot_profile_overlay(
            ax,
            ratio,
            {s: hists[s][key] for s in samples},
            sample_labels,
            _TRACK_TYPE_SHORT[level],
            metric.capitalize(),
            sample_colors,
        )
        ax.set_ylabel('Mean ' + metric)
        if variable == 'pT':
            _log_pt_axis(ax, hists[samples[0]][key])
    fig.suptitle(f'Completeness and purity — {_TRACK_TYPE_LABELS[level]}')
    _save_plot_page(pdf, fig, pairs, caption + '\nMatched tracks, including duplicates')
    plt.close(fig)


def _prefit_table_rows(hists):
    import numpy as np

    from .histogram_counts import matched_duplication_counts

    eff = hists['table_trackeff_vs_pT']
    profile = hists['table_nDuplicated_vs_pT']
    edges = eff['total'].axes[0].edges
    if not np.array_equal(edges, profile.axes[0].edges) or not np.array_equal(edges, eff['accepted'].axes[0].edges):
        raise ValueError('Pre-fit table axes disagree')
    totals = eff['total'].values()
    if not np.array_equal(totals, profile.counts()):
        raise ValueError('Pre-fit table particle counts disagree')
    duplicates = np.where(totals > 0, profile.values() * totals, 0)
    if not np.allclose(duplicates, np.rint(duplicates), rtol=0, atol=1e-6):
        raise ValueError('Nonintegral duplicate count in pre-fit table')
    matched_counts = eff['accepted'].values()
    duplicate_counts = np.rint(duplicates).astype(int)
    row_edges = [1, 2, 5, 15, 50] if np.array_equal(edges, [1, 2, 5, 10, 15, 20, 50]) else edges
    boundaries = np.searchsorted(edges, row_edges)
    rows = []
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        lo, hi = edges[start], edges[stop]
        matched = matched_counts[start:stop].sum()
        total = totals[start:stop].sum()
        dup = duplicate_counts[start:stop].sum()
        counts = matched_duplication_counts(matched, dup)
        rows.append(
            [
                f'[{lo:g}, {hi:g})',
                f'{int(matched):,} / {int(total):,}',
                f'{100 * matched / total:.2f}%' if total else '—',
                f'{dup:,} / {int(counts["total"]):,}',
                f'{100 * dup / counts["total"]:.2f}%' if counts['total'] else '—',
            ]
        )
    return rows


def _add_prefit_table(pdf, hists, label, inclusive, caption, num_events):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=_PAGE_SIZE)
    ax.axis('off')
    ax.set_title(f'Pre-fit performance — {label}', fontsize=13)
    ax.text(
        0.02,
        0.90,
        f'{num_events:,} evaluated event' + ('s' if num_events != 1 else '') + '\n' + caption,
        transform=ax.transAxes,
        va='top',
    )
    table = ax.table(
        cellText=_prefit_table_rows(hists),
        bbox=[0, 0.53, 1, 0.24],
        colLabels=['Truth $p_T$ [GeV]', 'Matched / targets', 'Efficiency', 'Duplicates / matches', 'Duplicate rate'],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    fake, tracks = inclusive['nTotalFakeTracks'], inclusive['nTotalTracks']
    rate = f'{100 * fake / tracks:.2f}%' if tracks else '—'
    ax.text(
        0,
        0.47,
        f'Inclusive fake rate (all selected candidates): {fake:,} / {tracks:,}  ({rate})',
        transform=ax.transAxes,
    )
    pdf.savefig(fig)
    plt.close(fig)


def _proto_track_caption(bundle):
    selection = bundle.get('provenance', {}).get('proto_seed_selection')
    if not selection:
        return 'Tracks: prototracks; no additional track cuts'
    caption = 'Tracks: prototracks' if selection.get('required_for_prefit') is False else 'Tracks: seeded'
    if 'min_measurements' in selection:
        caption += rf", nHits $\geq {selection['min_measurements']}$"
    return caption


def render_report(
    histograms_pickle: ReportInputs,
    output_pdf: Path | str,
    *,
    selection: str = "technical",
    reference_label: str | None = None,
    include_baselines: bool = True,
    working_point: str = "very_loose",
) -> Path:
    """Render pattern-recognition and fitting-performance plots to a PDF
    from a histogram bundle pickled by
    :func:`tracking_core.eval.dump_eval_histograms` -- no ACTS/pyacts
    import, so this is fast to rerun while iterating on plot styling. See
    the module docstring for the full page list.

    Accepts one bundle path, an ordered mapping of labels to paths, or a sequence
    of (path, optional label) pairs. Omitted labels use implementation metadata.
    Multi-pipeline bundles must have matching evaluation provenance and shared
    baselines. Ratios use the ColliderML reference by default; reference_label
    selects a labeled input instead. include_baselines=False omits the stored
    Truth and ColliderML reference samples, after checking their compatibility.

    Each report shows one particle selection and working point (technical and
    very_loose by default). Missing efficiency levels
    raise ValueError. Residual/resolution
    pages are omitted and noted when selection-specific fit histograms are absent.

    Returns ``output_pdf``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from .report_inputs import load_report_inputs, select_report_samples

    bundle, sample_labels, sample_colors = load_report_inputs(histograms_pickle)
    bundle, sample_labels, sample_colors = select_report_samples(
        bundle, sample_labels, sample_colors, reference_label=reference_label, include_baselines=include_baselines
    )
    selection = selection.replace("-", "_")
    from .definitions import WORKING_POINTS

    if working_point not in WORKING_POINTS:
        raise ValueError(f"Unknown working point: {working_point!r}")
    point = None if working_point == "very_loose" else working_point
    proto_key, kf_key = (level_key(base, selection, point) for base in ("proto", "kf"))
    matching = tuple(bundle.get('working_points', {}).get(working_point, WORKING_POINTS[working_point]))

    meta = bundle["meta"]
    eval_kwargs = bundle["eval_kwargs"]
    samples = bundle["samples"]
    track_stats = bundle["track_stats"]
    hists = bundle["hists"]

    pipeline_samples = [s for s in samples if s not in ("truth", "reference")]
    pattern_reco_samples = (["reference"] if "reference" in hists else []) + pipeline_samples
    fitting_samples = (["truth"] if "truth" in hists else []) + pattern_reco_samples
    for sample in fitting_samples:
        for key in (proto_key, kf_key):
            if key not in hists[sample]:
                raise ValueError(f"Particle selection {selection!r} is unavailable for {sample}: missing {key}")
    particle_caption = _particle_caption(bundle, selection)
    matching_caption = f"Matching: {working_point.replace('_', ' ')}; purity {matching[0]:g}"
    matching_caption += f", completeness {matching[0]:g}" if matching[1] else "; no completeness cut"
    proto_track_caption = _proto_track_caption(bundle)
    proto_caption = particle_caption + '\n' + proto_track_caption + '\n' + matching_caption
    kf_track_caption = (
        "Tracks: fitted; "
        rf"$p_T > {bundle.get('provenance', {}).get('reco_pt_cut', RECO_PT_CUT):g}$ GeV, "
        rf"nHits $\geq {eval_kwargs['min_measurements']}$"
    )
    kf_caption = particle_caption + '\n' + kf_track_caption + '\n' + matching_caption
    fit_key = level_key("fit", selection, point)
    has_fit = all(fit_key in hists[s] for s in fitting_samples)

    output_pdf = Path(output_pdf)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(_RCPARAMS), PdfPages(output_pdf) as pdf:
        _add_title_page(
            pdf,
            meta,
            eval_kwargs,
            samples,
            track_stats,
            sample_labels,
            bundle.get("pipelines"),
            bundle.get("provenance"),
            {
                s: {proto_key: c[proto_key]}
                for s, c in bundle.get("prefit_classification", {}).items()
                if proto_key in c
            },
            selection,
            particle_caption,
            omitted_fit=not has_fit,
            matching=matching,
        )

        proto_counts = kf_counts = None
        if all(track_stats[s].get("per_event") for s in fitting_samples):
            count_caption = (
                f"Report particle selection: {selection.replace('_', '-')}\n"
                "Collection counts; no truth-match requirement"
            )
            proto_counts = (track_stats, fitting_samples, count_caption + "\n" + proto_track_caption)
            kf_counts = (track_stats, fitting_samples, count_caption + "\n" + kf_track_caption)

        efficiency_pt_min = (bundle.get("selections", {}).get(selection) or {}).get("ptMin", eval_kwargs["pt_min_gev"])

        has_pileup = all(
            track_stats[s].get('per_event') and all('n_pileup' in event for event in track_stats[s]['per_event'])
            for s in fitting_samples
        )
        if has_pileup:
            _add_pileup_page(
                pdf, track_stats, fitting_samples, sample_labels, sample_colors, proto_track_caption, kf_track_caption
            )

        proto_hists = {s: hists[s][proto_key] for s in pattern_reco_samples}
        proto_quality = {s: hists[s][proto_key] for s in fitting_samples}
        for sample, histograms in proto_quality.items():
            if 'table_trackeff_vs_pT' in histograms:
                _add_prefit_table(
                    pdf,
                    histograms,
                    sample_labels[sample],
                    bundle['inclusive_native_statistics'][sample][proto_key],
                    proto_caption,
                    eval_kwargs['num_events'],
                )
        if not all(
            all(f'{metric}_vs_eta' in h for metric in ('completeness', 'purity')) for h in proto_quality.values()
        ):
            proto_quality = None
        truth_quality = bundle.get('provenance', {}).get('quality_coordinates') == 'truth'
        # Efficiency only: the proto fakeRatio/duplicationRatio histograms are always empty (title page counts).
        _add_ratio_page(
            pdf,
            proto_hists,
            pattern_reco_samples,
            "proto",
            "Pattern Recognition metrics",
            sample_labels,
            sample_colors,
            metrics=_RATIO_METRICS[:1],
            caption=proto_caption,
            multiplicity=None if has_pileup else proto_counts,
            efficiency_pt_min=efficiency_pt_min,
            matching_quality=None if truth_quality else proto_quality,
        )
        if truth_quality and proto_quality is not None:
            _add_matching_quality_page(
                pdf,
                proto_quality,
                fitting_samples,
                sample_labels,
                sample_colors,
                'proto',
                proto_caption,
                variables=('eta', 'pT'),
            )

        if all('proto_measurements' in track_stats[s] for s in fitting_samples):
            measurement_caption = proto_track_caption + '\nCollection counts; no truth-match requirement'
            if 'truth' in fitting_samples:
                measurement_caption += '\nTruth baseline particles: ' + _particle_caption(
                    bundle, 'technical'
                ).removeprefix('Particles: ')
            _add_measurement_page(pdf, track_stats, fitting_samples, sample_labels, sample_colors, measurement_caption)
        kf_hists = {s: hists[s][kf_key] for s in fitting_samples}
        _add_ratio_page(
            pdf,
            kf_hists,
            pattern_reco_samples,
            "kf",
            "Pattern recognition metrics",
            sample_labels,
            sample_colors,
            caption=kf_caption,
            multiplicity=None if has_pileup else kf_counts,
            efficiency_pt_min=efficiency_pt_min,
        )
        if all('completeness_vs_eta' in kf_hists[s] for s in fitting_samples):
            _add_matching_quality_page(pdf, kf_hists, fitting_samples, sample_labels, sample_colors, 'kf', kf_caption)

        provenance = bundle.get('provenance', {})
        windows = provenance.get('resolution_windows', {}) if selection == 'technical' and point is None else {}
        for name, (lo, hi) in windows.items():
            key = 'window:' + name
            profiles = {s: hists[s][key] for s in fitting_samples}
            _add_resolution_page(
                pdf,
                profiles,
                fitting_samples,
                f'Resolutions, truth pT {lo:g}–{hi:g} GeV',
                sample_labels,
                sample_colors,
                caption=kf_caption,
            )
        if has_fit and not windows:
            fit_hists = {s: hists[s][fit_key] for s in fitting_samples}
            _add_residual_page(
                pdf,
                fit_hists,
                fitting_samples,
                "Residual distributions",
                sample_labels,
                sample_colors,
                caption=kf_caption,
            )
            _add_resolution_page(
                pdf, fit_hists, fitting_samples, "Resolutions", sample_labels, sample_colors, caption=kf_caption
            )

        profile_key = 'kf_profile'
        cuts = provenance.get('fit_selection', {})
        if all(key in cuts and cuts[key] is None for key in ('max_holes', 'max_outliers')):
            profile_key = 'kf'
        if all(profile_key in hists[s] for s in fitting_samples):
            profiles = {s: hists[s][profile_key] for s in fitting_samples}
            caption = kf_track_caption + '\nDetector content before hole and outlier cuts'
            for region in _SUBREGIONS:
                if region != 'full' and not all(f'{region}_nMeasurements_vs_eta' in h for h in profiles.values()):
                    continue
                _add_quality_page(pdf, profiles, fitting_samples, region, sample_labels, sample_colors, caption=caption)

    return output_pdf
