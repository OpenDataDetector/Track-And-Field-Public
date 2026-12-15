"""Plot pre-fit and fitted efficiencies and tabulate inclusive rates for the PU200 GNN track builders."""

import argparse
import json
from pathlib import Path

from matplotlib.lines import Line2D

from figscripts.utils import diffeff, plot_helpers, style
from figscripts.utils.model_names import CKF_TRACKS
from figscripts.utils.report_data import efficiency_bins, load_snapshot, rebin_counts

BUILDER_LINES = {"FastWalkthrough": "-", "CC&JR": "--", "Pure CC": ":"}
RESULTS = Path(__file__).resolve().parents[2] / "results"


def efficiency_figure(data, count_field, stage, output, snapshot, level, reference_label):
    plt = style.setup()
    fig, axes = plt.subplots(1, 2, sharey=True)
    color = style.COLOURS["acorn"]
    handles = []
    (gnn,) = [m for m in snapshot["models"] if m.get("artifact_id") == data["checkpoint"]]
    (published,) = [m for m in snapshot["models"] if m["family"] == "reference"]
    for builder in data["builders"]:
        line = BUILDER_LINES[builder["name"]]
        handles.append(Line2D([], [], color=color, lw=1.3, ls=line, label=builder["name"]))
        for axis, histogram in zip(axes, diffeff.HISTOGRAMS, strict=True):
            key = histogram.removeprefix("trackeff_vs_")
            reference = gnn["histograms"][f"{level}[physics]@tight/{histogram}"]
            edges = reference["edges"]
            accepted = reference["accepted"] if builder["name"] == "FastWalkthrough" else builder[count_field][key]
            bins = rebin_counts(
                dict(lo=edges[:-1], hi=edges[1:], total=reference["total"], accepted=accepted), factor=1
            )
            diffeff.draw_efficiency(axis, bins, histogram, color=color, ls=line)
    reference_color = style.COLOURS["reference"]
    for axis, histogram in zip(axes, diffeff.HISTOGRAMS, strict=True):
        h = published["histograms"][f"{level}[physics]@tight/{histogram}"]
        common = gnn["histograms"][f"{level}[physics]@tight/{histogram}"]
        if h["edges"] != common["edges"] or h["total"] != common["total"]:
            raise ValueError(f"Published reference and builder bins differ for {level}/{histogram}")
        diffeff.draw_efficiency(axis, efficiency_bins(h), histogram, color=reference_color)
    handles.append(Line2D([], [], color=reference_color, lw=1.3, label=reference_label))
    diffeff.label_efficiency_axes(axes)
    axes[0].set(ylabel=f"Physics efficiency [%] · {stage.lower()}", ylim=(0.65, 0.92))
    style.percent_axis(axes[0])
    style.finish_comparison(fig, handles, event_count=len(snapshot['events']), height=3.5)
    fig.savefig(output)
    plt.close(fig)


def render(data, output):
    output.mkdir(parents=True, exist_ok=True)
    pre = load_snapshot(RESULTS / "pattern-recognition/counts.json.zst")
    if len(pre["events"]) != data["events"]:
        raise ValueError("Published reference snapshots must use the same paper cohort")
    for snapshot, level, field, stage, filename, label in [
        (pre, "proto", "prefit_accepted", "Tracks", "gnn_track_builders_prefit.pdf", CKF_TRACKS),
        (pre, "kf", "accepted", "Fitted tracks", "gnn_track_builders.pdf", f"{CKF_TRACKS} (refit)"),
    ]:
        efficiency_figure(data, field, stage, output / filename, snapshot, level, label)
    table = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Loose DM [\%]} & \multicolumn{1}{c}{Tight DM [\%]} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}",
        r"Stage & Track builder & Efficiency & Fake rate & Duplicate rate & Efficiency \\",
    ]
    for stage, label in (("proto", "Tracks"), ("kf", "Fitted tracks")):
        table.append(r"\midrule")
        for index, builder in enumerate(data["builders"]):
            group = rf"\multirow{{{len(data['builders'])}}}{{*}}{{{label}}}" if index == 0 else ""
            fields = [group, builder["name"].replace("&", r"\&")]
            for key in ("@very_loose/efficiency", "@very_loose/fake_rate", "@very_loose/duplicate_rate", "/efficiency"):
                accepted, total = builder["rates"][stage + key]
                value, error = plot_helpers.ratio(dict(accepted=accepted, total=total))
                digits = 3 if key.endswith("/duplicate_rate") else 2
                fields.append(rf"${value:.{digits}f}\pm{error:.{digits}f}$")
            table.append(" & ".join(fields) + r" \\")
    (output / "gnn_track_builders.tex").write_text("\n".join([*table, r"\bottomrule", r"\end{tabular}", ""]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = RESULTS / "appendix/acorn-track-builder.json"
    render(json.loads(path.read_text()), args.output)
