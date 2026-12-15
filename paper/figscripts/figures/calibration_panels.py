"""Main-body and appendix figures for the two calibration scans: truth pT >= 1 GeV and truth pT >= 10 GeV."""

import argparse
from pathlib import Path

from figscripts.utils import style
from figscripts.utils.calibration_plot import draw_panel
from figscripts.utils.calibration_scan import RESULTS, figure_settings, load_points, load_scan
from figscripts.utils.model_names import CKF_TRACKS
from figscripts.utils.report_data import load_snapshot

# One quantity in both panels: tight DM efficiency at pT >= 1 GeV and at pT >= 10 GeV.
MAIN = ((0, "proto", "tight"), (1, "proto", "tight"))
PANELS = [(stage, match) for stage in ("proto", "kf") for match in ("very_loose", "tight")]
# Two rows at most: loose DM before and after the fit; tight DM before the fit is in MAIN.
APPENDIX = tuple((cohort, stage, "very_loose") for stage in ("proto", "kf") for cohort in (0, 1))


def load_cohorts():
    points = load_points()
    inclusive, high = (load_scan(name, points) for name in ("inclusive", "highpt"))
    if high["models"] != inclusive["models"] or high["assignment_policy"] != inclusive["assignment_policy"]:
        raise ValueError("Incompatible calibration inputs")
    if inclusive["assignment_policy"] != "shared":
        raise ValueError("The calibration figures require the shared-assignment scan")
    # The CKF reference of each cohort is scored on that cohort's events (reference_provenance in the JSON).
    for cohort in (inclusive, high):
        counts = cohort["reference"]
        cohort["reference"] = {}
        for stage, match in PANELS:
            level = stage + ("@tight" if match == "tight" else "")
            pairs = [counts[level + "/" + metric] for metric in ("fake_ratio", "efficiency")]
            cohort["reference"]["technical", stage, match] = [100 * n / d for n, d in pairs]
    config = figure_settings()
    registry = load_snapshot(RESULTS.parents[1] / "models/manifest.json")["artifacts"]
    for cohort in (inclusive, high):
        cohort["chosen"] = set(config["chosen"])
        if cohort["chosen"] - {r["point"]["id"] for r in cohort["results"]}:
            raise ValueError("Configured calibration point is absent from this cohort")
        cohort["steps"] = {}
        for model, (artifact, digest) in cohort["models"].items():
            checkpoint = registry[artifact]
            if checkpoint["sha256"] != digest:
                raise ValueError(f"Calibration checkpoint digest differs for {model}")
            if model != "acorn":
                cohort["steps"][model] = checkpoint["training"]["global_step"]
    return inclusive, high


def select_series(cohort, names):
    def key(point):
        return point["decoder"] if point["model"] == "acorn" else point["model"]

    available = {key(row["point"]) for row in cohort["results"]}
    if not names or set(names) - available:
        raise ValueError(f"Unknown or empty calibration series selection: {names}")
    rows = [row for row in cohort["results"] if key(row["point"]) in names]
    return dict(cohort, results=rows, chosen=cohort["chosen"] & {r["point"]["id"] for r in rows})


def compose(panels, cohorts):
    plt = style.setup()
    plt.rcParams["savefig.bbox"] = None
    rows = len(panels) // 2
    legend_space = 0.25 if panels == APPENDIX else 0.15
    height = 2.15 * rows + 1.16 + legend_space
    fig, axes = plt.subplots(rows, 2, figsize=(style.PAGE, height), squeeze=False)
    fig.subplots_adjust(
        left=0.11 if panels == MAIN else 0.085,
        right=0.98,
        top=1 - (0.40 if panels == MAIN else 0.60) / height,
        bottom=(0.75 + legend_space) / height,
        hspace=0.63,
        wspace=0.34 if panels == MAIN else 0.25,
    )
    shared = {}
    series = set(figure_settings()["main" if panels == MAIN else "appendix"])
    for ax, (index, stage, match) in zip(axes.flat, panels, strict=True):
        cohort = select_series(cohorts[index], series)
        inset_box = (0.42, 0.49, 0.56, 0.45) if panels == MAIN and index == 1 else None
        for handle in draw_panel(ax, cohort, stage, match, high_pt=bool(index), inset_box=inset_box):
            shared[handle.get_label()] = handle
        # The second scan has its own threshold, truth pT >= 10 GeV with no upper limit. It is not the high pT of the
        # paper (8.1 to 100 GeV), so every label states the threshold.
        threshold = rf"Truth $p_{{\mathrm{{T}}}} \geq {10 if index else 1}$ GeV"
        step = "Tracks" if stage == "proto" else "Fitted tracks"
        matching = "Loose DM" if match == "very_loose" else "Tight DM"
        if panels == MAIN:
            ax.set_ylabel(f"{matching} track efficiency [%]\n" + threshold)
        else:
            ax.set_title(f"{step} · {matching} efficiency\n{threshold}", fontsize=8)
            if ax not in axes[:, 0]:
                ax.set_ylabel("")
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Loose DM fake rate [%]", fontsize=8)
        ax.yaxis.label.set_size(8)
    if panels == MAIN:
        bottom = 5 * (axes[0, 0].get_ylim()[0] // 5)
        axes[0, 0].set_yticks(range(int(bottom), 101, 5))
        axes[0, 0].set_ylim(bottom=bottom)
    labels = [key for key in shared if key not in (CKF_TRACKS, "Chosen point")] + [CKF_TRACKS, "Chosen point"]
    fig.legend(
        [shared[k] for k in labels],
        labels,
        loc="lower center",
        ncols=4,
        fontsize=7,
        handlelength=1.1,
        columnspacing=1.2,
        handletextpad=0.35,
        bbox_to_anchor=(0.5, 0.02 / height),
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cohorts = load_cohorts()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, panels in (("main", MAIN), ("appendix", APPENDIX)):
        fig = compose(panels, cohorts)
        fig.savefig(args.output / f"calibration_{name}.pdf", bbox_inches=None)
        style.plt.close(fig)


if __name__ == "__main__":
    main()
