#!/usr/bin/env python
"""CLI wrapper over tracking_core.eval.dump_eval_histograms.

Runs the (expensive) ODD KF chain once and pickles its histograms, for
later, ACTS-free rendering via make_report.py -- decouples report-styling
iteration from rerunning the Sequencer.

Usage::

    uv run python packages/tracking_core/scripts/run_eval.py \\
      --predictions-dir outputs/acorn \\
      --hits-dir <data_dir>/ttbar_pu0_tracker_hits/data/ttbar_pu0_tracker_hits \\
      --particles-dir <data_dir>/ttbar_pu0_particles/data/ttbar_pu0_particles \\
      --tracks-dir <data_dir>/ttbar_pu0_tracks/data/ttbar_pu0_tracks \\
      --geoid-map config/geoid_map.csv.zst \\
      --odd-json config/odd.json.zst \\
      --material-map config/material_map.json.zst \\
      --output outputs/acorn/histograms.pkl \\
      --num-events 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tracking_core.cli import add_eval_args, eval_kwargs


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, help='Required when evaluating the input sample.')
    parser.add_argument("--hits-dir", required=True, type=Path)
    parser.add_argument("--particles-dir", required=True, type=Path)
    parser.add_argument(
        "--tracks-dir",
        type=Path,
        default=None,
        help="ColliderML 'tracks' object directory -- when given, adds a "
        "'reference' sample scored from ColliderML's own published tracks "
        "(not all ColliderML samples ship these)",
    )
    parser.add_argument("--geoid-map", required=True, type=Path)
    parser.add_argument("--odd-json", required=True, type=Path)
    parser.add_argument(
        "--material-map",
        type=Path,
        default=None,
        help="gen3 JSON material map (.json/.json.gz/.json.zst -- e.g. "
        "config/material_map.json.zst) -- without it, the KF fit's "
        "multipleScattering/energyLoss corrections are inert",
    )
    parser.add_argument("--output", required=True, type=Path, help="output histograms pickle")
    parser.add_argument(
        "--event-map",
        type=Path,
        default=None,
        help="a ColliderML-split event_map.json with a 'position_to_event_id' "
        "map (e.g. as shipped next to a non-contiguous/reindexed event "
        "selection) -- when given, predictions_dir's event_id column is "
        "matched against the ORIGINAL event id for each Sequencer position "
        "instead of the position itself. Only needed when predictions_dir "
        "was produced against such a selection; a contiguous slice starting "
        "at event 0 needs no remap.",
    )
    add_eval_args(parser)
    parser.add_argument(
        "--summary-output", type=Path, help="Summary JSON path (default: summary.json beside --output)."
    )
    parser.add_argument("--report-output", type=Path, help="Render the existing technical-selection PDF report.")
    args = parser.parse_args(argv)
    if args.num_events is None:
        parser.error("--num-events / --events is required for direct evaluation.")

    from tracking_core.eval import dump_eval_histograms

    event_id_remap = None
    if args.event_map is not None:
        import json

        position_to_event_id = json.loads(args.event_map.read_text())["position_to_event_id"]
        event_id_remap = {int(position): event_id for position, event_id in position_to_event_id.items()}

    output_pickle = dump_eval_histograms(
        predictions_dir=args.predictions_dir,
        hits_dir=args.hits_dir,
        particles_dir=args.particles_dir,
        tracks_dir=args.tracks_dir,
        geoid_map=args.geoid_map,
        odd_json=args.odd_json,
        output_pickle=args.output,
        material_map=args.material_map,
        event_id_remap=event_id_remap,
        **eval_kwargs(args),
    )
    from tracking_core.summary import write_summary

    write_summary(output_pickle, args.summary_output or args.output.parent / "summary.json")
    if args.report_output is not None:
        from tracking_core.report import render_report

        render_report(output_pickle, args.report_output)
    print(f"wrote {output_pickle}")


if __name__ == "__main__":
    main()
