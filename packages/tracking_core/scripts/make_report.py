#!/usr/bin/env python
"""CLI wrapper over tracking_core.report.render_report.

Renders a PDF from histograms dumped by run_eval.py -- no ACTS/pyacts
import, so this is fast to rerun while iterating on plot styling.

Usage::

    uv run python packages/tracking_core/scripts/make_report.py \\
      --input outputs/acorn/histograms.pkl \\
      --output-pdf outputs/acorn/report.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage=("%(prog)s [-h] --input PATH [LABEL] [--input PATH [LABEL] ...] --output-pdf OUTPUT_PDF"),
    )
    parser.add_argument(
        "--input",
        nargs="+",
        action="append",
        required=True,
        metavar="VALUE",
        help="histogram bundle with optional label (defaults to implementation metadata); repeat to overlay runs",
    )
    parser.add_argument("--output-pdf", required=True, type=Path)
    parser.add_argument(
        "--selection",
        choices=("technical", "physics", "physics_hs", "physics-hs"),
        default="technical",
        help="One particle selection per report (default: technical).",
    )
    parser.add_argument("--reference-label", help="Input label to use as the ratio reference.")
    parser.add_argument(
        "--working-point",
        choices=("very_loose", "loose", "tight", "perfect"),
        default="very_loose",
        help="Matching working point for every scored report page.",
    )
    parser.add_argument("--omit-baselines", action="store_true", help="Omit Truth and the stored ColliderML reference.")
    args = parser.parse_args()
    if any(len(item) not in (1, 2) for item in args.input):
        parser.error("each --input requires PATH and an optional LABEL")
    if any(len(item) == 2 and not item[1].strip() for item in args.input):
        parser.error("input labels must be nonempty")

    from tracking_core.report import render_report

    inputs = [(Path(item[0]), item[1] if len(item) == 2 else None) for item in args.input]
    try:
        output_pdf = render_report(
            inputs,
            args.output_pdf,
            selection=args.selection.replace("-", "_"),
            working_point=args.working_point,
            reference_label=args.reference_label,
            include_baselines=not args.omit_baselines,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"wrote {output_pdf}")


if __name__ == "__main__":
    main()
