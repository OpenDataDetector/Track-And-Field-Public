"""Shared evaluator arguments; importing this module needs only the standard library."""

import argparse
from collections.abc import Sequence

from .definitions import (
    DEFAULT_BFIELD_TESLA,
    DEFAULT_CHI2_CUT,
    DEFAULT_ETA_MAX,
    DEFAULT_MAX_HOLES,
    DEFAULT_MAX_OUTLIERS,
    DEFAULT_MIN_MEASUREMENTS,
    DEFAULT_PT_MIN_GEV,
    RECO_PT_CUT,
    SELECTIONS,
    WORKING_POINTS,
)


def add_eval_args(
    parser: argparse.ArgumentParser,
    *,
    num_events: int | None = None,
    num_threads: int = 4,
    min_measurements: int = DEFAULT_MIN_MEASUREMENTS,
    selections: Sequence[str] = SELECTIONS,
    working_points: bool = True,
) -> None:
    """Add common evaluation options with the eval-checkout defaults."""
    group = parser.add_argument_group("ACTS evaluation")
    group.add_argument(
        "--num-events",
        "--events",
        type=int,
        default=num_events,
        help="Number of events to evaluate after --skip-events.",
    )
    group.add_argument(
        "--num-threads",
        "--threads",
        type=int,
        default=num_threads,
        help="ACTS Sequencer threads; affects wall time, not event selection.",
    )
    group.add_argument(
        "--skip-events",
        type=int,
        default=0,
        help="Skip this many input events, retaining original event positions for remapping.",
    )
    group.add_argument("--pt-min-gev", type=float, default=DEFAULT_PT_MIN_GEV, help="Minimum truth-particle pT in GeV.")
    group.add_argument("--eta-max", type=float, default=DEFAULT_ETA_MAX, help="Maximum absolute truth-particle eta.")
    group.add_argument("--bfield-tesla", type=float, default=DEFAULT_BFIELD_TESLA, help="Solenoid field in tesla.")
    group.add_argument('--chi2-cut', type=float, default=DEFAULT_CHI2_CUT, help='KF measurement chi2 rejection cut.')
    group.add_argument('--reco-pt-min-gev', type=float, default=RECO_PT_CUT)
    group.add_argument(
        '--max-holes', type=int, default=DEFAULT_MAX_HOLES, help='Final fitted-track hole cap (default: %(default)s).'
    )
    group.add_argument(
        '--max-outliers',
        type=int,
        default=DEFAULT_MAX_OUTLIERS,
        help='Final fitted-track outlier cap (default: %(default)s).',
    )
    group.add_argument(
        '--samples',
        nargs='+',
        choices=('truth', 'input', 'reference'),
        help='Samples to reconstruct; default truth/input plus reference when supplied.',
    )
    group.add_argument(
        '--resolution-window',
        nargs=2,
        type=float,
        action='append',
        metavar=('MIN', 'MAX'),
        help='Additional truth-pT window in GeV; repeat for multiple windows, using inclusive matching.',
    )
    group.add_argument(
        '--prefit-pt-table',
        action='store_true',
        help='Collect the pre-fit metrics table in truth-pT bins with edges 1, 2, 5, 10, 15, 20, 50 GeV.',
    )
    group.add_argument(
        "--min-measurements",
        type=int,
        default=min_measurements,
        help="Minimum measurements for technical-selection particles and reconstructed tracks.",
    )
    group.add_argument(
        "--selections",
        nargs="+",
        choices=SELECTIONS,
        default=list(selections),
        help="Particle selections; technical is always retained for fit diagnostics.",
    )
    group.add_argument(
        "--working-points",
        action=argparse.BooleanOptionalAction,
        default=working_points,
        help="Also evaluate loose, tight and perfect matching; otherwise use very loose only.",
    )


def eval_kwargs(args: argparse.Namespace) -> dict:
    """Translate shared options to dump_eval_histograms keywords; fixtures may resolve num_events afterwards."""
    return {
        "num_events": args.num_events,
        "num_threads": args.num_threads,
        "skip_events": args.skip_events,
        "pt_min_gev": args.pt_min_gev,
        "eta_max": args.eta_max,
        "bfield_tesla": args.bfield_tesla,
        "min_measurements": args.min_measurements,
        "selections": args.selections,
        "working_points": WORKING_POINTS if args.working_points else None,
        'chi2_cut': args.chi2_cut,
        'reco_pt_min_gev': args.reco_pt_min_gev,
        'max_holes': args.max_holes,
        'max_outliers': args.max_outliers,
        'samples': args.samples,
        'resolution_windows': {f'{lo:g}-{hi:g}': (lo, hi) for lo, hi in (args.resolution_window or [])},
        'prefit_pt_table': args.prefit_pt_table,
    }
