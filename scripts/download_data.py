"""Prime the colliderml cache for one or more configs.

Usage:
    python scripts/download_data.py --config-ids ttbar_pu0 ggf_pu200 --max-events 5000
"""

from __future__ import annotations

import argparse

import colliderml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config-ids",
        nargs="+",
        default=["ttbar_pu0"],
        help="One or more <channel>_<pileup> configs (e.g. ttbar_pu0, ggf_pu200).",
    )
    ap.add_argument("--max-events", type=int, default=1000)
    args = ap.parse_args()

    for cid in args.config_ids:
        print(f"\n== {cid} (max_events={args.max_events}) ==")
        frames = colliderml.load(cid, max_events=args.max_events)
        for k, v in frames.items():
            print(f"  {k:16s}  rows={v.height:6d}  cols={v.width:3d}")


if __name__ == "__main__":
    main()
