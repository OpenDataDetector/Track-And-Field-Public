"""Regenerate baselines/acorn/models/colliderml_meanrms_80000evts.triplets.pruned_f32.root
from the original upstream module map.

The upstream artifact (colliderml_meanrms_80000evts.triplets.root, ~256 MB)
is 75 columns of float64, but acorn's PyModuleMap.get_module_features()
(acorn/stages/graph_construction/models/py_module_map.py) only ever reads a
union of 44 of them across all three supported module_map.method values
(minmax, meanrms, hybrid) -- the rest are build-time-only diagnostics
(*_equal_min_max flags, MMG_min_version) or raw accumulators
(*sum/*sumSq, superseded by the *_mean/*_rms columns already in the file).

Dropping those 31 unused columns and downcasting the remaining float64 stat
columns to float32 (they're mean/RMS cut thresholds, not raw hit-level data
-- max relative error from the downcast measured at ~6e-8, i.e. plain
float32 rounding) takes the file from ~256 MB to ~88 MB. Verified
byte-for-byte identical predicted_track_id output against the original file
on a real 4-event ttbar_pu0 run before adopting this.

Usage:
    uv run --no-sync python baselines/acorn/scripts/build_pruned_module_map.py \\
        <path-to-original>.triplets.root
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import uproot

OUT_PATH = Path(__file__).resolve().parent.parent / "models" / "colliderml_meanrms_80000evts.triplets.pruned_f32.root"

# Module identifiers (uint64/uint32) are kept at full precision; only the
# float64 statistics columns get downcast to float32.
FEATURES_DOUBLET = ["z0", "dphi", "phiSlope", "deta"]
FEATURES_TRIPLET = ["diff_dydx", "diff_dzdr"]

KEEP = ["Module1", "Module2", "Module3", "Occurence"]
for feat in FEATURES_DOUBLET:
    for suffix in ("12", "23"):
        KEEP += [f"{feat}_{suffix}_mean", f"{feat}_{suffix}_rms"]
        KEEP += [f"{feat}min_{suffix}", f"{feat}max_{suffix}"]
for feat in FEATURES_TRIPLET:
    KEEP += [f"{feat}_mean", f"{feat}_rms", f"{feat}_min", f"{feat}_max"]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <path-to-original-triplets.root>")
    src = Path(sys.argv[1])

    f = uproot.open(src)
    t = f["TreeModuleTriplet"]
    all_branches = set(t.keys())
    missing = set(KEEP) - all_branches
    if missing:
        raise SystemExit(f"expected branches missing from source file: {missing}")
    print(f"keeping {len(KEEP)} of {len(all_branches)} branches")

    arrays = t.arrays(KEEP, library="np")
    arrays32 = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in arrays.items()}

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with uproot.recreate(OUT_PATH, compression=uproot.ZLIB(1)) as fout:
        fout["TreeModuleTriplet"] = arrays32

    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB, from {src.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
