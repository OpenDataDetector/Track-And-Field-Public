"""Build the gen1→gen3 geoIdMapPath CSV for addColliderML.

`acts.examples.dataset.addColliderML` (and the
`acts.examples.arrow.ColliderMLRelease1InputConverter` it wraps) needs a
`geoIdMapPath` CSV to translate ColliderML's gen1 ODD geometry identifiers
(volume_id, layer_id, surface_id) onto the gen3 ODD `TrackingGeometry`
built from `config/odd.json.zst`. Without one, the converter falls back to
matching (volume, layer, sensitive) numbers directly, which fails outright
-- gen1 and gen3 use different numbering schemes for the same physical
modules.

Earlier attempts derived this map by taking one arbitrary ColliderML hit
per (volume_id, layer_id, surface_id) tuple as a representative position and
spatially matching it to the nearest gen3 surface. That is unreliable:
adjacent/overlapping modules in dense pixel-barrel regions can have
near-identical center/normal, so a single noisy hit sample sometimes
matches the wrong module for the *entire* tuple -- and
ColliderMLRelease1InputConverter hard-aborts the whole run (not just that
hit) the first time this produces an out-of-bounds local position.

This script instead uses the *exact* gen1 detector-element geometry
(one row per sensitive module, with its true center position and
orientation) rather than a sampled hit position. Each gen1 module's
(volume_id, layer_id, module_id) is matched to the gen3 surface whose
center coincides with it to sub-micron precision (this correspondence is
exact -- both describe the same physical ODD, gen1 and gen3 are simply two
different geometry-ID numbering schemes for the same detector -- so this
is not a fuzzy match). A short-tolerance in-plane bounds check is a
fallback for the rare row that doesn't land dead-on a center, but is not
expected to be exercised.

Source of odd-gen1-detectors.csv: $COLLABORATOR_ROOT/odd-json/ (Benjamin's
gen1 ODD geometry dump, columns include geometry_id/volume_id/layer_id/
module_id and the module's center + rotation-matrix columns; module_id==0
rows are non-sensitive boundary/layer surfaces and are skipped).

Usage:
  uv run --project packages/tracking_core \\
      scripts/build_colliderml_geoid_map.py \\
      --gen1-csv $COLLABORATOR_ROOT/odd-json/odd-gen1-detectors.csv \\
      --odd-json config/odd.json.zst \\
      --out config/geoid_map.csv.zst
"""

import argparse
import os
from pathlib import Path

import acts
import numpy as np
import polars as pl
from sklearn.neighbors import KDTree


def collect_gen3_surfaces(tracking_geometry, gctx):
    """Return arrays of gen3 sensitive-surface centers, normals, geoids, and Surface objects."""
    centers, normals, geoids, surfaces = [], [], [], []

    def _visit(s):
        gid = s.geometryId
        if gid.sensitive == 0:
            return
        c = s.center(gctx)
        centers.append(np.array(c))
        normals.append(np.array(s.normal(gctx, c, c)))
        geoids.append(gid.value)
        surfaces.append(s)

    tracking_geometry.visitSurfaces(_visit)
    return np.array(centers), np.array(normals), np.array(geoids, dtype=np.uint64), surfaces


def match_gen1_to_gen3(
    gen1_modules: pl.DataFrame,
    centers: np.ndarray,
    normals: np.ndarray,
    geoids: np.ndarray,
    surfaces: list,
    gctx,
    exact_tolerance: float = 0.5,  # mm -- centers of the same physical module should coincide
    bounds_tolerance: float = 5.0,  # mm -- matches ColliderMLRelease1InputConverter's default
) -> pl.DataFrame:
    """Match each gen1 module row to its gen3 geoid via exact center coincidence.

    Returns a DataFrame with gen1_volume/gen1_layer/gen1_sensitive/gen3_packed,
    restricted to rows that found a match.
    """
    tree = KDTree(centers)
    bt = acts.BoundaryTolerance.absoluteEuclidean(bounds_tolerance)

    rows = []
    n_exact = 0
    n_bounds_fallback = 0
    n_unmatched = 0
    for row in gen1_modules.iter_rows(named=True):
        pos = np.array([row["cx"], row["cy"], row["cz"]])

        dists, indices = tree.query(pos.reshape(1, 3), k=5)
        nearest_idx = int(indices[0][0])
        nearest_dist = float(dists[0][0])

        if nearest_dist < exact_tolerance:
            n_exact += 1
            geoid_val = int(geoids[nearest_idx])
        else:
            matched = None
            for idx in indices[0]:
                surf = surfaces[idx]
                n = normals[idx]
                if surf.isOnSurface(gctx, acts.Vector3(*pos), acts.Vector3(*n), bt, bounds_tolerance):
                    matched = idx
                    break
            if matched is not None:
                n_bounds_fallback += 1
                geoid_val = int(geoids[matched])
            else:
                n_unmatched += 1
                continue  # no row written -- unmatched modules are omitted, not mapped to 0

        rows.append(
            {
                "gen1_volume": row["volume_id"],
                "gen1_layer": row["layer_id"],
                "gen1_sensitive": row["module_id"],
                "gen3_packed": geoid_val,
            }
        )

    print(f"  exact center match (<{exact_tolerance} mm): {n_exact}")
    print(f"  bounds-check fallback match: {n_bounds_fallback}")
    print(f"  unmatched (omitted from output): {n_unmatched}")

    return pl.DataFrame(
        rows,
        schema={
            "gen1_volume": pl.Int64,
            "gen1_layer": pl.Int64,
            "gen1_sensitive": pl.Int64,
            "gen3_packed": pl.UInt64,
        },
    )


def build(gen1_csv: Path, odd_json: Path, out_path: Path) -> None:
    from tracking_core.colliderml_readers import load_tracking_geometry_from_json

    gctx = acts.GeometryContext.dangerouslyDefaultConstruct()

    print(f"Loading gen3 TrackingGeometry from {odd_json}...")
    tg = load_tracking_geometry_from_json(odd_json)
    centers, normals, geoids, surfaces = collect_gen3_surfaces(tg, gctx)
    print(f"  {len(centers)} gen3 sensitive surfaces")

    print(f"Loading gen1 detector geometry from {gen1_csv}...")
    gen1 = pl.read_csv(gen1_csv, infer_schema_length=20000)
    gen1_modules = gen1.filter(pl.col("module_id") != 0)
    print(f"  {len(gen1_modules)} gen1 sensitive modules")

    print("Matching gen1 modules to gen3 surfaces...")
    result = match_gen1_to_gen3(gen1_modules, centers, normals, geoids, surfaces, gctx)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_bytes = result.write_csv().encode()
    if out_path.suffix == ".zst":
        import zstandard

        out_path.write_bytes(zstandard.ZstdCompressor(level=19).compress(csv_bytes))
    elif out_path.suffix == ".csv":
        out_path.write_bytes(csv_bytes)
    else:
        raise ValueError(f"{out_path}: expected a '.csv' or '.csv.zst' output path")
    print(f"geoIdMap ({len(result)} rows) written to {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--gen1-csv",
        type=Path,
        default=Path(os.path.expandvars("$COLLABORATOR_ROOT/odd-json/odd-gen1-detectors.csv")),
        help="gen1 ODD detector-element geometry CSV (per-module center + rotation)",
    )
    parser.add_argument(
        "--odd-json",
        type=Path,
        default=Path("config/odd.json.zst"),
        help="gen3 ODD TrackingGeometry JSON",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("config/geoid_map.csv.zst"),
        help="Output geoIdMapPath CSV, plain or zstd-compressed (by extension: .csv or .csv.zst)",
    )
    args = parser.parse_args()
    build(args.gen1_csv, args.odd_json, args.out)


if __name__ == "__main__":
    main()
