"""Build a (cml_volume, cml_layer, cml_surface) → acts_geoid lookup table.

For each unique (volume_id, layer_id, surface_id) tuple found in a ColliderML
tracker_hits parquet shard, this script probes the ODD gen3 TrackingGeometry
(loaded from config/odd.json.zst) to find the matching sensitive surface via:

  1. KD-tree over surface center positions for fast candidate lookup.
  2. Normal-vector distance check: a hit at position p is considered on surface
     S iff  |( p - S.center ) · S.normal| < tolerance.

The result is written to a gzip-compressed CSV (surface_map.csv.gz) with columns:
  volume_id  (u8)   — ColliderML volume
  layer_id   (u16)  — ColliderML layer
  surface_id (u32)  — ColliderML surface
  geoid      (u64)  — ACTS GeometryIdentifier raw value (0 = unmapped)

Usage:
  uv run --project packages/tracking_core \\
      scripts/build_colliderml_surface_map.py \\
      --hits local_data/colliderml/.../tracker_hits/train-00000-of-01000.parquet \\
      --out  config/surface_map.csv.gz
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.neighbors import KDTree


def collect_surfaces(tracking_geometry, gctx):
    """Return arrays of surface centers, normals, and geoid values."""
    centers = []
    normals = []
    geoids = []
    surfaces_list = []

    def _visit(s):
        gid = s.geometryId
        if gid.sensitive == 0:
            return
        center_v3 = s.center(gctx)
        center = np.array(center_v3)
        normal = np.array(s.normal(gctx, center_v3, center_v3))
        centers.append(center)
        normals.append(normal)
        geoids.append(gid.value)
        surfaces_list.append(s)

    tracking_geometry.visitSurfaces(_visit)
    return (
        np.array(centers),
        np.array(normals),
        np.array(geoids, dtype=np.uint64),
        surfaces_list,
    )


def find_geoid(
    pos: np.ndarray,
    tree: KDTree,
    centers: np.ndarray,
    normals: np.ndarray,
    geoids: np.ndarray,
    k: int = 10,
    tolerance: float = 1.0,  # mm
) -> int:
    """Return the ACTS geoid raw value for the surface closest to pos.

    Queries the k nearest surface centers, then accepts the first surface whose
    normal-distance to pos is within tolerance (mm). Returns 0 if none found.
    """
    dists, indices = tree.query(pos.reshape(1, 3), k=k)
    for idx in indices[0]:
        delta = pos - centers[idx]
        normal_dist = abs(float(np.dot(delta, normals[idx])))
        if normal_dist < tolerance:
            return int(geoids[idx])
    return 0


def plot_diagnostics(result: pl.DataFrame, flat: pl.DataFrame, out_path: Path) -> None:
    """Save an r-z / x-y scatter plot coloured by mapped vs unmapped status."""
    # Join representative positions back onto the result table
    data = result.join(
        flat.select(["volume_id", "layer_id", "surface_id", "rep_x", "rep_y", "rep_z"]),
        on=["volume_id", "layer_id", "surface_id"],
        how="left",
    )

    x = data["rep_x"].to_numpy()
    y = data["rep_y"].to_numpy()
    z = data["rep_z"].to_numpy()
    r = np.sqrt(x**2 + y**2)
    mapped_mask = data["geoid"].to_numpy() != 0

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    kw_mapped = dict(s=2, alpha=0.5, linewidths=0, label="mapped")
    kw_unmapped = dict(s=2, alpha=0.5, linewidths=0, label="unmapped")

    # r-z
    ax = axes[0]
    ax.scatter(z[~mapped_mask], r[~mapped_mask], color="tab:red", **kw_unmapped)
    ax.scatter(z[mapped_mask], r[mapped_mask], color="tab:blue", **kw_mapped)
    ax.set_xlabel("z  [mm]")
    ax.set_ylabel("r  [mm]")
    ax.set_title("r–z view")
    ax.legend(markerscale=4, framealpha=0.7)

    # x-y
    ax = axes[1]
    ax.scatter(x[~mapped_mask], y[~mapped_mask], color="tab:red", **kw_unmapped)
    ax.scatter(x[mapped_mask], y[mapped_mask], color="tab:blue", **kw_mapped)
    ax.set_xlabel("x  [mm]")
    ax.set_ylabel("y  [mm]")
    ax.set_title("x–y view")
    ax.set_aspect("equal")
    ax.legend(markerscale=4, framealpha=0.7)

    n_total = len(data)
    n_mapped = int(mapped_mask.sum())
    fig.suptitle(
        f"ColliderML → ACTS surface mapping  "
        f"({n_mapped}/{n_total} mapped, {100*n_mapped/n_total:.1f}%)"
    )
    fig.tight_layout()

    plot_path = out_path.with_name(out_path.stem + "_diagnostics.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Diagnostics plot saved to {plot_path}")


def build_map(hits_path: Path, out_path: Path, odd_json: Path, k: int, tolerance: float) -> None:
    import acts
    from tracking_core.colliderml_readers import load_tracking_geometry_from_json

    gctx = acts.GeometryContext.dangerouslyDefaultConstruct()

    print(f"Loading ODD TrackingGeometry from {odd_json}...")
    tg = load_tracking_geometry_from_json(odd_json)

    print("Collecting ODD sensitive surfaces...")
    centers, normals, geoids, _ = collect_surfaces(tg, gctx)
    print(f"  {len(centers)} sensitive surfaces found")

    print("Building KD-tree...")
    tree = KDTree(centers)

    print(f"Loading ColliderML hits from {hits_path}")
    df = pl.read_parquet(hits_path)

    # Flatten list columns across all events to collect unique (vol, lay, sen) tuples
    # and a representative position for each.
    print("Collecting unique (volume_id, layer_id, surface_id) tuples...")
    flat = (
        df.select(["true_x", "true_y", "true_z", "volume_id", "layer_id", "surface_id"])
        .explode(["true_x", "true_y", "true_z", "volume_id", "layer_id", "surface_id"])
        .group_by(["volume_id", "layer_id", "surface_id"])
        .agg(
            pl.col("true_x").first().alias("rep_x"),
            pl.col("true_y").first().alias("rep_y"),
            pl.col("true_z").first().alias("rep_z"),
        )
    )
    print(f"  {len(flat)} unique (vol, lay, sen) tuples")

    # Probe each unique surface
    mapped = 0
    rows = []
    for row in flat.iter_rows(named=True):
        pos = np.array([row["rep_x"], row["rep_y"], row["rep_z"]], dtype=float)
        geoid_val = find_geoid(pos, tree, centers, normals, geoids, k=k, tolerance=tolerance)
        if geoid_val != 0:
            mapped += 1
        rows.append(
            {
                "volume_id": row["volume_id"],
                "layer_id": row["layer_id"],
                "surface_id": row["surface_id"],
                "geoid": geoid_val,
            }
        )

    total = len(rows)
    print(f"Mapped {mapped}/{total} surfaces ({100*mapped/total:.1f}%)")

    result = pl.DataFrame(
        rows,
        schema={
            "volume_id": pl.UInt8,
            "layer_id": pl.UInt16,
            "surface_id": pl.UInt32,
            "geoid": pl.UInt64,
        },
    )

    unmapped = result.filter(pl.col("geoid") == 0)
    if len(unmapped) > 0:
        by_vol = (
            unmapped.group_by("volume_id")
            .agg(pl.len().alias("n_unmapped"))
            .sort("volume_id")
        )
        print("Unmapped surfaces by ColliderML volume:")
        for r in by_vol.iter_rows(named=True):
            print(f"  vol={r['volume_id']:3d}: {r['n_unmapped']} unmapped"
                  " (likely outside ODD tracking geometry)")

    import gzip as _gzip
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffixes[-2:] == [".csv", ".gz"]:
        with _gzip.open(out_path, "wt") as f:
            f.write(result.write_csv())
    else:
        result.write_csv(out_path)
    print(f"Written to {out_path}")

    plot_diagnostics(result, flat, out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--hits",
        type=Path,
        default=Path("local_data/colliderml/CERN__ColliderML-Release-1/ttbar_pu0_tracker_hits/data/ttbar_pu0_tracker_hits/train-00000-of-01000.parquet"),
        help="ColliderML tracker_hits parquet shard",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("config/surface_map.csv.gz"),
        help="Output CSV (or .csv.gz) file",
    )
    parser.add_argument(
        "--odd-json",
        type=Path,
        default=Path("config/odd.json.zst"),
        help="ODD gen3 TrackingGeometry JSON (requires pyacts >= 48.0.0)",
    )
    parser.add_argument("--k", type=int, default=10, help="KD-tree neighbours to probe")
    parser.add_argument("--tolerance", type=float, default=1.0, help="Normal-distance tolerance in mm")
    args = parser.parse_args()
    build_map(args.hits, args.out, args.odd_json, args.k, args.tolerance)


if __name__ == "__main__":
    main()
