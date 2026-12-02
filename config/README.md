# config/

Inputs for the pyacts-backed evaluation (`tracking_core.eval`, `run_eval.py`).

| File | What |
|---|---|
| `odd.json.zst` | ODD gen3 tracking geometry (JSON export), exported on 2026-09-28 from ACTS main `b3dabcdbea` in the format pyacts >= 48.0.0 reads (`TrackingGeometryJsonConverter.fromFile`). |
| `material_map.json.zst` | gen3 material map. |
| `geoid_map.csv.zst` | ColliderML (gen1) -> gen3 geometry-id map. |
| `surface_map.csv.gz`, `hepattn_reference.json` | see `scripts/build_colliderml_surface_map.py` and `docs/hepattn_reference.md`. |

The previous export, `odd.json.gz` (pyacts <= 47.7), was removed: it has the same
geometry ids, bounds and positions, but pyacts 48 can't read it ("Invalid
number of values for volume bounds").
