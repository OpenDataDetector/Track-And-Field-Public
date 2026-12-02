# colliderml_mini_hf

A 5-event slice of ColliderML Release 1 hard-scatter ttbar (PU0), in the
Hugging Face nested-directory layout acorn's `ColliderMLReader` expects.

Consumed by `packages/tracking_core/tests/test_report.py` and
`test_colliderml_eval.py` — this fixture has no CI of its own to run
against, but is a real dependency of the `tracking_core` test suite.

## Provenance

Sliced verbatim (no transformations, arrow schema preserved) from the first
5 event_ids of `train-00000-of-01000.parquet` in each of:

- `ttbar_pu0_tracker_hits`
- `ttbar_pu0_particles`

Source: CERN/ColliderML-Release-1 (CC-BY-4.0), HF layout, as documented in
`baselines/acorn/README.md`'s "Data" section.

## Layout

```
colliderml_mini_hf/
├── ttbar_pu0_tracker_hits/data/ttbar_pu0_tracker_hits/train-00000-of-00001.parquet  (5 events, ~575 KB)
└── ttbar_pu0_particles/data/ttbar_pu0_particles/train-00000-of-00001.parquet        (5 events, ~705 KB)
```

## Regenerating

```bash
uv run --no-sync python baselines/acorn/scripts/build_mini_fixture.py <colliderml_data_dir> [n_events]
```
