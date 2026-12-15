# Module-map results

These compressed counts reproduce `module_map_pt.pdf` and
`module_map_pareto.pdf` without Acorn, graphs, weights or a cut-search rerun.
The unified paper command in [the main guide](../../README.md) includes both plots.
For individual diagnostics, from the repository root:

```bash
(cd paper/results/module-maps && sha256sum -c SHA256SUMS)
uv run --locked --only-group paper python paper/plot.py module_map_plots pt \
  --input paper/results/module-maps/pt-test9998/summary.json \
  --output .artifacts/module-maps/module_map_pt.pdf --sample 'ColliderML $t\bar{t}$, PU200'
uv run --locked --only-group paper python paper/plot.py module_map_plots pareto \
  --input paper/results/module-maps/inputs/pareto_counts.json.zst \
  --output .artifacts/module-maps/module_map_pareto.pdf --sample 'ColliderML $t\bar{t}$, PU200'
```

The plotter accepts plain JSON or zstd directly. PDF timestamps may change file
hashes; plotted values/appearance are reproducible. `SHA256SUMS` identifies stored
files; `UNCOMPRESSED_SHA256SUMS` identifies the JSON bytes, verified after
decompression. Use `zstd -dc FILE.json.zst` to inspect a compressed file.
In `inputs/pt_counts.json.zst`, `provenance/pt_manifest.json.zst`,
`validation/confirmation_counts.json.zst` and `provenance/confirmation_manifest.json`, the module-map and
configuration paths of the selection YAML are written with `$COLLABORATOR_ROOT` and `$CERN_PROJECT`. Both hash
lists cover the rewritten files; `validation/figure-audit.json` keeps the hash of the original `counts.json`.

| Files | Contents |
|---|---|
| `pt-test9998/summary.json`, `pt-test9998/events.csv.zst` | Pooled per-bin counts, flows, efficiencies and mean graph sizes for both maps on the 9,998 test events of the paper (plotted; the 10,000-event collection without the two events that the test cohort excludes, `--cohort`); per-event totals, kept edges and graph sizes |
| `inputs/pt_counts.json.zst` | Earlier paired per-event counts for the first 1,000 test events; the 10,000-event collection reproduces them exactly |
| `inputs/pareto_counts.json.zst` | 110 candidates, recipes, tuning/confirmation IDs/counts, original-map reference and deployed cleaned-map counts |
| `validation/confirmation_counts.json.zst` | Independent paired evaluation on the exact 200 confirmation IDs; original-map counts matched the study |
| `provenance/pt_manifest.json.zst`, `confirmation_manifest.json` | Selection/configuration, IDs and extraction provenance |
| `provenance/map-identities.json`, `selected_996_python_clean.resolved.yaml` | Verified map identities and resolved deployment configuration |
| `validation/figure-audit.json`, `marker-audit.json` | Numerical checks, source revisions and hashes |

Source run: `$SHARED_ROOT/artifacts/runs/module-map-paper-20261021`.
Its `counts/counts.json`, `pareto_counts_deployed.json` and
`confirmation-200/counts/counts.json` became the three numerical files above;
manifests were renamed correspondingly. The cut study originated in Acorn's
`agent_doc/module_map_research_20261001/adaptive/confirmation/results.json`.
Audit files retain historical paths/hashes as evidence, not current plotting inputs.

The four map hashes were crosschecked against `modulemap.meanrms4.{doublets,triplets}`
and `modulemap.newcuts.selected996-clean.{doublets,triplets}` in the release
registry; see [the current artifact audit](../pattern-recognition/artifacts.json).
This identifies the map files, not the historical graph-generation inputs.

## Methods and interpretation

The pT plot compares deployed cleaned new cuts against MeanRMS4 on all 10,000
test graphs of both maps (`full_odd_meanrms4` and `full_odd_new_cuts` under
`$DATA_ROOT`). Counts are pooled
before division. Error bars are binomial standard errors on the pooled edge
counts; they ignore within-event dependence, so they are a lower bound on the
statistical uncertainty. The steps mark the bin extents; empty bins are undefined.
Selected map: 1.487 million edges per event, 99.564% target-edge efficiency;
MeanRMS4: 2.124 million and 99.659%.

The 10,000-event counts were collected on Perlmutter CPU nodes (job 62830522)
with Acorn 3019fcc, whose three hashed source files match the 1,000-event run,
and the selection YAML of `provenance/pt_manifest.json.zst`. One shard per node;
finished events are skipped, so a rerun resumes:

```bash
python paper/collect_module_map_counts.py --acorn /path/to/acorn-3019fcc \
  --acorn-revision 3019fcce613e766a70963e697df29cead3216589 \
  --meanrms4 $D/full_odd_meanrms4/graph_construction --new-cuts $D/full_odd_new_cuts/graph_construction \
  --selection module_map_new_cuts_eval.yaml --events 10000 --workers 112 \
  --shard $SLURM_PROCID --shards 4 --output /path/to/counts
PYTHONPATH=paper uv run --locked --only-group paper-test python \
  paper/condense_module_map_counts.py --counts /path/to/counts \
  --reference paper/results/module-maps/inputs/pt_counts.json.zst \
  --cohort paper/results/pattern-recognition/detailed-pu200.json.zst \
  --output paper/results/module-maps/pt-test9998
```

The condenser checks that both maps share the truth population of every event
and that the 1,000 events of `inputs/pt_counts.json.zst` have identical counts,
graph sizes and truth fingerprints (`reference_events_identical`).

The Pareto plot uses 200 confirmation events disjoint from 100 tuning events:
35 ten-cut/original-cut and 75 fourteen-cut/new-cut candidates. It shows the
**observed frontier among evaluated configurations**, with connecting lines as
visual guides—not a global optimum or untouched final test. Frontier maps precede
cleaning. The black diamond is the deployed cleaned map evaluated separately on
the same 200 IDs, not its 1,000-event test average. Edge efficiency is not track
efficiency. Cleaning can change both graph size and efficiency: connections with
occurrence ≤ 1 or zero width in an original cut can still accept edges.

The Pareto input follows the study's `adaptive/confirmation/results.json` schema.
The renderer checks common cohorts/denominators and recomputes efficiencies,
mean sizes and nondominated points. A deployed marker requires `deployed.events`
plus `confirmation_reference_events` with per-event IDs on that same cohort.

## Re-evaluate saved graphs

This requires Acorn and existing graph files; it does not construct graphs,
load a GNN or rerun cut selection. Use a new output directory:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --no-project --python /path/to/acorn/.venv/bin/python python \
  paper/collect_module_map_counts.py --acorn /path/to/acorn \
  --meanrms4 /path/to/full_odd_meanrms4/graph_construction \
  --new-cuts /path/to/full_odd_new_cuts/graph_construction \
  --selection /path/to/module_map_new_cuts_eval.yaml \
  --events 1000 --workers 2 --output /path/to/new/counts
```

The default cohort is the first lexicographically sorted new-cut test IDs; both
maps must contain them with matching truth-edge identities, pT and denominators.
For confirmation, add `--split valset --event-ids /path/to/ids.json --events 200`;
the ordered ID list must be unique, complete and match the requested count.
Outputs are `manifest.json`, per-event counts, `counts.json` and `complete.json`.
Acorn's nine logarithmic pT bins span 1–50 GeV; flows are stored separately and
global efficiency includes selected edges outside that range.

The manifest records selection YAML, IDs, code hashes, Acorn revision and graph
paths/sizes/mtimes/truth fingerprints. These do not certify graph bytes or prove
which map generated them. Verified map hashes identify the map files separately;
retain graph-generation provenance. The snapshots reproduce evaluated results,
not historical graph construction. Run focused checks with
`uv run --locked --only-group paper-test pytest paper/tests/test_module_map_plots.py`.
