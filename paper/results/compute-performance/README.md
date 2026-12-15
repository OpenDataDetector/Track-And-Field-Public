# Run the paper latency suite

From the review repository root, select one idle H100, A100 or RTX 5000 Ada.
Use the site's GPU reservation mechanism. The launcher runs locally, one
component per process. Its component list is at the bottom of
[the benchmark launcher](../../benchmark_paper_latency.sh).

```bash
bash paper/benchmark_paper_latency.sh --list
export CUDA_VISIBLE_DEVICES=0
export PAPER_NETWORK_PYTHON=/path/to/torch210/bin/python
export PAPER_ACORN_PYTHON=/path/to/acorn-runtime/bin/python
export PAPER_GNN_SOURCE=/path/to/acorn-7e10a43f
export PAPER_BUILDER_SOURCE=/path/to/acorn-48b703b6
export ARTIFACT_CACHE=/path/to/artifact-cache

args=(--graphs /data/graphs/testset --raw /data/colliderml --work /local/scratch/paper-latency)
bash paper/benchmark_paper_latency.sh "${args[@]}" --out results/smoke --smoke
bash paper/benchmark_paper_latency.sh "${args[@]}" --out results/full
```

**Software.** Use `uv` and the project's pinned hepattn revision from
`packages/ml_tracking/pyproject.toml`. The network interpreter needs Python 3.12,
PyTorch 2.10.0, the ColliderML model dependencies, PyG and the GNN's Acorn
dependencies (including torch-scatter built for that PyTorch/CUDA combination).
Use FlashAttention 2.8.3 for the published filter and both vanilla trackers on
all three GPUs. Install a wheel matching the interpreter's PyTorch, Python,
CUDA and C++ ABI using `uv pip install --python "$PAPER_NETWORK_PYTHON" --no-deps /path/to/flash_attn-2.8.3+….whl`.
Use an environment without the FA3 interface. The worker checks both the FA2
version and the function hepattn actually dispatches to.

For the four MaskFormer trackers the launcher explicitly selects
`--decoder-masks contiguous`. This uses contiguous decoder attention masks
with row chunking disabled. Frozen tracker inputs and encoder attention are
selected independently.

Check out both Acorn revisions from [OpenDataDetector/acorn](https://github.com/OpenDataDetector/acorn):
the tags `colliderml-paper-gnn` (`7e10a43`) and `colliderml-paper-track-building` (`48b703b`).
The first supplies the GNN's trained feature preprocessing. The second supplies
the three resident track builders. The builder environment used on H100 is
PyTorch 2.4.0+cu121, Python 3.10, and PyMMG's production double backend with
the cleaned map cuts enabled. Build the Acorn native CC extension from the
builder checkout with `ACORN_BUILD_CUDA_EXT=1` and `uv pip install --no-build-isolation -e .`.
Compile CUDA extensions for the target architecture (SM80, SM89 or SM90).
The compiled extension must be importable from that checkout. Sites that
load ROOT/TBB/CUDA through modules can set `PAPER_ACORN_RUNNER` to an executable
that activates the environment and runs the supplied Python script and arguments,
preserving the review source paths provided in `PYTHONPATH`.

For the timed ModuleMap build, use the [PyMMG wrapper and its build instructions](https://github.com/OpenDataDetector/pymodulemapgraph/blob/colliderml-paper/NATIVE_CUTS.md)
(tag `colliderml-paper`, `9ae3a7a`) with [ModuleMapGraph at the measured revision](https://github.com/OpenDataDetector/ModuleMapGraph/tree/colliderml-paper)
(tag `colliderml-paper`, `20ef7e1`); `scripts/build_pymmg.sh` builds this pair.
Set `MMG_SOURCE_DIR` to that ModuleMapGraph checkout, leave triplet profiling
disabled, and set `CMAKE_CUDA_ARCHITECTURES` to 80 (A100), 89 (RTX 5000 Ada)
or 90 (H100). The general Acorn example's `build_pymmg.sh` defaults select a
different pair of revisions.

**Data.** Supply the PU200 test graph directory and the raw release root
containing `ttbar_pu200_tracker_hits` (or simulation root with
`reco/tracker_hits`). The launcher verifies the canonical 32 compressed graph
hashes and raw event IDs. The network feature and ModuleMap inputs follow the
recorded graph-hit ordering. The artifact resolver downloads missing released
files or uses the local verified cache, including on an offline host.

**Matched inputs.** Run the reference suite once, then copy the resulting
`work/prepared` directory to the other machines and set `PAPER_PREPARED` to
that copy. This supplies exactly the same edge scores and retained-hit indices
across backends. Each consumer verifies the receipt before timing. Without
that override the first run prepares missing inputs locally; compare receipt
hashes before quoting cross-device ratios. Compiled caches stay machine-local.

Use `--only vanilla512` to select one row. For another checkpoint with the
same model interface, add one `network` line with a unique row ID, adapter
type, checkpoint artifact ID and, for a tracker, the filter calibration ID or
`all-hits` for a filterless checkpoint. The latter selects every graph node in
its original order. Both 84k no-filter runs use this selection.
Smoke uses all 32 events, one warm-up sweep and one measured sweep. Full uses
five warm-up and 40 measured sweeps with seed 42. Each run needs a new output
directory. A failed component has a log and a failed summary row, and the script
returns a nonzero status after attempting the remaining components.

The CSV reports the median and p16–p84 spread of event medians. Networks use
CUDA-event time. All four algorithms use synchronized wall time.
Per-component JSON retains both clocks and every sample.

| Algorithm | Input when timing starts | Timed work and output |
|---|---|---|
| ModuleMap | CPU hit tensors restricted to modules covered by the loaded map | PyMMG `build_edge_index`, including internal transfers, through return of the CPU edge index. |
| Connected Components (CC) | GPU-resident graph with frozen GNN edge scores | Score cut and component labeling, through return of per-hit labels on the GPU. |
| CC with junction removal (CCJR) | Same scored GPU graph | Edge copying and orientation, score cuts, component labeling and junction removal, through return of per-hit labels on the GPU. |
| FastWalkthrough | Same scored GPU graph | Filtering and component processing, transfer of the residual graph to CPU, and the CPU walk, through return of track groups. |

Event loading and reference comparisons occur outside all four timers. ModuleMap
loads the map and selects covered hits before timing. The three track builders
start after GNN scoring and the initial graph upload. Conversion of CC and CCJR
labels into track lists is outside their measured calls.

The full H100 NVL run has a [condensed result table](latency-h100-nvl.csv)
and [run metadata](latency-h100-nvl.run.json). Each row represents
1,280 measured calls over 32 PU200 events. The p16 and p84 columns describe
variation across events.

The A100-SXM4-80GB run (NERSC Perlmutter, one GPU of a shared node, 500 W) has a
[condensed result table](latency-a100-sxm4-80gb.csv) and
[run metadata](latency-a100-sxm4-80gb.run.json). It used the launcher and component
list of this directory unchanged, except that ModuleMap was not measured: at the time of
the run, the pinned PyMMG and ModuleMapGraph revisions were not in a public repository (they are now the
`colliderml-paper` tags of the OpenDataDetector mirrors above).
The network interpreter was a uv environment with PyTorch 2.10.0+cu130, the
FlashAttention 2.8.3 release wheel for CUDA 13 and PyTorch 2.10, and PyG with
torch-scatter for cu130. `LD_LIBRARY_PATH` must be unset for it on Perlmutter,
because the default CUDA 13.2 math libraries shadow the cuBLAS of the PyTorch wheel
(`CUBLAS_STATUS_NOT_INITIALIZED` at the first compiled matmul). The three track builders
ran through `PAPER_ACORN_RUNNER` in the Acorn Shifter image (PyTorch 2.4.0, CUDA 12.1,
Python 3.11), with the Acorn CUDA extensions built in place for SM80. The frozen
tracker inputs and GNN scores were prepared on the A100, without a copy of the H100
`prepared` directory, so their receipts differ from the H100 run.

The FlexGeo tracker behind the edge-aware filter (`flexgeo_edge`) was timed on the A100 only, on 2026-11-27 in a later
allocation (Slurm 62094959) with the same environment, cohort, protocol and prepared work directory. Its retained hits
have the same receipt as `edgegeo`. EdgeGeo was re-timed in that allocation as a drift check: 82.19 ms against 82.25 ms
(`flexgeo_edge_run` in the run metadata). The H100 and RTX cells and the H100 memory of this row are empty.

The EdgeGeo tracker with dynamic kNN (`edgegeo_dynknn`, `checkpoint.maskformer.pl_eg_pu200_dynknn_ft63k84k` behind
the edge-aware filter) was timed on the A100 on 2026-12-02 (Slurm 62418124), with the same environment, cohort,
protocol and prepared work directory, and the launcher and component list of origin/main 8edd460. Its retained hits
have the same receipt as `edgegeo`. EdgeGeo was re-timed in that allocation as a drift check: 82.46 ms against
82.25 ms (`edgegeo_dynknn_run` in the run metadata). The raw run is
`$SCRATCH/sprint_numbers/task3_latency/results/full-edgegeo_dynknn-20261202T130705Z`.

The RTX 5000 Ada [component timings](latency-rtx5000-ada.csv) cover all 12
components. Its [run metadata](latency-rtx5000-ada.run.json) records the same
cohort and frozen-input receipt hashes as the H100.

Generate the H100 pipeline figure and three-device component table from the repository root:

```bash
uv run --locked --only-group paper python paper/plot.py compute_headline build/compute
uv run --locked --only-group paper python paper/plot.py software_macros --output build/compute/macros/software.tex
```

Both also run in `make_paper_assets.sh`. `software.tex` holds the software versions
quoted in the compute section, read from `pyproject.toml`,
`packages/ml_tracking/pyproject.toml`, `uv.lock` and the H100 run metadata.

`refresh_compute.tex` reports integer milliseconds as median [p16, p84] across
events. A cell is empty where a device was not measured: the A100 ModuleMap cell,
and the H100 and RTX 5000 Ada cells and H100 memory of the FlexGeo tracker behind
the edge-aware filter. The 84k dynKNN tracker was measured on H100 and RTX,
and the two filterless trackers were measured on H100. The final column gives
[peak allocated GPU memory on H100](memory-h100-nvl.csv) in GiB during the
measured sweeps, including allocations already live at the start. The
`allocation_backend` field identifies the counter. For `pytorch`, the value is
`torch.cuda.max_memory_allocated`. For ModuleMap (`nativecuda`), it is the peak
sum of live CUDA device allocations in the single PyMMG worker. Both counters
exclude CUDA context overhead. PyTorch allocator reservations are excluded.

To reproduce the native measurement, run the suite above with `--only modulemap`
and a fresh output directory. In the Acorn runner, prefix its Python invocation
with `nsys profile --trace=cuda --cuda-memory-usage=true --sample=none --cpuctxsw=none -o modulemap`.
Export with `nsys export -t sqlite -o modulemap.sqlite modulemap.nsys-rep`.
In Nsight Systems 2025.5.2 the following SQLite query accumulates allocations
from process start and takes the peak between the benchmark's CUDA timing events.
The two timer-initialization records precede the first measured call.

```sql
WITH live AS (
  SELECT start, SUM(CASE memoryOperationType WHEN 0 THEN bytes ELSE -bytes END)
    OVER (ORDER BY start, rowid) AS bytes_live
  FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE memKind = 2
), marks AS (
  SELECT start, end FROM CUPTI_ACTIVITY_KIND_RUNTIME
  JOIN StringIds ON nameId = id WHERE value LIKE 'cudaEventRecord_%'
  ORDER BY start LIMIT -1 OFFSET 2
)
SELECT MAX(bytes_live) FROM live
WHERE start BETWEEN (SELECT MIN(start) FROM marks) AND (SELECT MAX(end) FROM marks);
```

In `compute_headline_h100.pdf`,
pipeline latencies sum the stage medians (`compute_headline.py`). The inclusive tight technical efficiency and the
very-loose fake rate are those of `tab:selection_metrics`, on the 9,998 test events of
`../pattern-recognition/detailed-pu200.json.zst`, for all pipelines including the CKF tracks. The tight efficiency
for pT >= 10 GeV uses the 400-event high-pT calibration scan (`../calibration/highpt.json`) for these pipelines.
The RopeMF row without a hit filter is in neither source: all three of its efficiency and fake-rate values come from
`../filter-swap/filter-swap.json`, on the 9,881 test events.
The MaskFormer evaluations use shared hit assignment at 84,000 updates. For the GNN, the evaluation used
FastWalkthrough cuts (CC, walk minimum, walk addition) of (0.075, 0.2, 0.6).
The timed call used (0.03, 0.2, 0.6).

## Training histories

```bash
uv run --locked --only-group paper python paper/plot.py training_history build/compute/training_histories_updates.pdf
uv run --locked --only-group paper python paper/plot.py training_history --x-axis gpu-hours build/compute/training_histories_gpuh.pdf
```

The main figure is drawn against MaskFormer updates. Its top axis gives GNN updates per
MaskFormer update at equal A100 GPU time: the update-weighted mean MaskFormer cost
(A100 GPU-seconds per update, summed over four GPUs, over each run's own updates from 0 or its
branch point, from [`training-time-pu200.csv`](training-time-pu200.csv)) divided by the GNN
benchmark time per update, rounded to an integer. The factor is printed in the top-axis
label and the per-run costs in the figure footer.
All 20 GNN checkpoints are drawn as points. The `--x-axis gpu-hours` variant is the
appendix figure against cumulative GPU-hours.

The [GNN history](gnn128-training-history.csv) contains all 20 checkpoint hashes,
update counts and pooled pre-fit technical tight efficiencies from run `9n4w1opj`.
Every checkpoint used the [same 128 development events](../hit-filter/graph-calibration.json.zst)
(`per_event[].event_id`), Acorn `7e10a43f` with FastWalkthrough cuts (0.01, 0.1, 0.6),
and ACTS 48.5 tight double matching at 0.9. The GPU-hours variant shows 14 points selected
by update spacing, with the published checkpoint circled.

GNN time is estimated from updates times the [A100 80 GB benchmark mean](../../../baselines/acorn/results/training-a100-sxm4-80gb.json)
of 0.7935 seconds, including data waits. The CSV also records elapsed H100 hours
from the W&B validation clock. Update-only H100 hours are empty because only
every 50th step duration was logged.

The [attention-model histories](training-histories-pu200.csv) have four curves and one point. The curves follow
the update history of each checkpoint. EdgeGeo and FlexGeo continue their parent runs from update 63,000. The
window-2048 run starts from the window-512 checkpoint at update 49,000. It is continued from update 63,000, and
the window-512 run ends at update 69,000. The point is the final checkpoint of EdgeGeo with dynamic kNN
(GraphMF-kNN), drawn without a line and without a cost. Each point evaluates the
saved checkpoint of that update (its SHA-256 is in the CSV) on the 128 development
events of the GNN history, with shared hit assignment at object threshold 0.2 and
mask threshold 0.5, scored with ACTS: technical tight pre-fit efficiency over all pT
and for pT >= 10 GeV (all targets minus the `trackeff_vs_pT` bins below 10 GeV, so
targets above 100 GeV count; 653 targets, as for the GNN). The matched and target
counts are in the CSV. Its time sums the logged update times (`step_seconds`, every
50th update, times 50) over four A100s along that history, excluding data loading,
validation, checkpointing and restarts. Updates logged twice after a restart from an
earlier checkpoint (window 2048, 70,800 to 71,000) count once, with their last logged
time. [`training-time-pu200.csv`](training-time-pu200.csv) gives the cumulative time
at every segment boundary, from which the training-history figure computes each
run's own cost per update.

[`collect_training_histories.py`](../../collect_training_histories.py) writes both
CSVs from the run directories (`metrics.jsonl`) and the inference record and ACTS
evaluation of each checkpoint. It requires shared assignment at 0.2 / 0.5, the
checkpoint's own update and the 128 event IDs of
[`graph-calibration.json.zst`](../hit-filter/graph-calibration.json.zst) for every point:

```bash
PYTHONPATH=packages/tracking_core/src uv run --locked --only-group paper \
  python paper/collect_training_histories.py RUNS EVALUATIONS \
  paper/results/compute-performance
```

The paper CSVs used `RUNS = R/runs/post-lock/runs` and `EVALUATIONS =
$SCRATCH/shared-history` (2026-11-27, inference with
`R/reports/paper-sprint-2026-11-24/shared-history/hist_infer.py`), where `R` is the
pilot run root. The in-loop validations (exclusive assignment, object threshold 0.3)
are 0.09 to 0.54 points lower in all-pT tight efficiency at the evaluated updates.
