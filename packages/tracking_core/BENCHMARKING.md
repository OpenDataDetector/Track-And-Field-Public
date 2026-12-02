# PyTorch inference benchmarks

`tracking_core.benchmarking` owns device preparation, timing and numerical
comparison. Model-specific loading and output interpretation stay in the Acorn
and attention adapters. Install the optional `tracking_core[benchmark]` extra
in the model's environment; importing the ordinary core package does not load
PyTorch. This API has no ONNX/TensorRT backend.

```python
import copy
import torch
from tracking_core.benchmarking import benchmark_latency, eval_numeric_stability

# forward(graph) accepts a complete graph object or a tensor dictionary.
candidate = torch.compile(copy.deepcopy(model).eval(), dynamic=True)
latency = benchmark_latency(candidate, graphs, warmup=3, repeats=20,
                            shuffle_seed=42, allow_tf32=False)
numeric = eval_numeric_stability(model, candidate, graphs, repeats=3,
                                 atol=1e-5, rtol=1e-4, allow_tf32=False)
```

Both functions return JSON-serializable dictionaries with `schema_version`,
`config`, `events` and `summary`. Save with `json.dumps(report, allow_nan=False)`.
The caller ensures model/input compatibility. Models receive one positional
graph argument and must not mutate inputs. No automatic keyword unpacking,
feature selection, graph construction or checkpoint loading occurs in core.
The Acorn GNN selects its configured features from the graph; other fields such
as `hit_x` can remain on that same graph for track building.

## Preparation and latency

`benchmark_latency(model, events, *, device='cuda:0', warmup=3, repeats=20,
shuffle_seed=42, autocast_dtype=None, allow_tf32=None, event_ids=None)` requires
a nonempty list. Tensors, nested dictionaries/lists/tuples and graph objects
implementing `.to(device)` are supported. Graph objects are deep-copied before
transfer. Every graph's tensors must fit on the GPU together. A cohort OOM is
an error, not an automatic switch to streaming. Original graph objects remain
unchanged. Models move to the selected device and remain there; original module
training flags and TF32 settings are restored, including on failure.

Preparation uses eval mode and no gradients. Each warmup sweep runs every event
once in seeded shuffled order; measurement begins after all warmup sweeps and
synchronization. Measured sweeps use a separate seeded shuffle, again once per
event per sweep. Warmup exercises all supplied shapes, but cannot guarantee
that a stochastic model never recompiles. Process-global Dynamo counter changes
during timing are retained and produce a warning. No counter change is not proof
of full compilation: eager graph breaks and fallback can still exist.

CUDA events measure the current-stream forward interval; synchronized wall
samples are also retained. Model-internal CPU work, scalar synchronization and
launch gaps can affect these intervals. Models using other streams must join
their work onto the current stream. Explicit input preparation, payload
transfers and warmup are excluded. MMG construction and Acorn segmentation are
not added by the adapters. These are sequential latency measurements, not
throughput measurements or cold-start measurements.

Each `events` entry has `event_id`, raw `cuda_ms`/`wall_ms`, per-call compilation
flags, `median_ms` and `p95_ms`. The cohort summary takes the median and linear
16th/84th percentiles of **per-event medians**. Those bounds describe event spread,
not a confidence interval. Warmup/preparation durations, actual execution order,
compiler counter deltas, and PyTorch allocator peaks are separate fields. Memory
peaks exclude preparation/warmup and do not describe external allocator usage.

`autocast_dtype` accepts `None`, `torch.float16` or `torch.bfloat16`; weight dtype
is unchanged. `allow_tf32=None` preserves existing flags; explicit booleans set
both matmul and cuDNN flags for the call. Reports retain effective flags and
parameter dtypes. This shared precision policy applies to both models in numeric
evaluation, so it measures compilation differences **at that precision**. For
an FP32-versus-reduced-precision comparison, wrap the candidate's forward with
its own autocast context and call the evaluator with `autocast_dtype=None`.

## Numerical and tracking diagnostics

`eval_numeric_stability(eager_model, compiled_model, events, *, device='cuda:0',
repeats=3, atol=1e-5, rtol=1e-4, autocast_dtype=None, allow_tf32=None,
event_ids=None, output_selector=None, output_to_tracks=None,
evaluation_config=None, evaluation_output=None, evaluation_python=None)` also
supports CPU. It performs one forward/model/event/repeat and snapshots outputs
before subsequent calls can overwrite storage. Repeats advance the ordinary RNG;
they expose stochastic variability rather than enforcing paired random draws.

`events[i].numerics` contains `eager_vs_compiled` for every repeat and
`eager_repeat`/`compiled_repeat` relative to each model's first output. Tensor
paths identify nested outputs. Each comparison reports shapes, finite/nonfinite
counts, maximum/mean absolute error, and the fraction exceeding
`atol + rtol * abs(reference)`. Nonfinite values fail tolerance, including matching
NaNs. Shape mismatches are reported explicitly. `summary.numerics` aggregates
counts and element-weighted means, not averages of event fractions. These are
diagnostics, not a blanket physics-equivalence verdict. `output_selector(output)`
can select comparable tensors without changing the output used for tracking.

To enable tracking metrics, supply `output_to_tracks(cpu_output, cpu_graph)`.
It receives detached CPU snapshots and returns a canonical Polars DataFrame:
`event_id`, `hit_id`, `predicted_track_id` (`-1` for unassigned), optional `score`.
Return one row per original hit, with original IDs and unassigned rows restored
for filtered hits. The caller owns model-specific segmentation/assignment; the
benchmark invokes the existing ACTS evaluator internally. No evaluator callback
or additional forward is needed.

```python
numeric = eval_numeric_stability(
    eager, candidate, graphs, output_to_tracks=to_tracks,
    evaluation_config={
        'hits_dir': hits_dir, 'particles_dir': particles_dir,
        'geoid_map': geoid_map, 'odd_json': odd_json,
        'event_id_remap': {7: 35, 9: 72},  # raw reader position -> graph event ID
        'num_threads': 1,
    },
    evaluation_output='new-quality-directory',
    evaluation_python='/path/to/acts/environment/bin/python',
)
```

Graph event IDs or explicit `event_ids` are required for tracking. Without a
remap, IDs are interpreted as raw reader positions. The output directory must
be new. Other evaluator cuts can be provided in `evaluation_config`; event range
and output paths are managed internally. With no `evaluation_python`, ACTS runs
in the current interpreter. Otherwise a `uv run --no-project` worker uses the
specified interpreter; this worker does not import PyTorch. The caller's
environment needs Polars for writing predictions, and the ACTS environment needs
the existing `tracking_core[eval]` dependencies and geometry/data access.

Tracking runs outside timing, once per event/model/repeat, and can be expensive.
Canonical predictions, evaluator job files, histogram bundles and summaries are
retained. Each event and `summary.tracking` provide efficiency/fake/duplicate
accepted/total counts and fractions by selection/level, candidate-minus-reference
`difference_pp` in percentage points, and repeat controls. Cohort rates sum ACTS
counts first; zero denominators produce `null`. Evaluator definitions are retained
and checked for consistency. No new truth matcher is introduced.

## Model launchers

Acorn: `bash baselines/acorn/scripts/benchmark.sh --checkpoint CHECKPOINT --manifest
MANIFEST --graph-root GRAPHS --events 32 --backend compile --precision fp32
--compare --out /bench/new-run`. Set `ACORN_BENCH_IMAGE` and `ACORN_BENCH_WORK` as
described in [Acorn latency](../../baselines/acorn/LATENCY.md). Paths must be
visible inside the container. The launcher calls `adapter.benchmark_gnn` and uses
the existing image; cache placement is configurable, with no required `/scratch`.

Attention: put `packages/ml_tracking/src:packages/tracking_core/src` on
`PYTHONPATH`, then use the trained checkpoint environment:

```bash
uv run --no-project --python ATTENTION_PYTHON python \
  -m ml_tracking.experiments.colliderml.inference_benchmark \
  --architecture edgegeo --checkpoint CHECKPOINT --manifest MANIFEST \
  --prepared FROZEN_SELECTIONS --events 32 --compile --precision bf16 \
  --compare --out NEW_RUN
```

Choose `filter` without `--prepared`, or `flexgeo` with frozen selections.
The attention adapter applies the model-local partial-compilation boundaries;
trackers include prediction probabilities. Selection/mask preparation outside the
forward is outside timing. Both CLIs use the same latency/numerics API and retain
checkpoint/manifest hashes. Tracking conversion is available through the Python
API. The CLIs' `--compare` compares eager and candidate at the selected precision.

Tracker decoder masks: `inference_benchmark` and `mltr-infer` take
`--decoder-masks {contiguous,as-trained}`, default `contiguous`, recorded as
`decoder_masks` in `result.json` (`provenance` for the benchmark). The MaskFormer
decoder passes a transposed boolean mask to torch SDPA for the hit-to-query
cross-attention; with a non-unit last stride CUDA falls back to the unfused math
path. `contiguous` copies the mask to a contiguous layout first
(`graph_attention.contiguous_mask_sdpa`): same weights and same permitted
connections, outputs equal up to bf16 rounding. Checkpoints trained with
`mltr-train` before the `contiguous_decoder_masks` plan key record `false`, so
`as-trained` rebuilds the slow path. On one A100 at PU200 (published filter,
108k hits) the decoder forward drops from 0.92 to 0.24 s per event and inference
peak memory from 27.0 to 9.1 GB. Quote timings with the default; use
`as-trained` only to reproduce an older measurement.
