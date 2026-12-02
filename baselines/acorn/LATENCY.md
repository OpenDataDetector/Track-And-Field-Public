# Acorn GNN latency

`adapter.benchmark_gnn` uses the shared `tracking_core.benchmarking` API to measure
shuffled, resident graph cohorts. It loads the checkpoint and applies upstream
feature preprocessing before timing; the timed forward includes the GNN and
sigmoid. MMG construction, transfers and CPU segmentation are excluded.

Use an existing pinned Acorn Singularity image with PyTorch 2.4 and its upstream
Acorn dependencies. The launcher does not build or modify the image:

```bash
export ACORN_BENCH_IMAGE=/path/to/acorn.sif
export ACORN_BENCH_WORK=/path/to/writable/runtime
bash baselines/acorn/scripts/benchmark.sh \
  --checkpoint CHECKPOINT --manifest MANIFEST --graph-root GRAPHS \
  --events 32 --backend compile --precision fp16 --compare --out /bench/new-run
```

The repository is mounted at `/repo` and the runtime at `/bench`; EOS is mounted
read-only when available. All input paths must be visible in the container.
Cache directories are created beneath the configured runtime, with no fixed
`/scratch` requirement. Optional `ACORN_BENCH_DEPS` mounts extra Python dependencies;
`ACORN_BENCH_DEVICE` selects the visible GPU (default 0).

The manifest contains `splits.diagnostic`, a list of event IDs and graph paths.
Absolute graph paths are used directly; relative paths resolve to
`GRAPH_ROOT/source_split/basename`. Optional graph SHA256 values are checked.
Graphs are loaded through PyG and preprocessing must preserve hit and edge order.

Choose `--backend eager|compile` and `--precision fp32|tf32|fp16|bf16`.
FP16/BF16 use autocast with unchanged weights. `--compare` runs eager/candidate
numerical and repeat diagnostics at the selected precision. Reports preserve
the checkpoint/manifest hashes. This does not invoke segmentation or ACTS;
tracking comparison is available through the Python API's `output_to_tracks`.

See [the shared API documentation](../../packages/tracking_core/BENCHMARKING.md)
for device preparation, shuffled sweeps, error bars, precision controls and
tracking evaluation. ONNX/TensorRT exploration belongs to the study archive.
