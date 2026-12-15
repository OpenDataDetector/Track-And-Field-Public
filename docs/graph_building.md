# Module-map graphs from ColliderML

GraphMF, GraphMF-kNN, their edge-aware hit filter and the GNN baseline read one graph per event: the tracker hits of
the event as nodes, candidate edges from a module map, and the truth track edges. `mltr-build-graphs` builds these
graphs from ColliderML Release 1 and a released module map. This page gives the data download, the PyMMG install,
the command, and the check against the graphs of the paper.

## What you need outside this repository

- Disk and network for the ColliderML download: 4.5 GB for the 8 test events of the check below, 1.5 TB for all
  10,000 PU200 test events (they span every shard). `scripts/download_data.py` prints the size before it starts and
  refuses more than 50 GB unless `--max-gb` is raised.
- An NVIDIA GPU (the graph construction runs on it; A100 tested) and CUDA 12.x `nvcc` (12.9 tested).
- A host C++ compiler that the nvcc accepts and that compiles C++20 (gcc 13 tested).
- ROOT 6, Boost, TBB, CMake and Ninja. `scripts/build_pymmg.sh` takes them from the LCG_107_cuda view on CVMFS
  (`/cvmfs/sft.cern.ch/lcg/views/LCG_107_cuda/x86_64-el9-gcc11-opt`, ROOT 6.34 and Boost 1.87), as PyMMG's CI does.
  Another installation of the same libraries needs `LCG_VIEW` pointed at a directory with an equivalent `setup.sh`;
  that is not tested.

## How the paper's graphs were made

Two Acorn stages (OpenDataDetector/acorn, tag `colliderml-paper-gnn`) made the graphs of the 100,000 PU200 events
(train 80,000, validation 10,000, test 10,000):

1. data reading, `ColliderMLReader`: one row per hit with its particle; hit features (`hit_x`, `hit_y`, `hit_z`, `hit_r`,
   `hit_phi`, `hit_eta`, truth positions, detector, volume, layer and module IDs), particle features (`pT`, `eta`,
   `d0`, `z0`, `nhits`, `pdg_id`, `radius`, `primary`) and the truth track edges between hits on consecutive modules
   of each particle;
2. graph construction, `PyMMGGraphBuilder` (`examples/ColliderML/module_map_new_cuts_infer.yaml`): candidate edges from
   the module map `modulemap.newcuts.selected996-clean` with PyMMG on the GPU, with the 14 doublet and triplet cuts of
   the map; hits on modules outside the map are left out of the call. Each candidate edge is then labelled as a truth
   edge or not.

`mltr-build-graphs` (`packages/ml_tracking/.../pilot/data/graph_build.py`) ports both stages with these settings, without
Acorn or torch-geometric. It calls the same PyMMG and ModuleMapGraph versions:

| Code | Mirror | Tag | Commit |
|---|---|---|---|
| PyMMG (Python bindings) | [OpenDataDetector/pymodulemapgraph](https://github.com/OpenDataDetector/pymodulemapgraph) | `colliderml-paper` | `9ae3a7a` |
| ModuleMapGraph (graph construction) | [OpenDataDetector/ModuleMapGraph](https://github.com/OpenDataDetector/ModuleMapGraph) | `colliderml-paper` | `20ef7e1` |

ModuleMapGraph `20ef7e1` applies the four triplet cuts that the new-cut map adds to the original ten (`circle_d0`,
`curvature`, `delta_curvature`, `z_residual`). `mltr-build-graphs` refuses a PyMMG that does not apply every cut the
map carries.

## 1. Download the events

ColliderML stores each table (`ttbar_pu200_tracker_hits`, `ttbar_pu200_particles`, ...) as 1000 parquet shards of 100
events; one shard is the smallest download. `colliderml.load(config, max_events=N)` downloads every shard of every
object table before it applies `N`, which is why `--max-events 5` fetched about 300 GB before the download script
was changed. `scripts/download_data.py` downloads only the shards that hold the requested events, of the tables the
pipelines read (tracker hits, particles, tracks), and prints the size first:

```bash
# the 8 PU200 test events of the end-to-end check
python scripts/download_data.py --events 10237 10296 10309 10332 10344 10414 10476 10489
# any part of the 10,000 PU200 test events of the paper; --dry-run prints the plan only
python scripts/download_data.py --events-file configs/events/ttbar_pu200_test.json --limit 100 --dry-run
```

| Selection | Shards per table | Download | On disk with `--trim` |
|---|---|---|---|
| 8 test events (10237 to 10489) | 3 | 4.5 GB | 0.12 GB |
| 10,000 test events | 1000 (all) | 1,508 GB | about 151 GB |

Per event the tables hold 7.1 MB of tracker hits, 7.8 MB of particles and 0.1 MB of tracks. The 8 events took 161 s
(24 to 100 MB/s per shard, anonymous download). The test events are spread over all 1000 shards, so the whole test
set needs the whole tables; `--trim` keeps only the requested events of each shard after its download. A plan above
50 GB stops before the first byte with the size; rerun with `--max-gb` above it once the disk has room.
`configs/events/ttbar_pu200_test.json` lists the 10,000 test events; two of them (31298 and 89521) are not in the
paper's results.

Point `COLLIDERML_SOURCE_ROOT` at the download for the commands below:

```bash
export COLLIDERML_SOURCE_ROOT=${COLLIDERML_DATA_DIR:-local_data/colliderml}/CERN__ColliderML-Release-1
```

## 2. Install PyMMG

PyMMG is a CUDA extension. `scripts/build_pymmg.sh` clones the two tagged mirrors, builds a wheel and installs it
into the repository environment (`.venv`, from `uv sync --all-groups --all-packages --all-extras`). It needs Linux
x86_64 with an NVIDIA GPU, CUDA 12 (`nvcc`), a host C++ compiler that nvcc accepts (gcc 13 was used), and ROOT 6,
Boost, TBB, CMake and Ninja; these come from the LCG_107_cuda view on CVMFS (`/cvmfs/sft.cern.ch`), as in PyMMG's CI.

```bash
CUDACXX=/usr/local/cuda-12.9/bin/nvcc CXX=g++-13 CC=gcc-13 bash scripts/build_pymmg.sh
```

The wheel takes about a minute and a half to compile (A100 and H100 targets, `CUDA_ARCHITECTURES` changes them).
The LCG view's own gcc 11 targets EL9; on other systems its headers do not compile under nvcc, so the script uses the
host compiler. PyMMG reads the module map with ROOT, so the commands that load it run after
`source scripts/pymmg_env.sh`, which sets up the view's libraries and keeps the repository's Python first.

## 3. Build the graphs

```bash
python scripts/models.py fetch modulemap.newcuts.selected996-clean.doublets modulemap.newcuts.selected996-clean.triplets
source scripts/pymmg_env.sh
mltr-build-graphs --module-map modulemap.newcuts.selected996-clean \
    --events-file configs/events/ttbar_pu200_test.json --limit 8 --raw --out work/graphs/pu200-test
```

This writes `work/graphs/pu200-test/testset/event<id>.pyg.gz` (a dict of tensors), `manifest.json` (the graph list,
`mltr-infer --manifest ... --split test` reads it) and, with `--raw`, `raw/testset/`, the raw fixture of the same
events for `mltr-evaluate --raw`. `--module-map` also takes a path prefix of `<prefix>.{doublets,triplets}.root`.
`--no-edges` runs the data reading alone, without PyMMG or a GPU. On one A100 the 8 events took 46 s, of which about
0.7 s per event is data reading and 2.3 s per event the candidate edges; a graph is about 15 MB.

GraphMF-kNN on these graphs, with the edge-aware hit filter it was trained with (its `depends_on` in
`models/manifest.json`) linked under the two names `--calibration` reads:

```bash
python scripts/models.py fetch checkpoint.maskformer.pl_eg_pu200_dynknn_ft63k84k --dependencies
F=work/filters/edgeaware; mkdir -p $F
ln -sf "$(python scripts/models.py path calibration.hitfilter.pu200_edgeaware_newgraphs.r97 | cut -f2)" $F/calibration.json
ln -sf "$(python scripts/models.py path checkpoint.hitfilter.pu200_edgeaware_newgraphs.step023000 | cut -f2)" $F/source_checkpoint.pt
mltr-infer --checkpoint "$(python scripts/models.py path checkpoint.maskformer.pl_eg_pu200_dynknn_ft63k84k | cut -f2)" \
    --manifest work/graphs/pu200-test/manifest.json --split test --events 8 \
    --calibration $F --object-threshold 0.2 --mask-threshold 0.5 --out work/predictions/dynknn
mltr-evaluate --predictions work/predictions/dynknn --raw work/graphs/pu200-test/raw/testset --events 8 \
    --working-points --out work/eval/dynknn
```

The evaluation with `--working-points` peaked at about 400 GB of host memory on these 8 events (a whole CPU node).
`--no-working-points` evaluates the very-loose matching only and keeps fewer histograms; we did not measure its peak.

## Check against the paper's graphs

The 8 PU200 test events 10237, 10296, 10309, 10332, 10344, 10414, 10476 and 10489 were built from the public download
with the command above and compared with the graphs that the paper's inference read:

| Quantity | Result |
|---|---|
| Candidate edges | identical sets in the same order (1.31 to 1.79 million per event) |
| `edge_y`, `track_to_edge_map`, `track_edges` | identical |
| Hit and particle features, IDs, `num_nodes` | identical, except below |
| `hit_phi`, `track_particle_eta` | up to 4.8e-7 apart (one float32 ulp); `hit_phi` on about 40% of the hits |
| `hit_eta` | up to 9e-6 apart (float32 rounding of `-log(tan(theta/2))` near eta 0) |

The last two rows come from numpy's float32 `arctan2`, `log` and `tan` on another machine and numpy build; recomputing
them in float32, in float64 or with torch does not reproduce the paper's values either. The MaskFormer trackers and
their filters compute their inputs from `hit_x`, `hit_y` and `hit_z` and the edges, which are identical; the GNN takes
cos and sin of `hit_phi`. Building the graphs again in the locked environment (torch 2.9.1) gives tensors equal to
the first build.

Neither tracker gives bit-identical results when run again on the same graphs on the GPU, so the built graphs are
compared with repeated runs on the paper's graphs. Prototrack efficiency at the tight working point on the 8 events
(6582 target particles in both raw fixtures; the built runs read the raw fixture of `--raw`):

| Tracker | Paper's graphs | Built graphs |
|---|---|---|
| GraphMF-kNN (`checkpoint.maskformer.pl_eg_pu200_dynknn_ft63k84k`, edge-aware filter) | 0.9312, 0.9319, 0.9322, 0.9325 (four runs) | 0.9319, 0.9321, 0.9341 (three runs) |
| GNN + FastWalkthrough (`checkpoint.acorn.9n4w1opj.step2424000`) | 0.9266, 0.9269 (two runs) | 0.9259 |

GraphMF-kNN keeps a different number of hits after the filter in every run (tens per event out of 31,000 to 44,000),
on the paper's graphs as on the built ones. The highest built run, 0.9341 (6148 particles), is 10 particles above the
highest run on the paper's graphs. The runs at 0.9341 (built), 0.9319 and 0.9322 (paper's graphs) used the locked
environment, the others torch 2.11.

For the GNN, the edge scores of two runs on the paper's graphs differ by at most 2e-5 and their connected-component
tracks are identical. On the built graphs the edge scores differ from the paper's graphs by up to 0.0066 and 0 to 2
connected-component tracks per event change (of about 2,600). With `hit_phi`, `hit_eta` and `track_particle_eta`
copied from the paper's graphs into the built ones, the scores differ by at most 4e-5 and the tracks are identical:
the one-ulp differences of `hit_phi` change the GNN scores. FastWalkthrough on the same scores gives the same tracks
each time, but follows score differences of 2e-5: the repeat run on the paper's graphs changes 0 to 2 FastWalkthrough
tracks per event, as do the built graphs.

## What the built graphs do not have

- The strip end points `hit_{top,bottom}_{x,y,z,r,phi}` of the paper's graphs. Acorn computed them from the ODD gen1
  detector description (a CSV of the module surfaces), which is not public. No released model reads them;
  `--detector-csv` adds them when that file is at hand.
- The torch-geometric `Data` wrapper: the graphs are plain dicts of the same tensors, which the readers of this
  repository and `scripts/run_acorn_graphs.sh` accept.
