# Paper figures, tables and macros

Everything in the paper that comes from a number is generated here from the condensed results in `results/`.
No ACTS, no inference and no event data are needed: install the `paper` dependency group and run, from the
repository root,

```bash
python paper/assets.py --out .artifacts/paper            # all 37 generators, a few minutes on one core
python paper/figscripts/utils/paper_asset_identity.py --generated .artifacts/paper
```

The second command compares every output with the manuscript copy in `expected/` (the revision in
`expected/REVISION`): PDFs page by page at 144 dpi, tables and macros byte for byte, or after removing comments and
mark-up where `paper-assets.json` says `normalized`, and the front-page JPEG by pixels within a tolerance (`image`:
JPEG bytes depend on the machine). `tests/test_paper_assets.py` runs the same comparison under
pytest. `AUDIT.md` at the repository root maps each figure, table and macro file to its generator, its condensed
results and its released models, and lists what is not reproducible here.

## Layout

| Path | What |
|---|---|
| `assets.py` | the list of generators and their arguments; `--only tables` or `--only figures` |
| `plot.py NAME ...` | runs one generator (`python paper/plot.py --help` lists them, `NAME --help` their options) |
| `paper-assets.json` | generated file, manuscript file, comparison mode and generator of every compared asset |
| `expected/` | the manuscript's copies of those assets |
| `figscripts/figures/` | one module per generator |
| `figscripts/utils/` | readers of the condensed results, count-based efficiencies, style, model names |
| `figscripts/architecture/` | TikZ sources of the four pipeline figures (`build.sh`, needs tectonic) |
| `results/<collection>/` | condensed numerical inputs, each with a README, `SHA256SUMS` and provenance |
| `collect_*.py`, `export_dataset_comparison.py` | how the condensed results were made from the evaluation reports (need the original reports, see below) |
| `paper_latency.py`, `run_paper_latency.py`, `benchmark_paper_latency.sh` | the component-latency benchmark behind `results/compute-performance` (GPU, released checkpoints) |
| `make_*_plots.sh`, `make_metrics_table.sh` | plots and tables from your own evaluation reports (`summary.json`, `histograms.pkl`) |
| `tests/` | unit tests of the readers and generators |

## Result collections

| Result collection | Scope |
|---|---|
| [compute-performance](results/compute-performance/README.md) | H100 NVL, A100 SXM4 and RTX 5000 Ada component latencies and the H100 tracking summary figure |
| [pattern-recognition](results/pattern-recognition/README.md) | Pre-fit efficiencies, quality, multiplicities, track lengths, tables and result macros |
| [track-fitting](results/track-fitting/README.md) | Fitted efficiency/resolution panels and selected fitting diagnostics, tables and macros |
| [GNN track-builder appendix](results/appendix/acorn-track-builder.json) | Pre-fit and fitted comparisons of FastWalkthrough, CC&JR and pure CC |
| [Impact parameters](results/appendix/d0_z0_efficiency.csv), [particle species](results/appendix/pid_efficiency.csv) | Pre-fit ACTS counts on the 9,998 PU200 test events, from a rescore of the saved predictions with separate selections per pT range and per species; standard errors over 80 groups of events (`d0_z0_efficiency`, `pid_efficiency`) |
| [hit-filter](results/hit-filter/README.md) | Calibration comparison on 128 events |
| [filter-swap](results/filter-swap/README.md) | PU200 trackers behind each hit filter or none, on the 9,881 test events |
| [highpt-9881](results/highpt-9881/README.md) | High-pT appendix on the 9,881 PU200 test events (`highpt_9881`) |
| [highpt](results/highpt/README.md) | Earlier high-pT collection on 9,883 PU200 events (1,000 diagnostic and 8,883 held-out test events) |
| [frontpage](results/frontpage/README.md) | Front-page event display (event 6709 of the 1,000 diagnostic events) |
| [emulation-gpuh](results/emulation-gpuh/README.md) | GPU-hours of the PU0 emulations and of the default models |
| [study-gpuh](results/study-gpuh/README.md) | Total GPU-hours of the PU0 building-block study (every run of the study directory) and of the PU200 trainings (four trackers, three hit filters): `macros/study_gpuh.tex` (`study_gpuh_macros`) |
| [pu0-histories](results/pu0-histories/README.md) | In-loop technical tight efficiency of the 264 final PU0 runs on 128 development events, every 5,000 updates: `fig/pu0_histories.pdf` and `macros/pu0_histories.tex` (`pu0_histories`) |
| [calibration](results/calibration/figures.yaml) | Inclusive and high-pT technical working-point scans |
| [calibration-rescore](results/calibration-rescore/README.md) | Re-scoring of every calibration point with one evaluator, scripts and provenance |
| [gnn-builders-9881](results/gnn-builders-9881/README.md) | GNN track-builder table on the 9,881 test events (`gnn_builders_table`) |
| [matching-tolerance](results/matching-tolerance/README.md) | Efficiencies at each matching threshold (`matching_tolerance`) |
| [module-maps](results/module-maps/README.md) | Edge efficiency versus pT on the 9,998 test events and cut-selection frontier |
| [dataset-comparison](results/dataset-comparison/README.md) | Hit eta, contributor pT and production radius; TrackML, ColliderML and ITk occupancy |
| [window-cost](results/window-cost/README.md) | One-A100 training-step cost and reach of the attention windows |
| [training-cost](results/training-cost/README.md) | Logged update times of the PU200 MaskFormer trainings |
| window-cost, training-cost | `tables/gpu_norm.tex` (`gpu_norm`): one-A100 benchmark steps and the median logged step of each checkpoint |
| [dynknn](results/dynknn/README.md) | Cost of GraphMF-kNN and the pairs the kNN adds |
| [gpu-profile](results/gpu-profile/README.md) | A100 kernel profile of the GNN |
| [shared-hits](results/shared-hits/README.md) | Shared hits among the CKF tracks |
| [neighbourhoods](results/neighbourhoods/README.md) | Record and plans of the encoder-neighbourhood figure |
| [pu0-ablation](results/pu0-ablation/README.md) | PU0 ablation arms and emulations: pre-registration, readouts, statistics |
| [appendix](results/appendix/supporting-numbers.json) | Supporting appendix numbers (`appendix_supporting_macros`) and the VanillaMF decay-length scan (`vanilla_decay_length`) |

## Bold values and files outside the compiled paper

The generators write the bold values of the tables: `filter_swap.tex` (best value of each column within a group of
rows; a group of one row has none), `selection_metrics_technical.tex` and `selection_metrics_appendix.tex` (each
column within a selection), `highpt_technical.tex` and `highpt_hardscatter.tex` (each row), `matching_tolerance.tex`
(each column) and `kf_fitting_effects.tex` (best ML model of each column). Best is the highest efficiency and the
lowest fake or duplicate rate, decided on the printed values, and ties are all bold. `kf_resolutions.tex` has no
bold: its cells are macros.

Some generated files are in the manuscript repository but not in the compiled paper at the revision in
`expected/REVISION` (for example `fig/pu0_differential.pdf`, cut on 14 December 2026). They are still generated and
compared; `AUDIT.md` lists them. `ablation_table.tex` has no Note column: the configuration added after the
registration (no RoPE) has `N/A` as its Holm p. The species sentences of the appendix use `PidGnnElectronGain` and
`PidGnnSigmaPlusLoss` of `appendix_supporting.tex` (`PidSigmaPlusTargets` is generated and not printed).

## Provenance and paths

Each collection records the event cohort, the evaluation settings, the code revision and the SHA-256 of the
checkpoints it was made from; `models/manifest.json` resolves those hashes to released files. The private run
directories that the provenance names are written with symbolic roots (`$RUN_ROOT`, `$DATA_ROOT`, `$SCRATCH`,
`$CERN_PROJECT`, `$COLLABORATOR_ROOT`, ...): the hashes of the original evidence are unchanged, and `SHA256SUMS`
were recomputed for files whose path strings were rewritten.

## From predictions to condensed results

The ACTS evaluation (`mltr-evaluate`, `tracking_core.eval`) writes `summary.json` and `histograms.pkl` per model.
`plot.py export_reports` condenses such reports into the pattern-recognition snapshot (contract:
`results/pattern-recognition/requirements.yaml`); the `collect_*.py` scripts condense the other studies. They read
the original reports under `$RUN_ROOT` and `$SCRATCH`, which are not part of this release (AUDIT.md, gap 10):

```bash
python paper/plot.py export_reports --requirements paper/results/pattern-recognition/requirements.yaml \
  --manifest my-reports.json --snapshot my-counts.json.zst
```

## Calibration figures

`results/calibration/figures.yaml` selects the series of the main and appendix calibration figures; `points.csv`
gives the decoder and cut values of each point and `inclusive.csv`/`highpt.csv` the counts.

## GNN macros

`macros/gnn.tex` and `macros/module_map_cuts.tex` read the released GNN checkpoint:

```bash
python scripts/models.py fetch checkpoint.acorn.9n4w1opj.step2424000
python paper/plot.py gnn_macros --artifact-id checkpoint.acorn.9n4w1opj.step2424000 --output-dir .artifacts/gnn
```
