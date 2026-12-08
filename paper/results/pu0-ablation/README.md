# PU0 ablation and emulation readouts

Inputs of the PU0 building-block study in the paper: Sec. 5.2 (`fig:ablation_forest`, `fig:ablation_pareto` =
`fig/pu0_money.pdf`), the ablation appendix (`tab:ablation_wave1`, `tab:ablation_final`, `tab:litemu_final`,
`fig:litemu_forest`), `fig:cluster_shape_pt` in the high-pT appendix, and the PU0 numbers in the text and the
conclusion (`macros/pu0_ablation.tex`).

## Files

| file | content |
|---|---|
| `event_counts.parquet` | per split (`test1000`, `eval1000` = the 1,000 development events), endpoint and event: the numerators that `load_endpoint` of the run-root `results-wave2/scripts/analyze.py` derives from the ACTS evaluator outputs (tight, very-loose DM, tight above 10 GeV, tight in pT and abs(eta) bins, fine pT bins of the cluster-shape figure, very-loose and tight fakes, very-loose duplicates) and the candidate-cut track count |
| `event_targets.parquet` | per split and event: the matching denominators (technical targets), identical for every endpoint |
| `endpoints.json` | per split: event order, and per endpoint the source directory, the sha256 of the four evaluator files read (`acts/summary.json`, `acts/events.parquet`, `acts/targets.parquet`, `fake/classes.json`) and the perfect and inclusive-DM counts |
| `configurations.json` | the registry of PU0 configurations: every variation of the two defaults (id, hypothesis condition, reference default, family, forest block, registered or added), the composite, the five emulations and the two published MaskFormer models with their rows in `emulations/FREEZE.json`; under `added`, the variations added after the test readout (no RoPE, DEVIATIONS 43, six seeds) with seeds, reference, census records, checkpoint sha256 and endpoint directories. The configuration counts of the text (`pu0_macros.py`: `\AblConfigurations`, `\AblVariations`, `\AblComposites`, `\AblEmulations`, `\AblPublishedModels`) and the arm lists of the forest figure are read from it |
| `census_final.json` | every ablation run: arm, backbone, seed, state, step, skipped and applied updates, rollbacks (`results-final/census_final.json`) |
| `design/` | hypothesis designs (`design_core.json`, `design_w3.json`), the seed-to-seed standard deviation over ten earlier seeds per default (`seed_sd.json`), the launch plan, and the sample-size rule (`sample_size.py`, `sample_size.txt`, `delta_sd.txt`) |
| `emulations/` | `FREEZE.json` (the frozen emulation rows and comparisons evaluated on the test events, with code-tree and checkpoint hashes), `ADDED.json` (the row added after the freeze: the HEPTv2-inspired model with LSH attention, DEVIATIONS 26, copied from the run-root `lsh/FREEZE.json` by `collect_pu0_ablation.py --add-added`; its comparisons are computed after the frozen ones), `rows_final.json` (the same rows and comparisons before the freeze, used for the development readout), `TEST1000_PLAN.md` |
| `protocol/` | `PROTOCOL.md`, `DEVIATIONS.md` (the run-root file of 2026-12-03, through entry 43), `DEVIATIONS_entry43_addendum.txt` (the test readout of the no-RoPE arm), `DEVIATIONS_entry43_seeds1005_1006_addendum.txt` (its seeds 1005 and 1006) and the pre-registration hash files of the deviations and of the freeze |

An endpoint is one evaluator output: an ablation run at 60,000 updates with the default writer (`ab_<arm>_<eg|fg>_s<seed>`),
or an emulation run with its frozen readout (`<run>@<readout>`). The split names follow the run root:
`eval1000` is the development set of the paper.

## Regenerate

Routine renders read the precomputed ablation and emulation statistics, ellipse covariances and cluster-shape intervals.
After changing the event counts, statistical inputs or analysis code, refresh these three files from the repository root, then update their entries in `SHA256SUMS`.

```bash
export OPENBLAS_NUM_THREADS=1
inputs=paper/results/pu0-ablation
PYTHONPATH=paper uv run --locked --only-group paper-test python -m figscripts.utils.pu0_results
uv run --locked --only-group paper-test python paper/plot.py pu0_money --ellipses-json "$inputs/ellipse_covariances.json" --out .artifacts/paper
uv run --locked --only-group paper-test python paper/plot.py pu0_cluster_shape --json "$inputs/cluster_shape_intervals.json" --out .artifacts/paper
```

```bash
export UV_PROJECT_ENVIRONMENT=$SCRATCH/venv-paper   # keep the environment off CFS
for g in pu0_ablation_forest pu0_emulations pu0_money pu0_cluster_shape pu0_macros; do
  uv run --locked --only-group paper-test python paper/plot.py $g --out docs/paper
done
```

`figscripts/utils/pu0_stats.py` is the statistics module of the protocol (section 4.2), copied from the run-root
`analyze.py`; `figscripts/utils/pu0_results.py` is a port of `results-final/scripts/analyze_final.py` (ablation, sha256
`513a2680...`) and `litemu3/analyze3.py` (emulations, sha256 `80cb5b4e...`). The bootstrap seeds are those of the
run root (20261116 for the readout, 20261124 for the ellipses, 20261125 for the cluster-shape figure).

Checked on 2026-11-28 against the run root and the Overleaf paper at `2e5ef33`:
- the dicts returned by `ablation_results()` and `emulation_results()` equal the run-root `results.json` and
  `results_{test1000,eval1000}.json` in all 52,424 numeric fields (bit-identical);
- `tables/ablation_table.tex` and `tables/litemu_final.tex` are byte-identical to the paper's;
- `ablation_forest.pdf`, `pu0_litemu_forest.pdf`, `pu0_money.pdf` and `pu0_cluster_shape_pt.pdf` rasterise
  (Ghostscript, 200 dpi) to the same pixels as the paper's; the ellipse covariances and the cluster-shape values
  equal the run-root caches;
- the tabular of `tables/ablation_wave1.tex` is identical, line by line, to the inline table `tab:ablation_wave1` (the interim wave-1 numbers equal the
  final readout on the development events);
- of the 73 macros, 72 correspond to a number in the paper text, and 69 of them equal it. Three differ:
  `\AblMoneyEmuSeedsMin` is `three` where the `fig:ablation_pareto` caption reads two (the published
  dynamic-query row, two seeds, is not plotted in `fig/pu0_money.pdf`); `\EmuPublishedMaskFormerLossMin` is `19`
  where the conclusion reads 17 for the models "with their published architectures and settings" (17 is the tuned
  dynamic-query row, first-hit threshold 0.1; `\EmuMaskFormerLossMin` keeps 17 for the appendix range over all
  rows); `\EmuTestDevMaxDiff` is `0.41` (0.402 rounded up) where the appendix reads "at most 0.4".

## Provenance

`collect_pu0_ablation.py` wrote `event_counts.parquet`, `event_targets.parquet` and `endpoints.json` from the sources of the run-root readouts
(`$RUN_ROOT/runs/ablation-appendix`), with `--check-analyze`:
every count equals the run-root `analyze.load_endpoint` output. The evaluator outputs themselves (ACTS histograms,
about 350 MB per endpoint) are stored only on `/pscratch`; `endpoints.json` records their sha256.

The readout was run with `PROTOCOL.md` (sha256 `d1417b1d...`, identical to `protocol/PROTOCOL.md`) and
`DEVIATIONS.md` (sha256 `234183ab...`, the digest of the first 42,593 bytes of `protocol/DEVIATIONS.md`); later entries (21 onward) were appended after the
readout. The PU0 GNN reference of entry 21 is not part of the paper figures.

The no-RoPE arm (`ab_norope_fg_s1001`-`s1006`, DEVIATIONS 43) was trained and read out after the test readout of
every registered arm: seeds 1001-1004 with Daniel's approval of 2026-12-03 for their test readout
(`protocol/DEVIATIONS_entry43_addendum.txt`), seeds 1005 and 1006 added with his approval of 2026-12-04 so that it has
the six seeds of a normal configuration (`protocol/DEVIATIONS_entry43_seeds1005_1006_addendum.txt`, written before any
run of those seeds). Its test inference used the same events, the same writer
(`results-final/scripts/infer_t1k.py`, legacy exclusive, object 0.3, mask 0.5, code tree `code-5061ca0` of the RopeMF
default) and the same scoring (`results-final/scripts/score_final.py`) as the other arms; the run-root
`norope/FREEZE.json` and `norope/FREEZE_s1005_s1006.json` hold the checkpoint, plan and script hashes written before
the test inference. `collect_pu0_ablation.py --add-added --check-analyze` appended its endpoints (test1000 and eval1000)
to the condensed tables and left the other rows unchanged. `ablation_results()` gives it under `added`: a normal
configuration of the RopeMF encoder family (F7F), paired against the RopeMF default on the same six seeds with the
estimator and pair minimum of the registered arms, computed after every registered comparison: every other number is
unchanged (checked field by field by the run-root `norope/registry_regen.py` and
`norope/registry_regen_s1005_s1006.py`). `ellipse_covariances.json` keeps the stored covariances of the other points
(their recomputation agrees to a relative 1e-9); the no-RoPE point is drawn last from the same random stream. It is
in no Holm family; whether it joins F7F is decided separately, since that changes the Holm p of head_windows.
`norope_loss_split.json` (run-root `norope/loss_split.py`) joins the test1000 ACTS target records of each no-RoPE run
and its paired RopeMF default by event and particle: of the targets the default matches tightly and no RoPE does not,
the share still matched very-loose, and the split by the failed tight requirement (completeness only, purity only,
both), inclusive and above 10 GeV; `pu0_macros.py` writes the `\AblNoRope...Share` macros from it.

`endpoints.json` records the sha256 of the four evaluator files read per endpoint, not of the ACTS histogram files
(`acts/histograms.pkl`, which the readout does not use). Most sources are on `/pscratch`; 86 development-event
sources are in the run tree on CFS. `FREEZE.json` names the code tree of each emulation row in words and the
checkpoint sha256 of each MaskFormer and decoder-free seed (none for the native EncCla model). The training code
patches and the checkpoints are registered separately in `models/manifest.json`.

`SHA256SUMS` lists the sha256 of the stored files. Update the data, the generators and the checksums together.
