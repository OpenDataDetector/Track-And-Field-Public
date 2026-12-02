# ColliderML / TrackML paper comparison

The figure compares 100 events each from ColliderML Release 1 ttbar PU200
(existing GNN testset) and original TrackML accuracy-phase training data.
These are descriptive cohorts, not a reconstruction-performance evaluation.

`counts.json.zst` contains only the four histograms needed for three panels:
all-hit and signal-hit eta, charged-contributor pT and production radius.
It stores integer bin/flow counts, integrated totals, exact event IDs,
selections and source provenance. `SHA256SUMS` covers the checked-in numerical inputs.

## Extract and plot

Run from the repository root. TrackML CSVs are read directly from the ZIP;
ColliderML uses prepared copies of raw arrays with one event per Parquet row
group. Only one event is processed at a time; no event files are extracted.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
uv run --locked --only-group dataset-analysis python paper/export_dataset_comparison.py \
  --trackml $CERN_PROJECT/data/TrackML/zenodo-4730167/train_1.zip \
  --colliderml $SHARED_ROOT/artifacts/datasets/ttbar_pu200-gnn-testset-1000ev-rg1 \
  --manifest $SHARED_ROOT/artifacts/datasets/ttbar_pu200-gnn-testset-1000ev/manifest.json \
  --events 100 --output .artifacts/dataset-comparison/counts.json.zst
```

Each dataset's IDs are independently permuted with seed 20261113, then the
first 100 are selected and sorted. SHA-256 hashes identify the selected decoded
input columns, cohort manifest and extractor; they do not certify entire raw
files or unselected events. The downloaded TrackML archive's published MD5
was verified separately.

Render from checked-in results without raw data:

```bash
uv run --locked --only-group paper-test python paper/plot.py dataset_comparison \
  --output .artifacts/paper/dataset_comparison.pdf
```

The standard `make_paper_assets.sh` includes this figure, using the shared paper
style. `paper-assets.json` maps it to the pinned Overleaf manuscript asset.

## Definitions

- All hits use recorded positions, including unassigned truth. Signal hits
  require particle pT>1 GeV, |eta|<3, production r<2 mm and |z|<200 mm, without
  an additional charge or primary cut. All-hit curves are solid; signal curves
  are dotted. Legend totals include entries outside displayed ranges.
- Particle spectra count charged particles contributing at least one recorded
  hit, once per particle. Production radius has linear x with 5 mm bins.
  Displacement alone does not identify material secondaries.
- Densities are per event and per unit horizontal coordinate; underflow,
  overflow and nonfinite counts are retained. Hit eta uses log y starting at 100.
- One ColliderML hit (event 5647, particle 120033) lacks particle properties.
  It remains in all hits and is excluded from property-dependent selections.
  TrackML particle ID zero is counted separately as unassigned truth.

## Detector-region hit fractions

`hit-fractions.json` records pooled pixel, short-strip and long-strip hit counts
on the same 100 ColliderML events. It includes all raw tracker hits and,
separately, hits belonging to technical target particles, using the cuts from
`tracking_core.eval.selection_cuts('technical')`. Unknown particle IDs remain in
the raw population but cannot enter the target population. Fractions divide the
region count by the total hit count of that population, not by the event count.
These are occupancy fractions, not expected hole opportunities.

The generator maps raw volume IDs through the existing geometry-ID map and ACTS
detector-region definitions. Its receipt identifies the cohort, geometry and
selected decoded input columns; it does not certify whole raw files.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
uv run --locked --only-group dataset-analysis python paper/plot.py hit_fractions \
  --dataset $SHARED_ROOT/artifacts/datasets/ttbar_pu200-gnn-testset-1000ev-rg1 \
  --output .artifacts/paper/macros/hit_fractions.tex
```

Omit `--dataset` to regenerate macros from the stored counts without raw data;
the aggregate paper-assets command does this automatically. Macros are
`ColliderML{Pixel,ShortStrip,LongStrip}HitPercent` for raw hits and
`ColliderMLTechnical{Pixel,ShortStrip,LongStrip}HitPercent` for target hits.
`ColliderMLHitFractionEvents` records the event count. Percentages have one
decimal place and do not include a percent sign.

## ATLAS reference

`atlas-itk-fig09-pu200.json` directly stores the digitized sum of pixel and strip
clusters from [ATLAS IDTR-2023-01 Figure 9](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/IDTR-2023-01/fig_09.pdf),
with source URL, PDF hash and method. No ATLAS extraction or download is needed.
The sample is ttbar at 14 TeV, mean pileup 200, ITk layout 03-00-00.
Vector square-marker centres give 50 pixel bins and 34 strip bins; missing strip
coverage outside |eta|<2.72 contributes zero. The sum spans -4<eta<4 in bins of
width 0.16, divided by that width when plotted. No uncertainties were digitized.
The approximate integral is 462.8k clusters/event. The requested legend label
"ATLAS ITk all hits" denotes these published clusters, as clarified in the
legend title and manuscript caption; this is not an identical hit definition.

Raw-data references: [TrackML](https://zenodo.org/records/4730167) and
[ColliderML Release 1](https://arxiv.org/html/2512.15230v1).
