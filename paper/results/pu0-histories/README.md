# In-loop efficiency histories of the final PU0 runs

The technical tight pre-fit efficiency of each final PU0 run during its training, for the figure
`fig/pu0_histories.pdf` (`figscripts/figures/pu0_histories.py`): tight efficiency against training updates, one curve
per configuration of the summary figure `fig/pu0_money.pdf`.

| File | Content |
|---|---|
| `histories.csv` | one line per run and evaluated update: run, group and configuration (as in `results/study-gpuh/pu0-runs.csv`), seed, update, tight matched targets, technical targets, and their ratio in percent |
| `table_readout.csv` | same columns: the saved checkpoints of the runs of the two trackers with the Refiner, every 4,000 updates, re-read with the readout of the table |
| `SOURCES.json` | run root, the logged key, sha256 and size of every `validation.jsonl` read, the runs without a 128-event series, and under `table_readout` the readout, tools and sha256 of every scored summary of `table_readout.csv` |

## Source

Every run of the study directory `runs/ablation-appendix/runs` of the pilot run root evaluates the model with ACTS
during training and logs the result in its `validation.jsonl`: on 16 development events every 1,000 updates, and on
128 development events every 5,000 updates (keys `val128/...`).
`collect_pu0_histories.py` keeps the 128-event series of `val128/acts/proto@tight/efficiency` with its counts
(`_accepted`, `_total`), for the 264 final runs of the tables (`table = 1` in `results/study-gpuh/pu0-runs.csv`). The
same 128 events and 5,604 technical targets are used in every run. A repeated update keeps its last record.

262 runs have a series, 3,141 points in all. The two runs without one are the failed seeds `le1_v62606_s1002` and
`le3_v6_t0.1_q256_lr05_s1001`, which are not in the tables. Three runs have no evaluation at one update
(`le1_egt_a_lr05_s1003` at 10,000, `ab_no_mask_attention_eg_s1001` at 45,000, `ab_ignore_nontarget_eg_s1001` at
55,000); the figure interpolates these linearly within the run.

## What the curves are, and are not

- The events are development events. The tables and the summary figure use the 1,000 test events.
- The in-loop evaluation uses the track writer of the training plan, not the readout chosen for the tables (object
  and mask thresholds of the MaskFormers, connected-components cut, condensation thresholds, token grid). The one
  exceptions are the two trackers with the Refiner (next section).
- For the 37 configurations drawn from the in-loop series, the seed mean of the last point is 0.1 to 1.7 percentage
  points below the tabulated test value (median 0.7). The edge classification and object condensation emulations are
  at 1.4 and 1.7.
- Not drawn: `own_decoding` and `ocaux`, second readouts of runs drawn as the GraphMF default and `oc_aux`; and every
  configuration that is not a point of the summary figure (the composite, the registered object condensation and
  dynamic-query rows, the LSH row). Their runs are in `histories.csv`, and so are the in-loop series of both
  training stages of the two rows with the Refiner, which are final runs of the tables and are not drawn (next
  section): the Refiner stages, and the AlphaHits-inspired trackers `aht_e_lion1_60k_s1001` to `s1003`. The
  TrackFormers-inspired trackers are the runs of their own curve.
- The runs of a curve are the successful seeds of the test readout, as in the summary figure.

## Trackers with the Refiner: saved checkpoints every 4,000 updates re-read with the readout of the table

The Refiner stages of the AlphaHits-inspired tracker (`ahr_rlion60`, runs `ahr_d_lion05_60k_s1001` to `s1003`,
DEVIATIONS 44) and of the TrackFormers-inspired tracker (`ref_lion60`, runs `ref_c_lion08_60k_s1001` to `s1003`,
DEVIATIONS 45) train for 60,000 updates with the shared recipe. Their in-loop evaluation uses an existence floor of
0.1 (48.8% at 60,000 updates for the AlphaHits-inspired runs, in `histories.csv`), while the table uses the readout
frozen in `alphahits/FREEZE_RLION60.json` and `refiner/FREEZE_LION60.json` (both `e0.02_m0.5_exist_x_hits`: existence
floor 0.02, mask cut 0.5, at least 3 hits, keep fraction 0.5, ranked by existence times hits). The in-loop series are
therefore not drawn. Instead the 15 saved checkpoints of each run (4,000 to 60,000 updates) were read again with the
readout of the table, on the same 128 development events and 5,604 technical targets:

- inference: `runs/ablation-appendix/alphahits/refiner_grid.py` on CPU in fp32, as for the table value, into
  `<run>/eval/step-<update>-curvecpu/<point>/dev128/`;
- scoring: `runs/ablation-appendix/alphahits/score_ah.py`, the ACTS scoring of the table; the scored
  `acts/summary.json` of each endpoint is copied next to its predictions, where `collect_pu0_histories.py` reads the
  `proto@tight` counts. The collector takes the runs, the readout point and the last update of each row from its
  freeze file (`collect_pu0_histories.TABLE_READOUT`), checks the inference record of every endpoint against them and
  records the sha256 of the freeze file in `SOURCES.json`. After a new freeze of a row, rerun the collector.

`table_readout.csv` has the 90 points. Seed mean of the tight efficiency:

| Updates | 4,000 | 8,000 | 12,000 | 16,000 | 20,000 | 24,000 | 28,000 | 32,000 |
|---|---|---|---|---|---|---|---|---|
| AlphaHits-inspired [%] | 63.03 | 65.11 | 65.78 | 66.36 | 67.09 | 68.02 | 67.81 | 68.88 |
| TrackFormers-inspired, with Refiner [%] | 57.92 | 62.13 | 64.38 | 65.68 | 67.39 | 68.70 | 68.86 | 69.50 |

| Updates | 36,000 | 40,000 | 44,000 | 48,000 | 52,000 | 56,000 | 60,000 |
|---|---|---|---|---|---|---|---|
| AlphaHits-inspired [%] | 69.36 | 69.53 | 69.79 | 69.62 | 70.86 | 71.66 | 71.92 |
| TrackFormers-inspired, with Refiner [%] | 69.91 | 70.81 | 71.34 | 71.76 | 73.64 | 75.26 | 76.69 |

The last points are 0.5 and 0.4 percentage points below the tabulated test values (72.46 and 77.12), inside the range
of the other curves. These curves have their own updates (every 4,000, the others every 5,000), so they are not part
of the rank correlation between 10,000 and 60,000 updates; their first point, at 4,000 updates, is left of the axis
range of the figure.

## Regenerate

```bash
PYTHONPATH=packages/tracking_core/src uv run --locked --only-group paper-test \
  python paper/plot.py pu0_histories --out .artifacts/paper
```

writes `fig/pu0_histories.pdf`. Not in `make_paper_assets.sh`. The labelled curves carry a band of one standard deviation over seeds (n - 1; no band for one seed); `--bands defaults` draws it for the two defaults only and `--bands none` for no curve. On NERSC,
`collect_pu0_histories.py` rebuilds this directory (both CSV files) from the run root in under a minute on a login
node:

```bash
uv run --locked --only-group paper-test python paper/collect_pu0_histories.py
```

Update all files and `SHA256SUMS` together.
