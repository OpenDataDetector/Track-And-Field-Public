# High-pT appendix results

Pre-fit tracking counts of the high-pT appendix (`app:highpt`): `fig:highpt_eff_pt`, `tab:highpt` and the
`\Highpt*` macros.

Cohort: 9,883 ttbar PU200 events. These are the 1,000 diagnostic events (`pu200-newcuts-paper1000-v1`,
`\NumEvaluationEventsFullPileup`) and 8,883 held-out test events (`pu200-newcuts-test10k-b1-v1` to `-b4-v1`, 2,000,
2,000, 2,000 and 2,883 events). The held-out events are disjoint from the training, validation and diagnostic events.
This is not the 9,998-event cohort of `pattern-recognition/detailed-pu200.json.zst`, and not the 1,000-event cohort of
`filter-swap/`. The events of each group are in `event-ids.json`.

Groups: every ACTS evaluation chunk of 125 events is one group. The last chunk of `b4` has 8 events and joins the
group before it, so there are 79 groups (8 diagnostic, 71 held-out). Paired differences between two models give the
pooled difference and a 95% interval: the mean of the 79 per-group differences plus or minus
t(0.975, 78) sd / sqrt(79).

| File | Content |
|---|---|
| `highpt.json` | cohort, settings, bin edges, group names, and per model the description and the identity of the scored predictions (checkpoint path and sha256, config sha256, thresholds, receipt paths) |
| `group-counts.csv` | per model and group: events, technical tight efficiency, hard-scatter physics tight efficiency and very loose fake rate as accepted/total ACTS counts |
| `group-bins.csv` | per model and group: technical tight efficiency per `trackeff_vs_LogPt` bin (accepted and total) |
| `pooled-bins.csv` | the same bins summed over all groups, with their edges in GeV |
| `event-ids.json` | event IDs of each group |

Counts are pre-fit (ACTS proto level). Tight is `proto@tight` (0.9, double matching), technical selection. Very loose
is `proto` (0.5, double matching); the fake rate is over all candidate-cut tracks. High pT is the four bins from
8.11 to 100 GeV (65,868 technical target particles). The MaskFormer predictions use shared hits with object threshold
0.2 and mask threshold 0.5, one inference per checkpoint. The CKF tracks are the published tracks of the ColliderML
release, scored as the ACTS reference sample of the same chunks. The GNN is the Acorn GNN-128 at update 2,424,000
(`checkpoint.acorn.9n4w1opj.step2424000`) with FastWalkthrough at component, minimum and add thresholds of
0.075, 0.2 and 0.6, on all 9,883 events.

Models: `CKF`, `GNN`, `EG_ext84k` (EdgeGeo paper run), `EG_dynknn_ft84k` (EdgeGeo + dynamic kNN, 84,000 updates),
`EG_dynknn_cf_ft84k` (the same with cluster features from update 63,000), `FG_ext84k` (FlexGeo paper run),
`FG_cf_84k` (FlexGeo + cluster features from update 63,000), `OVC_ext_84k` (FlexGeo trained on the hard-scatter
overlay events), and the shorter EdgeGeo runs with and without the kNN quoted in the text: `EG_69k`,
`EG_dynknn_69k` (decayed from 63,000 to 69,000 updates) and `EG_br25k`, `EG_dynknn_br25k` (decayed from 15,000 to
25,000). `highpt_macros.py` checks that all ten MaskFormer checkpoints are registered in `models/manifest.json`
(releases v3, v5, v6 and v8), matching by checkpoint sha256. The GNN edge scores come from
`checkpoint.acorn.9n4w1opj.step2424000`; `collect_highpt.py` records that sha256 for every event set.

Regenerate the manuscript files from the repository root:

```bash
PYTHONPATH=packages/tracking_core/src uv run --locked --only-group paper-test \
  python paper/plot.py highpt_eff_vs_pt --out .artifacts/paper/fig
PYTHONPATH=packages/tracking_core/src uv run --locked --only-group paper-test \
  python paper/plot.py highpt_macros --out .artifacts/paper
```

The first writes `highpt_eff_vs_pt.{pdf,png,json}` (`fig/highpt_eff_vs_pt.pdf` in the manuscript). The second
writes `macros/highpt.tex` and `tables/highpt.tex` (the tabular of `tab:highpt`).

`collect_highpt.py` rebuilds this directory on NERSC from the scored chunks
(`$SCRATCH/study-scoring-1000/chunks` for the diagnostic events,
`$SCRATCH/highpt-heldout/chunks` for the held-out events and for the CKF and GNN everywhere) and the
inference receipts (`infer_sh/<tag>/inference.json`; for the GNN, the `timing.json` of the edge scores named by the
predictions' `meta.json`, which gives the checkpoint sha256 and the events). It refuses a model whose receipts differ
between event sets, whose thresholds or hit assignment differ from those stated above, whose scored events are not in
its receipt, or whose groups, events or technical targets differ from those of the CKF tracks. It needs about five minutes on one CPU node. Update all files and `SHA256SUMS` together.
