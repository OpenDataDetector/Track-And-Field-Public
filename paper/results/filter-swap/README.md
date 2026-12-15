# PU200 filter-swap results

Each tracker fine-tuned from update 63,000 to 84,000 behind a different hit filter, or without one. These are the
numbers of `tab:filter_swap`, the `\Swap*` macros (Sec. 5.3, 5.4, abstract and conclusion), the `\Cluster*`
macros of the high-pT appendix and the EdgeGeo update-time macros.

Cohort: the 9,881 PU200 test events: the 9,998 test events of `pattern-recognition/detailed-pu200.json.zst` without the
117 development events, in 79 groups of about 125 events. Rescored with the current evaluator (shared hits, fakes over
all candidate-cut tracks).

| File | Content |
|---|---|
| `filter-swap.json` | per result tag: run, checkpoint artifact ID and sha256, kept hits per event, accepted/total ACTS counts |
| `cluster-controls.json` | technical tight efficiency per 125-event group for the cluster-feature comparison, and the stored group statistics |
| `update-times.csv` | sampled update times (every 50th update, four A100 GPUs) of the EdgeGeo fine-tunes with and without the edge filter |

Counts are pre-fit (ACTS proto level) with shared hit assignment, object threshold 0.2 and mask threshold 0.5.
`filter-swap.json` states the matching and the fake-rate definition. `EG_ext84k_exclusive` is the same EdgeGeo
predictions with exclusive assignment, used only for the shared-minus-exclusive macros. Kept hits are the mean hits
per event in the tracker input cache. The swap checkpoints are registered in `models/manifest.json` (releases v5 and
v7). The cluster-feature checkpoint (`FG_cf_84k`, also used by the shuffle and zero-feature controls) is
`checkpoint.maskformer.pl_fg_pu200_ft_clusterfeat` in the manifest; its rows carry the checkpoint sha256 and no artifact ID.

Regenerate the manuscript files from this directory:

```bash
PYTHONPATH=packages/tracking_core/src uv run --locked --only-group paper-test \
  python paper/plot.py pu200_swap_macros --output-dir .artifacts/paper
```

This writes `macros/pu200_final.tex` and `filter_swap.tex` (the tabular of `tab:filter_swap`). The generator checks
each registered checkpoint's sha256, schedule and branch point against the registry. `collect_filter_swap.py`
rebuilds this directory from the pilot run root on NERSC. Update all three files and `SHA256SUMS` together.
