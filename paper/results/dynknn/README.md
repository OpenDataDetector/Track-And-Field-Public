# EdgeGeo + dynamic kNN: cost and the pairs the kNN adds

## Inference at 84,000 updates (2026-11-30)

The paper latency suite measures the resident tracker forward pass for
`checkpoint.maskformer.pl_eg_pu200_dynknn_ft63k84k` with compiled BF16 inference and contiguous decoder masks.
The percentiles describe the spread of the 32 per-event medians, each from 40 measured sweeps after five warm-ups.

| GPU | Median (ms) | 16th percentile (ms) | 84th percentile (ms) | Peak PyTorch allocation (GiB) |
|---|---:|---:|---:|---:|
| H100 NVL | 144.31 | 98.11 | 207.38 | 6.28 |
| RTX 5000 Ada | 268.26 | 203.39 | 423.18 | 6.25 |

Run the [paper latency suite](../compute-performance/README.md) with `--only edgegeo_dynknn`.
The edge-aware R97 filter was replayed on the paper cohort. Its frozen selection receipt differs from
the historical EdgeGeo receipt. For a matched run, set `PAPER_PREPARED` to the archived `prepared`
directory. Under `$COLLABORATOR_ROOT/compute-performance/dynknn-84k-20261130/`, the H100 report is in
`full/`, the RTX report is in `rtx5000-ada/`, and both use the frozen inputs in `prepared/`.

## Cost (2026-11-25, one NVIDIA A100-SXM4-80GB)

- `cost-steps.csv`: training step (`train`) and eager forward (`infer`) per event for 24 development events. The
  rows cover EdgeGeo with and without `blocks.dynamic_knn` (k 16, every 2 layers) and both decoder-mask layouts
  (`_default`, `_contig`). The kNN increase is the median over events of the paired per-event ratio.
- `cost-latency.json`: compiled bf16 inference with the paper latency protocol (32 events, 5 warm-up and 40
  measured sweeps; medians of the event medians). The EdgeGeo tracker is
  `pl_eg_pu200_bg2_s42` at 69,000 updates. The dynamic-kNN tracker is `pl_eg_pu200_dynknn_s42` at 21,500
  updates. Both are timed on the same hits. We assume the latency does not depend on the training state of
  either checkpoint.

## Inspection (2026-11-25)

The checkpoint is the decay branch `pl_eg_pu200_dynknn_s42_br15k25k` at 25,000 updates. The events are the 117
PU200 development events not in the diagnostic set.

- `knn-pairs.json`: for the module map (`0`) and each kNN search (layers 2 to 10), the number of unordered hit
  pairs. An added pair is an unordered pair of hits in which one hit is a kNN neighbour of the other and that is
  not a module-map edge. The file also counts the pairs whose two hits belong to the same particle and to the same
  target particle. It bins the target-particle pairs by their distance in hit order along the track.
  `module_map_consecutive_target_hits` counts consecutive kept hits of target particles on all 117 events and how
  many of them the module map joins. `module_map_consecutive_target_hits_rules_subset` is the same count from the
  static-rule analysis on 48 of the events, kept as a cross-check.
- `knn-swaps.json`: inference-only ACTS accepted and total counts of the technical tight efficiency and the very
  loose fake rate. The trained model runs with the kNN pairs reduced to a subset at inference (for example,
  only the pairs of different particles). `plain25k_none` is the matched branch trained without the kNN. The
  volume-restricted search is a mask on the dense similarity matrix, so it measures the efficiency of such a search,
  not its run time.
- `knn-search-blocks.json`: kept hits per event, per detector volume and per (volume, layer). The fraction of the
  pairwise comparisons that a search within each volume needs is the sum of the squared volume counts divided by
  the squared hit count.

`collect_paper_numbers.py dynknn` writes these files from `R/reports/dynknn-cost`, `R/reports/dynknn-physics` and
the side tables of the inspection on `$SCRATCH/dynknn-physics/side`. R is
`$RUN_ROOT`.
