# Hit-filter calibration results

`graph-calibration.json.zst` and `published-calibration.json.zst` contain two
operating points per filter on 128 shared calibration events. `SHA256SUMS`
identifies the stored bytes. The unified command in [the paper guide](../../README.md)
produces `hit_filters.pdf` and its JSON audit from these inputs.

Dots are events; stars are hit-weighted aggregates. This is calibration data,
not an independent test or a full ROC curve. Signal-hit recall is not particle
efficiency or a truth ceiling; hit-count reduction is not a measured end-to-end
speedup. Keep this cohort distinct from the 1,000-event tracking comparisons.

Update both inputs and checksums together when replacing this study. Preserve
source and selection metadata; previous collections belong in Git, not dated
directories. Individual diagnostics use `plot.py filter_comparison --help`.
