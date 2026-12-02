# Selected track-fitting results

The main-body comparison in `selected-pu200.json.zst` uses the same 9,998
events and seven-measurement pre-fit selection as the detailed PU200 comparison.
The fitter requires a valid triplet seed. ACTS truth-finder tracks supply
the fitting reference. The two truth-pT windows are 1–2 and 5–15 GeV.
The ordered `events` list indexes each model's `tracks.proto` and `tracks.fit`
counts. The renderer bins these counts for the multiplicity figure. The hole and outlier profiles count
tracks before either veto and retain the paired event-group jackknife error.
The appendix uses eta-binned widths for all six parameters in both windows.
Resolutions use very-loose matches to technical particles after both cuts.
The [pattern-recognition collection](../pattern-recognition/README.md) identifies
the batch source and event manifest. Both snapshots record its SHA-256.
Each fitting model records the SHA-256 of the concatenated `verified.json`
receipts in batch order. Truth receipts are under `truth-supplement`.
The profile errors use the same 20 groups across pipelines, formed by shuffling
the 200 batches with NumPy generator seed 20261125 and grouping ten at a time.

The baseline calibration point and the appendix track-builder comparison use
matched 1,000-event controls in `../pattern-recognition/counts.json.zst`.
