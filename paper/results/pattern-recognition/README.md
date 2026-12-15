# Pattern-recognition results

The baseline table and detailed PU200 comparison use `detailed-pu200.json.zst`. It covers the
10,000-event test split excluding events 31298 and 89521, which contain
measurements without truth associations. All 128 development events in
`../hit-filter/graph-calibration.json.zst` occur in this cohort.
Pre-fit tracks require seven measurements.
The fit still requires a valid triplet seed. The snapshot retains the counts
for the tables, differential efficiencies, track and measurement multiplicities,
and quality profiles. The fitting snapshot supplies the Gaussian core widths.
The snapshot stores ordered event IDs and each pipeline's prototrack count
per event in `track_stats.per_event`. MaskFormer-2048 contributes to the tables only.

`logpt-pu200.json` holds the technical loose-DM and tight-DM counts per `trackeff_vs_LogPt` bin of all six
pipelines on the same events. `tab:highpt_technical` uses the standard pT ranges of the paper (1 to 2.3, 2.3 to 8.1,
8.1 to 15.2 and 15.2 to 100 GeV; high pT is 8.1 to 100 GeV), which are bins of this axis. The snapshot has these
histograms for five pipelines and not for MaskFormer-2048, so `collect_logpt_counts.py` condensed them from the
stored evaluations of the same predictions on NERSC. For the five pipelines the counts equal the snapshot's, and
`paper_review_assets.py` checks this on every run. The hard-scatter table `tab:highpt_hardscatter` keeps the stored
table bins (1, 2, 5, 15, 50 GeV): its duplicate counts exist only on that axis.

The source collection is
`$COLLABORATOR_ROOT/score-scans/pu200-detailed-9998-20261126`. Its
`verified-final.json` identifies the 200 batch receipts per model.
The snapshot records their index digests, the evaluation revision and the digest
of `reproduction/eval9998.json`. The prediction audit and the 84k checkpoint
and filter identities are in `reproduction/prediction-audit.json` and
`reproduction/plan.json`. The GNN uses the FastWalkthrough settings in
`../appendix/acorn-track-builder.json`.

The EdgeGeo + dynamic kNN results use the plain 84k checkpoint identified in
`../calibration/inclusive.json`. Its 9,998-event run and batch receipts are in
`$CERN_PROJECT/gnn_colliderml/edgegeo-dynknn-9998-20261130/verified-final.json`.

`counts.json.zst` retains the seeded GNN efficiency for the 1,000-event filter comparison,
the published-track rates on the 1,000 events (no longer read by the calibration figures,
which use the 100-event reference in `../calibration/inclusive.json`), and eight efficiency histograms for
the appendix track-builder comparison (GNN and published tracks, before and
after fitting, versus truth pT and eta). The ordered event IDs, model
identities and inference settings tie the controls to the original studies.
`counts.provenance.json` identifies the source revision and the projected file.
`SHA256SUMS` records the compressed bytes of both snapshots. In `counts.json.zst`, the report directory of the GNN
reference and the track directory of the published tracks are written with `$SHARED_ROOT` and `$COLLABORATOR_ROOT`;
the hashes in `SHA256SUMS` and `counts.provenance.json` are those of the rewritten file.
