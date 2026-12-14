# GNN track builders on the test events

Pre-fit tracking rates of the three GNN track builders (FastWalkthrough, CC&JR, pure CC) and the CKF tracks on the 9,881
PU200 test events (the 9,998 test events without the 117 development events), physics selection, 2,424,000-update GNN
edge scores, shared hits, current evaluator. `cohort` holds the values in percent and the physics
targets (accepted, total) at high pT, 8.11 to 100 GeV (`efficiency_8_100`, `targets_8_100`, the top four bins of
`trackeff_vs_LogPt`), which the table prints, and from 15.2 to 100 GeV (`efficiency_15_100`, `targets_15_100`).
`collect_logpt_counts.py` wrote the high-pT counts from the stored per-group counts on NERSC and checked that the same
files reproduce the 15.2 to 100 GeV counts. Fitted tracks were not rescored on these events. Regenerate the tabular of
`tab:gnn-track-builders` with `plot.py gnn_builders_table --out <paper root>`.
