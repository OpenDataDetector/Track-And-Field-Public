# GNN track builders on the test events

Pre-fit tracking rates of the three GNN track builders (FastWalkthrough, CC&JR, pure CC) and the CKF tracks on the 9,881
PU200 test events (the 9,998 test events without the 117 development events), physics selection, 2,424,000-update GNN
edge scores, shared hits, current evaluator. `cohort` holds the values in percent and the 15 to 100 GeV physics
targets (accepted, total). Fitted tracks were not rescored on these events. Regenerate the tabular of
`tab:gnn-track-builders` with `plot.py gnn_builders_table --out <paper root>`.
