# Matching tolerance at a pileup of 200

Technical efficiency at double-matching thresholds from 0.50 to 1.00 and the loose-DM fake rate of the six pipelines
of `tab:matching_tolerance`, on the 9,881 PU200 test events (the 9,998 test events without the 117 development
events, 79 groups of about 125 events). 84,000-update MaskFormer checkpoints, the 2,424,000-update GNN, shared hits,
current evaluator, fakes over all candidate-cut tracks. Per model, `cohort` holds the pooled values and `groups` the
number of groups. Regenerate the tabular with `plot.py matching_tolerance --out <paper root>`.
