# Encoder neighbourhoods of one query hit

`neighbourhoods.json` is the record that `figscripts/figures/neighbourhoods.py` writes next to
`fig/neighbourhoods.pdf`. It gives the event and the query hit. For each neighbourhood it gives the number of hits
in the neighbourhood (`keys`) and how many of them belong to the particle of the query hit (`track_hits_inside`).
Both counts include the query hit. `plan-{window,band,box}.json` are copies of the PU20 plans in
`R/runs/pareto-v1/plans` and `plan-graph.json` of the plan in `R/runs/pileup-ladder-v1/plans`; they set the
neighbourhood sizes. R is `$RUN_ROOT`.
