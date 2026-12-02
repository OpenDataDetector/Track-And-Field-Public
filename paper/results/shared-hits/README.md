# Shared hits among the CKF tracks

`ckf-shared-hits.json` counts hits that are on more than one track among the CKF tracks of the ColliderML release
(`reco/tracks`, after the greedy ambiguity solver). The counts are per event for two cohorts: `detailed`, the events
of `../pattern-recognition/detailed-pu200.json.zst`, and `paper1000`, the 1,000-event comparison cohort. A track is
a `track_id` with its `hit_ids`. Repeated (event, hit, track) rows count once.

`collect_paper_numbers.py shared-hits` writes the file from
`$COLLIDERML_SOURCE/simulation/full_pileup/ttbar/v1/parquet/reco/tracks`.
