# Calibration scan with the current evaluator (2026-12-04): provenance

The counts in `../calibration` (paper Fig. 7 and its appendix version), all 329 points and both CKF references,
come from one evaluator: `mltr-evaluate` (`pilot.score.prediction_run`) of origin/main 3f93b2f6, pyacts 48.5.0,
technical selection, shared hits, working points, at least 7 measurements, chi2 100, at most 2 holes and 2 outliers,
pre-fit fakes over every candidate-cut track. Inclusive: the 100 events of `inclusive.json`, truth pT >= 1 GeV,
fitted pT >= 0.9 GeV. High pT: the 400 events of `highpt.json`, truth and fitted pT >= 10 GeV. This directory holds
the scripts that produced them.

Inference, one pass per checkpoint (`evaluation.sources` in the JSON companions):

- MaskFormer: `scripts/scan_infer_shared.py` stores, per event, the object probability of every query and every
  (query, hit) pair with object probability >= 0.01 and mask probability >= 0.3, bf16, with the run's own code copy.
  EdgeGeo, FlexGeo, Window-2048 and Window-512 were inferred on 2026-11-26. EdgeGeo + dynamic kNN (84,000 updates,
  contiguous decoder masks as trained) was inferred on 2026-12-04 (`scripts/gpu_work_dk.sh`, one A100 on `shared`,
  ledger 8ed1758864, Slurm 62633224, 0.10 GPU-h). `scripts/task.py` builds the shared predictions of each grid point
  from these pairs.
- GNN: the edge scores of the 2,424,000-update release checkpoint on these events, written on 2026-11-27 by
  `baselines/acorn/adapter/infer_graphs.py` (`runs/gnn-pu200-paper/scripts/gnn_infer.sh`, ledger a21662ae68).
  `scripts/gnn_build.py` rebuilds the tracks of all 104 points on CPU with Acorn 7e10a43 in the pinned image:
  FastWalkthrough and pure CC through `rebuild_tracks.build`, CC&JR through Acorn's `CCandJunctionRemoval` (edge and
  junction cut = `score_cut_cc`, minimum chain length 7). The FastWalkthrough labels at c078 equal those of the
  paper's c078 run hit for hit. `task.py` maps hit ids as `runs/gnn-pu200-paper/scripts/combine_gnn.py`.

Scoring: `scripts/worker.py` and `scripts/job.sh` (CPU, `-A <account>`, debug and interactive), one task per
(point, cohort, chunk), task lists in `scripts/tasks_*.txt`. `scripts/collect_all.py` sums the chunks into
`../calibration/*.csv`; `scripts/update_json.py` writes the `evaluation` block; the high-pT CKF reference was
written with `collect_calibration_reference.py`.

`direct.json`: the chosen point of each figure model scored from the handover predictions, which are separate
inference runs of the same checkpoints. Their tight efficiencies differ from the scan's by up to 0.07 points on the
inclusive events and up to 0.53 points (10 of 1,895 particles) on the high-pT events.
`scripts/cmp_gnn_handover.py` shows that the handover GNN predictions differ from these in a few dozen hits per
event.
