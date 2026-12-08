# Training cost of the PU200 MaskFormer runs

- `logged-step-seconds.csv`: `step_seconds` of every timing row in the `metrics.jsonl` of ten PU200 training
  runs (rank 0, every 50th update): the eight below and the two of the EdgeGeo + dynamic kNN checkpoint,
  `pl_eg_pu200_dynknn_s42` to 63,000, then `pl_eg_pu200_dynknn_ft63k84k`. This is the forward, matching, loss, backward with the DDP all-reduce,
  clipping and the optimizer step. Data loading, validation and checkpointing are excluded. When a restart rewrites
  a step, the first record is kept. Keeping the last or the shortest record changes no sum by more than 0.02
  GPU-hours.
- `w2048-84k-ledger-jobs.csv`: the Slurm jobs of the window-2048 checkpoint at 84,000 updates in three segments
  (window-512 parent to update 49,000, window-2048 run to 63,000, continuation to 84,000), with the `sacct`
  allocation seconds from the job ledger. GPU-hours are 4 GPUs times the allocation time, summed per segment and
  rounded once. The total is the `compute.gpu_hours` of its `models/manifest.json` record.

`text_macros.py` sums step_seconds x (updates since the previous timing row) x 4 GPUs along the update history of
each checkpoint (`CHAINS` in that script):

| Checkpoint | Segments |
|---|---|
| EdgeGeo, 84,000 | `pl_eg_pu200_bg2_s42` to 63,000, then `pl_eg_pu200_ext84k` |
| FlexGeo, 84,000 | `pl_fg_pu200_bg2_s42` to 63,000, then `pl_fg_pu200_ext84k` |
| FlexGeo, edge-aware filter, 84,000 | `pl_fg_pu200_bg2_s42` to 63,000, then `pl_fg_pu200_ft_edgefilter` |
| default MaskFormer, window 512, 69,000 | `pl_va_pu200_bg2_s42` |
| default MaskFormer, window 2048, 84,000 | `pl_va_pu200_bg2_s42` to 49,000, `pl_va_pu200_bg2_s42_w2048` to 63,000, then `pl_va_pu200_w2048_ft_published` |

Each segment must end on its branch step, so a missing timing row raises an error. The logged rows sample every
50th update, so the sums estimate the update time from that sample.

`collect_paper_numbers.py training-cost` writes both files from `R/runs/post-lock/runs/<run>/metrics.jsonl`, the
job lists that `R/reports/paper-sprint-2026-11-24/remaining84k/w2048_84k_gpuh.py` selects, and `R/gpu_budget.json`. R is `$RUN_ROOT`.
