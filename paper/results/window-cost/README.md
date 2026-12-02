# Attention-window cost at a pileup of 200

Benchmark of 2026-11-20 on one NVIDIA A100-SXM4-80GB (Slurm 61639871): torch 2.9.1, FlashAttention 2.8.3, bf16
autocast, no `torch.compile` on the model, TF32 off, batch size 1. The first 24 development events of
`pu200-newcuts-train80k-v1` are used, with the same event IDs behind every filter. The checkpoints are loaded with
strict loading. Within one checkpoint, the configurations differ in the encoder window size and the decoder-mask
layout. The window has no learned parameters. A training step is `PilotTracker.training_step` with Lion at learning
rate 1e-30, so the weights stay fixed. Timing uses CUDA events. Three untimed warm-up passes run before the 24 timed
events.

- `tracker-steps.csv`: one row per configuration, mode (`train` step or `infer` model time) and event, with the
  peak allocated GPU memory. Configurations `va_pub_w*` use the window-2048 MaskFormer at 84,000 updates behind the
  published filter. `_contig` selects the contiguous decoder masks (same model and loss).
- `filter-steps.csv`: median training step, inference time and peak memory of the published hit filter (trained
  at window 1,024) at windows 512 to 16,384, over the same events.
- `reach.csv`: the fraction of a hit's same-particle hits within +-W/2 sorted-phi ranks (periodic). It is
  pooled over target hits of the same 24 events, for one encoder layer and for twelve stacked layers.

`text_macros.py` takes ratios of medians from these files. `collect_paper_numbers.py window-cost` writes them from
`R/reports/window-cost/{data.json,filter_data.json,reach.json}` (`SOURCES.json` records their digests). The
benchmark scripts are in `R/reports/window-cost/scripts`. R is `$RUN_ROOT`.
