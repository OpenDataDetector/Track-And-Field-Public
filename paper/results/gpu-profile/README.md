# GNN kernel profile on A100

`gnn-a100-profile.json` holds a profile of the GNN (hidden dimension 128, eight message-passing iterations) on
one NVIDIA A100-SXM4-80GB, taken on 2026-11-23 (Slurm 61857336). The GNN is compiled as in the latency suite.

- `modes.<bf16|tf32>.kernels`: the nsys kernel summary (`cuda_gpu_kern_sum`) over six cohort events with three
  measured forwards each (18 forwards per mode), with bf16 autocast and without autocast (TF32).
  `measured_forwards` is counted from the NVTX ranges of each capture (`prof/nsys_<mode>.sqlite`).
- `modes.<mode>.suite_summary_ms`: the latency-suite median over the 32 cohort events for the same two modes.

The caption of the latency table quotes the bf16 ATen scatter-add kernel time and the total kernel time per
forward, and the TF32 suite median. `collect_paper_numbers.py gpu-profile` writes the file from
`$SCRATCH/paper-latency-a100/{prof,diag}`.
