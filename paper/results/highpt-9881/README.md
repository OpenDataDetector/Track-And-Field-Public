# High-pT appendix results, test events only

Same files and format as `../highpt/README.md`, on 9,881 ttbar PU200 test events: the 9,998 test events of
`pattern-recognition/detailed-pu200.json.zst` without the 117 development events (equivalently, the 9,883 events of
`../highpt/` without events 31298 and 89521). The 79 groups and the paired intervals are as in `../highpt/`, and the
scored predictions are the same as there. `highpt.json` does not carry the checkpoint digests, so the generator
`figscripts/figures/highpt_9881.py` does not check the checkpoint registry. It writes `macros/highpt.tex`,
`tables/highpt.tex` and `fig/highpt_eff_vs_pt.pdf` of the paper.
