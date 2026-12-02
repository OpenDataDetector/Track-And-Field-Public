# PU0 ablation appendix: launch plan, 2026-11-13

Preparation only. Nothing was launched, no GPU was used, no existing file was changed. Everything here was written to
`R/runs/ablation-appendix/launch-plan-2026-11-13/`. R = $RUN_ROOT.

Scope: the approved core list (OPTIONS.md, approved 2026-11-06, PLAN.md section 10): 25 arms, 28 hypotheses, 14
families, 60k updates, 1.5 pt target, ceiling about 2,490 GPU-h.

Summary:

| quantity | value | source |
|---|---|---|
| seed sd at 0.5x, 60k, dev1000 | EdgeGeo 0.491 pt, FlexGeo 0.317 pt (10 seeds each) | computed from files |
| s_pair from the rule | EdgeGeo 0.899 pt, FlexGeo 0.580 pt | computed (rule script) |
| seeds per condition | 6 to 8 (EdgeGeo default 8, FlexGeo default 6) | computed (rule script) |
| confirmation training runs | 197 | computed (rule script) |
| GPU-h at 60k | 1,311 as charged per run; 1,377 with 5% failures; 1,517 at the protocol's 7.7 per run | computed from the ledger |
| GPU-h at 120k | 2,623; 2,754 with 5% failures; 3,034 at 15.4 per run | inferred (2 x the 60k cost) |
| wall-clock, 60k | 3.8 days on 4 nodes, 2.1 days on 8 nodes, queue time not included | computed from one measured window |
| wall-clock, 120k | 7.5 days on 4 nodes, 4.3 days on 8 nodes, queue time not included | inferred |
| arms with a switch in the frozen code | 13 of 25, none smoke-tested on the locked recipe | grep of the frozen tree |
| arms with no usable switch in the frozen code | 12 of 25 | grep of the frozen tree |

## 1. Seed sd at the 0.5x recipe

Metric: dev1000 (directory name `eval1000`) technical tight inclusive efficiency before the fit, step-060000 checkpoint,
ACTS evaluator. Read from `<run>/eval/step-060000/eval1000/acts/summary.json`, field
`inclusive_metrics.input.proto@tight.trackeff_vs_eta` (the field `phase2/report.py` reads). Script `seed_sd.py`, output
`seed_sd.json`.

| model | runs | n | mean % | seed sd (pt) | sigma_U = 1.2934 x sd | s_pair = sqrt(2) x sigma_U |
|---|---|---:|---:|---:|---:|---:|
| EdgeGeo | `post-lock/runs/pl_eg_pu0_lr05_s901..s910` | 10 | 91.696 | 0.491 | 0.635 | 0.899 |
| FlexGeo | `post-lock/runs/pl_fg_pu0_lr05_s901..s910` | 10 | 88.608 | 0.317 | 0.410 | 0.580 |

Per-seed values (dev1000 tight %):

| seed | 901 | 902 | 903 | 904 | 905 | 906 | 907 | 908 | 909 | 910 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EdgeGeo | 91.518 | 91.646 | 92.710 | 91.494 | 91.214 | 92.262 | 91.473 | 91.110 | 91.527 | 92.001 |
| FlexGeo | 88.539 | 88.897 | 88.437 | 88.508 | 88.636 | 89.379 | 88.508 | 88.466 | 88.466 | 88.245 |

Status of the 20 runs (all checked in `seed_sd.json`):

- None is missing, failed or unscored. All 20 have `result.json` state complete at step 60,000, a step-060000
  checkpoint, `lr_scale` 0.5 and the expected seed in `config.json`, 0 rollbacks, 4 to 37 skipped updates (under 0.1%),
  a dev1000 score and a scoring done-marker. The technical-target denominator is identical in all 20.
- Seeds 901 and 902 ran in the regular-batch job 60909217 (two runs per GPU); seeds 903 to 910 ran in the Phase 2
  interactive windows (one run per GPU). Same plan apart from name and seed, same code (code-5061ca0).
- The scores come from non-deterministic inference (`inference.json` has `"deterministic": false`). The protocol's
  strict deterministic inference (section 1.5) does not exist yet. The earlier readout measured a 3-target difference
  (0.05 pt) between two inference passes of one checkpoint, small against a 0.3 to 0.5 pt seed sd.

Paired sd: the rule does not take a measured paired sd. Protocol section 3.1 items 3 and 4 define
s_pair = sqrt(2) x 1.2934 x sigma_run, where 1.2934 is the one-sided 80% upper bound factor for 9 degrees of freedom.
This is a working scenario (arm sd equal to the default's, no same-seed correlation). A paired arm-minus-default sd
cannot be measured from existing runs: no arm has been trained at the 0.5x recipe. Two things on disk are close to it,
both listed for information only and not used:

| same-seed pairs on disk | n | sd of the paired difference (pt) | sqrt(sd_a^2 + sd_b^2) (pt) | same-seed correlation |
|---|---:|---:|---:|---:|
| EdgeGeo 0.5x minus 1x, seeds 901-910 | 10 | 0.493 | 0.768 | 0.60 |
| FlexGeo 0.5x minus 1x, seeds 901-910 | 10 | 0.373 | 0.452 | 0.32 |

For this one recipe change the measured paired sd is below the rule's s_pair on both models, so the rule's scenario is
the more cautious of the two here. That is one change, not evidence for every arm.

For reference, the earlier seed sd at 1x (void intake, `readout/tables/seed_spread_dev1000.json`): EdgeGeo 0.591,
FlexGeo 0.322. At 120k only three seeds exist (2001 to 2003): EdgeGeo sd 0.47, FlexGeo 0.21, too few to apply the rule.

## 2. Seeds per arm from the protocol's rule

Script `apply_rule.py`, output `design_core.json`. It executes `R/runs/ablation-appendix/scripts/sample_size.py` in
memory (sha256 138590ca...) with the same three scope changes OPTIONS.md and `readout/scripts/render.py` used: the core
arm and contrast lists, the `truth_residual` line removed, optimizer-grid runs 6 to 0. `power`, `required`, the
hypothesis construction and the nested allocation are the script's own. It reproduces the approved rows first (217 runs
at s_pair 1.0, 281 at 1.2). It needs scipy, so it was run with the eval48 Python on a login node (CPU, seconds).

Inputs: s_pair 0.899 (EdgeGeo), 0.580 (FlexGeo), target 1.5 pt, power 0.80, 6 to 14 pairs.

| family | arm | backbone | seeds | training runs |
|---|---|---|---:|---:|
| F0 | no_edge_features | EdgeGeo | 8 | 8 |
| F0 | no_mask_attention | EdgeGeo | 8 | 8 |
| F0 | no_hit_update | EdgeGeo | 8 | 8 |
| F1 | feat_size | EdgeGeo | 6 | 6 |
| F2 | pt_weight | EdgeGeo | 6 | 6 |
| F3 | no_dice | EdgeGeo | 8 | 8 |
| F3 | no_matched_focal | EdgeGeo | 8 | 8 |
| F3 | final_only | EdgeGeo | 8 | 8 |
| F3 | ce_loss_only | EdgeGeo | 8 | 8 |
| F3T | ignore_nontarget | EdgeGeo | 6 | 6 |
| F4 | shared_cost | EdgeGeo | 7 | 7 |
| F4 | sinkhorn | EdgeGeo | 7 | 7 |
| F5 | denoise | EdgeGeo | 8 | 8 |
| F5 | dec4 | EdgeGeo | 8 | 8 |
| F5 | own_decoding | EdgeGeo | 8 | 0 (inference on the default's checkpoints) |
| F6 | infonce | EdgeGeo | 8 | 8 |
| F6 | hinge | EdgeGeo | 8 | 8 |
| F6 | oc_aux | EdgeGeo | 8 | 8 |
| F6 | influencer_aux | EdgeGeo | 8 | 8 |
| F7E | dyn_knn | EdgeGeo | 6 | 6 |
| F7F | head_windows | FlexGeo | 6 | 6 |
| F8 | lr_half (to be redefined, section 5) | EdgeGeo | 6 | 6 |
| B | feat_d1nc | EdgeGeo | 7 | 7 |
| B | softmax_full | EdgeGeo | 7 | 7 |
| L | composite | EdgeGeo | 7 | 7 |
| | **25 arms** | | | **169** |
| control | default (EdgeGeo) | EdgeGeo | 8 | 8 |
| control | default_repeat | EdgeGeo | 8 | 8 |
| control | default_flex (D-F) | FlexGeo | 6 | 6 |
| | **27 trained conditions** | | | **197** |

Seeds are nested: a condition with n seeds uses confirmation seeds 1001 to 1000 + n.

Per hypothesis:

| family | hypothesis | family size m | required pairs | planned pairs | minimum pairs | family power at 1.5 pt | study power (28 tests) |
|---|---|---:|---:|---:|---:|---:|---:|
| F0 | each of 3 arms vs default | 3 | 8 | 8 | 6 | 0.860 | 0.437 |
| F1, F2, F3T, F7E, F8 | feat_size, pt_weight, ignore_nontarget, dyn_knn, lr_half vs default | 1 | 6 | 6 | 5 | 0.870 | 0.192 |
| F3 | each of 4 arms vs default | 4 | 8 | 8 | 6 | 0.817 | 0.437 |
| F4 | shared_cost, sinkhorn vs default | 2 | 7 | 7 | 5 | 0.843 | 0.309 |
| F5 | denoise, dec4, own_decoding vs default | 3 | 8 | 8 | 6 | 0.860 | 0.437 |
| F6 | each of 4 arms vs default | 4 | 8 | 8 | 6 | 0.817 | 0.437 |
| F7F | head_windows vs D-F | 1 | 6 | 6 | 5 | 0.993 | 0.498 |
| B | feat_d1nc, softmax_full vs default | 2 | 7 | 7 | 5 | 0.843 | 0.309 |
| C | softmax_full - ce_loss_only | 2 | 7 | 7 | 5 | 0.843 | 0.309 |
| C | infonce - hinge | 2 | 7 | 8 | 6 | 0.909 | 0.437 |
| L | composite - feat_d1nc, composite - denoise | 2 | 7 | 7 | 5 | 0.843 | 0.309 |

Registered sensitivity (the script's own function), family power minimum / median: as planned 0.82 / 0.84; arm sd 1.5 x
the default's 0.60 / 0.65; same-seed correlation -0.3: 0.71 / 0.75; both 0.49 / 0.55.

How far the count moves with the input: 172 runs with the point sd and no 80% bound; 242 runs with the 1x sd; 281 runs
at the approved ceiling row.

## 3. Runs, GPU-hours and wall-clock

Scripts `ledger_dump.py`, `run_timing.py`, `cost.py`; outputs `run_timing.json`, `cost.json`.

Measured cost of finished 60k PU0 runs:

| basis | packing | measured | GPU-h per 60k run |
|---|---|---|---:|
| regular batch job 60909217 (pl-RB-w1), ledger with sacct accounting | 2 runs per GPU (one GPU with 1) | 16 GPUs x 12.90 h = 206.35 GPU-h charged; 31 runs finished in it (20 EdgeGeo/FlexGeo 1x, 8 LR runs, 3 vanilla-2411), dev128 and dev1000 inference included | **6.66 as charged** |
| training time only, same job (metrics.jsonl) | 2 per GPU | EdgeGeo 12.25 h, FlexGeo 10.56 h per run; 0.56 and 0.47 s per update | 6.1 / 5.3 |
| Phase 2 interactive windows 61051681 to 61084546 | 1 run per GPU | EdgeGeo 10.64 h, FlexGeo 9.22 h per run; 0.49 and 0.41 s per update; 306 GPU-h for 30 runs (one window at its reserved ceiling) | about 10.2 as charged |
| protocol 5.1 planning number | 3 to 4 per GPU (round 1) | 3.85 per 30k x 2, includes x1.1 for slower arms | 7.7 |

Two runs per GPU slow each run by about 15% and cut the charged cost per run by about a third against one per GPU. The
6.66 is an upper attribution: a few 30k-branch attempts shared the same GPUs for part of that job. Packing of 3 to 4
per GPU has not been measured for 60k runs on the locked recipe (a 300-update smoke of 4 per 40 GB GPU gave 0.55 to
0.8 s per update, `ACCOUNTING.md`); the totals below assume the measured 2 per GPU.

Totals for 197 runs:

| budget per run | GPU-h per run | total | with 5% failure allowance | at the protocol's planning rate | approved ceiling |
|---|---:|---:|---:|---:|---:|
| 60k | 6.66 (measured, as charged) | 1,311 | 1,377 | 1,517 (7.7 per run) | 2,490 |
| 120k | 13.3 (inferred: 2 x 60k) | 2,623 | 2,754 | 3,034 (15.4 per run) | 2,490 |

Not in these totals: the extra cost of slower arms (denoise, sinkhorn, dyn_knn, oc_aux, influencer_aux and composite
are rated higher-cost in OPTIONS.md and none has a measured step time on the locked recipe; the 7.7 column carries the
protocol's flat 10%); about 50 GPU-h the OPTIONS.md convention keeps for checks and inference; any new planning runs
(section 5). The 120k cost per run is inferred, not measured for packed runs: the 120k extensions ran one per GPU and
their step time (0.50 s EdgeGeo) matches the 60k runs (0.49 s), so cost is taken as linear in updates.

Wall-clock, 2 runs per GPU, one wave = 12.90 h (the measured allocation of job 60909217) at 60k and 25.8 h at 120k
(inferred):

| budget | nodes (4 A100 each) | concurrent runs | waves | days, whole waves | days if lanes refill at once |
|---|---:|---:|---:|---:|---:|
| 60k | 4 | 32 | 7 | 3.8 | 3.3 |
| 60k | 8 | 64 | 4 | 2.1 | 1.7 |
| 120k | 4 | 32 | 7 | 7.5 | 6.6 |
| 120k | 8 | 64 | 4 | 4.3 | 3.3 |

Queue time is not included. The 16-GPU regular job 60909217 waited about 6.7 h; the 16-GPU regular job 61029022 had not
started after about 10 h and was cancelled. A 48 h regular window holds three 60k EdgeGeo runs per lane, or one 120k
run. CPU scoring took about 6 minutes per run and split on the CPU queue.

## 4. Readiness

Method: grep for each arm's plan key in the two frozen trees (`R/runs/newgraph-retrain/code-5061ca0`,
`R/runs/post-lock/code-23b3196`). I did not build any model or run any test. The two trees differ only in the
vanilla-2606 model, the AdamW option and a parameter-name fix (`diff -rq`), so they hold the same arm switches. The
round-3 blocks (`blocks_r3.py`) exist only in the pre-lock round-3 trees (`R/runs/pu0-round3/code-pu0-round3-*`,
`R/worktrees/pu0-round3`), not in either frozen tree and not on the main checkout.

Smoke tests on the locked recipe: none for any arm. `R/runs/post-lock/smoke` holds default-model smokes only, and no
arm plan exists under `R/runs/post-lock/plans`. "Pilot" below means the arm ran in rounds 1 to 3 on older code and an
older recipe.

| family | arm | switch in the frozen code | state |
|---|---|---|---|
| F0 | no_edge_features | none | **missing**, new code (protocol 5.5) |
| F0 | no_mask_attention | none | **missing**, new code (protocol 5.5) |
| F0 | no_hit_update | `maskformer.bidirectional_ca` | exists, unit test in tree, no pilot run found, no smoke |
| F1 | feat_size | `hit_features.set = D2` | exists, pilot round 1, no smoke |
| F2 | pt_weight | `weights` + `pt_sidecars` | exists, used by the PU200 runs on this tree, never run at PU0 |
| F3 | no_dice | `loss_variant.kind = focal_only` | exists, pilot round 1, no smoke |
| F3 | no_matched_focal | `loss_variant.kind = dice_only` | exists, pilot round 1, no smoke |
| F3 | final_only | `loss_variant.kind = final_only` | exists, pilot round 1, no smoke |
| F3 | ce_loss_only | `loss_variant.kind = softmax_ce_lossonly` | exists, pilot round 2, no smoke |
| F3T | ignore_nontarget | round-3 tree only | **missing** from the frozen code |
| F4 | shared_cost | only the Dice-free `shared_focal` with SciPy | **missing** as specified (full cost, locked solver) |
| F4 | sinkhorn | only Dice-free variants, cap 1,000 | **missing** as specified (full cost, cap 5,000, cap logging) |
| F5 | denoise | `blocks.denoising` with `skip_loss_layers` | exists, pilot round 1 (nodn0), no smoke |
| F5 | dec4 | `decoder_layers = 4` | key exists; the mapped initialisation the protocol requires is **missing** (a plain rebuild changes 93 of 357 shared tensors) |
| F5 | own_decoding | ownership decoding exists only inside the softmax kinds | **missing** as a standalone inference mode on default checkpoints |
| F6 | infonce | `blocks.infonce`, round-1 form only | **missing**: the HEPTv2 form is in the round-3 tree only |
| F6 | hinge | round-3 tree only | **missing** from the frozen code |
| F6 | oc_aux | round-3 tree only | **missing** from the frozen code |
| F6 | influencer_aux | round-3 tree only | **missing** from the frozen code |
| F7E | dyn_knn | round-3 tree only (`dynamic_knn`) | **missing** from the frozen code |
| F7F | head_windows | round-3 tree only (`flex_headwin`) | **missing** from the frozen code |
| F8 | lr_half | `lr_scale` | key exists; the arm equals the new default and has to be redefined |
| B | feat_d1nc | `hit_features.set = D1nocharge` | exists, pilot rounds 1 and 2, no smoke |
| B | softmax_full | `loss_variant.kind = softmax_ce` | exists as the round-1 kind, which calls SciPy; the protocol asks for the locked solver; pilot rounds 1 and 2, no smoke |
| L | composite | `hit_features` D1nocharge + `blocks.denoising` | both keys exist and the pair ran in round 2; no smoke |

Counts: 13 arms have a usable switch in the frozen code (no_hit_update, feat_size, pt_weight, no_dice,
no_matched_focal, final_only, ce_loss_only, denoise, dec4 key, lr key, feat_d1nc, softmax_full, composite), three of
them with an open item (dec4 initialisation, lr redefinition, softmax_full solver). 12 arms have no usable switch:
no_edge_features, no_mask_attention, ignore_nontarget, shared_cost, sinkhorn, own_decoding, infonce (HEPTv2 form),
hinge, oc_aux, influencer_aux, dyn_knn, head_windows. Seven of those 12 need a port of round-3 code onto the frozen
tree, five need new code. Any port changes the training-code hash, so a new frozen tree and the unchanged-default check
are needed again.

Protocol 5.5 artifacts: only `data/test1000_audit.json` and `data/test1000_level_check.json` exist (test1000 level
built, zero overlap, sidecars row-aligned). Not on disk: `registry.json`, `LOCK.json`, `design/design.json`,
`arms/registry_check.json`, `arms/init_check.json`, `arms/determinism.json`, `arms/resume.json`,
`arms/aux_weights.json` (needed by infonce, hinge, oc_aux, influencer_aux), the all-particle evaluator fixtures, strict
deterministic inference with the test1000 mapping, the analysis executable and its selftest, the lane permutation, the
code reviews.

Default-baseline control runs:

| runs | on disk | reusable as confirmation controls under the protocol |
|---|---|---|
| EdgeGeo and FlexGeo, seeds 901-910, 0.5x, 60k | 20, complete, scored on dev1000 | no: convention 4 and section 3 keep development seeds 901-910 out of the appendix inference; they set n and serve calibration (auxiliary weights use seed 901) |
| EdgeGeo and FlexGeo, seeds 2001-2003, 0.5x, 60k and 120k | 6 + 6, complete, scored on dev1000 | no: not confirmation seeds (1001 onward), no canonical stored initialisation, not in lanes fixed before launch |
| default, default_repeat (EdgeGeo, seeds 1001-1008), D-F (FlexGeo, seeds 1001-1006) | none | all 22 must be new |

Using the 901-910 runs as controls would save 14 of the 22 control runs (about 93 GPU-h at 60k) and would be a
deviation: those runs were already read on dev1000, they set n, and their inference is not deterministic.

## 5. Deviations that launching now would require

1. Recipe: 0.5x LR for every model instead of the locked 1x (DEVIATION_LR05.md); the recipe template
   (`design/recipe_template_*.json` has `lr_scale` 1.0) and its sha256 must be reissued.
2. Intake: the frozen intake manifests name the void 1x runs; no intake manifest was frozen before the 0.5x planning
   runs, and seeds 901 and 902 at 0.5x pre-date the decision (they were LR-qualification runs with identical plans).
3. Arm F8 `lr_half` is now the default; the arm must be redefined before lock (for example the old 1x, or 0.25x), which
   changes the registry.
4. Budget: the protocol fixes 60k on the argument that the default is within about 1 pt of its plateau; at 0.5x the
   60k to 120k gain is +2.0 pt (EdgeGeo) and +4.1 pt (FlexGeo), `phase2/extend/RESULTS.md`, so that argument no longer
   holds. Staying at 60k needs the claim reworded to "at 60k, before the plateau"; moving to 120k is a protocol revision
   and costs about 2,620 to 3,030 GPU-h, above the approved 2,490 ceiling.
5. If 120k: the rule sets n from 10 planning seeds at the campaign budget; only 3 seeds exist at 120k. Extending the 20
   planning runs from their step-048000 checkpoints is 20 x 72k updates, about 160 GPU-h (inferred), and it is a
   continuation, not the standalone runs the protocol asks for.
6. Scope: the protocol text (rev 3.1, decision 9) still says the full 74-hypothesis list; the approved 25-arm core is a
   pre-lock revision that is not yet written into the protocol, the registry or `sample_size.py`.
7. The optimizer_swap grid (protocol 5.5 prerequisite) is dropped with the core list; the AdamW runs are a separate
   workstream.
8. Planning scores come from non-deterministic inference and the planning runs used two packings (2 per GPU for seeds
   901-902, 1 per GPU for 903-910); the protocol's deterministic inference does not exist yet.
9. Code: 12 of 25 arms have no usable switch in the frozen tree; launching needs a new frozen tree, so the planning
   runs and the campaign would run on different training-code hashes (the protocol's "one source tree for every run").
10. Lock conditions 3 to 5 of the protocol (code changes, stored passing checks, LOCK.json) are not met; a launch
    before them is a launch without a lock.
11. Cost basis: the totals use the measured 6.66 GPU-h per run at 2 per GPU in place of the protocol's 7.7 at 3 to 4
    per GPU; `cost.json` at lock should replace both with per-arm smoke timings.

## Files in this folder

| file | content |
|---|---|
| `seed_sd.py`, `seed_sd.json` | per-run status and scores, seed sd, s_pair, same-seed 0.5x vs 1x pairs, 120k reference |
| `apply_rule.py`, `design_core.json` | the rule applied to the core list: allocation, hypotheses, power, sensitivity |
| `ledger_dump.py`, `run_timing.py`, `run_timing.json` | ledger rows and per-run training time of finished 60k runs |
| `cost.py`, `cost.json` | totals and wall-clock |
