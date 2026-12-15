# Deviations from PROTOCOL.md (rev 3.1)

PROTOCOL.md is left unedited because its sha256 is recorded in results-wave1/results.json. This file is the running log
of deviations. Each entry: date, what changed, why, and where the evidence is.

1. 2026-11-13. Recipe at 0.5x the published learning rate (the lock used 1x). Decided by Daniel (post-lock
   DEVIATION_LR05.md). Seed counts were recomputed from the 0.5x development seeds
   (launch-plan-2026-11-13/seed_sd.json).
2. 2026-11-13. The arm "lr_half" equals the new default. It is replaced by lr_quarter (lr_scale 0.25), decided by
   Daniel. The analysis must map lr_quarter to the registered F8 hypothesis (review finding 5).
3. 2026-11-14. Four no_matched_focal seeds stopped under Daniel's rule that failed runs do not keep training: s1004,
   s1007 and s1008 on the start-up plateau (loss 16.67), s1005 after a guard stop with no checkpoint (update 585). None
   matches a failure state of section 2.6. They are counted as failures and not replaced (results-wave1/RESULTS.md
   section 5; review finding 2).
4. 2026-11-16. Wave-1 readout on dev1000 and dev128; the test1000 readout follows all waves. No lock, no frozen
   analysis code, non-deterministic inference (results-wave1/RESULTS.md section 5).
5. 2026-11-16. Wave 2 runs on a new frozen tree, code-wave2 = code-5061ca0 plus five patches
   (code-wave2/WAVE2_TREE.md). The default path is bitwise unchanged over 50 updates on EdgeGeo and FlexGeo
   (wave2/equivalence). The training-code hash differs from wave 1.
6. 2026-11-16. Auxiliary-loss weights of the F6 arms calibrated by convention 3 on a new seed-901 warmup run
   (wave2/calibration, arms/aux_weights.json). The first calibration used warn-only determinism (review finding 6).
7. 2026-11-16. influencer_aux: the ported code squared both repulsive hinges; the published loss (Ref. influencer2024)
   uses linear hinges. Fixed to linear on Daniel's decision in a separate tree, code-wave2-influencer (one two-line
   patch, INFLUENCER_FIX.patch). Weight recalibrated with strict determinism: 4.658 (squared-hinge weight was 6.352).
   The 8 runs moved to the end of their lanes. Remaining differences from the paper's equation (2): weights a and b set
   to 1, one margin of 1.0 for both repulsive terms, and an average over the nearest 256 negatives instead of pairs
   within the radius. Kept on Daniel's decision (2026-11-16) and stated in the appendix.
8. 2026-11-20. New F4 arm sinkhorn_ts, added on Daniel's decision; the wave-2 arm sinkhorn is not voided. Why: the
   as-run specification (section 2.2 F4, eps 0.03 on the square cost C) gives a uniform transport plan, because C is
   the default loss normalised by the number of targets P (entries of order 1/P) while eps 0.03 was set for the pilot
   square cost, which is P times larger. At oracle outputs on real PU0 events <Pi, C> is 1.8x the Hungarian value,
   every query gets the same loss and all 7 seeds stay at the empty-mask plateau (0 tracks on dev128 at 60k). The arm
   as run therefore tests uniform assignment, not entropic transport in place of the Hungarian matching. This is a
   defect of the specification, not an implementation bug under section 2.6 (the code does what F4 states), so the
   sinkhorn runs are reported as run and labelled "uniform assignment": 6 seeds completed; s1007 is not to train
   further (Daniel); it was stopped at update 27,000 of 60,000 on 2026-11-20 (process killed, entry removed from
   post-lock/slots/I1.lanes, backup I1.lanes.bak-20261120-s1007) and is reported as missing for this arm.
   Evidence: results-wave2/SINKHORN_DEBUG.md.
   sinkhorn_ts = sinkhorn with the plan solved on P * C (eps_eff = eps / P, plan key loss_variant.eps_scale
   "targets"); the loss stays <Pi, C>, plan detached, eps 0.03, tolerance 1e-3, cap 5,000, no entropy term. Everything
   else as the EdgeGeo default (60k updates, 0.5x recipe), seeds 1001 to 1007 (the old arm's allocation), paired
   against the existing default runs of the same seeds (not rerun). Code: frozen tree code-wave2-sinkhorn = code-wave2
   plus one change in appendix_matching.py (eps_scale, default "none" = the as-run arm; the 9 decoder outputs of an
   event solved in one batched call with per-output convergence, same plans as the serial solver to 1e-4) and
   tests/test_sinkhorn_ts.py (oracle check: <Pi, C> within 1e-3 of the Hungarian value on real PU0 events; the
   code-wave2 code fails it). Tree, tests and plans: code-wave2-sinkhorn/SINKHORN_TREE.md; smoke and launch:
   wave2-sinkhorn/. The training-code hash differs from
   wave 2 (one file). sinkhorn_ts enters family F4 as an added hypothesis; whether F4's Holm family counts it in
   place of or in addition to sinkhorn is to be decided before the test readout.
9. 2026-11-20 (written 07:20 PST, before any wave-3 run, smoke or result exists). Amendment: wave 3, graph-free arms,
   Daniel's decision of 2026-11-20 (option B). Pre-registration in full; nothing below changes after a wave-3 result.
   **Question.** How much of EdgeGeo's lead, and of the gains of the arms that helped, depends on the module-map graph?
   Every earlier arm except head_windows runs on the graph; dyn_knn is the union of the graph mask with kNN.
   **Arms** (code: frozen tree code-wave3 = code-wave2 plus one file, encoder_blocks.py, keys `graph_free` and
   `flex_knn`, and one test file; wave3/CODE_W3.md). Everything not listed is the default of the backbone: 60k
   updates, 0.5x recipe, data, dev128 in-loop validation, end-of-run inference on dev128 and dev1000.
   - no_graph (EdgeGeo): the encoder does not read the graph; every hit attends to every hit of the event. No graph,
     so no edges and no edge state: each relational layer runs as plain multi-head attention with its own q/k/v/out
     projections. This equals the relational layer on the complete graph with zero edge state (tested). Relative edge
     geometry is zero (maskformer.edge_features false, as no_edge_features). Edge MLPs, geometry projections and edge
     value/bias layers stay in the parameter set (same initial weights as the default) and get no gradient.
   - knn_only (EdgeGeo): dyn_knn's kNN rule (k 16, cosine of the detached normalized hidden state, symmetrised, self
     loops, rebuilt every 2 layers) without the graph union. The first-layer neighbourhood has no graph: the rule is
     applied from layer 0, where the hidden state is the encoder input (the embedded 9 input features), so layers 0-1
     attend to the kNN of the embedded inputs. Edge state from zero at every layer and the edge MLP as in dyn_knn;
     relative edge geometry zero (maskformer.edge_features false).
   - denoise_fg, hinge_fg, shared_cost_fg (FlexGeo, on D-F): the wave-1/2 EdgeGeo arm keys copied unchanged (plan
     generator asserts equality). hinge keeps the convention-3 weight calibrated on EdgeGeo (6.903,
     arms/aux_weights.json); no FlexGeo recalibration. This reverses PROTOCOL 2.5 "FlexGeo transfer arms not run"
     (Daniel, 2026-11-03) by Daniel's decision of 2026-11-20.
   - knn_fg (FlexGeo, on D-F): dyn_knn adapted to window attention, as the UNION of the default geometric window with
     the kNN adjacency (k 16, hidden states, every 2 layers from layer 2; layers 0-1 window only), the direct analogue
     of dyn_knn's union with the graph. Rotary relative geometry applies to every attended pair as in D-F.
   - Not included: feat_size, feat_d1nc, composite (cluster features, not in the public release); head_windows
     (already a FlexGeo arm); pt_weight (not a gain on tight). No other wave-2 arm is a significant gain.
   **Seeds** (wave3/seed_rule.py, the protocol's rule 3.1 run unmodified, output wave3/design_w3.json): no_graph and
   knn_only 7 seeds (1001-1007; families of 2 at s_pair 0.90 need 7); the four FlexGeo arms 6 seeds (1001-1006,
   family of 4 at s_pair 0.58 needs 6, equal to D-F's 6). Reference runs are the existing ones, not rerun: EdgeGeo
   default s1001-s1008, no_edge_features s1001-s1008 (s1007, s1008 pending in slot I1), D-F s1001-s1006. Minimum
   pairs max(5, planned - 2) = 5 for every hypothesis. 38 training runs. No seed is added after any wave-3 result.
   **Families and Holm** (endpoint T on tight, PROTOCOL 4.2, unchanged estimator):
   - G (vs EdgeGeo default, m = 2): no_graph, knn_only.
   - GC (contrasts vs no_edge_features, m = 2): no_graph - no_edge_features (the graph mask against attention to all
     hits, both with zero geometry; no_graph also has no edge state, so this contrast is labelled a bundle);
     knn_only - no_edge_features (graph against the kNN neighbourhood, zero geometry and the same edge machinery in
     both: the cleanest graph question of the wave).
   - FT (vs D-F, m = 4): denoise_fg, hinge_fg, shared_cost_fg, knn_fg.
   - Wave-3 scope: Holm over these 8 together. The 28-hypothesis study scope of waves 1-2 is not changed.
   Planned family power at 1.5 pt: 0.84 (G, GC), 0.90 (FT); wave-3 scope 0.57 and 0.79 (design_w3.json).
   **What counts as what** (decision labels, same rule as results-wave2/RESULTS.md section 2):
   - An arm is a "gain" / "loss" in its family when family-scope Holm p < 0.05 with D tight > 0 / < 0. A FlexGeo arm
     "transfers" when it is a gain with no secondary (DM, perfect, >10 GeV tight lower; fake VL, dup VL higher) whose
     95% interval lies entirely on the harmful side. Otherwise "not resolved: the 95% interval is [a, b]", never "no
     effect".
   - "EdgeGeo's lead depends on the graph" when no_graph is a loss in G. knn_only - no_edge_features answers whether
     the graph can be replaced by a learned kNN neighbourhood given zero geometry: a gain or "not resolved" with the
     interval inside +-1 pt (descriptive TOST, 90% interval) means it can, a loss means it cannot.
   - Descriptive, registered now, no decision: (a) lead retained, R = (arm - D-F) / (default - D-F) on dev1000 tight,
     seeds 1001-1006 (all three exist), crossed-bootstrap percentile interval; (b) transfer ratio D_FT / D_EG for
     denoise, hinge, shared_cost (and knn_fg against dyn_knn); (c) secondaries of PROTOCOL 4.5; (d) step time from
     metrics.jsonl.
   - Stated expectation, not a hypothesis: no_edge_features lost 35 pt with the graph kept, so G mostly measures
     losing the geometry; GC is the graph question.
   **Health and dispositions:** PROTOCOL 2.6 unchanged (collapse: tight < 10% at the budget checkpoint; endpoint F
   sign test per arm; numerical termination, capacity failure rule with one exclusive rerun, infrastructure retries
   at most 2; implementation bug = void all seeds of the arm). DEVIATIONS 3 applies: a run with a loss blow-up is
   held and reported, not continued. Smokes (1,000 updates, seed 1001, debug QOS) check that each new code path
   trains; they are not data.
   **Readout:** interim on dev1000 and dev128 when all 38 runs are complete, scored by the wave-2 scoring path;
   test1000 with every other wave. Training and inference on code-wave3, whose default path and the FT arms' code
   files are byte-identical to code-wave2 (only encoder_blocks.py differs, imported only with an encoder key).
   Plans: wave3/make_plans_w3.py; lanes: lanes/wave3_g01-g19.txt (2 runs per 1-GPU shared batch job, <gpu account>, through
   the ledger); smoke and launch: wave3/.
10. 2026-11-20 (written 13:40 PST; no wave-3 production run has started, no wave-3 result exists; only the 1,000-update
   smokes of entry 9 ran). Amendment of entry 9, Daniel's decision of 2026-11-20: knn_only keeps edge features.
   **Why:** as registered in entry 9, knn_only zeroed the relative edge geometry, so its comparison with the default
   was confounded with the edge-feature loss (no_edge_features: -35 pt with the graph kept).
   **What changed:** knn_only = dyn_knn's kNN neighbourhood (k 16, cosine of the detached normalized hidden state,
   symmetrised, self loops, rebuilt every 2 layers; layers 0-1 on the kNN of the embedded input features, as in entry
   9) WITHOUT the graph union, WITH the 5-D relative edge geometry that EdgeGeo computes on module-map edges
   (relational_encoder.relative_edge_features), computed on the kNN edges, plus the same edge MLP and edge state as
   dyn_knn. The plan no longer has maskformer.edge_features false; everything else equals the default. The code path
   is the one entry 9 already registered for edge_features true (no training-code change; a test now asserts that the
   geometry on the kNN edges equals relative_edge_features applied to those pairs). The 7 knn_only plans of entry 9
   were never run; they are kept in plans/held-knn-only-zero-geometry/. no_graph is unchanged and is labelled "no
   graph and no edge features": full attention over about 4.4k hits has no edge set on which to carry pairwise
   geometry at an acceptable cost (the relational edge path on all ~19M pairs per layer).
   **Hypotheses and families:** G unchanged in membership (no_graph vs default, knn_only vs default, m = 2). knn_only
   vs default is now the graph question of the wave: a learned kNN neighbourhood with geometry against the module-map
   graph with geometry, all else equal. GC changes one contrast: knn_only - no_edge_features is withdrawn (it now
   differs in both neighbourhood and geometry) and replaced by knn_only - dyn_knn (the graph union removed, given the
   kNN neighbourhood with geometry: does the graph add anything on top of kNN?). GC = {no_graph - no_edge_features
   (bundle, as entry 9), knn_only - dyn_knn}, m = 2. Seeds by the rule (wave3/seed_rule.py, design_w3.json; entry-9
   versions kept as seed_rule_v1.py, design_w3_v1.json): knn_only 7 (1001-1007) unchanged; knn_only - dyn_knn has 6
   planned pairs (dyn_knn has 6 seeds and gets none added), minimum 5, family power at 1.5 pt 0.74. Wave-3 scope
   Holm over the same 8 hypotheses. Labels, success rules, descriptive quantities, health rules and readout as entry 9;
   "knn_only - no_edge_features answers ..." in entry 9 is replaced by: "the module-map graph is replaceable by a
   learned neighbourhood" when knn_only vs default is a gain, or not resolved with its 90% interval inside +-1 pt
   (descriptive TOST); "it is not" when knn_only is a loss.
   **Jobs:** the 7 pending lanes jobs holding knn_only runs were cancelled before starting (controllers stopped first;
   Slurm 61660775, 61660799, 61660832, 61660855, 61660910, 61661036, 61661058; ledger entries settled at 0 GPU-h by
   wave3/settle_cancelled.py). The other runs of those jobs (knn_fg s1001-s1003, shared_cost_fg s1004-s1005,
   denoise_fg s1006, no_graph s1007) are relaunched unchanged, paired with the new knn_only runs of the same seed, in
   lanes/wave3b_g01-g07.txt. The other 12 entry-9 jobs are untouched. Smoke and launch: wave3/README.md section 3.
11. 2026-11-21 (written 01:30 PST, before any run, smoke or result of this round exists). Literature emulation round 1
   (Daniel's decision, 2026-11-21): published models placed on the PU0 ablation plots as "Lego emulations" built from
   existing blocks, each tuned with the same effort as our MaskFormer. Full pre-registration: litemu1/PREREG.md
   (sha256 9c5e308d614dadff69c8b5fb9768328839b000158e67353391db312f504053ae, litemu1/PREREG.sha256); mapping and
   tuning plan: R/reports/literature-emulation/MAPPING.md sections 4.2, 4.3 and 5.2. No new training code.
   **Emulations:** M3 HEPTv2-Lego = D-F + blocks.infonce form "paper" + our decoder (code-wave3); M4 EGT-Lego = EdgeGeo
   with the graph replaced by a kNN neighbourhood rebuilt in the encoder, with edge geometry (the knn_only path of
   entry 10; code-wave3); M1 vanilla 2411 and M2 vanilla 2606 pairing runs on seeds 1001-1003 with their existing
   configs and phase-2 trees (code-5061ca0; code-23b3196 + hepattn 1df05cc). The oc_aux OC readout is not in this
   round: it needs a clustering writer (MAPPING X2), a new block.
   **Tuning (M3, M4):** stage 1 = 4 settings (the paper's setting a + 3 one-at-a-time changes) x seed 901 x 20k
   (warmup 1.5k, decay 16k to 20k, lr_scale 0.5); hv2: tau 0.07 (a), tau 0.1, weight x 3, geometric box x 1.5; egt:
   k 64 every layer (a), k 64 every 2, k 32 every 1, k 16 every 1. Pick by dev128 tight among eligible settings
   (complete, not held, tight at least 10%); setting a wins if within 0.5 pt of the best. Stage 2 = the winner at
   lr_scale 0.25 / 0.5 / 1.0 x seed 901 x 60k; keep 0.5x unless another LR meets the LR_RULE.md stability criteria and
   is ahead on dev1000 tight by at least 1.0 pt (fallbacks in PREREG.md section 5). Stage 3 = the choice on seeds
   1001-1003 x 60k. Rules implemented in litemu1/pick.py. The InfoNCE weight is the EdgeGeo convention-3 value
   (1.0569, tau 0.1), not recalibrated, as hinge_fg in entry 9.
   **References:** M3 vs D-F (ab_default_flex_fg, the backbone it modifies); M4 vs the EdgeGeo default; M1 and M2 vs
   the EdgeGeo default (common forest-plot axis), M1 also vs D-F. Every emulation is also read against the EdgeGeo
   default for the forest plot. Existing runs of seeds 1001-1003, not rerun.
   **Hypotheses:** descriptive placements only: where each emulation lies on dev1000 tight vs very-loose fake rate,
   and its paired tight difference to its reference with the PROTOCOL 4.2 estimator and unadjusted 95% intervals,
   n = 3, labelled "emulation". No Holm family: no component is adopted or rejected on these numbers. A later decision
   that uses one of them needs its own pre-registered test on fresh seeds.
   **What the emulations cannot capture** (PREREG.md section 2): HEPTv2's LSH buckets, 3,000 slots, phi-sector
   decoding and its decoder loss; EGT's HDBSCAN readout, scalar bias form and training scale; the authors' optimizers,
   epochs and batch sizes for every model.
   **Health:** PROTOCOL 2.6 and entry 3 (blow-up -> HOLD, not continued). Smokes (1,000 updates, seed 1001, debug QOS)
   are not data. Plans: litemu1/make_plans_le1.py; lanes: lanes/le1_*.txt; launch and cost: litemu1/README.md.
12. 2026-11-21 (written 01:55 PST, before any run, smoke or result of this round exists). Literature emulation round 2
   (Daniel's decision, 2026-11-21): the published decoder-free track finders placed on the PU0 ablation plots as Lego
   emulations, tuned with the same effort as round 1 (entry 11) and our MaskFormer. Full pre-registration:
   litemu2/PREREG.md (sha256 64ec3145cc589d02c3503c88c86508c11c096ce3e0326d04b575a1afda01531f, litemu2/PREREG.sha256);
   mapping: R/reports/literature-emulation/MAPPING.md (M6, M8, M9, M11; X1-X4).
   **Emulations:** M6 OC-Lego (EdgeGeo encoder, no decoder, object condensation at weight 1, condensation-point
   readout); M8 Exa.TrkX/GNN4ITk-Lego (EdgeGeo encoder, no decoder, edge-classification BCE on the module-map edges,
   connected components with junction removal); M11 AlphaHits-Lego with TrackFormers EncCla (M9) as one stage-1
   setting (the wave-3 no_graph dense encoder, no decoder, per-hit binned-token head, tracks = hits sharing a token);
   and the OC readout of the 8 existing oc_aux checkpoints (inference only).
   **Code:** new frozen tree code-litemu2 = code-wave3 + litemu_blocks.py (plan key blocks.decoder_free, sha256
   2284c35cc66b...) + two dispatch edits in building_blocks.py and lightning_fresh.py (code-litemu2/LITEMU2.patch,
   sha256 b1d645aa8e1c...); token bin edges litemu2/token_bins.json (sha256 f2e6a7674a1c...). Tests: litemu2/tests
   (21 new, full CPU suite 613 passed / 29 skipped, ruff clean). The writers return one pseudo query per cluster, so
   the unchanged writer, in-loop ACTS validation, end-of-run inference and scoring path apply.
   **Tuning:** stage 1 = 4 settings (paper setting a + 3 one-at-a-time changes) x seed 901 x 20k; oc: q_min 0.5,
   dim 24, knn_only encoder; edge: persistent edge state, edge_dim 64, positive weight 3; tok: coarse codebook,
   smoothing 0, EncCla joint 5,400 classes. Pick by dev128 tight, setting a within 0.5 pt wins; the 10% collapse
   threshold applies at 60k only. Stage 2 = LR 0.25 / 0.5 / 1.0 x seed 901 x 60k, round-1 rule. Inference grid of the
   readout on the stage-2 choice (dev1000; fake VL not above the EdgeGeo seed-901 default's by more than 1 pt).
   Stage 3 = seeds 1001-1003 x 60k with the chosen setting, LR and readout. Rules in litemu2/pick.py.
   **References:** oc, edge vs the EdgeGeo default; tok vs no_graph (its backbone) and the EdgeGeo default; existing
   runs of the same seeds, not rerun.
   **Hypotheses:** descriptive placements only (dev1000 tight vs fake VL, paired tight differences with the PROTOCOL
   4.2 estimator and unadjusted 95% intervals, n = 3, labelled "emulation"); no Holm family, as entry 11.
   **What the emulations cannot capture** (PREREG.md section 2): staged training and IN aggregation (M6, M8), the
   walkthrough builder (M8), AlphaHits' router, Refiner, NMS, pretraining and scale, the authors' recipes.
   **Dispatch:** race copies per stage (one 4-GPU regular job and 1-GPU shared jobs holding the same runs; the copies
   still pending are cancelled when one starts; Daniel's authorisation of 2026-11-21), through mltr-budget, <gpu account>;
   detached controller litemu2/controller.py. Health: PROTOCOL 2.6 and entry 3. Smokes are not data.
13. 2026-11-21 (written 22:45 PST, before any stage-3 result of the token emulation exists). Amendment of entry 12,
   Daniel's decision of 2026-11-21: softer, inference-only groupings of the AlphaHits-Lego token head on the tuned
   checkpoints (no retraining), to measure how much of its tight efficiency the exact-token readout loses. Full text:
   litemu2/PREREG_AMEND1.md (sha256 e741192f0dcce7e224ebe4c08046a1cada6357b9fb1f8e993a0a7cbcc63df3cb). Readouts:
   exact (reference), neighbour-token merge (a), DBSCAN on expected bin coordinates with eps {0.5, 0.75, 1.0, 1.5} x
   min_samples {1, 3} (b); signal cut 0.5. Runs: the stage-2 winner (seed 901) and the stage-3 seeds 1001-1003 on dev128
   and dev1000; choice on dev128 of seed 901 (fake VL within 1 pt of the EdgeGeo seed-901 default's), every point
   reported on dev1000. Descriptive only; the registered stage-3 tok placement (exact token) is unchanged. One GPU per
   job on shared / shared_interactive through R/scripts/race, CPU scoring by the same ACTS path.
   Also recorded here (no rule changed): stage dispatch was repaired during stages 2 and 3 when race units got no
   shared_interactive copy (litemu2/README.md running log; replaced copies cancelled while pending, 0 GPU-h); and the
   edge emulation's stage-1/2 choices were made under the registered junction-removal readout, which splits true tracks
   on this graph (README.md; the registered grid chose junction off).
14. 2026-11-22 (written 12:10 PST, before any result of the steps below exists). Literature emulations, corrective
   inference-only analyses after the Astra and Carbon tuning reviews (R/reports/literature-emulation/review_tuning/
   {astra,carbon}/review.md), Daniel's decision of 2026-11-22 ("Do all those, then start on Carbon's referee proof
   prescription"). Registered results of entries 11-13 stay as registered; every number below is labelled "corrective
   (DEVIATIONS 14)" next to them. No training in this entry except item (c)'s overfit check, which is not data. Code:
   A/litemu3 (running log README.md): dump3.py (one forward per event of a checkpoint with the frozen code-litemu2 tree,
   CPU fp32, head outputs saved), readout3.py (readouts from the dumps, written by the unchanged writer through the X2
   pseudo-query probabilities), walk3.py (ACORN's own walkthrough builders in the pinned acorn image sha256:981c2112),
   scoring by the unchanged post-lock ACTS orchestration (litemu2/score_litemu2.py path). Selection only on development
   data already exposed (dev128, seed 901, dev1000). Fake cap everywhere: very-loose fake rate not above the EdgeGeo
   default seed-901 0.5x run's (pl_eg_pu0_lr05_s901, post-lock readout) on the same split by more than 1 pt; ties
   (0.01 pt) as PREREG 6 (nearest the registered readout, then the larger threshold). Because dumps are CPU fp32 where
   the registered runs used GPU bf16, the registered readout point is recomputed from every dump and its difference
   to the registered number is reported.
   **(a) Edge classifier, corrected selection.** Checkpoints: stage 1 le2_edge_{a,b,c,d}_s901 step 20,000 on dev128;
   stage 2 le2_edge_c_lr{025,05,1}_s901 step 60,000 on dev1000. Readouts per checkpoint: plain connected components
   (no junction removal) at cut {0.2, 0.3, 0.4, 0.5, 0.6, 0.7}, the junction-removal reference at 0.5, and ACORN
   FastWalkthrough and CCandWalk at ACORN's example cuts (cc 0.01, walk min 0.1, add 0.6). Each checkpoint's operating
   point = its highest tight under the fake cap over the CC and walkthrough points (the fake cap is applied per
   checkpoint, since positive weighting changes score calibration). Oversized components are reported per point
   (clusters >= 30 and >= 50 hits, the largest, hits in clusters >= 30). Corrected stage 1: PREREG 4 rule on these
   operating points (setting a wins within 0.5 pt). Corrected stage 2 (if c still wins): PREREG 5 rule on the three
   saved LRs at their operating points on dev1000 (keep 0.5x unless a stable LR is ahead by >= 1.0 pt). If the
   corrected stage-1 winner is not c, its three LRs (0.25 / 0.5 / 1.0 x seed 901 x 60k, litemu2 plans) are trained and
   read out the same way. If the corrected LR is 1.0x (the top of the grid), one more seed-901 run at 2.0x is trained
   and adopted only if stable (LR_RULE.md) and ahead of 1.0x by >= 1.0 pt. Stage 3 is retrained (seeds 1001-1003,
   60k) only if the setting or LR changes; if only the readout changes, the existing stage-3 checkpoints are read out
   with the corrected operating point (inference only).
   **(b) Object condensation, readout families added** on le2_oc_b_lr05_s901 (step 60,000, dev1000): the registered
   20-point condensation grid (recomputed), DBSCAN on the cluster coordinates (eps {0.1, ..., 0.8} x min_samples {1, 2}
   x beta floor {0, 0.1}, 32 points), and two-radius collection (condensation point unless an earlier point lies within
   t_d; each hit joins its nearest point within t_h = t_d / 2; t_beta {0.1, 0.3, 0.5, 0.7} x t_d {0.4, 0.6, 0.8, 1.0,
   1.2, 1.6}, 24 points). PREREG 6 rule over the union. If the choice is not the registered tb0.5_td0.6, the stage-3
   checkpoints (seeds 1001-1003) are read out with it, reported next to the registered OC row.
   **(c) TrackFormers EncCla.** (i) The native EncCla 15 (R/runs/trackformers-pu0/enccla15_400ep, last checkpoint,
   the 30.6% dev128 row of pu0-baselines/RESULTS.md, 30 phi x 30 theta x 3 p x 2 q bins, native code and recipe) is
   run on dev1000 and rescored on dev128 through the same post-lock ACTS orchestration as every emulation; no tuning.
   It is the EncCla row ("native code and recipe"); the 20k tok_d result stays in the stage-1 table only. The row is
   adequate if the dev128 rescore is within 1 pt of 30.6%; otherwise EncCla-Lego gets its own 60k screen (entry to
   follow). (ii) Joint-label check of the litemu2 joint head: true signal and true joint classes through the writer
   (dev128; ours 30 phi x 15 eta x 6 p x 2 q and the paper's 30 x 30 theta-equivalent eta quantiles x 3 p x 2 q, edges
   from the targets of training events 0-499, litemu3/token_bins3.json) as the class-collision ceiling; and an overfit
   check (not data): the tok_d model with each binning trained on the first 16 dev128 events (AdamW 3e-4, bf16, 4,000
   updates, one event per update) and read out on the same 16 events; the encoding passes if overfit tight reaches
   90% of the ceiling on those events.
   **(d) Token head.** Relabelled "binned-token head (AlphaHits backbone inspired, no Refiner)" in every table.
   Diagnostics on le2_tok_b_lr1_s901 (dev128, param sidecars): true signal + true tokens through the writer (ceiling of
   its coarse codebook, and of the fine 32/32/64 codebook), predicted signal + true tokens, true signal + predicted
   tokens, predicted both (the registered readout); per-axis exact and within-one-bin accuracy, joint top-1, occupied
   tokens, and tokens per target (splits) over hits of valid targets. Descriptive.
   Pre-registration hash: litemu3/DEVIATIONS.prereg14.sha256 (sha256 of this file right after writing this entry).
   Implementation note (12:15 PST, before any scored result): CPU dumps were checked against the GPU bf16 litemu2
   grid on le2_edge_c_lr05_s901 cut 0.5 (98.15% of assigned hits in identical clusters); the recomputed registered
   points carry this difference.
15. 2026-11-22 (written 12:25 PST, before any run or result of this entry exists). Carbon's prescription (review_tuning/
   carbon/review.md, Question 3), Daniel's decision of 2026-11-22; ranks 1 and 3-6 (rank 2 is entry 14). All new runs
   are named le3_*, plans in A/plans, raced through R/scripts/race (1-GPU groups on shared + shared_interactive, full
   4-GPU bundles on regular), <gpu account>, one detached controller litemu3/controller.py (heartbeat every 10 min in
   litemu3/logs/controller.log). Packing and health as entry 12 (PROTOCOL 2.6, entry 3). Endpoints: dev1000 tight at
   step 60,000 (stage 1: dev128 at 20,000); stability LR_RULE.md; "eligible" = complete, no HOLD, tight >= 10% (at 60k).
   Registered rows of entries 11-13 stay; tuned rows are labelled "tuned (DEVIATIONS 15)". Descriptive placements, no
   Holm family (as entries 11-12).
   **Rank 3, token head** ("binned-token head, AlphaHits backbone inspired, no Refiner"), code-litemu2 unchanged.
   (i) LR: the coarse codebook (setting b) at lr_scale 2.0 and 4.0, seed 901, 60k (le3_tok_b_lr2_s901,
   le3_tok_b_lr4_s901), against le2_tok_b_lr1_s901; keep 1.0x unless a qualifying (eligible and stable) LR is ahead
   by >= 1.0 pt at the registered readout (signal 0.5, exact), the highest of those. (ii) Codebook: the fine codebook
   (setting a, 32/32/64, smoothing 0.1) at the chosen LR (le3_tok_a_<lr>_s901); it replaces the coarse one if
   eligible and within 0.5 pt of it or better (the paper-setting rule of PREREG 4). (iii) Readout on the chosen
   seed-901 run, dev1000: the registered 9-point grid plus the 9 amendment-1 groupings; PREREG 6 rule (fake cap);
   if no point meets it the registered readout is kept and the unconstrained best is reported, labelled.
   (iv) Seeds 1001-1003 at the chosen codebook, LR and readout, trained only if codebook or LR changed. The EncCla
   row is entry 14 (c); EncCla-Lego's own 60k screen runs only if 14 (c) finds the native row inadequate. M11b
   (decoder as Refiner proxy) is not in this entry.
   **Rank 4, vanilla 2606** (code-23b3196 + hepattn 1df05cc, as le1_v62606). Stage 1: first_hit_threshold {0.05, 0.1,
   0.3} x max_queries {256, 1024}, seed 901, 20k, 0.5x (le3_v6_t<thr>_q<cap>_s901); the registered (0.3, 256) wins
   within 0.5 pt of the best dev128 tight. Stage 2: the winner at lr_scale 0.125, 0.25, 0.5 (seed 901, 60k; the
   registered setting's 0.5x run is post-lock pl_v6_pu0_lr05_s901, the identical plan); PREREG 5 rule (keep 0.5x
   unless a stable LR is ahead by >= 1.0 pt). Writer (0.3, 0.5) for selection. Stage 3: seeds 1001-1003 if setting or
   LR changed (else the le1 pairing runs are the row).
   **Rank 5, object condensation** (code-litemu3 = code-litemu2 + oc.normalisation "object", litemu_blocks.oc_loss_object,
   code-litemu3/LITEMU3.patch sha256 377bb651..., litemu_blocks.py sha256 485d2376...; 24 tests pass, ruff clean).
   Three seed-901 60k 0.5x arms: o1 per-object normalisation, dim 8, q_min 0.5; o2 registered loss, dim 24, q_min 0.5;
   o3 per-object normalisation, dim 24, q_min 0.01 (Lieret-like). Each arm's operating point = entry 14 (b)'s 76-point
   readout grid under the fake cap; the best arm gets seeds 1001-1003 (at its operating point) only if it is ahead of
   le2_oc_b_lr05_s901's entry-14 operating point by >= 1.0 pt and stable.
   **Rank 6, seeds**, launched only while the litemu3 charge (ledger, le3*) is at most 45 GPU-h without them, in this
   order: s1004 and s1005 of the final edge row, the final v62606 row, and the hv2 row (litemu1's stage-3 choice, after
   litemu1 picks it; not duplicating its runs). Seed 902 LR replication, same budget gate: for an emulation of entries
   14-15 whose seed-901 runner-up LR is within 1.0 pt of the chosen one, both on seed 902 (60k); the choice changes
   only if the other LR's two-seed mean is ahead by >= 1.0 pt with both its runs stable, then stage 3 is retrained.
   **Rank 1, final scoring plan** (litemu3/TEST1000_PLAN.md, written before any of it runs). Writer sensitivity
   (PROTOCOL 4.5 item 8) symmetrically on dev1000 for every decoder row (EdgeGeo default s1001-s1008, D-F default,
   vanilla 2411 and 2606 registered and tuned, HEPTv2-Lego, EGT-Lego, no_graph when complete): object {0.1, 0.2, 0.3,
   0.5} x mask {0.4, 0.5, 0.6} chosen on the seed mean of its confirmation runs, fake cap 1 pt above the EdgeGeo
   default's, item-8 ties; inference only. Decoder-free rows keep their readout chosen on seed 901. Every row is
   reported with the common writer (0.3, 0.5) and its tuned writer/readout. After every choice above is final, the
   frozen list (litemu3/FREEZE.json: rows, checkpoints, readouts, writer pairs, code and analysis-script hashes) is
   written, then litemu3/TEST1000_UNBLINDED, then one inference and scoring pass on test1000 per checkpoint, reported
   once; no choice changes after that file exists.
   Pre-registration hash: litemu3/DEVIATIONS.prereg15.sha256.
16. 2026-11-23 (written 00:50 PST; no vanilla-2606 stage-1 run has reached 20k, no stage-1 endpoint exists). Amendment of
   entry 15 rank 4 (vanilla 2606 stage 1), my decision under Daniel's approval of entry 15, reported to him. Observed
   before any endpoint: (i) until 23:30 on 2026-11-22 every le3_v6_* run failed at model build because the I1 lanes
   runner dropped the "+hepattn" code suffix (fixed by the main session in post-lock/scripts/pl_lanes.sh; the runs
   restarted from scratch, no update had been applied); (ii) with max_queries 1024, le3_v6_t0.1_q1024 and
   le3_v6_t0.3_q1024 crash at update 150-160 in hepattn-1df05cc decoder.py:170, the fallback used when no hit passes
   the first-hit threshold, source_prob.topk(max_queries) with fewer than 1024 hits in the event; (iii)
   le3_v6_t0.3_q256 (the registered setting) failed at update 1,454 after two spike-guard rollbacks ("no checkpoint
   left"), and le3_v6_t0.05_q256 was in rollback at 1,351.
   **Decisions.** (a) The fallback is clamped to the event's hit count, top-k(min(max_queries, hits)), in a copy of
   hepattn (A/code-hepattn-le3, HEPATTN_LE3.patch sha256 a7e4fbc1..., decoder.py sha256 ad76ae5a...); nothing else
   changes, and a run that never takes the fallback computes exactly what it computes on hepattn-1df05cc. The two
   crashed settings rerun from scratch as le3_v6_t0.1_q1024c_20k_s901 and le3_v6_t0.3_q1024c_20k_s901 on the clamped
   tree; the crashed runs get a HOLD file. le3_v6_t0.05_q1024 continues on the original tree; if it crashes in the
   fallback it reruns as le3_v6_t0.05_q1024c. Stage 2 and 3 of a q1024 winner use the clamped tree. (b) Spike-guard
   failures stay failures (PROTOCOL 2.6, entry 3): such a setting is not eligible and is reported; the registered-
   setting tie preference applies only if it is eligible; with no eligible setting the vanilla-2606 tuning stops after
   stage 1 and the registered row (le1 pairing runs) stays. Rules otherwise as entry 15.
   Implementation note (01:10 PST, no q1024c update applied yet): the 2606 trainer rejects any hepattn other than
   1df05cc, so the q1024c runs use A/code-23b3196-le3 = code-23b3196 whose provenance check also accepts the clamped
   copy, recorded as "1df05ccb...+le3-topk-clamp" after checking decoder.py's sha256 and that every other hepattn file
   equals 1df05cc (LE3.patch sha256 41d240df...). code-23b3196 itself is unchanged (running v6 runs keep their hash).
17. 2026-11-23 (written 08:26 PST; no seed-902 HEPTv2 run exists). Daniel's instruction of 2026-11-23 08:30 (via the
   main session: get the remaining registered work running). Entry 15 rank 6's seed-902 LR replication is extended to
   HEPTv2-Lego (round 1, litemu1): its seed-901 stage-2 choice 1.0x was ahead of 0.5x by 1.01 pt (92.21 vs 91.20
   dev1000) at the top of the LR grid. le3_hv2_c_lr05_s902 and le3_hv2_c_lr1_s902 (litemu1 plans, seed 902, 60k); the
   choice moves to 0.5x only if 0.5x's two-seed mean is ahead of 1.0x's by >= 1.0 pt with both 0.5x runs stable, then
   litemu1's stage 3 is rerun at 0.5x. EGT-Lego gets the same check when litemu1 picks its stage-2 LR, if the runner-up
   is within 1.0 pt. test1000 stays as registered in entry 15 (no inference before the freeze).
18. 2026-11-23 (written 14:25 PST; no test1000 output of any litemu row exists). Daniel's decision of 2026-11-23
   ("Yes to all", then "Do these yourself", in the main session): test1000 inference may run for rows whose readout or
   writer is frozen before every row is frozen. Predictions are written and neither scored nor opened until
   litemu3/TEST1000_UNBLINDED exists; score3.py keeps refusing test1000 without it; dump3.py and wg_dump.py accept
   test1000 when litemu3/TEST1000_INFERENCE_OK exists. Frozen rows: EdgeGeo default, D-F default, vanilla 2411,
   no_graph, edge (c, 0.5x, CC 0.4, s1001-1005), token (registered readout), OC registered and OC o2 rows, OC readout
   of oc_aux, native EncCla. Selection, picks and freeze rules of entries 14-17 are unchanged.
19. 2026-11-24 (written 05:25 PST; no test1000 output of any litemu row has been scored or opened). Daniel's sprint
   decision of 2026-11-23/24 (via the main session): freeze by 14:00 on 2026-11-24, EGT-Lego marked "not completed" if
   its stage 3 is not complete by then. Recorded here, no rule of entries 14-18 changed:
   (a) The EGT-Lego seed-902 LR check of entry 17 (runner-up 1.0x at 90.81 within 1 pt of 0.5x at 91.30 on seed 901)
   was not run: two 60k runs (about 12 h each) and a possible stage-3 retrain do not fit before the freeze. It could
   change the choice only if 1.0x led 0.5x by >= 2.98 pt on seed 902. Reported as not run next to the EGT row.
   (b) Rows whose writer was chosen on 2026-11-24 before the freeze (HEPTv2 (0.2, 0.5), tuned vanilla 2606 (0.1, 0.5))
   and the OC readout of oc_aux get their test1000 inference under entry 18 (unit litemu3/t1k/g4). The OC readout of
   oc_aux on test1000 runs litemu2/readout_grid.py, extended to test1000 with the TEST1000_INFERENCE_OK gate (two lines;
   backup readout_grid.py.bak-20261124-test1000) through t1k_job.sh kind "ocaux".
   (c) Figures for the paper show only rows of litemu3/FREEZE.json on test1000. The wave-1-3 arms keep their own
   test readout under PROTOCOL.md; none of their test1000 outputs is produced here.
20. 2026-11-24 (written 06:55 PST, before any test1000 output of an ablation arm exists; census
   results-final/census_final.json lists none under the end-of-run path). Daniel's approval of 2026-11-24 (his words,
   relayed by the main session: "Yes, go ahead with scoring"). This is the protocol's single test readout (PROTOCOL
   1.2, 5.3) for every ablation condition of waves 1-3 and sinkhorn_ts. Every ablation seed has finished: all 242
   ab_* runs are at their final state (237 complete at 60,000 updates; no_matched_focal s1004, s1005, s1007, s1008
   stopped or failed as entry 3; sinkhorn s1007 stopped as entry 8). Nothing below changes after a test1000 number
   exists, and no choice is made on test1000.
   **Frozen per run.** Checkpoint = step-060000.ckpt (the final one); runs without it are failures as entries 3 and 8.
   Inference = the end-of-run path that produced every dev1000 number (runs/pu0-baselines/scripts/infer_ckpt.py,
   copied to results-final/scripts/infer_t1k.py with test1000 added to its sets and nothing else changed except: for
   runs with hit_features, the test1000 cluster sidecar directory (clusterinfo-v1/pu0-newcuts-test1000-v1, built and
   audited in data/test1000_audit.json) is appended to the plan's sidecar list; same columns and norm.json). Code =
   the tree the run's lane trained it on (A/lanes: code-5061ca0 for wave 1, code-wave2, code-wave2-influencer,
   code-wave2-sinkhorn, code-wave3). Writer = registered legacy exclusive assignment, object 0.3, mask 0.5, for every
   arm; own_decoding = ownership decoding of the 8 default checkpoints (INFER_DECODING=ownership, code-wave2, as on
   dev1000); softmax_full decodes by ownership inside the model, as on dev1000. Inference is not deterministic, as for
   every dev1000 number (entry 4). PROTOCOL 4.5 item 8 (per-arm writer tuning) is not applied: every arm keeps the
   registered writer.
   **Scoring and analysis.** ACTS scoring by results-wave2/scripts/score_wave2.py unchanged except for its mirror
   directory ($SCRATCH/ablation-final), CPU, -A <project>. Statistics by results-wave2/scripts/analyze.py
   imported unchanged (load_endpoint, rate, Boot seed 20261116, paired = PROTOCOL 4.2, holm), run once on test1000
   and once on dev1000 (dev1000 endpoints of runs not scored at the wave-2 or interim readouts are scored first,
   same path). Collapse rule (tight < 10%) on test1000 as PROTOCOL 2.6. lr_quarter stands for lr_half (entry 2).
   Families and Holm: waves 1-2 as design_core.json (28 hypotheses, families F0-F8, B, C, L); sinkhorn_ts is added to
   F4 IN ADDITION to sinkhorn (F4 m = 3, study scope 29), the larger of the two options of entry 8; wave 3 as entries
   9-10 (G, GC, FT; wave-3 scope Holm over its 8). Descriptive rows as wave 2 (composite - default, default_repeat -
   default). Minimum pairs max(5, planned - 2).
   **Already seen on test1000 before this entry:** the EdgeGeo default (8 seeds), the D-F default (6) and no_graph
   s1001-s1003 were read on test1000 for the litemu3 emulation rows (entry 19, FREEZE.json) through a different path
   (wg_dump.py GPU forward + wg_write.py writer). Those numbers are known (EdgeGeo default 92.02, D-F 89.27 at their
   frozen writers). The ablation readout uses the end-of-run path above for both arms and defaults, so arm and
   reference share one inference path, as on dev1000; the emulation rows stay as frozen in litemu3 and are not rescored.
   **Paper:** the final ablation table and figures replace the interim ones; graph-structured and graph-free arms are
   shown separately. Pre-registration hash: results-final/DEVIATIONS.prereg20.sha256.
21. 2026-11-26 (written 02:24 PST, before any dev1000 or test1000 output of this row exists, apart from a dev1000 smoke of the chain with a 2-epoch smoke checkpoint; the GNN is still
   training). Daniel's request of 2026-11-26 (via the main session): train the repository's GNN pipeline at PU0 and add
   it to the money plot as a new reference row, "take all the code and working points that are currently in the
   repository". This entry registers that row's single test1000 readout. Nothing in entries 1-20 changes, and the GNN
   is not part of any family, hypothesis or Holm correction.
   **Model, unchanged from the repository.** Module-map graph (no hit filter at PU0, Daniel 2026-11-26): the derived
   per-event graphs of D/prepared/pu0-newcuts-v1 (the induced subgraph of the new-cut PU200 module-map graph on the
   hard-scatter hits, the graphs the EdgeGeo cache is built from); train[0:10000] for training, dev128 for
   validation. Edge classifier: acorn InteractionGNN2 in the pinned acorn image (sha256:981c2112...), trained with
   acorn's own `train` and the PU200 reference config of checkpoint gofyj4c0 (full_odd_meanrms4/configs_eos/
   gnn_train.yaml) with only paths, data_split, DataLoader workers and W&B fields changed
   (R/runs/gnn-pu0-acorn/config/). Stopping (R/runs/gnn-pu0-acorn/README.md, written before the run): until the best
   dev128 val_loss improves by less than 1% over 30 epochs, or 48 h; checkpoint = acorn's best-*.ckpt by dev128
   val_loss. Track building: the repository's FastWalkthrough working point (baselines/acorn/configs/
   track_building_fastwalkthrough.yaml: 0.01 / 0.1 / 0.6, adapter/rebuild_tracks.py) as the row; connected
   components at the repository's default score cut 0.5 (adapter/infer_graphs.py) as a secondary row. No setting is
   chosen on dev1000 or test1000: every setting is the repository's or acorn's, the checkpoint is chosen on dev128.
   **Scoring.** The unchanged ablation path: post-lock readout/scoring/score.py evaluate() (evaluator with working
   points, acts_export, track_classes_all) on the per-event predictions concatenated in raw-fixture order
   (R/runs/gnn-pu0-acorn/scripts/score_gnn.py), CPU, -A <project>; dev1000 first, then test1000 once. Rates by
   results-wave2/scripts/analyze.py load_endpoint and rate. Money plot: one point per split, ellipse from a bootstrap
   over test events only (one model). Reported whatever the numbers are.
22. 2026-11-26 (written 11:00 PST, before any production run or result of this entry exists; only the 200-update smokes
   of the spec ran). Box arm, Daniel's decision of 2026-11-26 ("Go with the three box recommendations and get
   started"): which hits attend vs how they attend. Spec, counts and smokes: R/reports/building-blocks/box_edgeaware/
   SPEC.md (the union arm and the BXC family there are withdrawn by this entry).
   **Arm** box (`ab_box_eg_s<seed>`): the EdgeGeo default with its fixed one-hop edge list replaced by every hit pair
   inside FlexGeo's PU0 box (wrapped |dphi| < 0.15, |deta| < 0.30, the values of D-F's plan, geometric_flex's mask
   test on the same phi and eta = asinh(z / r)); attention_edges, the 5-D relative edge geometry, edge MLP, edge bias
   and edge values run on those pairs exactly as on graph edges; same parameter set and initial weights. Plan = the
   default plan of the same seed plus blocks.edge_set {"pattern": "box", "dphi": 0.15, "deta": 0.3}, nothing else
   (60k updates, 0.5x recipe, data, no hit filter). At PU0 the box has 16x the graph's edges (dev128 mean 193k vs 11.6k
   per event) and contains 94.8% of the graph's non-self edges, so a graph-union-box arm was not run.
   **Code:** frozen tree code-box = code-wave3 plus encoder_blocks.py key `edge_set` and test_edge_set_box.py
   (code-box/BOX.patch, sha256 0b97ed68f796f1d512502903bc1f359c8fad18d498c31308b209d1c15ffc35ff;
   encoder_blocks.py sha256 f825394f450fb9dcf2c134515cd434ea5d409c03254875d7d2d24311299fe27f). Full CPU suite 600
   passed / 29 skipped, ruff clean. Equivalence: edge_set "graph" equals the default bitwise on CPU (1 thread,
   deterministic algorithms, 2 real dev128 events: logits, loss, all 445 gradients).
   **Seeds:** 1001-1007 (7 runs), fixed by Daniel's decision before any result. Rule 3.1 run unmodified
   (seed_rule_box.py) gives 7 for the two-arm design of the spec and 6 for one hypothesis (m = 1, power 0.87 at 1.5
   pt); with 7 pairs the planned power is 0.93. No seed is added after any result. Minimum pairs max(5, 7 - 2) = 5.
   Reference: EdgeGeo default s1001-s1007 (existing, not rerun).
   **Hypothesis:** one, box vs the same-seed EdgeGeo default, endpoint T (tight, PROTOCOL 4.2 estimator, unchanged
   analyze.py), its own scope (m = 1, Holm = the unadjusted p), labelled "added after the test readout of its
   reference". Labels as entry 9 ("gain" / "loss" at p < 0.05, else "not resolved: the 95% interval is [a, b]").
   **Descriptive only, no test:** box - D-F (seeds 1001-1006; mechanism bundle: edge machinery and edge geometry vs
   rotary q/k encodings, box fixed) and the 2x2 table {graph, box} x {edge-aware, plain} with no_edge_features and D-F;
   secondaries of PROTOCOL 4.5; step time.
   **Readout:** writer = registered legacy exclusive (object 0.3, mask 0.5), as every ablation row; references not
   re-inferred. dev1000: the lanes runner's end-of-run inference (runs/pu0-baselines/scripts/infer_ckpt.py) at
   step-060000, scored by results-final/scripts/score_final.py unchanged except its output directory
   ($SCRATCH/ablation-box), CPU -A <account>; reference endpoints as found by analyze_final.endpoint_dir.
   After all 7 dev1000 endpoints are scored, box/FREEZE.json (checkpoints, code, plan and script hashes) is written,
   then test1000 inference once (results-final/scripts/infer_t1k.py through results-final/t1k_job.sh, code-box) and
   scoring by the same path; the references' test1000 endpoints are those of entry 20, already known (EdgeGeo
   default 92.01). Nothing is chosen on test1000. Waiter: box/waiter.py.
   **Health:** PROTOCOL 2.6 and entry 3 (blow-up -> HOLD, not continued). Smokes (200 updates, seed 1001) are not data.
   **Jobs:** lanes box/lanes_g01-g04.txt (2 runs per 1-GPU job; s1007 alone), raced on shared + shared_interactive
   through R/scripts/race, <gpu account>, ledger; W&B group ablation-appendix. Pre-registration hash:
   box/DEVIATIONS.prereg22.sha256.
23. 2026-11-27 (written 02:15 PST, before any production run or result of this entry exists; only the 200-update smokes
   ran). dyn_knn with the kNN search restricted to the detector volume, Daniel's decision of 2026-11-27 (PU0 first;
   recommendation of R/reports/dynknn-physics/REPORT.md sections 4 and 6). Spec and checks:
   R/reports/building-blocks/dynknn_volume/SPEC.md.
   **Arm** dyn_knn_volume (`ab_dyn_knn_volume_eg_s<seed>`): the dyn_knn arm's plan of the same seed plus
   blocks.dynamic_knn.search "volume", nothing else (k 16, every 2, graph joined, relative geometry on the kNN edges,
   60k, 0.5x recipe, data, no hit filter). At each refresh a hit's 16 nearest other hits (cosine of the detached
   normalized hidden state) are searched only among hits of its own ACTS volume (9 ODD volumes), block-wise per volume
   (fewer neighbours in a volume of <= 16 hits). Volume from cache (r, z) by fixed cuts (r 2.070, 7.565; |z| 5.614,
   12.156, 11.807, mm * 0.01) that agree with the derived graphs' hit_volume_id on every hit of dev128, train[0:2000],
   dev1000 and test1000 (volume_rule.json, 17.5M hits).
   **Code:** frozen tree code-knnvol = code-wave2 (the dyn_knn arm's tree) plus encoder_blocks.py key
   dynamic_knn.search and test_dynknn_volume.py (code-knnvol/KNNVOL.patch sha256
   17a6676a265c7cc5425a0463f45dad42e6add27ace590bbfd4195771defc01c0; encoder_blocks.py sha256
   5e84369cabf447205e42a7613e2e40b9e82f0a6190f2763f02a70e17549696c1). CPU suite 589 passed / 29 skipped, ruff clean.
   Equivalence: with search absent or "all", code-knnvol equals code-wave2 bitwise on the dyn_knn s1001 config (CPU, 1
   thread, deterministic, 2 real dev128 events: logits, loss, 445 gradients).
   **Seeds:** rule 3.1 run unmodified (seed_rule_knnvol.py, design_knnvol.json): m = 1 requires 6, dyn_knn has 6, so
   1001-1006 (6 runs), power 0.87 at 1.5 pt, minimum pairs 5. No seed is added after any result. Reference: dyn_knn
   s1001-s1006 (existing, code-wave2, not rerun).
   **Hypothesis:** one, dyn_knn_volume - dyn_knn (two arms, same seeds), endpoint T on tight (PROTOCOL 4.2 estimator,
   unchanged analyze.py), two-sided, its own scope (m = 1), labelled "added after the test readout of its reference".
   Labels as entry 9. PROTOCOL 4.4 keeps equivalence and non-inferiority descriptive, so "as good" is read only from
   the TOST annotation (90% interval inside +-1 pt, exploratory, not corrected); planned 90% half-width about 0.8 pt.
   **Descriptive only:** dyn_knn_volume vs the EdgeGeo default (same seeds); PROTOCOL 4.5 secondaries; step time and
   search cost.
   **Readout:** registered legacy exclusive writer (object 0.3, mask 0.5); references not re-inferred. dev1000: lanes
   end-of-run inference at step-060000, scored by results-final/scripts/score_final.py unchanged except its output
   directory ($SCRATCH/ablation-knnvol), CPU -A <account>; reference endpoints via
   analyze_final.endpoint_dir. After all 6 are scored, knnvol/FREEZE.json, then test1000 once by the entry-20 path
   (dyn_knn's test1000 numbers are already known, entry 20: 95.36); nothing is chosen on test1000. Waiter:
   knnvol/waiter.py.
   **Health:** PROTOCOL 2.6 and entry 3. Smokes (200 updates, seed 1001) are not data.
   **Jobs:** knnvol/lanes_g01-g03.txt (2 runs per 1-GPU job), raced on shared + shared_interactive through
   R/scripts/race, <gpu account>, ledger; W&B group ablation-appendix. Pre-registration hash: knnvol/DEVIATIONS.prereg23.sha256.
24. 2026-11-27 (written 04:35 PST, before any production run or result of this entry exists; only the 600-update GPU
   smoke smoke_ref_b_s1001, CPU checks and CPU design numbers from the registered tracker's dev128 dumps exist).
   Refiner arm: the TrackFormers-inspired emulation (registered token row, le2_tok_b_lr1) plus AlphaHits' Refiner
   (2611.13222, Sec. 4.4-4.6, App. A.1.2), Daniel's decision of 2026-11-27 ("Let's implement and train this ablation
   arm"). PU0 only. Spec: refiner/SPEC.md (sha256 a06c3192ab93d295197c66b399d56483dbc6b9f190caa42032b1a081969d097e).
   **Arm:** frozen registered tracker of the same seed (le2_tok_b_lr1_s<seed>, step 60,000, weights loaded strictly
   by sha256, never updated) + a local MaskFormer Refiner (32 slots, hepattn EncoderLayer / MaskFormerDecoderLayer,
   Matcher and mask losses) on 3x3x5 (central |eta| <= 1: 3x3x7) neighbourhoods of the tracker's tracks + greedy NMS
   (each hit in at most one track). No preconditioner, no Gate (SPEC section 1 gives the reasons). Loss weights and
   matching cost as AlphaHits. Recipe: AdamW peak 1.5e-4 (x lr_scale), 1.5% linear warmup then cosine to 0, 12 epochs
   of the 10,000 training events = 120,000 updates (one event, all its neighbourhoods, per update); the rest as the
   token plan (bf16, clip 0.1, spike guard, data, event order, validation cadence), instrumentation reduced to weight
   norms.
   **Code:** frozen tree code-refiner = code-litemu3 + refiner_blocks.py + dispatch (building_blocks.py) +
   lightning_fresh.py (training-code hash entry, optimizer.kind "adamw", schedule_cosine; absent = unchanged);
   code-refiner/REFINER.patch sha256 71ea6c38c151c41fcc62968e2e699ac6b9d5f29d0b54618f9b0560b7dea526c6,
   refiner_blocks.py sha256 bacbbf6bcca3e4f153e8fb36bf7eeb8f29bbd0cfef196b5ba612e846c563867e. 12 new CPU tests
   pass; the litemu and building-block tests pass unchanged; ruff clean.
   **Checks (not data):** identity refiner (refiner/identity_check.py, CPU fp32): the refiner pipeline with
   blocks.refiner {"identity": true} gives the registered tracker's assignment and writer inputs on every event
   (dev128: s901, s1001, s1002, s1003, 128/128 each; refiner/checks/). GPU smoke (600 updates, shared_interactive,
   ledger c9a68d8c43): finite throughout, training loss 3.2 -> 1.1-1.3, val final loss 0.32 -> 0.26, 0.10-0.12 s per
   update, inference 0.024 s per event; at 600 updates no slot reaches existence 0.3, so the smoke writes no tracks
   (pipeline checked with a CPU grid point at existence 0.1).
   **Tuning (fixed effort as the other emulations, SPEC section 4):** stage 1, tracker s901, refiner seed 901, 40,000
   updates, settings a (3x3x5, members at signal >= 0.5), b (3x3x5, members >= 0.1), c (5x3x5, members >= 0.1);
   winner = highest dev128 tight, a kept within 0.5 pt. Stage 2: winner at lr_scale 0.5 / 1.0 / 2.0, 120,000 updates;
   keep 1.0x unless another qualifying, stable (LR_RULE.md) LR leads by >= 1.0 pt on dev1000 tight. Readout grid on
   the stage-2 choice (dev1000, 18 points: existence {0.3, 0.5, 0.7} x mask {0.3, 0.5, 0.7} x rank {exist,
   exist_x_hits}); highest dev1000 tight with very-loose fake <= 1.28% (EdgeGeo default 0.28% + 1 pt), else the
   default (0.5, 0.5, exist), every point reported. Stage 3: seeds 1001-1003 on the trackers of the same seeds,
   120,000 updates, chosen setting, LR and readout. Rules implemented in refiner/jobs.py, plans by
   refiner/make_plans.py (stage-1 plan hashes refiner/plans_stage1.json). Nothing is chosen on test1000.
   **Placement:** descriptive, as the litemu rows: dev1000 tight vs very-loose fake, paired differences to the token
   row (same seeds) and the EdgeGeo default (PROTOCOL 4.2 estimator, n = 3, unadjusted 95%), labelled "emulation,
   tuned". A further DEVIATIONS entry and refiner/FREEZE.json come before the one test1000 readout.
   **Health:** PROTOCOL 2.6, entry 3 (blow-up -> HOLD, reported).
   **Jobs and cost:** lanes files refiner/lanes_*.txt (several runs per GPU), raced on shared + shared_interactive
   through R/scripts/race, <gpu account>, ledger, W&B group ablation-appendix; CPU work -A <account>. Estimate from the smoke:
   stage 1 about 4 GPU-h, stage 2 about 13, stage 3 about 13, grid and test1000 about 1: about 31 GPU-h (Daniel's
   ceiling without a new question: about 60). Pre-registration hash: refiner/DEVIATIONS.prereg24.sha256.
25. 2026-11-27 (written 05:00 PST; stage-1 runs ref_{a,b,c}_s901 at about 12,000 of 40,000 updates; no stage-1
   endpoint has been scored; the in-loop validation at the default readout has been seen). Amendment of entry 24, readout
   only (no training change). **Observed:** at 10,000 updates the in-loop dev128 validation of all three stage-1 runs
   gives about 0.1% tight at the registered default readout (existence 0.5). A diagnostic of ref_b_s901 on one
   validation event (refiner/diag_slots.py, not an endpoint) shows the reason: the slot masks match the truth objects
   (mean best IoU 0.87 per truth object) but several slots carry the same track (mean pairwise slot IoU 0.41) and the
   existence head barely separates slots (standard deviation 0.035 across slots, maximum 0.59), as expected with about
   3 truth objects per 32 slots (an existence prior near 0.1). Duplicates are what the NMS removes, so the existence
   cut 0.5 discards good proposals rather than duplicates. **Change:** (i) default readout existence 0.1 (mask 0.5,
   rank exist, NMS as entry 24); (ii) stage-1 endpoint = dev128 at that readout, written by refiner/refiner_grid.py on
   CPU fp32 (grid_cpu3_job.sh) for the three runs alike, ranked by the entry-24 rule; (iii) stage-2 and stage-3 plans
   carry existence 0.1 as their readout (in-loop validation and end-of-run inference); (iv) readout grid 24 points:
   existence {0.1, 0.2, 0.3, 0.5} x mask {0.3, 0.5, 0.7} x rank {exist, exist_x_hits}, ties to the point closest to
   (0.1, 0.5, exist), cap and fallback as entry 24 with (0.1, 0.5, exist) as the fallback. Code tree, losses, LRs,
   budgets and every other rule unchanged. Hash: refiner/DEVIATIONS.prereg25.sha256.
26. 2026-11-27 (written 08:00 PST, before any production run or result of this entry exists; only the 600-update GPU
   smokes and CPU checks ran). HEPTv2-Lego LSH row, Daniel's decision of 2026-11-27 ("Implement a new arm, and add it
   as the LSH-version of heptv2 as well as the non-LSH version"): the registered HEPTv2-Lego row (entries 11, 15, 17,
   19; litemu3/FREEZE.json rows.hv2) with its FlexGeo box neighbourhood replaced by HEPTv2's OR-AND E2LSH block
   attention; nothing else changes (no phi-sector decoding, Q256, our decoder and loss, InfoNCE paper form tau 0.07
   weight 3.1706, lr_scale 1.0, recipe, data). Spec: R/reports/building-blocks/lsh_hept/SPEC.md (sha256 d26faa59f7982b496995638d8139f0426a52e68d1b609a4c757446036561403e).
   Registered row and the box row stay as they are; this row is added next to them.
   **Neighbourhood** (plan key blocks.lsh {"block", "or_hashes": 3, "num_regions": 100, "region_length": 10240}),
   ported from baselines/heptv2/upstream commit 4ba3157c (heptv2/model/attention.py HEPTAttention.forward,
   get_geo_shift_single, qkv_res; utils/hash_utils.py E2LSH, get_regions; data/preprocess.py match_fixed_region_bins):
   per layer, per OR table (3) and per head (8), hits sorted by a 2-D E2LSH projection of (eta, phi) shifted by their
   quantile region in phi and eta (m_AND = 2; 100 cells of random aspect, region sizes from region_length 10,240, the
   repository's native HEPTv2 PU0 fixed_seq_len 10,230 rounded to 10 blocks of 1,024); contiguous blocks of `block`
   hits, attention within blocks (flex_attention, pad keys masked), inverse permutation, OR tables combined by a
   softmax over their log-sum-exp. Hashes drawn once at build (upstream: requires_grad=False parameters, never
   resampled), from a generator seeded by the plan seed + 20261127, kept as buffers in the checkpoint: inference is
   deterministic, the global RNG, parameter set and initial weights equal the box row's. phi linear in [-pi, pi),
   no wrap, as upstream. D-F's rotary (phi, eta) q/k encodings kept.
   **Code:** frozen tree code-lsh = code-wave3 (the registered row's training tree) plus encoder_blocks.py key `lsh`
   and test_lsh_hept.py (code-lsh/LSH.patch sha256 e4dce9df74129d9678f3bf638af195d9f85234fa5d85316105b20ac9866325cc; encoder_blocks.py sha256 c767365c9248171e946e737ea0b5adca930a3c61af76f7d681ce636f5345f92a; test_lsh_hept.py
   sha256 175f81a2c17eb23bd97ed5c508d953684fbae6bc8288173f8a6bc3623e301e88). 13 new CPU tests pass (block attention equals a loop reference of HEPT's bucket attention and OR
   combination; block >= hits equals dense attention; permutations and inverse; locality and AND order; key absent
   leaves FlexGeo unchanged; same parameters and RNG; deterministic eval; hashes travel with the state dict),
   with the wave-3 and round-3 encoder tests 30 passed; full CPU suite rerun without test_model_artifacts.py (needs artifact_store, not on the tree path; unrelated) pending
   (Slurm 62099114, SPEC 6.3); ruff clean.
   Equivalence: with the lsh key absent, code-lsh equals code-wave3 bitwise on the le1_hv2_c_lr1_s1001
   config (CPU fp32, 1 thread, deterministic, eager flex_attention in both trees, 2 real dev128 events: logits, loss,
   305 gradients); with lsh {block 1024} the loss changes (274.70 -> 99.05, 502.90 -> 267.39 at initialisation).
   **GPU smoke** (600 updates, seed 1001, alone on one A100-80GB, shared_interactive, Slurm 62098411, ledger
   9c47a562c6, 0.35 GPU-h; not data): block 1,024 / block 128 / box (registered plan on code-lsh): median 0.419 /
   0.414 / 0.444 s per update, peak GPU memory 1.46 / 1.46 / 1.44 GB, finite, 0 skipped, 0 rollbacks. At PU0 the step
   is not set by the attention pattern. (A first smoke, Slurm 62098325, 0.02 GPU-h, stopped at start on a smoke-plan
   schedule error; plans regenerated with stop_after_step.)
   **Tuning (fixed effort; the InfoNCE settings and LR are the registered row's tuned values):** stage 1 = block size
   a 1,024 (paper), b 512, c 256, d 128 (HEPTv2 Fig. 5 range), m_OR 3, m_AND 2 throughout; seed 901, 20,000 updates
   (warmup 1.5k, decay 16k to 20k), lr_scale 1.0; one 1-GPU job, 4 runs (lsh/lanes_s1.txt, plan hashes
   lsh/plans_s1.json). Winner = highest dev128 tight among eligible (complete, no HOLD, tight >= 10%), a kept within
   0.5 pt (entry 11 rule); dev1000 scored, reported, not used. No LR stage. Stage 3 = the winner on seeds 1001-1005
   (the registered row's seeds, so every seed pairs), 60,000 updates, as the registered plan. Writer: the litemu3 rule
   unchanged (object {0.1, 0.2, 0.3, 0.5} x mask {0.4, 0.5, 0.6} on the dev1000 seed means; very-loose fake <= 1.279%,
   the cap of the registered row's writer pick; ties nearest (0.3, 0.5)); the common writer (0.3, 0.5) also reported.
   Rules in lsh/jobs.py (stage1, writer); plans lsh/make_plans.py. Nothing is chosen on test1000.
   **Readout and freeze:** stage 1 by the lanes' end-of-run inference (plan writer); stage 3 by the registered row's
   path (litemu3 wg_dump / wg_write / score3 / analyze3, copied to lsh/ with only directories and gates changed,
   CPU scoring -A <account>, endpoints $SCRATCH/lsh/endpoints) with the registered row's writer
   policy (DEVIATIONS 20 and Daniel's decision of 2026-11-26: the PU0 ablation and emulation rows are not rescored with
   shared assignment, so the pair shares one writer). After the writer pick: lsh/rows.json, the dev1000 analysis, then
   lsh/FREEZE.json (+ FREEZE.sha256: rows, checkpoint sha256s, code and script hashes), then one test1000 inference
   (chosen and common writer) and lsh/TEST1000_UNBLINDED, then scoring and the analysis. Reference rows (HEPTv2-Lego
   box, EdgeGeo default, D-F) are litemu3/FREEZE.json's, already read on test1000, not re-inferred. Driver
   lsh/controller.py (log lsh/logs/controller.log).
   **Placement:** descriptive, as entries 11 and 15: tight vs very-loose fake; paired differences LSH - HEPTv2-Lego
   box (same seeds), LSH - EdgeGeo default, LSH - D-F (PROTOCOL 4.2 estimator, n = 5, unadjusted 95%), labelled
   "emulation, tuned". No Holm family.
   **Health:** PROTOCOL 2.6 and entry 3 (blow-up -> HOLD, reported, not continued). Smokes are not data.
   **Jobs and cost:** raced on shared + shared_interactive through R/scripts/race (<gpu account>, ledger, W&B group
   ablation-appendix; gpu_interactive only on an idle W/I1 node by an srun --overlap step, Daniel's update of
   2026-11-27); stage 3 as lsh/lanes_s3_g01 (3 runs) and _g02 (2 runs). Estimate from the smoke: stage 1 about 5 GPU-h,
   stage 3 about 26, dumps and test1000 about 2: about 33 GPU-h; the controller stops a submission that would take
   the row above 60 GPU-h (lsh/ALERT_BUDGET). Pre-registration hash: lsh/DEVIATIONS.prereg26.sha256.
27. 2026-11-29 (written 06:20 PST, before any production run or result of this entry exists; only the 600-update GPU
   smokes smoke_aht_s100{1,2,3} and smoke_ahr_b_s1001, CPU checks and the step-0 ceilings of
   refiner/ceiling/REPORT.md exist). AlphaHits-faithful arm, Daniel's approval of 2026-11-29 ("make the AlphaHits /
   TrackFormers emulation faithful and rerun it at PU0"). PU0 only. Spec: alphahits/SPEC.md. Goal: a faithful
   emulation of AlphaHits' moving parts (2611.13222: backbone Sec. 5.4, Tracker Sec. 4.3, Refiner Sec. 4.4-4.6,
   App. A.1.1-A.1.2) and an account of the remaining gap; not a tuned number.
   **Tracker (aht_s<seed>):** the registered token row's plan (le2_tok_b_lr1_s<seed>) with only `blocks` changed:
   codebook 32 pT x 128 eta x 64 phi (AlphaHits backbone sizes); per-axis neighbour-smoothed ("ordinal") CE with
   smoothing 0.04 / 0.06 / 0.08, L_token = mean of the three axes; class weights on the pT axis; per-hit charge-sign
   head (BCE on hits of valid targets); Huber regression head (delta 1) on standardised (log pT, eta, sin phi,
   cos phi); signal head; total 1.0 token + 0.5 signal + 1.0 regression + 0.2 charge (AlphaHits-TrackFormer weights,
   App. A.1.1); 8 learned register tokens prepended to the hit sequence (backbone Sec. 3.1); readout = exact token
   with AlphaHits' charge-aware preconditioner (App. A.1.2: split a candidate when >= 50% of its hits have charge
   confidence > 0.8 with >= 2 confident hits of each sign; merge fragments of <= 2 hits into a charge-compatible
   neighbouring candidate with >= 4 hits and >= 2x the fragment's size when it is clearly preferred).
   **Ours where the paper gives no number (stated as ours in SPEC and README):** bin edges pT log-uniform 1-100 GeV
   (end bins open), eta uniform on [-3, 3], phi uniform (Daniel, 2026-11-29); pT class weights n_c^(-1/2) scaled to
   a target-weighted mean of 1 (alphahits/token_book.json, train[0:500]); "neighbouring" = within one bin on every
   axis; "clearly preferred" = preference (mean token probability of the candidate's bins over the fragment's hits)
   >= 2x the second best; signal = hit on a valid target; regression without the vertex, d0, zPOCA and q/pT terms;
   the central region of the Refiner window = eta bins inside |eta| <= 1 (refiner SPEC).
   **Still ours, unchanged from the token row:** graph-free dense 12-layer encoder d 256 (no learned router, no
   block-sparse attention, 12 not 18 layers), our 9 hit inputs and input net, no hit filter, Lion + WSD 60,000
   updates at lr_scale 1.0 with one event per update (the token row's tuned LR; no tracker LR stage), bf16, spike
   guard, data and event order; no Gate (every candidate refined); no multi-task pretraining; PU0 ColliderML.
   **Refiner (ahr_*):** the refiner arm (entries 24-25) on the frozen aht tracker of the same seed, its window
   defined in the 32 x 128 x 64 codebook; centres = the preconditioned candidates; three more member features
   (charge probability, centre charge sign, member of the centre's candidate). Recipe, losses, slots, NMS as entry 24.
   **Code:** code-alphahits = code-refiner + litemu_blocks.py (pt axis, per-axis smoothing and class weights, mean
   reduction, charge and regression heads, `candidates` with the preconditioner), encoder_blocks.py (graph_free
   "registers"), refiner_blocks.py (candidate centres, charge features); every new key absent = unchanged.
   code-alphahits/ALPHAHITS.patch sha256 cf8c39102e4975f744f29579c14ae5483e490f416a69c3cf499ce053a5d8b439;
   litemu_blocks.py 4a524eb001b65e895b51301433a3fa6a2ef63204f93af098af24ce9db38a795b; refiner_blocks.py
   aedad7d99f31b417853bcdc6e29c57180c088b355a2431fe16f9055e785839c4; encoder_blocks.py
   07acb9862edc8886b7fb218290ef99da3f3e63f407d95e62902bd8241b33a361; token_book.json
   281e3b105626f2fc271fbde042ba6d151a5c3bc2c5d34c01aa5e987f5f13a460; tracker plans alphahits/plans_trackers.json
   (sha256 729b155750599820ad1defa90f9515a339cac5a0139771539752fdbf7acba849). 10 new CPU tests
   (test_alphahits_blocks.py) and the litemu, refiner, graph-free, encoder and building-block suites pass (71 tests);
   ruff clean.
   **Checks (not data):** bitwise equivalence code-refiner vs code-alphahits (CPU fp32, 4 dev128 events: head
   outputs, eval assignment, loss terms) for the registered le2_tok_b_lr1_s901 and ref_c_lr2_s1001 checkpoints
   (alphahits/equiv.py, logs/equiv_{tok,ref}.json); identity refiner == preconditioned tracker readout
   (alphahits/identity_check.py) on the smoke tracker (16/16 dev128 events), and on each production tracker (dev128,
   and eval1000 for s1001) before its Refiner runs; GPU smokes finite (tracker 0.08-0.12 s per update with 3 runs on
   one GPU; refiner 0.09 s per update).
   **Runs, seeds, stage rules (copied from refiner/SPEC.md section 4 and entry 25; implemented in alphahits/jobs.py,
   driver alphahits/controller.py):** trackers aht_s901, aht_s1001, aht_s1002, aht_s1003 (60,000 updates).
   Stage 1 (tracker s901, refiner seed 901, 40,000 updates, lr 1.0x): settings a (3x3x5, central 3x3x7, members at
   signal >= 0.5; the AlphaHits rule), b (same window, members >= 0.1), c (5x3x5, central 5x3x7, members >= 0.1);
   endpoint dev128 tight at existence 0.1, mask 0.5, rank exist (CPU fp32 grid point); winner = highest dev128 tight
   among complete runs without HOLD, a kept if within 0.5 pt. Stage 2: winner at lr_scale 0.5 / 1.0 / 2.0, 120,000
   updates, seed 901; keep 1.0x unless another qualifying (tight >= 10%), stable (LR_RULE.md) LR leads by >= 1.0 pt on
   eval1000 (dev1000) tight. Readout grid on the stage-2 choice (eval1000, 24 points: existence {0.1, 0.2, 0.3, 0.5} x
   mask {0.3, 0.5, 0.7} x rank {exist, exist_x_hits}); highest tight with very-loose fake <= 1.28%, ties to the
   point nearest (0.1, 0.5, exist), else that default. Stage 3: seeds 1001, 1002, 1003, each on the tracker of the
   same seed, 120,000 updates, the chosen setting, LR and readout.
   **Readouts:** dev128 and eval1000 only, ACTS evaluator (alphahits/score_ah.py = refiner/score_ref.py path):
   tight, loose and very-loose efficiency (technical targets, pT > 1 GeV by selection), tight at pT > 10 GeV, fake
   and duplicate rates, for the tracker row and the Refiner row. Every stage report also gives the tracker's per-axis
   exact / within-one accuracy, joint top-1, signal recall and precision, charge accuracy, and the one-token,
   one-candidate and one-neighbourhood reach (>= 90% / >= 50% of a target's hits; alphahits/tracker_diag.py, the
   quantities of refiner/ceiling/REPORT.md), so that per-hit accuracy and codebook limits are separated.
   **Placement:** descriptive, as entries 11 and 24: paired same-seed differences (PROTOCOL 4.2 estimator, n = 3,
   unadjusted 95%) of the aht tracker row - the registered token row (le2_tok_b_lr1), and of the ahr Refiner row -
   the refiner arm's stage 3 (ref_c_lr2), on eval1000 (and dev128), labelled "emulation, AlphaHits-faithful parts".
   **No test1000:** nothing of this arm is inferred or scored on test1000 without Daniel's explicit OK and a further
   entry (dump_ah.py and score_ah.py refuse it).
   **Health:** PROTOCOL 2.6 and entry 3: a loss blow-up puts the run on HOLD, reported, not continued; curves
   inspected at checkpoints.
   **Jobs and cost:** lanes alphahits/lanes_*.txt (trackers: 3 runs on one GPU + 1; refiner stages 3 runs on one GPU),
   raced on shared + shared_interactive through R/scripts/race (<gpu account>, ledger, W&B group ablation-appendix,
   DataLoader workers <= 4, umask 007); never gpu_interactive, never premium. CPU work -A <account>. Estimate: smokes
   0.5, trackers about 7, stage 1 about 2, stage 2 about 5, grid about 1, stage 3 about 5: about 20 GPU-h; the
   controller makes no submission that would take the arm (ledger, ah-* races) above 35 GPU-h and stops every race
   if it passes 35 (alphahits/ALERT_BUDGET). Pre-registration hash: alphahits/DEVIATIONS.prereg27.sha256.
28. 2026-11-29 (written 06:45 PST, before any production run or result of this entry exists; only CPU checks and the
   600-update GPU smokes ran). HEPTv2-faithful arm (hf), Daniel's approval of 2026-11-29 (via the main session: "make
   the HEPTv2, EGT and object-condensation PU0 emulations faithful to the originals' main moving parts, on a neutral
   base, and rerun them"). Spec: R/reports/building-blocks/faithful_emulations/SPEC.md (sha256 033252aec9e9bdfc3e7a9b6c878f19cb34f7996dbec4686b886c0868d05b3d00).
   **Arm:** the HEPTv2-Lego LSH row (entry 26, lsh_a: LSH block 1024, 3 OR tables, InfoNCE paper form tau 0.07,
   lr_scale 1.0) plus HEPTv2's main moving parts, from baselines/heptv2/upstream 4ba3157c (train_phase48_scatter_amp_scratch.yaml):
   per-layer learned MLP coordinate embedding of (eta, phi, r, z) on the attention input in place of the rotary
   encodings; background head (BCE, positive weight 6, loss weight 1.8, training only); phi-sector decoding with a
   shared slot bank (equal-count phi sectors, no overlap; one decoder pass per sector with the same slots; per-sector
   targets and Hungarian matching; losses summed over sectors; output sectors x slots queries with sector-local masks);
   mask focal weight 200 (loss and cost), InfoNCE weight 12. repair.chunked_mask_loss = slots (one chunk; equal loss,
   test; 3x faster at 3,000 slots). Stays ours: decoder layers (8, mask attention, hit update), null-mask and object
   losses, InfoNCE head, encoder layer type, writer and recipe (SPEC section 1).
   **Code:** code-hv2f = code-lsh + heptv2_blocks.py + building_blocks.py dispatch (key absent: not imported) +
   test_heptv2_blocks.py (sha256: heptv2_blocks.py ce1a40da32d03c81bdd74ac757b33acaa3d5e4bea6aaf7305e0787bcaf253bbe, building_blocks.py 00d2e8a3c1a00b86292846328b7c74ab47a37e7d0e3cecd9eeafff09bdf38126, test_heptv2_blocks.py 7e8e71861236233cefde99215a2da21a56b51b3329bd0791a3cbfd1a879cf73c). 9 CPU tests pass with the 13 LSH tests; ruff clean. Identity: with the key absent, code-hv2f equals code-lsh bitwise on lsh_a_s1001's config (CPU fp32, 2 dev128 events, logits, loss, all
   gradients). Arm on real events: finite loss and gradients, 9,000 queries.
   **GPU smoke** (not data): race faithful-smoke, Slurm 62228510 (shared_interactive, A100-80GB), 0.71 GPU-h for the four smokes; smoke_hf_a (3 x 3,000) ran at about 4.1 s per update with the mask loss in chunks of 64 queries and was stopped after its 300-update validation (one chunk: about 1.4 s, profile on the shared GPU); smoke_hf_b (3 x 200) 600 updates in 695 s; both finite, 0 skipped, in-loop ACTS validation ran.
   **Tuning (fixed effort, as entry 26):** stage 1 seed 901, 20,000 updates (decay 16k-20k), sectors x slots a 3 x
   3,000 (paper), b 3 x 200, c 2 x 200, d 4 x 200; rule of entry 11 (highest dev128 tight, eligible tight >= 10%, a
   kept within 0.5 pt); dev1000 reported, not used. No LR stage (lr 1.0x of the LSH row). Stage 3: winner on seeds
   1001-1003, 60,000 updates. Writer: the litemu3 grid on the dev1000 seed means, cap 1.279% (as entry 26); common
   writer (0.3, 0.5) reported. Rules faithful/jobs.py, plans faithful/make_plans.py (stage-1 hashes
   faithful/hf/plans_s1.json).
   **Placement:** descriptive, paired same-seed (PROTOCOL 4.2, n = 3, unadjusted 95%): hf - LSH row, hf - HEPTv2-Lego
   box, hf - EdgeGeo default; labelled "emulation, faithful". Then faithful/hf/FREEZE.json. No test1000 inference or
   scoring without Daniel's explicit OK.
   **Health:** PROTOCOL 2.6 and entry 3 (blow-up -> HOLD, reported). **Jobs and cost:** raced on shared +
   shared_interactive (R/scripts/race, <gpu account>, ledger, W&B), lanes faithful/hf/lanes_*.txt, controller
   faithful/controller.py hf. Estimate stage 1 about 13 GPU-h (4 runs on one GPU), stage 3 about 25 (about 40 if setting a wins), writer grid about 1: about 39 GPU-h (54 with a); above the 26-33 of MAPPING because sector decoding runs the decoder three times. The three faithful arms share an 80 GPU-h ceiling (controller budget
   gate). Hash: faithful/hf/DEVIATIONS.prereg.sha256.
29. 2026-11-29 (written 06:45 PST, same status). EGT-faithful arm (ef), same decision. Spec as 28.
   **Arm:** the EGT-Lego row (entry 11, le1_egt_a_lr05: EdgeGeo relational encoder on the 64 nearest hits by hidden-
   state cosine, rebuilt every layer; lr_scale 0.5) with EGT's (2609.39196) attention and readout: logit q_i.k_j /
   sqrt(d) + psi_l(h_i, h_j, dx_ij) per head (2-layer MLP, hidden 64, last layer zero-initialised), plain values (no
   edge state, edge MLP or edge values); decoder-free (no query decoder, no matching): per-hit regression of the parent
   target's (q/pT, sin phi0, cos phi0, eta, z0/100 mm), SmoothL1 over target hits, plus a signal head (BCE; ours);
   readout HDBSCAN on the regressed parameters of hits with signal >= 0.5. Stays ours: signal head, parameter set and
   scales, kNN on hidden-state cosine, relative geometry features, layer type, recipe.
   **Code:** code-egtf = code-litemu3 + encoder_blocks.py graph_free "bias": "egt" + litemu_blocks.py head "regress"
   + lightning_fresh.py (param sidecars for the regress head) + test_faithful_egt.py (sha256: encoder_blocks.py 3239f6d0424a17289a3ecd16b66f7ae10482cd9ef39d30417264bedfe11e5cbc, litemu_blocks.py ada9da9f8a63497b218a89b5ac630b4a0e882dc4c901763a1e2518ae6b24ed2e, lightning_fresh.py e32802c7d5084f2d3dbcfe1d19ae1273c17c04bc8e705f5c64ba86c7bb9dfe35, test_faithful_egt.py 1ecd75f59d723fd0a53e2d76562c1ecef0fda980a1345cc8239188a2e2aa86f2). 4 new tests
   pass with the litemu, wave-3 and round-3 encoder tests (45); ruff clean. Identity: keys absent, code-egtf equals code-wave3
   bitwise on le1_egt_a_lr05_s1001's config. Arm on a real event: finite loss and gradients.
   **GPU smoke** (not data): 600 updates in 236 s, peak 2.2 GB, finite, 0 skipped; validation ran (tight 0 at 600 updates: the signal head still below 0.5 on most hits).
   **Tuning:** stage 1 seed 901, 20,000 updates, kNN a k 64 every 1 (EGT), b k 64 every 2, c k 32 every 1, d k 16
   every 1 (MAPPING 4.3); rule as 28. Stage 3: seeds 1001-1003, 60,000 updates. Readout grid on the dev1000 seed
   means: HDBSCAN min_cluster_size {3, 5, 8} x min_samples {1, 3} x epsilon {0, 0.05} at signal cut 0.5; highest
   tight with fake VL <= 1.279%, else the default (5, 3, 0); default reported. **Placement:** ef - EGT-Lego, ef -
   EdgeGeo default, as 28. Health, jobs, freeze and test1000 as 28. Estimate stage 1 about 5, stage 3 about 10, grid about 1: about 16 GPU-h. Hash:
   faithful/ef/DEVIATIONS.prereg.sha256.
30. 2026-11-29 (written 06:45 PST, same status). OC-faithful arm (of), same decision. Spec as 28.
   **Arm:** the registered OC row (entry 12, le2_oc_b_lr05: EdgeGeo encoder on the module-map graph, OC head dim 8,
   q_min 0.5, noise weight 1, condensation-point readout; lr_scale 0.5) with the module-map graph replaced by the
   graph-free kNN encoder (blocks.graph_free knn, kNN in the hidden state rebuilt every `every` layers; the GravNet-like
   end-to-end variant of 2312.03823) and the readout by DBSCAN in the OC cluster space. Stays ours: attention layer on
   the kNN graph (GravNet: distance-weighted aggregation in a learned space), OC loss form, no separately trained
   graph / edge classifier / filter.
   **Code:** code-ocf = code-litemu3 + litemu_blocks.py OC readout "clustering": "dbscan" + test_faithful_oc.py
   (sha256: litemu_blocks.py a8b9f3aa6f4fc08bede2e8c9748e5ddcd09ab27d856bcb0f600f1e92c1a9c3d8, test_faithful_oc.py c69044cf4d6acb5ed855e39e30bf3e14ccd23000e8418ace695d9e9f2d50bff0). 3 new tests pass with the litemu tests (30); ruff clean. Identity: keys absent, code-ocf equals
   code-litemu2 bitwise on le2_oc_b_lr05_s1001's config. Arm on a real event: finite loss and gradients.
   **GPU smoke** (not data): 600 updates in 221 s, peak 1.1 GB, finite, 0 skipped, validation ran.
   **Tuning:** stage 1 seed 901, 20,000 updates, kNN a k 4 every 1 (GravNet variant, CATALOGUE D3), b k 16 every 1,
   c k 32 every 1, d k 16 every 2 (wave-3 knn_only); rule as 28. Stage 3: seeds 1001-1003. Readout grid: DBSCAN eps
   {0.2, 0.4, 0.6, 0.8} x min_samples {2, 4} x beta floor {0, 0.05}; rule as N2 (default 0.6, 2, 0).
   **Placement:** of - OC registered, of - OC tuned (dim 24), of - EdgeGeo default, as 28. Health, jobs, freeze and
   test1000 as 28. Estimate stage 1 about 3, stage 3 about 8, grid about 1: about 12 GPU-h. Three arms: about 67 GPU-h (82 if hf setting a wins: the controller then stops the hf stage-3 submission at the 80 GPU-h gate and it is reported). Hash: faithful/of/DEVIATIONS.prereg.sha256.
31. 2026-11-29 (written 08:35 PST; no stage result of entry 27 exists or has been read: the four entry-27 trackers
   aht_s901, aht_s1001, aht_s1002, aht_s1003 are at about 30,000 of 60,000 updates, only their in-loop health curves
   were looked at; no Refiner run exists). Amendment of entry 27 (AlphaHits-faithful arm), Daniel's decision of
   2026-11-29 (via the main session): the TrackFormers-inspired token row and the AlphaHits arm get tuning comparable
   to our defaults (EdgeGeo about 160 GPU-h of PU0 tuning, FlexGeo about 110; the token row had about 10, the refiner
   arm about 20). **Budget:** up to 120 GPU-h for the arm (tracker + Refiner, including the 4.05 GPU-h used so far);
   the controller makes no submission whose expected cost would take the arm above 120 and stops every ah-* race if
   it passes 120 (alphahits/ALERT_BUDGET); the arm stops and is reported at the cap. Every stage report gives the
   GPU-h used so far. Entry 27's stage plan is replaced by the stages below; its arm definition (setting a), code,
   checks, readouts, placement, no-test1000 and health rules stay.
   **Tracker stages** (rules in alphahits/jobs.py; plans alphahits/make_plans.py; driver alphahits/controller.py v2):
   T1 settings screen, seed 901, Lion 1.0x, 20,000 updates (WSD decay 16k-20k): a AlphaHits-faithful (entry 27);
   b no register tokens; c plain CE (no neighbour smoothing, no pT class weights); d no regression head; e 18 encoder
   layers (AlphaHits-TrackFormer depth); f AlphaHits-TrackFormer codebook 20 x 129 x 64 (pT log-uniform 1-100 GeV,
   eta uniform on [-3, 3], class weights by the same rule). Winner = highest dev128 tight among complete runs without
   HOLD; a kept within 0.5 pt (entry 11 rule). T23 LR and optimiser qualification at the full budget (60,000 updates,
   seed 901, the T1 winner): Lion lr_scale 0.5 / 1 / 2 / 4 and AdamW (weight decay 0.05 on block weights, as the
   defaults' post-lock AdamW screen pl_eg_pu0_adamw_*) at lr_scale 5 / 10 / 20 (10x the Lion scale, as there);
   qualifying = complete, no HOLD, eval1000 tight >= 10%, stable by LR_RULE.md over the second half; Lion 1.0x (the
   token row's LR) kept unless another qualifying run leads it by >= 1.0 pt on eval1000 tight, then the highest; if
   Lion 1.0x does not qualify, the highest qualifying. If the winner is a, aht_s901 is the Lion 1.0x run.
   TGRID tracker readout on the chosen run (inference only, eval1000): signal cut {0.3, 0.4, 0.5, 0.6, 0.7} x
   preconditioner {on, off} (alphahits/tgrid.py, CPU dump); highest tight with very-loose fake <= 1.28%, ties to the
   point nearest (0.5, on), else (0.5, on), unconstrained best reported. T4 length: the chosen recipe at 120,000
   updates (WSD decay over the last 20%), seed 901; adopted if qualifying and >= 1.0 pt ahead of the 60,000 run on
   eval1000 tight. T5: seeds 1001-1003 at the chosen setting, optimiser, LR and length (the entry-27 runs
   aht_s1001-1003 when that is a / Lion 1.0x / 60k).
   **Refiner stages** on the chosen trackers of the same seed, with the TGRID tracker readout (centres):
   R1 settings, refiner seed 901, AdamW 1.0x, 40,000 updates: a (3x3x5, central 3x3x7, members >= 0.5; AlphaHits),
   b (members >= 0.1), c (5x3x5, central 5x3x7, members >= 0.1), d (a with a Refiner of AlphaHits' size: dim 176,
   3.05 M parameters vs 3.2 M); endpoint dev128 tight at existence 0.1, mask 0.5, rank exist (entry 25); a kept within
   0.5 pt. R23 at 120,000 updates (12 epochs): AdamW (AlphaHits' optimiser) lr_scale 0.5 / 1 / 2 / 4 of 1.5e-4 and
   Lion (weight decay 0.5 on matrices) lr_scale 0.05 / 0.1 / 0.2; rule as T23 with AdamW 1.0x as the reference.
   RGRID: the 24-point grid of entry 25 on the chosen run, eval1000, fake cap 1.28%. R4 length: the chosen recipe at
   240,000 updates (24 epochs, cosine), adopted if qualifying and >= 1.0 pt ahead of the 120,000 run (at the chosen
   readout) on eval1000 tight. R5: seeds 1001-1003, each on the T5 tracker of the same seed.
   **Readouts, diagnostics, placement:** as entry 27 (dev128 and eval1000 only, ACTS; tracker per-axis accuracy and
   one-token / one-candidate / one-neighbourhood reach for every tracker run, alphahits/tracker_diag.py; paired
   same-seed differences aht T5 - token row, ahr R5 - refiner arm stage 3, plus the EdgeGeo default; descriptive).
   **Files:** alphahits/make_plans.py sha256 00148fa27c29ccf7785b40c231c7fa8a2f57be127f0f7e2a8b35e37696b4e5c9;
   jobs.py 2aff4fbfbfe75115a5c2883a9427e1c602cb8ca5dbfa47ed43ec897be2ebc9a9; controller.py
   ea0122541202f249890b7ff80b71bbcaa8803678bc38ec84c3878779a54872c9; tgrid.py
   26e14d3141ddec19841a9381e2906b0d8a60f11ca77d06a3265ed0e215715491; token_book.json (axes and regression unchanged,
   axes_tf added for T1 f) e89498f846073689aaa0def403db3eb9053225fce459774e17b2ed3cc1bf523d; T1 plan hashes
   alphahits/plans_t1.json (a65aaef90262b377499b05871f6adc20fac6a7520e8a5158ab5049559c0214e4). Code tree
   code-alphahits unchanged.
   **Estimate:** T1 about 3 GPU-h, T23 about 8, TGRID CPU, T4 about 8, T5 0-8, R1 about 2, R23 about 12, RGRID 1,
   R4 about 7, R5 about 5-10: about 50-60 GPU-h with the 4 used; well inside 120. Wall time about 2-3 days (stages
   run one after the other). Jobs: as entry 27 (shared + shared_interactive races, at most 3 runs per GPU, <gpu account>,
   ledger, W&B, no gpu_interactive, no premium; CPU -A <account> debug). Pre-registration hash:
   alphahits/DEVIATIONS.prereg31.sha256.
32. 2026-11-29 (written 09:55 PST; no stage result of entries 27 or 31 exists or has been read: the six T1 runs are at
   12,000-16,500 of 20,000 updates and the four entry-27 trackers at about 45,000 of 60,000, none scored; no pick).
   Amendment of entries 27 and 31, Daniel's revised decision of 2026-11-29 (via the main session): the arm's cap is
   80 GPU-h in total (9.6 used at writing), the most any other emulation got (HEPTv2-inspired about 80), in place of
   120, with the protocol of the other emulations. **Mandatory stages:** T1 4-setting screen at 20,000 updates on seed
   901: settings a, c, e, f of entry 31 are eligible (rule of entry 31: highest dev128 tight, a kept within 0.5 pt);
   b and d were already running at this amendment, finish and are reported, not eligible. T23 three learning rates at
   the full budget for the winner: Lion lr_scale 0.5 / 1 / 2 (60,000 updates; rule of entry 31 with Lion 1.0x as the
   reference). TGRID as entry 31 (inference only). T5 seeds 1001-1003 (the entry-27 runs when the choice is a / Lion
   1.0x / 60k). Refiner: R1 4-setting screen a-d at 40,000 updates (one third of the Refiner's 120,000, as entry 24's
   stage 1; rule of entry 31); R23 AdamW lr_scale 0.5 / 1 / 2 at 120,000 (AdamW 1.0x reference); RGRID as entry 31;
   R5 seeds 1001-1003. **Optional stages,** each decided once when its stage is entered and run only if the arm's
   GPU-h so far + its expected cost + the expected cost of the mandatory stages still to come is <= 80: tracker AdamW
   lr_scale 5 / 10 / 20 (60,000, expected 4 GPU-h; joins T23's rule), T4 length 120,000 (6), Refiner Lion lr_scale
   0.05 / 0.1 / 0.2 (120,000, 4; joins R23's rule), R4 length 240,000 (7); rules as entry 31. Mandatory expected costs
   used by the gate: T23 4, T5 4, R1 3, R23 4, RGRID 1, R5 4 GPU-h. The controller makes no submission that would
   take the arm above 80 and stops every ah-* race if it passes 80 (alphahits/ALERT_BUDGET); the arm then stops and
   is reported. Tracker Lion 4x and Refiner AdamW 4x of entry 31 are dropped. **Projected total:** 9.6 used + about
   20 mandatory + about 21 optional = about 51 GPU-h (about 60 if an optional stage changes the choice after a final
   stage's plans exist; the gate keeps it <= 80). **Files:** alphahits/controller.py sha256
   b912851d1a14b8f7da0a877f457d5094b6a829224353acd33fd4505d6105da9a; alphahits/make_plans.py
   bb2b446c6108086b541988a1e17a204731f4d8b0cf5ef7a4f2050472308ca87c; jobs.py, tgrid.py and code-alphahits unchanged.
   Pre-registration hash: alphahits/DEVIATIONS.prereg32.sha256.
33. 2026-11-29 (written 13:50 PST, before any stage-3 result of entries 29 or 30 exists or has been read: the stage-3
   runs ef_a_s1001-1003 are at about 12,000 and of_c_s1001-1003 at about 20,600 of 60,000 updates, only their update
   counts were looked at; no tuning result of this entry exists). Amendment of entries 29 (ef) and 30 (of), Daniel's
   requirement of 2026-11-29 (via the main session): every emulation gets a well-tuned readout, so that an untuned
   clustering step is never what makes an emulation lose. **New stage (CPU, dev128) before the eval1000 readout grid:**
   (i) dev128 dumps of the per-hit head outputs (faithful/tune_dump.py, CPU fp32; the ef dump also stores the parent
   targets' truth parameters from the param sidecars, for diagnostics only); (ii) round 1, the same points for every
   checkpoint of an arm, drawn log-uniformly with numpy default_rng(20261129) (faithful/<arm>/tune/points_r1.json):
   **ef** 4 anchors (plan default: raw parameters, HDBSCAN 5 / 3 / 0, eom, signal cut 0.5, noise dropped; the same
   standardised; with noise to nearest cluster; with leaf selection) + 100 points over signal cut U[0.2, 0.8],
   scaling {raw, per-parameter standardised over the event's selected hits}, fixed (not learned) weights on q/pT,
   eta and z0 log-U[0.25, 4] (phi weight 1, applied to sin and cos), min_cluster_size log-U[2, 16], min_samples
   log-U[1, 10], cluster_selection_epsilon 0 (p 0.3) or log-U[0.001, 0.5], selection method {eom, leaf}, noise
   {drop, nearest clustered hit in the same space}; **of** 2 anchors (plan default DBSCAN 0.6 / 2 / 0; the registered
   condensation-point readout t_beta 0.5, t_d 0.6) + 60 DBSCAN points (eps log-U[0.05, 2], min_samples log-U[1, 8],
   beta floor 0 (p 0.3) or log-U[0.01, 0.7]) + 40 condensation-point points (t_beta log-U[0.05, 0.9], t_d
   log-U[0.1, 2.5]); (iii) round 2 (refine): one-at-a-time steps around the round-1 best (of: around the best of each
   family): signal cut +-0.05 / 0.1, weights and eps x {0.5, 0.7, 1.4, 2} (of eps and t_d also x {0.85, 1.2}), integer
   parameters +-1 / 2, eps or beta floor from 0 to {0.003, 0.01, 0.03, 0.1} / {0.01, 0.05, 0.1, 0.2} (or to 0), each
   binary option flipped; ef also gets six diagnostic points (true signal and / or true parameters, at the default
   and at the round-1 best), reported, never selectable. **Rule:** over rounds 1 and 2, the highest dev128 ACTS tight
   (seed mean over the arm's complete stage-3 runs) among points with very-loose fake <= 1.279% (the cap of jobs.py);
   if no point meets the cap, the highest tight among points whose fake is <= the plan default's fake; ties to the
   lower fake, then grid order. The chosen point is frozen (faithful/<arm>/picks/tune_s3.json) and joins the eval1000
   grid of entries 29 / 30 as the point "tuned"; the eval1000 rule is unchanged except that when no grid point meets
   the cap, "tuned" is used instead of the plan default (the default is still reported). Every number from the frozen
   ACTS evaluator through faithful/score.py; dev128 and eval1000 only, no test1000. **Exploratory run on stage 1:**
   the same procedure on the stage-1 winners (ef_a_s901, of_c_s901, step 20,000; picks/tune_s1.json) to measure how
   much of the gap to le1_egt_a_lr05 and le2_oc_b_lr05 is the readout; reported, not used for any choice. **Inspired
   rows:** no change: le1_egt_a_lr05 uses our decoder with the writer grid, le2_oc_b_lr05's condensation readout had
   the 76-point grid of entry 14(b); hf uses the writer grid of entry 28 (no clustering parameters). **Controllers:**
   ef and of stopped with faithful/<arm>/STOP (documented mechanism) and restarted on the edited controller.py, which
   runs this stage (tune_readout.step: CPU dumps, round 1, scoring, refine, round 2, pick; sbatch -A <account> debug,
   else regular) after the stage-3 runs are final and before the eval1000 head dumps; hf not touched. **Files**
   (sha256): faithful/tune_readout.py 22265eda187ac1e60485fd0058a4785cc8ebe8837789e0bf79e99211c39ef4af;
   tune_families.py 214d713f99421c95489165f94ff9728fb8caa80f85c7522b4ea1a29d3a4d67d9; tune_dump.py
   7eb076722be72348a0911d663ed0a246e6f16a3dda727668a2b8242a0bf8be3e; tune_dump_cpu.sh
   60abe5f502337efb41b49e793d8e9cb003306a3c97fd6783e398ed20cdeac98d; tune_cpu.sh
   ef2d5a8fd7e8b28a7e16ca8fc3d6816c137e628ca65b66c9f5916e4a43bbcd3f; controller.py
   ecc7cad79f31bc4c327165df13bba5f8f64255ed89e5e8d7d4a1b6b6fc8feac1 (was df37730d...); jobs.py
   a019067e25574f0e159db3ea5d62154a45f9718fb9d3d1edc8adfd6243f3a1e0 (was 242793fa...); readout_df.py
   857378065e37c267e4035ea3de9ee96d16d63e5f16827b1b9ad9f2aefd376d8e (was d820d5fd...; family regress_hdb2 added);
   ef/tune/points_r1.json fa4e6eb1222f383268a04edd5f4793f1d741b592663cb70cb97d533425695e94; of/tune/points_r1.json
   4e2d0ec69be114495d5eb3d740b3ed5eaebd0dda5d2eac06282685cc68cb8a76 (backups *.bak-20261129-entry33). **Cost:** CPU
   only, about 3 x 120 dev128 endpoints per arm (about 1-2 node-h of scoring per arm); no GPU. Pre-registration hash:
   faithful/<arm>/DEVIATIONS.prereg33.sha256.
   **Addendum 33a** (written 14:01 PST, no tuning endpoint scored or read yet, no stage-3 result read). sklearn
   1.8.0's HDBSCAN raises TypeError for cluster_selection_epsilon > 0 under numpy 2 (_tree.pyx traverse_upwards
   converts a 1-element array to a scalar); it raised on 30 of the 104 round-1 ef points and would also have stopped
   the entry-29 eval1000 grid points with epsilon 0.05. Fix (no change of the algorithm): tune_families.hdbscan_labels
   reproduces sklearn's cluster selection (_get_clusters, epsilon_search) in Python with that conversion fixed, on
   sklearn's own single-linkage tree, _condense_tree and _do_labelling; epsilon 0 uses sklearn's labels.
   faithful/test_tune_families.py on 8 dev128 events of ef_a_s901: port == sklearn on 32 / 32 epsilon-0 cases and
   on 43 / 43 epsilon > 0 cases where sklearn runs (it raised on 53); the plan default point == litemu_blocks.
   regress_assignment on 8 / 8 events. readout_df.py sends entry-29 grid points with epsilon > 0 through the same
   function. Diagnostics only: faithful/regress_diag.py (per-parameter residuals vs truth, dev128). Files (sha256):
   tune_families.py 7d11dc389ee24ddeea43d392e3f103ae68b91124b5bcbbba7f7994db9396eab6; readout_df.py
   aa41ba344c7912630d41db668b8f1783a2ec02958752ceeb669e30062b27ef82; test_tune_families.py
   351887842e4e1700680aab5de256916d16caeef7592b6ce10303b187e5ae0af9; regress_diag.py
   a3b1f6834d0d0de4e143609db0a6e766bb78d7ee0e473b365a85cbf17a30185f; tune_score_alloc.sh (scoring inside a CPU
   allocation, same environment as score_cpu.sh) 5a8b2b539044f80409c0d03a109278960d9427e5a0862cd8178901b2a99988fc.
   Hash: faithful/<arm>/DEVIATIONS.prereg33a.sha256.
   **Addendum 33b** (written 14:12 PST; exploratory stage-1 round 1 scored and read, no stage-3 result read). A point
   that writes no track has an undefined fake rate; tune_readout.py counted it as 0% and so within the cap (of_c_s901
   r1_db010, 0 tracks, was taken as the round-1 best). Corrected: such a point is never eligible (fake undefined, as
   litemu2/pick.py summary returns None). The of stage-1 round 2 was regenerated around the corrected best (the voided
   file kept as of/tune/points_r2_s1.json.void-33b, its predictions deleted, none scored). tune_readout.py sha256
   372f0b5b03d8c4aca77fe8ed9002e6944920b0f94670ed3c01594bc357e86729. Hash: faithful/<arm>/DEVIATIONS.prereg33b.sha256.
   **Addendum 33c** (written 14:30 PST; no stage-3 result read). The controllers run on /usr/bin/python3.11, which has
   no numpy: tune_readout.py imports numpy only inside points_r1 and readout (no change of any rule or point;
   points_r1.json hashes unchanged). Dry run of tune_readout.step under python3.11 with a stub submitter: it asks for
   the stage-3 dev128 dumps (faithful-tdump-ef, step-060000.ckpt, ef_a_s1001-1003) and returns. tune_readout.py sha256
   38fcaf111f030ee08ea930f5c195a5d68e8125146344871e564dc3a18e6b1689. Hash: faithful/<arm>/DEVIATIONS.prereg33c.sha256.
34. 2026-11-30 (written 05:12 PST; no result of the 120k tracker seeds aht_e_lion1_120k_s1001-1003 exists or has been
   read: they were stopped at updates 60,000-61,400 of 120,000, never scored; no Refiner run exists). Amendment of
   entries 27, 31 and 32 (AlphaHits-faithful arm), Daniel's decision of 2026-11-30 (via the main session): kill the
   120k schedule entirely; every emulation uses 60,000 tracker updates; 120k is not reported anywhere, the appendix
   included. **Changes:** (i) the tracker length stage (T4) is dropped: its run aht_e_lion1_120k_s901 and its pick
   (picks/t4.json, report_T4.json, moved to alphahits/excluded_120k/) are excluded from every pick and report; (ii)
   the final tracker seeds are aht_e_lion1_60k_s1001, s1002, s1003: setting e (18 encoder layers), Lion lr_scale 1.0,
   60,000 updates (the T23 choice, aht_e_lion1_60k_s901), readout signal cut 0.5 with the preconditioner (TGRID
   choice); (iii) the 120k seeds aht_e_lion1_120k_s1001-1003 were stopped (race ah-t5-g1 stopped, Slurm 62281538
   cancelled, ledger a37c82fe6b settled at 4.70 GPU-h) and are excluded; nothing is deleted; (iv) the optional
   Refiner length stage (R4, 240k) is dropped as well; the Refiner keeps the refiner arm's registered 120,000 updates
   (12 epochs, entry 24; AlphaHits' schedule), which is the Refiner's own budget, not the tracker schedule. Every
   other rule of entries 31 and 32 stays (R1 settings a-d at 40k, R23 AdamW 0.5 / 1 / 2 and the optional Lion screen
   by the 80 GPU-h gate, RGRID, R5 seeds 1001-1003 on the 60k trackers of the same seeds). **Budget:** the 80 GPU-h
   cap stays; the GPU-h already spent count, including the 120k runs (arm at 33.8 GPU-h at writing). Projected:
   T5 about 5, R1 about 4, R23 about 9 (with the Lion screen), RGRID 1, R5 about 5: about 57 GPU-h in total.
   **Files:** alphahits/controller_state.json (step T5, picks t4 = t23, optional T4 and R4 false, the 120k races and
   pick under "excluded_120k"); alphahits/excluded_120k/ (plans_t4.json, plans_t5.json, lanes, t4.json, report_T4.json,
   diag of the 120k s901 run); controller.py: only the race and lanes names of a stage take a tag (T5 races are
   ah-t5b-*, since the stopped race ah-t5-g1 keeps its name), sha256 0461f7964f7c5c4ed5c1b1e2e0cfe30e8e488884e1f7a2718cbb7e15b24c7917.
   Pre-registration hash: alphahits/DEVIATIONS.prereg34.sha256.
35. 2026-11-30 (written 05:55 PST; no T5 or Refiner result exists or has been read: the 60k tracker seeds
   aht_e_lion1_60k_s1001-1003 are at about 5,000 of 60,000 updates on shared, no Refiner run exists). Amendment of
   entry 34 (AlphaHits-faithful arm), Daniel's standing rule of 2026-11-30 (via the main session): work that fills
   >= 2 GPUs runs on a gpu_interactive node. **Change (scheduling only; no rule, plan, seed or readout changes):**
   the Refiner stages R1 (4 runs, 40k) and R23 (AdamW 3 + the optional Lion 3, 120k) each run as one 4-GPU race on
   the interactive QOS (-q interactive -C gpu, 240-minute windows chained by the race tooling with
   --allow-interactive, PILOT_GPU_ACCOUNT <gpu account>, ledger; runs round-robin over GPUs 0-3, at most 2 per GPU; no
   shared copy). The T5 tracker seeds keep their running 1-GPU shared race (ah-t5b-g1, 3 runs on one GPU: 1-GPU work).
   RGRID and R5 (one GPU each) stay on shared + shared_interactive, as does the later test1000 readout. Order: R1
   starts now on the frozen T23 tracker aht_e_lion1_60k_s901 with the TGRID readout, while T5 trains; R5 waits until
   T5 is done, scored and diagnosed. Node GPU-h count x4 (gpus x elapsed in the ledger) in the 80 GPU-h cap.
   **Projected:** 34.6 used + T5 5 + R1 about 7 (node) + R23 about 20 (node) + RGRID 1 + R5 about 5 + test1000
   inference about 1: about 74 GPU-h; the gate and the budget watch keep it <= 80 (the optional Lion screen is
   decided by the gate when R23 is entered). **File:** alphahits/controller.py sha256
   7473f4ef0f5e13081ec359b81b77f8c6e5dc1b9da3c2e0394c86b16ea1427a29 (train_node; R5 waits for T5); state: step R1,
   picks.trackers = aht_e_lion1_60k_s{901,1001,1002,1003} with the TGRID readout. Pre-registration hash:
   alphahits/DEVIATIONS.prereg35.sha256.
36. 2026-11-30 (written 09:30 PST; the R1 pick is read (setting d, dev128 tight 63.33; picks/r1.json), no R23, R5 or
   T5 result exists or has been read; the R23 node race had run about 5 minutes, about 700 updates, nothing scored).
   Amendment of entries 32 and 35 (AlphaHits-faithful arm), to stay inside the 80 GPU-h cap. Measured cost: R1 on the
   node took 2.2 h per run alone on a GPU (0.14-0.15 s per update with the 18-layer frozen tracker) and charged about
   12 GPU-h (x4 node), so R23 on a node (6 runs, 120,000 updates, 2 per GPU) would cost about 30 GPU-h and R5 about 8:
   arm about 87 GPU-h. **Changes:** (i) the optional Refiner Lion screen (lr_scale 0.05 / 0.1 / 0.2) is re-decided
   with the measured costs (entry 32 gate, now R23 8, R5 8, Lion screen 8 GPU-h) and dropped: six R23 runs fill two
   GPUs, which entry 35 puts on a node (about 30 GPU-h), and that takes the arm above 80; its three runs (ahr_d_lion0{05,1,2}_120k_s901) stopped after about 700 updates, marked
   EXCLUDED, not in any pick or report; (ii) R23 = AdamW lr_scale 0.5 / 1 / 2 only (rule of entry 31 with AdamW 1.0x as
   the reference), packed 3 runs on one GPU on shared + shared_interactive (1-GPU work, so the >= 2-GPU node rule of
   entry 35 does not apply); the three runs resume from their node checkpoints (infrastructure-interruption rule of
   PROTOCOL 2.6; same plans). Race ah-r23-n1 stopped, Slurm 62308750 cancelled, ledger 6ca07088a6 settled at
   0.18 GPU-h. **Projected:** 47.1 used + T5 rest about 1 + R23 about 8 + RGRID 1 + R5 about 8 + test1000 about 1:
   about 66 GPU-h. **File:** alphahits/controller.py sha256
   9c1dbcc269a0abc9b96c0308c6108e0797f419d9583a67ecd37e0df7674049e8 (NODE_STAGES = R1 only; measured gate costs).
   Pre-registration hash: alphahits/DEVIATIONS.prereg36.sha256.
37. 2026-12-01 (written 02:58 PST, before any production run or result of this entry exists; only the 200-update smokes,
   the GPU bench and the pair-count check ran). Two-hop arm, a post-registration exploratory arm added at Daniel's
   request of 2026-12-01 (layout and 4 seeds: Daniel's choice of 2026-12-01, about 45 GPU-h approved): the EdgeGeo
   encoder attends over A + A^2 of the same module-map graph instead of A.
   **Arm** twohop (`ab_twohop_eg_s<seed>`): the EdgeGeo default with its one-hop edge list (A = symmetrised module-map
   graph with self loops, attention_edges) replaced by every pair reachable in at most two hops
   (graph_attention.khop_edges(graph, hits, 2), boolean sparse product, once per event on the GPU, 1.4 ms per event).
   EdgeGeo reads the graph only through this edge list (no hit filter at PU0; graph_edge_target is computed but
   unused), so the 5-D relative edge geometry, edge MLP, edge bias and edge values run on the two-hop pairs, as the box
   arm (entry 22) does on box pairs; same parameter set and initial weights. Plan = the default plan of the same seed
   plus blocks.edge_set {"pattern": "twohop"}, nothing else (60k updates, 0.5x recipe, data, no hit filter).
   At PU0 (32 dev128 events, twohop/unit_check_gpu.json) A + A^2 has 3.1x the non-self pairs of A (mean degree 1.64 ->
   5.06) and holds 40.5% of the true same-particle ordered hit pairs vs 21.8% for A.
   **Code:** frozen tree code-twohop = code-box plus encoder_blocks.py pattern "twohop" and test_edge_set_twohop.py
   (code-twohop/TWOHOP.patch sha256 2c307629db1035b12d7168fa6034b3843ad79ac76517b9b761d7240a64b17c7c;
   encoder_blocks.py sha256 3adb4e87cba718cdff8fc04875824cf5d31d474bd4097820e0ef3a104303107d). Edge-set tests (twohop
   + box, incl. the entry-22 "graph" bitwise equivalence with the default) 12 passed, ruff clean.
   **Seeds:** 1001-1004 (4 runs), fixed by Daniel's decision before any result; no power rule, no seed added after any
   result. Reference: EdgeGeo default s1001-s1004 (existing, not rerun).
   **Analysis:** exploratory, outside the registered families: twohop - default (same seeds) with the unchanged
   analyze.py paired estimator (PROTOCOL 4.2, Boot seed 20261116) on tight, and the PROTOCOL 4.5 secondaries (dm,
   tight_gt10, fake_vl, dup_vl), on dev128 and eval1000; intervals reported, labels as entry 9, marked exploratory.
   **Readout:** registered legacy exclusive writer (object 0.3, mask 0.5); lanes end-of-run inference at step-060000 on
   dev128 and eval1000 only, scored by results-final/scripts/score_final.py unchanged except its output directory
   ($SCRATCH/ablation-twohop), CPU -A <account>; reference endpoints via analyze_final.endpoint_dir.
   No test1000 inference or scoring without Daniel's explicit OK.
   **Health:** PROTOCOL 2.6 and entry 3 (blow-up -> HOLD, not continued). Smokes (200 updates, seed 1001; Slurm
   62352302, debug, 0.20 GPU-h) are not data: same step time as the default (0.44 vs 0.46 s), peak memory 1,463 vs
   1,421 MiB.
   **Jobs:** twohop/lanes_n1.txt, one run per GPU on one gpu_interactive node (-q interactive -C gpu, 240-minute
   windows chained by the race tooling with --allow-interactive, no other queue), PILOT_GPU_ACCOUNT <gpu account>, ledger;
   W&B group ablation-appendix. Pre-registration hash: twohop/DEVIATIONS.prereg37.sha256.
38. 2026-12-01 (written 03:39 PST; no test1000 output of any row below exists; the eval1000 analysis of the frozen
   rows is done, alphahits/results_eval1000.json). Freeze and the single test1000 readout of the AlphaHits-faithful
   arm, Daniel's explicit OK of 2026-11-30 (via the main session; recorded in alphahits/TEST1000_UNBLINDED and
   refiner/TEST1000_UNBLINDED: "Daniel, chat 2026-11-30: run those pipelines on the proper test events"), with paired
   comparisons against the token row, the refiner arm's row and the EdgeGeo default; nothing is chosen on test1000.
   **Frozen rows** (alphahits/FREEZE.json, sha256 106e13084781e0d5ac2897ff3c51ccd1ffdcdfbc5406e7db321321f5f02b6435,
   in alphahits/FREEZE.sha256; checkpoint, plan, code, script and pick hashes inside): aht = aht_e_lion1_60k_s1001-1003
   (setting e, Lion 1.0x, 60k; readout signal 0.5 + preconditioner, tgrid point t0.5_pre); ahr =
   ahr_d_adamw05_120k_s1001-1003 (Refiner setting d, AdamW 0.5x, 120k, on the aht tracker of the same seed; readout
   e0.1_m0.5_exist_x_hits); tok = le2_tok_b_lr1_s1001-1003 at litemu3/FREEZE.json's test1000 endpoint (already read
   on test1000 under entry 18, not re-inferred); ref = ref_c_lr2_s1001-1003 at its registered stage-3 readout
   (e0.1_m0.5_exist_x_hits, refiner/picks/grid.json); this entry is also the refiner arm's freeze (entry 24 asked for a
   further entry before its test1000 readout); eg_default = ab_default_eg_s1001-1003 at litemu3/FREEZE.json's
   endpoint (already read). **Inference** (one 1-GPU race on shared + shared_interactive, alphahits/t1k_work.sh, list
   alphahits/t1k/list.txt): aht dumps on test1000 with dump_ah.py --device cuda (GPU bf16, as the lanes' end-of-run
   inference) then tgrid.py at t0.5_pre only (CPU); ahr with alphahits/refiner_grid.py at the frozen point only; ref
   with refiner/refiner_grid.py (code-refiner) at its point only. **Scoring:** alphahits/score_ah.py (the frozen ACTS
   orchestration), CPU -A <account>. **Analysis:** alphahits/analyze_ah.py rows.json test1000 (PROTOCOL 4.2 estimator,
   n = 3, unadjusted 95%; descriptive): ahr - ref, ahr - tok, ahr - eg_default, aht - tok, aht - eg_default, ahr - aht.
   **Post hoc, descriptive only:** the frozen ahr Refiners lose very-loose efficiency at existence 0.1 (eval1000 VL
   66.6 vs the tracker's 95.4) and every pre-registered grid point at existence >= 0.2 falls to about 13% tight, so
   the same GPU job also writes eval1000 readouts at existence 0.02 and 0.05 (mask 0.5, rank exist and exist_x_hits;
   alphahits/t1k/posthoc_points.json); reported as a diagnostic of the existence calibration, never selectable, never
   read on test1000. **Cost:** about 1-1.5 GPU-h (arm at 65.2 of 80 GPU-h). Pre-registration hash:
   alphahits/DEVIATIONS.prereg38.sha256.
39. 2026-12-01 (written 09:06 PST; no number of the grid below exists or has been read; the only existence < 0.1
   numbers read are entry 38's post-hoc eval1000 diagnostics on the stage-3 seeds s1001-1003). Refiner readout floor
   fix for the AlphaHits-faithful tracker + Refiner row (ahr), Daniel's approval of 2026-12-01 on reading the entry-38
   results (via the main session). **Why:** the Refiner readout grid (entry 25: existence {0.1, 0.2, 0.3, 0.5}, taken
   over unchanged by entries 31-36) has its floor at 0.1. The frozen ahr Refiners give most true tracks an existence
   probability just below 0.1 (very-loose efficiency 66.7% at 0.1 against 95.5% for their own tracker; every grid
   point at existence >= 0.2 is near 13% tight), so the registered row (test1000 tight 47.46) measures the grid floor,
   not the Refiner. **Change:** the grid of the stage-2 choice ahr_d_adamw05_120k_s901 (step 120,000) is extended to
   existence {0.02, 0.05, 0.1, 0.2, 0.3, 0.5} x mask {0.3, 0.5, 0.7} x rank {exist, exist_x_hits} (36 points,
   alphahits/grid36.json); everything else of the rule is unchanged (jobs.py grid36 = the grid rule of entry 25: highest
   eval1000 tight with very-loose fake <= 1.28%; ties (0.01 pt) to the point nearest (0.1, 0.5, exist) in grid steps,
   then the larger existence and mask; if no point meets the cap, (0.1, 0.5, exist)). Selection on eval1000 only. CPU
   only (account <account>): all 36 points are written in one CPU fp32 pass (alphahits/refiner_grid.py with
   REFINER_GRID_DEVICE=cpu, REFINER_GRID_DIR=grid36cpu), so the selection compares points at one precision; the
   entry-38 GPU bf16 grid stays as it was. The selected point is frozen (alphahits/FREEZE39.json + .sha256); the three
   stage-3 Refiners ahr_d_adamw05_120k_s1001-1003 are then read at that point on eval1000 and on test1000 (CPU fp32,
   same script). **test1000 is read twice for this row:** the first read (entry 38, test1000 tight 47.46, existence
   0.1, mask 0.5, rank exist_x_hits) used the original grid; the second read is at the point selected here; both
   are reported, the first is not withdrawn, and the two are labelled "registered grid (entry 38)" and "extended
   existence grid (entry 39)". No other row changes and none is re-read: the old Refiner row (ref_c_lr2), the token
   row, the AlphaHits tracker row and the EdgeGeo default keep their entry-38 test1000 endpoints. **Analysis:** the
   entry-38 paired table (analyze_ah.py, PROTOCOL 4.2, n = 3, unadjusted 95%) with the new row ahr39 added (ahr39 -
   ref, - tok, - eg_default, - aht, - ahr), on eval1000 and test1000 (alphahits/rows39.json). **Files:** jobs.py sha256
   769ac81bc22ade8a380e8df58e6cc16d3fc315d1a5b63bff0bf374eab84c6f92 (grid36, c36. endpoints); refiner_grid.py
   fb96d5e0e59357dc36a576bb213673a371cc3f60d1b0bf619ecfac6c926da7f6 (REFINER_GRID_DIR); grid36.json
   c206b4dee8530ccc8430dd388b507b310ae4ee5e818c9c8cd0d43c8b76135071. **Cost:** CPU only, no GPU-h. Pre-registration
   hash: alphahits/DEVIATIONS.prereg39.sha256.
40. 2026-12-01 (written 09:20 PST; the twohop runs of entry 37 are at about 34,000 of 60,000 updates; only in-loop
   validation has been read, no end-of-run inference or ACTS readout of dev128 / eval1000 exists). Amendment of entry 37
   (two-hop arm). Daniel's early-stop rule of 2026-12-01 (via the main session): at 15,000 updates compare twohop with
   the EdgeGeo default (same seeds) on validation final-layer loss and in-loop tight; stop if within the default's seed
   spread on both, continue if clearly ahead. Read at 09:00 (the runs had passed 15k at about 05:00):
   in-loop proto tight (technical, 128 dev events) at 15k twohop 76.27 [75.30, 77.25] vs default 75.78 [75.00, 77.80]
   (inside the spread); val128 final-layer loss at 15k twohop 0.2705 [0.2604, 0.2792] vs default 0.2833
   [0.2773, 0.2876] (lower on all 4 seeds, outside the spread); neither branch of the rule applied
   (twohop/matched.json, twohop/matched.py). **Decision (Daniel, 2026-12-01):** run all four seeds to 60k as planned; no
   change to plans, seeds or readout. **Cost:** measured about 0.6 s per update with validation, so the arm is about
   55 GPU-h (node x4), above the 45 of entry 37; approved by Daniel. No test1000.
41. 2026-12-01 (written 11:00 PST, before any production run or result of this entry exists; only the CPU tests, the
   GPU bench and the 200-update smokes ran). Decoder-only arm, a post-registration exploratory arm added at Daniel's
   request of 2026-12-01 (approved 2026-12-01; 4 seeds, about 50 GPU-h): queries and hits exchange information in every
   layer from the first, while hit-hit attention keeps the module-map graph.
   **Arm** deconly (`ab_deconly_eg_s<seed>`): the EdgeGeo encoder (12 layers) followed by the MaskFormer decoder
   (8 layers) is replaced by one interleaved stack of L = 10 layers. Layer i runs (1) EdgeGeo encoder layer i unchanged
   (one-hop module-map edge list, 5-D relative edge geometry, edge MLP, edge bias, edge values, edge state reset per
   layer), then (2) at layers 2-9 the unchanged object and mask heads predict from the current queries and hits
   (auxiliary outputs layer_0 .. layer_7, matched and weighted as decoder-layer outputs), then (3) MaskFormer decoder
   layer i unchanged (query->hit cross-attention, query self-attention, query dense, hit->query cross-attention, hit
   dense). Cross-attention is unmasked in layers 0-4 (both directions) and masked in layers 5-9 by the predictions of
   (2) in the same layer, built as MaskFormerDecoder builds them (mask threshold, detached, empty rows attend
   everywhere). Layers 0-1 have no auxiliary loss (the default has none before its decoder either); unlike the
   default's layer_0, the first auxiliary layer also has the object loss (its queries have already been updated).
   Final outputs, loss, matching, heads and readout as the default. Initialisation: build_model with 10 encoder and 10
   decoder layers under the plan seed (fresh init; not mapped from the default's tensors).
   **Size choice:** the stack has 20 blocks like the default (10 hit-hit + 10 decoder vs 12 + 8). GPU bench
   (deconly/gpu_bench.json, A100 80 GB, train step without optimizer, median of 20 dev128 events; peak allocated
   median / max incl. the 6 largest training events): default 21.36M parameters, 0.376 s, 0.41 / 0.67 GB; L = 10
   (M = 5, A = 8) 23.14M (+8%), 0.372 s, 0.42 / 0.68 GB; L = 12 27.67M (+30%), 0.417 s; L = 16 36.73M (+72%), 0.487 s;
   L = 20 45.79M (+114%), 0.57-0.61 s. L = 10 is the closest match in parameters, step time and memory; L = 20 would
   double the parameters and cost about 1.6x.
   **Plan** = the default plan of the same seed plus encoder_layers 10, decoder_layers 10 and blocks.interleaved
   {"unmasked_layers": 5, "aux_layers": 8}, nothing else (60k updates, 0.5x recipe, data, no hit filter).
   **Code:** frozen tree code-deconly = code-twohop plus interleaved.py, the encoder_blocks.py key "interleaved" and
   test_interleaved_deconly.py (code-deconly/DECONLY.patch sha256
   c69e2bf8cac859e21abdade960a79875b2462aa09cc7a4737127ce5460cc4c4d; interleaved.py sha256
   af30d5e71e2deab1565108553629c3e9656f6671d1f8e526bf6f4d75f9b0604d; encoder_blocks.py sha256
   5b4d7b08e1ef97b6de5388146b81ee8bccc42b54b7ad558ba231caf439135849). Plans without the key are bitwise unchanged.
   Tests (forward equal to a hand-written interleaved stack for four (M, A) schedules, masking schedule, a hit in
   another graph component reaches a hit's layer-1 input only in the arm, gradients, disabled block = equal-depth
   default, state-dict round trip, validation) plus the encoder-block, twohop/box, graph-free and building-block suites:
   48 passed, ruff clean.
   **Seeds:** 1001-1004 (4 runs), fixed before any result; no seed added after any result. Reference: EdgeGeo default
   s1001-s1004 (existing, not rerun); dynamic kNN s1001-s1004 shown for reference only.
   **Analysis:** exploratory, outside the registered families: deconly - default (same seeds) with the unchanged
   analyze.py paired estimator (PROTOCOL 4.2, Boot seed 20261116) on tight, and the PROTOCOL 4.5 secondaries (dm,
   tight_gt10, fake_vl, dup_vl), on dev128 and eval1000; intervals reported, labels as entry 9, marked exploratory.
   **Readout:** registered legacy exclusive writer (object 0.3, mask 0.5); lanes end-of-run inference at step-060000 on
   dev128 and eval1000 only, scored by results-final/scripts/score_final.py unchanged except its output directory
   ($SCRATCH/ablation-deconly), CPU -A <account>; reference endpoints via analyze_final.endpoint_dir.
   No test1000 inference or scoring without Daniel's explicit OK.
   **Health:** PROTOCOL 2.6 and entry 3 (blow-up -> HOLD, not continued). Smokes (200 updates, seed 1001, L = 10 / 16 /
   20; Slurm 62371490, shared_interactive, 1 GPU) are not data: L = 10 loss 640 -> 20.7 at 200 (default smoke 20.5),
   no non-finite or skipped update, peak memory used 1,423 vs 1,421 MiB (default smoke).
   **Jobs:** deconly/lanes_n1.txt, one run per GPU on one gpu_interactive node (-q interactive -C gpu, 240-minute
   windows chained by the race tooling with --allow-interactive, no other queue), launched when a gpu_interactive slot
   frees (both were busy at writing: the LRV PU200 chain and the twohop node); PILOT_GPU_ACCOUNT <gpu account>, ledger; W&B
   group ablation-appendix. Pre-registration hash: deconly/DEVIATIONS.prereg41.sha256.
42. 2026-12-02 (written 00:49 PST; no GPU number of the point below exists). Precision check of entry 39, Daniel's
   approval of 2026-12-02 (via the main session). The entry-39 frozen point of the AlphaHits tracker + Refiner row
   (existence 0.02, mask 0.5, rank exist_x_hits; alphahits/FREEZE39.json, t1k/point39.json) is read on eval1000 ONLY
   with GPU bf16 inference (alphahits/refiner_grid.py on cuda, as the other rows were read; REFINER_GRID_DIR
   grid39gpu), seeds 1001-1003, and compared with entry 39's CPU fp32 eval1000 numbers (tight, very loose, fake VL),
   per seed and as the paired mean difference (PROTOCOL 4.2 estimator, n = 3). Descriptive: nothing is chosen, the
   frozen point and the entry-39 test1000 read stay; test1000 is not read. One 1-GPU race on shared_interactive
   (+ shared), PILOT_GPU_ACCOUNT <gpu account>, ledger, about 1 GPU-h (alphahits/prec42_work.sh sha256
   c56f05264a8ae0226147f5edd5013cb2603baba634eb2e3a54859023d37aa985; jobs.py sha256
   cbc911962758d562ec98344d15b4dec57d5b8ef29a767c60cf5ffb5903f07f2c, endpoints "g39."). Hash:
   alphahits/DEVIATIONS.prereg42.sha256.
43. 2026-12-03 (written 12:14 PST, before any production run or result of this entry exists; only the CPU design check
   and one 300-update smoke ran). No-RoPE FlexGeo arm, a post-registration exploratory arm added at Daniel's request
   (approved 2026-12-03): the paper names the FlexGeo tracker (RopeMF) after its rotary encoding, and no PU0 arm has
   removed it.
   **Arm** norope (`ab_norope_fg_s<seed>`): the FlexGeo default (box attention neighbourhood |dphi| < 0.15,
   |deta| < 0.3, 32 eta bands, FlexAttention) with the rotary (phi, eta) rotation of q and k switched off; the box
   neighbourhood, the block mask, the hit sorting and padding, the input embedding (which keeps the hit coordinates as
   features), the decoder and the recipe are unchanged. The rotation has no parameters and draws no random numbers.
   **Plan** = ab_default_flex_fg_s<seed> with repair.geometric_flex.rotary false and its name, nothing else (60k
   updates, 0.5x recipe, WSD schedule, data, no hit filter); written by norope/make_plans.py (sha256
   5ab40232ee173fe5197aaa674798cb368a90cf0d0ffe149a6a1a22ce746bdf0d), which asserts that only name and repair differ.
   Plan sha256: s1001 3139fff2e93d7218ddab00bd5b4a830727c11bc9d03371b9f2a82b1d273fe581, s1002
   2f94e8b2e0825947b5c769ba9d580bcbc649e960115989e490eba939685b15e8, s1003
   fc3023f97dd05061383d586ca4a9239eef5e4bc5d17e34df8563d25d04a48cb5, s1004
   98b5c2f6f90477ee8df27ee020a2bfe37c0da7968c2f885e59aaf192e46b7012.
   **Code:** no new code. The switch exists in the frozen tree the FlexGeo default trained on
   (runs/newgraph-retrain/code-5061ca0, GeometricFlexEncoder(rotary=False): rotary = None, q and k unrotated), and the
   lanes pin that tree, so the training-code hash equals the default's (checked on the smoke: all 12 file hashes equal).
   **Design check** (norope/design_check.py sha256 13be25e476e92248c32db1fdf2d41e3c0ed25b8241db0ffcf3ce7aefa2e7faef,
   CPU, code-5061ca0; norope/design_check.json sha256 42e0f2a50f89df44c4c91b033be817bb1c09feef8621c37dffd1bba1a4ecb7d6):
   for s1001-s1004 the default build reproduces the run's recorded initial_parameter_sha256, and the norope build has
   the same parameter names, shapes and bytes (21,024,257 parameters both; parameter difference 0), equal state dicts
   including buffers, the same module tree, and encoder.rotary True vs False. Initial weights and data order are
   therefore those of the paired default run.
   **Seeds:** 1001-1004 (4 runs), fixed by the request before any result; no seed added after any result. Reference:
   FlexGeo default s1001-s1004 (existing, not rerun; trained in wave 1 with 2-3 runs per GPU, the arm runs one per GPU:
   wall time differs, the computation does not). EdgeGeo (GraphMF) default and dynamic kNN s1001-s1004 for reference
   only.
   **Analysis:** exploratory, outside the registered families: norope - FlexGeo default (same seeds) with the unchanged
   analyze.py paired estimator (PROTOCOL 4.2, Boot seed 20261116) on tight, and the PROTOCOL 4.5 secondaries (dm,
   tight_gt10, fake_vl, dup_vl), on dev128 and eval1000; intervals reported, labels as entry 9, marked exploratory.
   **Readout:** registered legacy exclusive writer (object 0.3, mask 0.5), as the reference endpoints; lanes end-of-run
   inference at step-060000 on dev128 and eval1000 only, scored by results-final/scripts/score_final.py unchanged except
   its output directory ($SCRATCH/ablation-norope; norope/score_norope.py), CPU -A <account>; reference
   endpoints via analyze_final.endpoint_dir. No test1000 inference or scoring without Daniel's explicit OK.
   **Health:** PROTOCOL 2.6 and entry 3 (blow-up -> HOLD, not continued). Smoke (300 updates, seed 1001,
   smoke_norope_fg_s1001; Slurm 62530970, shared_interactive, 1 GPU) is not data: same event order as the default (event ids equal), loss
   303 -> 18.97 at 300 (default s1001 288 -> 18.92), no non-finite or skipped update, 0.37-0.40 s per update alone on
   a GPU (the default ran 0.42-0.55 s packed 2-3 per GPU).
   **Jobs:** norope/lanes_n1.txt (sha256 47001dd9927b434cf0b843fb234641fbf19f41a02f92660675e86e8562ef4e8a), one run per
   GPU on one gpu_interactive node (-q interactive -C gpu, 240-minute windows chained by the race tooling with
   --allow-interactive, no other queue), PILOT_GPU_ACCOUNT <gpu account>, ledger; W&B group ablation-appendix. Budget about
   45-50 GPU-h; going past it needs Daniel's OK. Pre-registration hash: norope/DEVIATIONS.prereg43.sha256.
44. 2026-12-13 (written 12:16 PST, after the fact: the runs of this entry were launched at 07:30 PST without an
   entry (alphahits/RLION60_NOTES.md is the launch record); when this is written the learning-rate pick, the readout
   grid, the freeze and the eval1000 and test1000 readouts of this entry all exist and are reported below). Refiner
   stage of the AlphaHits-faithful arm retrained with the shared recipe. Ordered by Daniel on 2026-12-13 ("follow the
   same training recipe as all other emulations"); the six-scale grid, the weight-decay scope and the pick rule were
   set by the analysis session running the study, the pick rule before any seed 1001-1003 or test1000 readout.
   **Why:** the Refiner stage of the row "AlphaHits tracker + Refiner" (ahr / ahr39: ahr_d_adamw05_120k, entries 32,
   36, 38, 39) was the only emulation stage trained off the shared recipe: AdamW, cosine schedule, 120,000 updates.
   Every other emulation stage, the tracker of this arm included (aht_e_lion1_60k), uses Lion, the WSD schedule and
   60,000 updates.
   **Runs:** `ahr_d_lion<tag>_60k_s<seed>`, Refiner setting d on the frozen tracker of the same seed
   (aht_e_lion1_60k_s<seed>/checkpoints/step-060000.ckpt, sha256 checked by the plan script and by the trainer), code
   tree code-alphahits. Plan = ahr_d_adamw05_120k_s<seed> with exactly these keys changed (asserted by
   alphahits/make_plans_rlion60.py): optimizer {kind lion, weight_decay 1.0, decay "matrices"}; schedule_wsd
   (warmup 1,500 updates, constant to 48,000, linear decay to 0 at 60,000); steps 60,000; lr_scale;
   keep_checkpoints_every 4,000; validate_large_every 5,000; name. Model, Refiner block, tracker checkpoint, data,
   spike guard and instrumentation are unchanged. Plan hashes: alphahits/plans_rlion60.json.
   **Two points where the plans are not a literal copy of the shared recipe:** (i) weight-decay scope: the shared
   recipe has weight_decay 1.0 with decay scope "blocks"; that scope selects parameters by name (encoder. /
   decoder.) and every trainable Refiner parameter is named blocks_ref.*, so it would decay nothing. The plans keep
   the shared value 1.0 with scope "matrices", the scope of the AdamW Refiner plans. (ii) learning-rate unit: with
   schedule_wsd the peak is 5e-5 x lr_scale, as for every shared-recipe run (the cosine Refiner plans used 1.5e-4 x
   lr_scale).
   **Learning-rate screen:** six scales on the dev seed 901, lr_scale 0.025 / 0.05 / 0.1 / 0.2 / 0.5 / 1.0 (peak
   1.25e-6 to 5e-5), each to 60,000 updates; the same six scales on seeds 1001-1003 were trained in the same
   allocations (24 runs), so that the seeds of the picked scale exist without a second round. Only seed 901 enters
   the pick; the seed runs at the other five scales are not read.
   **Pick rule:** jobs.py 'lr' rule of entry 31 (seed 901, eval1000 tight, ACTS proto@tight, technical targets;
   qualifying = complete, no HOLD, tight >= 10%, stable by litemu1/pick.py over the second half) at one fixed readout
   for every scale, e0.02_m0.5_exist_x_hits (the point frozen in FREEZE39.json), CPU fp32. No reference scale was
   registered for a Lion Refiner stage, so the reference clause of the rule has no defined reference: the pick is the
   highest qualifying scale (set 2026-12-13 about 11:39 PST, before any seed 1001-1003 readout and before test1000;
   recorded in picks/rlion60_lr.json, rule_note). Result: all six qualify; eval1000 tight 64.16 / 65.89 / 67.75 /
   70.49 / 71.73 / 71.03 for 0.025 / 0.05 / 0.1 / 0.2 / 0.5 / 1.0; pick lr_scale 0.5 (ahr_d_lion05_60k_s901), not
   at an edge of the grid. With lr_scale 1.0 as the reference the rule of entry 31 would keep 1.0 (71.03, no scale
   ahead by >= 1.0 pt); recorded as alternative_with_reference, not used.
   **Readout:** procedure of entry 39 unchanged: the 36-point grid (alphahits/grid36.json) of the picked seed-901 run
   at step 60,000 on eval1000, CPU fp32, grid rule jobs.py grid36 (highest eval1000 tight with very-loose fake <=
   1.28%, ties as entry 25). Selected and frozen point: existence 0.02, mask 0.5, rank exist_x_hits
   (e0.02_m0.5_exist_x_hits, the point of entry 39; alphahits/FREEZE_RLION60.json, sha256
   13c344ab4f69c4dc05d4f4e62c71f0f9a943dbe205526b947645eb55fc1bbd18, in FREEZE_RLION60.sha256). The seeds
   ahr_d_lion05_60k_s1001-1003 were then read at that point on eval1000 and, once, on test1000 (new row ahr_rlion60;
   rows_rlion60.json = rows39.json plus this row; analyze_ah.py unchanged, PROTOCOL 4.2, n = 3, unadjusted 95%:
   ahr_rlion60 - ref, - tok, - eg_default, - aht, - ahr39). The same point is read on dev128 at the 15 saved
   checkpoints 4,000 to 60,000 of the three seed runs (folder curvecpu) for the history figure. Scripts:
   $SCRATCH/scratch/paper-edits-1212/rlion60_readout (rl.py, RUNBOOK.md; hashes in the freeze file).
   **Results** (alphahits/results_rlion60_eval1000.json, results_rlion60_test1000.json; seeds 1001 / 1002 / 1003):
   test1000 tight 72.46 (71.54 / 71.76 / 74.07), fake VL 0.68; ahr_rlion60 - eg_default -19.13 [-21.64, -16.63];
   ahr_rlion60 - ahr39 +0.74 [+0.19, +1.29]. eval1000 tight 72.55 (71.80 / 71.60 / 74.25), fake VL 0.74;
   ahr_rlion60 - eg_default -18.95 [-21.60, -16.31]; ahr_rlion60 - ahr39 +0.83 [+0.34, +1.32].
   **Row in the paper:** ahr_rlion60 replaces ahr39 as the AlphaHits-inspired row; ahr (entry 38) and ahr39 (entry
   39) stay in the study record and are not withdrawn. The tracker row aht and the other rows are unchanged and not
   re-read.
   **Execution:** all GPUs through the ledger, account <gpu account>, W&B on. Window 1: Slurm 63117494, gpu_interactive,
   4 nodes (16 GPUs), ledger 2f34bb9965 (rlion60-w1), started 07:30 PST: the 16 runs at lr_scale 0.025 to 0.2, one
   per GPU (node = seed, GPU = scale); from 07:39 the 8 runs at lr_scale 0.5 and 1.0 as a second run on GPUs 0-1 of
   each node (sidecar step, no new ledger entry). Eight runs of the TrackFormers-inspired Refiner arm (ref_c_lion*,
   to be covered by its own entry) shared GPUs 2-3 from 07:39 to 07:44 and were taken off because the step time of
   the original runs rose above 0.19 s per update. Window 2: Slurm 63123365, gpu_interactive, 4 nodes, ledger
   7a21859fd4 (rlion60w2-w1), reserved 11:06 PST: the runs cut at the end of window 1 resumed from
   checkpoints/last.ckpt (infrastructure-interruption rule of PROTOCOL 2.6, same plans) and finished their last
   updates; the rest of the window trains the ref_c_lion* runs. Health: PROTOCOL 2.6 and entry 3; no run on HOLD.
   **Cost:** window 1 charged 57.35 GPU-h (16 GPUs x 12,904 s); window 2 is still running when this is written and
   is shared with the ref_c_lion* runs, so its charge and the part used by the ahr_d_lion* tails are not settled.
   Readout on CPU (account <account>), no GPU-h. The 80 GPU-h cap of entry 36 was for the AdamW arm (65.2 used); this
   retraining is outside it.
   Hash of the file with this entry: alphahits/DEVIATIONS.entry44.sha256.
   **Addendum 44a** (written 2026-12-13 16:45 PST, after every GPU job of entries 44 and 45 has ended; no number of
   entry 44 is changed). Cost, settled in the ledger: window 2 (Slurm 63123365, ledger 7a21859fd4) charged 55.78
   GPU-h (16 GPUs x 12,551 s). It carried the tails of the eight ahr_d_lion05 / ahr_d_lion1 runs (resumed 11:06:30
   PST, complete within about 10 minutes) and, for the rest of the window, the ref_c_lion* runs of entry 45. With
   window 1 (57.35) the two windows that carried runs of entry 44 charged 113.13 GPU-h, shared with entry 45.

45. 2026-12-13 (written 16:45 PST, after the fact: the runs of this entry were launched from 07:34 PST without an
   entry (alphahits/RLION60_NOTES.md, ARM 2, is the launch record); when this is written the learning-rate pick, the
   readout grid, the freeze and the eval1000 and test1000 readouts of this entry all exist and are reported below).
   Refiner stage of the TrackFormers-inspired arm retrained with the shared recipe. Ordered by Daniel on 2026-12-13
   with entry 44 ("follow the same training recipe as all other emulations"); the six-scale grid, the weight-decay
   scope and the pick rule were set by the analysis session running the study, the pick rule at 13:42 PST, before any
   readout of this arm.
   **Why:** as entry 44. The Refiner stage of the row "TrackFormers-inspired tracker + Refiner" (ref: ref_c_lr2,
   entries 24, 25, 38, 39) was trained with AdamW, a cosine schedule and 120,000 updates; every other emulation
   stage, the tracker of this arm included (le2_tok_b_lr1), uses Lion, the WSD schedule and 60,000 updates.
   **Runs:** `ref_c_lion<tag>_60k_s<seed>`, Refiner setting c on the frozen tracker of the same seed
   (le2_tok_b_lr1_s<seed>/checkpoints/step-060000.ckpt), code tree code-refiner. Plan = ref_c_lr2_s<seed> with the
   keys of entry 44 changed (alphahits/make_plans_rlion60.py ref): optimizer {kind lion, weight_decay 1.0, decay
   "matrices"}; schedule_wsd (warmup 1,500 updates, constant to 48,000, linear decay to 0 at 60,000); steps 60,000;
   lr_scale; keep_checkpoints_every 4,000; validate_large_every 5,000; name. The two points of entry 44 where the
   plans are not a literal copy of the shared recipe (weight-decay scope "matrices"; peak 5e-5 x lr_scale) apply
   here unchanged. Plan hashes: refiner/plans_lion60.json.
   **Learning-rate screen:** six scales on the dev seed 901, lr_scale 0.05 / 0.1 / 0.2 / 0.4 / 0.8 / 1.6 (peak
   2.5e-6 to 8e-5), each to 60,000 updates. The first grid was 0.05 to 0.4; 0.8 and 1.6 were added on seed 901 at
   07:39 PST (the first grid stops below a tenth of the AdamW peak, 3e-5; RLION60_NOTES.md). Seeds
   1001-1003 were trained at 0.05 / 0.1 / 0.2 / 0.4 from the start, and at 0.8 from 12:48 PST, as insurance before
   the pick was known (the seed-901 runs at 0.8 and 1.6 were not complete then, and no readout of this arm
   existed). No seed run at 1.6 exists. Only seed 901 enters the pick; the seed runs at the scales that were not
   picked are not read.
   **Pick rule:** as entry 44: jobs.py 'lr' rule of entry 31 (seed 901, eval1000 tight, ACTS proto@tight, technical
   targets; qualifying = complete, no HOLD, tight >= 10%, stable by litemu1/pick.py over the second half) at the
   fixed readout e0.02_m0.5_exist_x_hits, CPU fp32; no reference scale is registered for a Lion Refiner stage, so
   the pick is the highest qualifying scale (picks/lion60_lr.json, rule_note). Result: all six qualify; eval1000
   tight 60.67 / 65.43 / 69.91 / 76.07 / 77.33 / 77.21 for 0.05 / 0.1 / 0.2 / 0.4 / 0.8 / 1.6; pick lr_scale 0.8
   (ref_c_lion08_60k_s901), not at an edge of the grid.
   **Readout:** procedure of entry 39: the 36-point grid (alphahits/grid36.json) of the picked seed-901 run at step
   60,000 on eval1000, CPU fp32, grid rule jobs.py grid36 (highest eval1000 tight with very-loose fake <= 1.28%).
   Selected and frozen point: existence 0.02, mask 0.5, rank exist_x_hits (e0.02_m0.5_exist_x_hits, also the
   unconstrained best of the grid; refiner/picks/lion60_grid36.json; refiner/FREEZE_LION60.json, sha256
   c82f12cccbad5e550a894733a3bb6dc366076ebfee098e01ebf8da0149a1c14e, in FREEZE_LION60.sha256). This is a change of
   readout against the recorded row ref, which was read at the point of the 24-point grid of entry 25
   (e0.1_m0.5_exist_x_hits on test1000), whose lowest existence floor is 0.1. The seeds ref_c_lion08_60k_s1001-1003
   were then read at the frozen point on eval1000 and, once, on test1000 (new row ref_lion60; refiner/rows_lion60.json;
   analyze_ah.py unchanged, PROTOCOL 4.2, n = 3, unadjusted 95%: ref_lion60 - ref, - tok, - eg_default,
   - ahr_rlion60).
   **Results** (alphahits/results_lion60_eval1000.json, results_lion60_test1000.json; seeds 1001 / 1002 / 1003):
   test1000 tight 77.12 (76.87 / 77.17 / 77.33), fake VL 1.23; ref_lion60 - eg_default -14.47 [-16.07, -12.87];
   ref_lion60 - ref +10.86 [+7.74, +13.97]; ref_lion60 - ahr_rlion60 +4.66 [+1.57, +7.76]. eval1000 tight 77.20
   (76.92 / 77.19 / 77.50), fake VL 1.17; ref_lion60 - eg_default -14.30 [-15.82, -12.78]; ref_lion60 - ref +10.75
   [+7.54, +13.97].
   **Recipe against readout (eval1000 only):** the difference to the recorded row ref is mostly the readout, not
   the recipe. The old runs ref_c_lr2_s1001-1003 (AdamW, 120,000 updates) re-read at the new point
   (row ref_same_readout, refiner/rows_lion60_likeforlike.json, alphahits/results_lion60_likeforlike_eval1000.json)
   give eval1000 tight 78.44, fake VL 1.05: ref_same_readout - ref +11.99 [+10.29, +13.70]; like for like,
   ref_lion60 - ref_same_readout -1.24 [-3.20, +0.72], an interval that includes zero. The old runs were not read
   on test1000 at the new point.
   **Row in the paper:** ref_lion60 replaces ref as the TrackFormers-inspired tracker with the Refiner (one sentence
   of the emulation appendix; no table row, figure point or curve). ref (entries 38, 39) stays in the study record
   and is not withdrawn. The other rows are unchanged and not re-read.
   **Execution:** all GPUs through the ledger, account <gpu account>, W&B on. Seed 901 at 0.05 / 0.1 and at 0.2 / 0.4:
   two gpu_shared_interactive jobs, two runs on one GPU each (Slurm 63117547, ledger 2f1c7c122c; Slurm 63117550,
   ledger 37b288ca1d; started 07:34 PST). Eight runs (seed 901 at 0.8 and 1.6; seeds 1001-1003 at 0.2 and 0.4) ran
   from 07:39 to 07:44 PST on GPUs 2-3 of window 1 of entry 44 (Slurm 63117494) and were taken off (entry 44).
   Window 2 (Slurm 63123365, 4 nodes, from 11:06 PST): those eight runs from their checkpoints, the six seed runs
   at 0.05 and 0.1, and from 12:48 PST the three seed runs at 0.8 as an overlap step on two idle GPUs of one node
   (one run on GPU 0, two on GPU 1). Window 3 (Slurm 63128330, gpu_interactive, 1 node, ledger 4ba481606c
   (lion60w3-w1), reserved 14:37 PST): the three seed runs at 0.8 resumed from checkpoints/last.ckpt
   (infrastructure-interruption rule of PROTOCOL 2.6, same plans), one per GPU; the fourth GPU was for any other
   run of this entry not complete after window 2. Health: PROTOCOL 2.6 and entry 3;
   no run on HOLD.
   **Cost:** the two shared_interactive jobs charged 2.85 and 2.82 GPU-h, window 3 charged 7.09 GPU-h (4 GPUs x
   6,379 s); windows 1 and 2 (57.35 and 55.78 GPU-h) are shared with entry 44. All jobs of entries 44 and 45
   together charged 125.90 GPU-h. Readout on CPU (account <account>), no GPU-h.
   Hash of the file with this entry: refiner/DEVIATIONS.entry45.sha256.

   **Addendum 45a** (written 2026-12-14 04:25 PST; no number of entry 45 is changed). Row in the paper, by an
   author decision of 2026-12-13 (evening): ref_lion60 is shown like the other emulation rows. It is the row
   "TrackFormers-inspired, with Refiner" of the emulation table (after "TrackFormers-inspired"), a point with a 68%
   contour in the summary figure, a row of the emulation forest figure, and a curve of the training-history
   figure. The contour is drawn after that of ahr_rlion60 from the same random stream, so no other contour
   changes. The curve is the 15 saved checkpoints of ref_c_lion08_60k_s1001-1003 (4,000 to 60,000 updates) re-read
   at the frozen point of refiner/FREEZE_LION60.json on the 128 development events of the in-loop series, with the
   tools and the device of the table value, as for ahr_rlion60 (entry 44): seed mean 57.92% at 4,000 updates and
   76.69% at 60,000. This replaces the sentence "no table row, figure point or curve" of entry 45. The comparison,
   the frozen point and the test numbers of entry 45 are unchanged.

   **Addendum 45b** (written 2026-12-14 04:44 PST, after the fact: the readout below ran from 04:14 to 04:41 PST
   without an entry; it covers the readout grids of entries 44 and 45, and no number of either entry is changed).
   Extended existence axis of the readout grid. In the grids of entries 44 and 45 the picked existence cut, 0.02,
   was the lowest value scanned. The grid was extended by 36 points per row: existence cuts 0.01, 0.005, 0.002,
   0.001, 0.0005 and 0 (no cut), at mask cuts 0.3, 0.5 and 0.7 and both ranks (exist, exist_x_hits), min_hits 3
   and keep_fraction 0.5 as before (alphahits/grid36x.json, the union grid of 72 points). As for the first 36
   points: seed-901 pick runs only (ahr_d_lion05_60k_s901, ref_c_lion08_60k_s901), eval1000, CPU fp32, no test
   event read. Rule unchanged (entry 39, jobs.py grid_pick): highest eval1000 tight with very-loose fake rate at
   most 1.28%; ties within 0.01 percentage points go to the point nearest (0.1, 0.5, exist) in grid steps, then
   to the larger existence cut and mask cut.
   **Outcome:** the pick is unchanged for both rows, e0.02_m0.5_exist_x_hits. At mask 0.5 and rank exist_x_hits
   the tight efficiency is the same at every existence cut from 0.02 down to 0, with the same number of matched
   particles: ahr_d_lion05_60k_s901 71.73% (30,249 of 42,170; very-loose fake 0.830% at 0.02 and 0.832% below);
   ref_c_lion08_60k_s901 77.33% (32,608 of 42,170; very-loose fake 1.134% at 0.02, rising to 1.155% at 0). Seven
   points tie at the top in each row and the tie rule gives 0.02, the largest existence cut among them. At 0.05
   the tight efficiency is 71.70% and 77.19%. The picked existence cut and mask cut are now interior points of
   their axes; both ranks of the code are scanned. FREEZE_RLION60.json and FREEZE_LION60.json, the test numbers
   and every asset are unchanged.
   **Files:** alphahits/grid36x.json; alphahits/picks/rlion60_grid36x.json; refiner/picks/lion60_grid36x.json.
   **Execution:** CPU only (account <account>, Slurm 63159974), no GPU-h.
   **Open at the time of writing:** a scan of keep_fraction and min_hits, which are fixed at 0.5 and 3 in both
   grids, is running; its outcome is added below when it is complete.

   **Addendum 45c** (written 2026-12-14 05:09 PST, after the fact: the scan below ran from 04:43 to 05:08 PST; it
   is the open item of addendum 45b and covers both rows; no number of entries 44 and 45 is changed).
   Scan of keep_fraction and min_hits, and a departure from the literal grid rule. At the picked existence cut,
   mask cut and rank (0.02, 0.5, exist_x_hits), keep_fraction 0, 0.3, 0.4, 0.5, 0.6, 0.7 and 1 was scanned
   against min_hits 3, 4, 5 and 7: 27 further points per row (alphahits/grid36xx.json, a union grid of 99 points),
   seed-901 pick runs, eval1000, CPU fp32, no test event read.
   **Outcome:** the surface is flat. Over the 28 points the eval1000 tight efficiency spans 71.71% to 71.76%
   (0.05 points) for ahr_d_lion05_60k_s901 and 77.30% to 77.46% (0.16 points) for ref_c_lion08_60k_s901. The
   literal rule of entry 39 on the union grid gives a different point for each row, at keep_fraction 1.0, the
   bound of the code: for ahr_d_lion05_60k_s901 keep_fraction 1.0 with min_hits 7, tight 71.76% (30,262 of
   42,170), very-loose fake 0.98%, which is +0.03 points or 13 matched particles over the frozen point (71.73%,
   30,249); for ref_c_lion08_60k_s901 keep_fraction 1.0 with min_hits 3, tight 77.39% (32,636 of 42,170),
   very-loose fake 1.05%, which is +0.07 points or 28 matched particles over the frozen point (77.33%, 32,608).
   **Decision, a departure from the literal rule:** the frozen point e0.02_m0.5_exist_x_hits (keep_fraction 0.5,
   min_hits 3) is kept for both rows. There is no new freeze and no second read of test1000. Reason: the two
   gains are differences on one seed of a few hundredths of a point, smaller than the spread over the three seeds
   on test1000 (standard deviation 1.4 and 0.23 points) and smaller than every difference quoted for these rows.
   The numbers of both rows stand (test1000 tight 72.46% and 77.12%). The rule was not applied as written, and
   the points it gives are stated above.
   **Files:** alphahits/grid36xx.json; alphahits/picks/rlion60_grid36xx.json; refiner/picks/lion60_grid36xx.json.
   **Execution:** CPU only (account <account>, Slurm 63161024), no GPU-h.
