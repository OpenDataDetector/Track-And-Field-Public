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
