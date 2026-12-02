# PU0 ablation appendix: pre-registered protocol

Revision 3.1, 2026-11-03, with Daniel's decisions of 2026-11-03 (section 6) and Astra's check of the sample-size rule.
v0 kept as PROTOCOL_v0.md; changes and reasons for revisions 1 to 3.1 in REVIEW_RESPONSE.md. Status: NOT LOCKED. The protocol locks when (1) the recipe slot in
section 1.4 is filled by the spike-fix workstream, (2) the sample-size rule of section 3 has been applied to the
development-seed defaults and Daniel has approved the resulting GPU-h, (3) the code changes listed in section 5.5 exist, (4) every check of
section 5.5 has a stored, passing artifact, and (5) `LOCK.json` holds the hashes listed there. After the lock, every
change goes into the deviations log (section 7) with date and reason, and the appendix reports every deviation.

R = $RUN_ROOT, D = $DATA_ROOT.

## 0. What the appendix claims, and in what form

The appendix answers one kind of question: holding a fixed default MaskFormer track finder fixed, what does one
declared intervention do to PU0 tracking performance at a stated training budget? An intervention is one named change
whose complete effect on inputs, architecture, objective, matching and track writing is recorded in the registry
(section 2). Each answer is a paired difference to the default with an interval, a decision under a stated
multiplicity scope, and the cost of the change.

Each arm has two confirmatory endpoints, because a mean over trainings cannot be tested reliably when rare failed
trainings may not appear in the sample (section 3, simulation C):

- **Endpoint T (tight):** the mean change in tight efficiency over independent trainings on the fixed 10,000-event
  training cohort, evaluated on new events from the same PU0 population, at the stated budget, among seed pairs where
  neither the arm's run nor the default's run failed (failure defined in section 2.6).
- **Endpoint F (failure):** whether the arm fails more often than the default (section 4.2).

What the appendix can claim: "among trainings that do not fail, X changes tight by D [interval]", together with the
failure result for X ("X failed in k of n trainings against k0 for the default; a failure probability above U is
excluded at 95%"). What it cannot claim: the mean change over all trainings including failures, when a failure mode
is rarer than about 1 in n trainings (n is 6 to 14 per hypothesis, section 3); nothing in such a design can rule such a
mode out. The appendix states this
limit in its method section. Neither endpoint is a prediction for one future training run, and neither says anything
about other training cohorts, other pileup levels, or combinations of blocks.

Rounds 1, 2 and 3 of the PU0 screen (R/runs/pu0-round1, pu0-round2, pu0-round3) are the pilot. No pilot run and no
pilot number enters the appendix inference. The pilot shaped the arm list, the variance planning of section 3 and the
failure rules of section 2.6, and the appendix says so.

| pilot problem | where it was found | what this protocol does |
|-|-|-|
| rounds 1, 2, 3 used different recipes and code | LEVEL.md, LOSS_ARMS.md, TRIAGE.md | one locked recipe and one source tree for every run; no pilot run reused (section 5.4) |
| seeds added to arms that looked good | Argon full review, finding 2 | one seed count and one fresh seed list for every arm, fixed before launch |
| the decision rule changed three times | LEDGER_README.md | one rule, written here, df = n - 1, its operating characteristics simulated (section 3) |
| 3 seeds cannot resolve 1.5 to 2 pt | section 3 | n chosen from a stated working variance scenario (between the two pilot rounds) and the largest family |
| bundled or mislabelled interventions | round1-loss review; protocol reviews (Astra 2, Argon 1) | every row lists its complete changes; bundles are labelled; Dice-free matching arms replaced (section 2) |
| buggy or collapsed arms | round1-loss, round1-blocks reviews | disposition table fixed in advance (section 2.6) |
| eval1000 used in selections | section 1.2 | a fresh test1000, read once; eval1000 becomes dev1000 |
| fake rate over associated tracks, or over technical-majority tracks only | Argon full review 3; section 4.5 | one fake definition (Daniel, 2026-11-03), from an all-particle ACTS classification |
| in-loop and offline scores differ by up to 0.7 pt | Astra results review 5, Fable 2 | every reported number from offline inference in deterministic mode |
| outcome-selected follow-up stages | protocol reviews (Astra 6, Argon 4) | no stage selected by results; one budget for every arm |

## 1. The default baseline

### 1.1 Model

The default is **EdgeGeo**: the hepattn MaskFormer at the pinned commit, mode hybrid, the 1-hop new-cut graph mask
and the relational edge encoder (edge_dim 32, relative geometry), dim 256, 12 encoder and 8 decoder layers, 256
queries, the 9 cache inputs (x, y, z, r, s, phi, eta, u = x/r^2, v = y/r^2), the published loss (object BCE 0.1, Dice 2,
normalised focal 50, null-mask focal weight 5, every decoder output supervised, Hungarian matching with lap1015_late on
sparse costs whose terms mirror the loss), no optional block, no extra hit features, no hit filter. This is the
round-1 control plan (R/runs/pu0-round1/plans/control_s42.json) with the recipe replaced by the locked one.

Why EdgeGeo: it is the strongest PU0 model at every budget measured (eval1000 tight, 3-seed means: 86.73 / 90.34 /
91.03 at 30k / 60k / 100k, against FlexGeo 78.62 / 84.98 / 88.57 and vanilla 63.51 / 72.28 / 77.31;
R/runs/pu0-baselines/results/tables.md), it is the model of the paper's PU200 headline, and every pilot block was
built against it.

**FlexGeo gets its own default (D-F)**, used only for the arms that act on window attention (family F7F). D-F is the
pu0-baselines FlexGeo model (window 512 plus geometric_flex: dphi 0.15, deta 0.30, 32 bands, rotary) on the locked
recipe and budget. FlexGeo arms are compared only with D-F. All other blocks are tested on EdgeGeo only; the appendix
states that transfer to FlexGeo is not tested (Daniel, 2026-11-03: no transfer arms).

The default is the plain model, so most arms are additions. The default's own components are ablated in family F0
(section 2.2). Family L tests a two-block composite with leave-one-out contrasts (committed, Daniel 2026-11-03).

### 1.2 Data level and splits

Level: `D/prepared/pu0-newcuts-v1` unfiltered (R/runs/pu0-baselines/LEVEL.md): the hard scatter of new-cut PU200
events with all its descendants and hits, the induced subgraph of the new-cut PU200 graph, no hit filter, Q256. Median
4,359 hits and 62 targets per event on dev128 (LEVEL.md:52). Graph root pinned to D/full_odd_new_cuts/graph_construction.

| split | events | role |
|-|-|-|
| train | 10,000 (newcuts-v1 80k order, train[0:10000]) | training only |
| dev128 | 128 (validation split of the 80k manifest) | in-loop validation, health monitoring only |
| dev1000 | 1,000 (train[10000:11000], formerly "eval1000") | development readout: writer-threshold tuning (section 4.5), optimizer LR choice (section 2.2), any later combination |
| test1000 | 1,000 (train[11000:12000]) | final readout, scored once for all runs after the analysis code is frozen |

test1000 overlap audit (Astra protocol review, finding 12; astra/audit.txt): zero overlap with the current PU0
training set, dev128, eval1000, the historical hard-scatter ladder cohorts and the new-cut paper1000 manifest; all ids
are in the source training list. Before lock the audit is extended to graph construction and tuning inputs,
normalisation statistics (hit features use the first 500 training events), pretrained components (none at PU0) and
diagnostic event lists, with identities compared as (dataset, original event id), and stored with hashes. "Seen" means
used to fit, tune, select or check anything; preparing files is not exposure. The PU200 80k trackers trained on these
events at PU200; no PU0 model is initialised or distilled from them, and the appendix states the reuse chain. The event
list is frozen once by the rule "train[11000:12000] of the newcuts-v1 80k order" and never edited.

eval1000 exposures (why it is demoted):

| past choice | used eval1000 results? |
|-|-|
| filter calibration and the no-filter decision | eval1000 recall and oracle ceilings computed (LEVEL.md:54-72); whether the decision used them is not recorded |
| LR (lr_scale 1) | no: dev128 probes (pu0-round1b/results/probes.md) |
| seeds 45, 46 for denoise, InfoNCE, softmax, D1nocharge, D1shuf | yes |
| round-2 loss and strip arms, round-3 triage ranking | designed after round-1 results on dev128 and eval1000 |
| 60k pilot arms and the combo D1nc + denoise + softmax | chosen after round-1 and round-2 results |
| decision-rule revisions (LEDGER_README.md:38-47) | yes, written after eval1000 readouts |
| deterministic inference | chosen after the noise-floor readout on dev128 and eval1000 (noise_floor.md) |
| this protocol's variance planning and margin rationale | yes (section 3 uses eval1000 deltas) |
| orphan attachment | thresholds tuned on dev128 only, reported on eval1000 (pu0-round3/RESULTS.md:10-14) |

Decided (Daniel, 2026-11-03): test1000 is the final readout; eval1000 is dev1000.

### 1.3 Training budget

Budget curves (3 seeds, decayed branches of one trunk per seed, pre-fix guard; tables.md):

| model | set | 30k | 60k | 100k |
|-|-|-|-|-|
| EdgeGeo | dev128 | 85.95 (sd 1.45) | 89.53 (sd 0.34) | 90.41 (sd 1.81) |
| EdgeGeo | eval1000 | 86.73 (sd 1.17) | 90.34 (sd 0.52) | 91.03 (sd 1.56) |
| FlexGeo | dev128 | 78.05 (sd 1.37) | 84.25 (sd 0.76) | 88.30 (sd 1.09) |
| vanilla 2411 | dev128 | 63.19 (sd 0.67) | 71.54 (sd 0.51) | 76.60 (sd 0.55) |

EdgeGeo gains 3.6 pt from 30k to 60k and 0.7 to 0.9 pt more by 100k; FlexGeo still gains 4.0 pt from 60k to 100k.

**Decided: 60k updates for every arm, no follow-up stage** (Daniel, 2026-11-03). At 60k the default is within about
1 pt of its 100k value, so the effects are measured close to the plateau the paper's PU0 numbers will sit on, and
there is no selection between budgets. D-F is further from its plateau at 60k, which the appendix states for F7F.
Alternative: 30k for every arm, with every claim stated "at 30k" and no persistence stage; optionally a 60k replication
of a subset fixed now, outcome-blind, with fresh seeds and its own family. v0's dev-selected 60k persistence stage is
withdrawn.

Every run is standalone (no trunk and branch). Schedule at budget B: the locked warmup, constant to 0.8 B, linear decay
to 0 at B. Attempted updates, skipped updates and applied optimizer updates are recorded separately; the budget is in
attempted updates.

### 1.4 Recipe (slot: filled by the spike-fix workstream)

> **RECIPE SLOT, NOT YET LOCKED.** The spike-fix workstream fills every field below on dev data only, without any
> appendix run, and writes the plan template and its sha256. Until then no appendix run starts.
>
> | field | locked value |
> |-|-|
> | optimizer, weight decay | ... (pilot: Lion, 1e-5) |
> | peak LR, scaling convention | ... (pilot: 5e-5, lr_scale 1) |
> | warmup, schedule shape | ... (pilot: 1,500; decay over the last 20%) |
> | gradient clip | ... (pilot: 0.1) |
> | spike guard: version and parameters | ... (pilot: fixed guard, max_consecutive 500) |
> | precision, mask-head precision, logit cap | ... (pilot: bf16, none) |
> | pT-weighted mask loss | ... (pilot PU0: none; PU200 80k retrains: on) |
> | loss weights, null weight, solver, writer thresholds | ... (pilot: as section 1.1; object 0.3, mask 0.5) |
> | batch | 1 event per update, world size 1 |
> | DataLoader workers | at most 4 |
> | source tree: trainer commit, hepattn pin, native LAP library, Python and package versions, file sha256s | ... |
> | measured step time, packed and alone | ... |

Health requirements, on the default at the chosen budget, dev data, measured before launch: at most 1% skipped
updates, no guard adoption, and final dev128 tight in a range written into the slot by the spike-fix workstream. If a
requirement fails, the recipe is not locked; there is no discretionary exception. If the recipe changes after the first
appendix run starts, every run restarts.

### 1.5 Inference and evaluation

- The checkpoint at the budget, nothing else. No early stopping, no best-checkpoint selection.
- Offline inference with strict deterministic algorithms (no warn-only mode; any backend exception documented per
  architecture before lock), test1000 and dev1000 mappings, and an output cache keyed by checkpoint, source, data,
  writer and mode hashes (infer_ckpt.py:20-42 needs these changes; section 5.5). Two deterministic repeats of one run of
  every arm must give identical prediction hashes.
- Writer: object 0.3, mask 0.5, exclusive legacy assignment, except arms whose declared change is the decoding.
- Evaluator: one frozen commit (ben-rule-eval 4bd017b plus the all-particle classification of section 4.5), pyacts 48,
  pre-fit (proto) only.

## 2. The arm registry

### 2.1 What an arm is

An arm is the default plus one declared intervention. Its registry row records the complete change to inputs,
architecture, objective, matching cost and writer. A plan checker asserts that the plan differs from the default
template only in the declared key; a separate behaviour check asserts the recorded invariants (for example, "loss and
writer unchanged" for own_attention). A **single** changes one named mechanism. A **bundle** changes several and is
labelled in every table.

Conventions:

1. Loss-term changes apply to the matching cost in the same way, as in the default, whose cost terms mirror the loss
   terms. So no_dice removes Dice from both, and that is one intervention. Declared exceptions, which change the loss
   only and leave the matching cost as the default's: ignore_nontarget, obj_norm, hard_example, ls_weight, pt_weight,
   exclude_secondaries (target removal changes which targets exist, so the cost matrix loses those columns, but no
   cost term changes). Each row's unit test asserts which of loss and cost changed.
2. Initial weights: a canonical default initialisation is built and stored for each seed first. Every arm declares a
   map from its surviving parameters (or tensor slices) to that initialisation and loads them through the map; new
   modules draw from a separate generator seeded from the seed. Equality is checked through the map. dec4 keeps decoder
   layers 0 to 3 of the default; tied_decoder records the source layer of every alias. (A plain rebuild fails: at
   decoder depth 4 vs 8, 93 of 357 shared tensors differ because the relational encoder is built after the decoder;
   astra/init_check.txt.)
3. Auxiliary weights: the auxiliary term is 10% of the total loss including itself, w = L0 / (9 La). Procedure, on
   development seed 901 only (never a confirmation seed):
   a. Train the default with seed 901 to the end of the locked warmup (update W); keep that checkpoint.
   b. For each auxiliary head (infonce, hinge, oc_aux, influencer_aux, bg_head, firsthit_head, hit_params'
      regression): attach the head, initialised from its own generator with seed 901, freeze the backbone, and train
      the head alone for 500 updates on training events 0 to 499 of seed 901's event order, with the locked optimizer
      and the locked peak LR.
   c. Measure L0 (the default's total loss, all supervised outputs) and La (the head's loss at weight 1) on training
      events 500, 501, 502 of that order, fp32, deterministic, evaluation mode; average over the three events.
   d. If La is zero or not finite on any of them, use events 503 onward until three finite, nonzero values exist; if
      none of events 500 to 599 gives three, the arm is dropped before lock and reported as not calibratable.
   One global weight per head, stored in arms/aux_weights.json. hit_seeded uses firsthit_head's weight and its head
   initialisation, so contrast C5 isolates the seeding. This is a reproducible scale heuristic, not a claim of equal
   gradient influence. (The pilot plans used weight 1.0 for bghead, firsthit and hitseed and 0.1 for hitparam:
   r3_*_s42.json, blocks_hitparam_s42.json.)
4. Development seeds 901 to 910 serve every tuning and calibration step (auxiliary weights, optimizer_swap LR, the
   writer-tuning grid's checks, smokes). They never enter the appendix inference. Confirmation seeds are 1001 onward.

### 2.2 Families

**F0. Default components (EdgeGeo).** Question: which of the default's own mechanisms carry its performance?

| arm | complete change |
|-|-|
| no_edge_features | relational encoder without edge features (graph mask kept) |
| no_mask_attention | decoder cross-attention without the mask from the previous layer |
| no_hit_update | decoder without the hit-update (bidirectional) cross-attention |
| null_weight_1 | null-mask focal weight 5 -> 1 in loss and cost |

maskformer_options.py (round-3 code copy, KNOWN set at line 13) covers no_hit_update and null_weight_1 today.
no_edge_features and no_mask_attention must be implemented and pass the checks of section 5.5 before lock; the
protocol does not lock without them (no drop clause). no_edge_features keeps the encoder's tensor shapes and sets the
edge-feature input of the relational encoder to zero; no_mask_attention passes an all-true attention mask to every
decoder cross-attention.

**F1. Hit input features.**

| arm | complete change | pilot |
|-|-|-|
| feat_size | + size0, size1, ncells, log1p (set D2; hit_features.py:11) | cluster_D2 |
| feat_meas_unc | + sd0, sd1, is_2d (first half of D3) | new |
| feat_meas_frame | + measurement directions u, v, n (second half of D3) | new |
| feat_charge | + log1p(10 charge / mm) | new |
| feat_time | + standardised hit time | r3_hittime |
| feat_layer | + learned (volume, layer) embedding | r3_layerembed |

Feature rows carry their provenance (available from the ColliderML cluster tables) separately from their statistical
result; availability in a real detector readout is not claimed.

**F2. Long strips and high pT.**

| arm | complete change | pilot |
|-|-|-|
| ls_encoder | input embedding untied for long-strip hits (copy of the shared net at init; same initial function) | strips_lsenc |
| ls_encoder_side | three untied input nets (off long strips, inner sensor, outer sensor) | strips_lsside |
| ls_spacepoint | + stereo-crossing columns sp_along, sp_count (straight-line crossing; 95.6% correct partners, 16 mm median along-strip error; STRIP_ARMS.md:35-43) | strips_sp |
| ls_weight | missed-hit focal weight 2 on long-strip hits | r3_lsweight |
| pt_weight | pT-weighted mask loss toggled relative to the lock | PU200 recipe |

**F3. Mask loss form.**

| arm | complete change | pilot |
|-|-|-|
| no_dice | Dice removed from loss and cost | loss_focal |
| no_matched_focal | matched-mask focal removed from loss and cost; null focal kept (loss_variants.py:725-731) | loss_dice |
| lovasz | Dice and matched focal replaced by the Lovasz hinge in loss and cost | loss_lovasz |
| final_only | intermediate-layer losses removed | loss_finalonly |
| obj_norm | focal positive-hit mass normalised per target | r3_objnorm |
| hard_example | HEPTv2 positive-miss reweighting (weight 1, max 3) | r3_hardex |
| ce_loss_only | per-hit softmax CE over queries and a noise slot (logit fixed at 0) replaces Dice, focal and null focal, with its exact CE matching cost; forward and writer unchanged | loss_softmaxlossonly |

**F3T. Training targets.** Question: does changing which particles and hits the loss sees help, without changing what
is evaluated?

| arm | complete change | pilot |
|-|-|-|
| exclude_secondaries | particles produced beyond 260 mm removed from training targets; their hits become non-target hits (none of them is a technical target) | r3_exclude without electrons |
| ignore_nontarget | non-target hits neither positive nor negative in the matched mask loss | r3_ignorenontarget |

The pilot's exclusion also removed all electrons, including prompt technical targets that the evaluation counts, and
turned their hits into negatives (hit_meta.py:31, blocks_r3.py:1205-1221). That version is not carried forward. The
hit-meta sidecar gets a separate key for "production radius > 260 mm" and exclude_secondaries reads only that key
(code change listed in section 5.5). Particles beyond 260 mm are not technical targets: the technical selection
requires a prompt origin (tracking_core definitions.py and eval.py selection cuts), so this arm does not train against
the evaluated population. Their hits become non-target hits for every query, as for any non-target particle in the
default.

**F4. Matching and object target.**

| arm | complete change | pilot |
|-|-|-|
| shared_cost | matching cost = the exact change of the default loss (Dice, focal, object BCE, null terms) when a query moves to a target; locked solver | new (pilot loss_shared dropped Dice and used SciPy; loss_variants.py:99-140) |
| sinkhorn | entropic transport on the default's full cost (Dice included), log domain, float64, eps 0.03, tolerance 1e-3, cap 5,000; plan detached, loss = transported default loss | new (pilot sinkhornconv used a Dice-free cost; loss_variants.py:144-150) |
| quality_target | object target = detached matched IoU^0.5, floor 0.1 | blocks_quality |
| ddq | matching-cost penalty (+1e4) on queries whose mask IoU with a higher-scoring query exceeds 0.7; no change at inference | r3_ddq |
| one_to_many | side queries q + MLP(q) (last layer zero-initialised) through the shared mask and object heads, top-2 queries per target, training only | r3_o2m |
| group_detr | 2 query groups, self-attention within group, Hungarian per group, group 1 at inference | r3_groupdetr |

Exact specification of shared_cost and sinkhorn, per decoder output, with Q queries, P targets, U = Q - P, mask
logits x, object logits z, Dice D_qp, focal F_qp, null focal F0_q and BCE(z, t) as in the default:

    real column p:     C_qp = 2 D_qp / P + 50 F_qp / P + 0.1 BCE(z_q, 1) / Q
    dustbin column j:  C_qj = 0.1 BCE(z_q, 0) / Q + 5 F0_q / U          (j = 1..U, identical columns)

The square matrix is Q x Q. For any one-to-one assignment Pi of queries to the P real and U dustbin columns,
<Pi, C> equals the default loss of that output for that assignment. shared_cost: Hungarian (locked solver) on C, loss
= the default loss at that assignment, so the matching minimises the training loss exactly. sinkhorn: entropic plan
Pi_eps on C with unit row and column marginals (log domain, float64, eps 0.03, tolerance 1e-3 on the largest marginal
error, cap 5,000 iterations), Pi detached, loss = <Pi_eps, C> (no entropy term in the loss). Both reduce to the
default loss at a hard assignment. A CPU fixture on small events (Q up to 6, with null queries and P = 0) enumerates
all assignments and checks that shared_cost's assignment minimises the default loss and that <Pi, C> equals the default
loss for every permutation. Sinkhorn logging: iterations, final residual and cap hits per output; capped outputs train
on the capped plan; the arm is labelled "approximate entropic transport" with the fraction of capped output-updates.
No claim of an exact envelope gradient is made.

**F5. Decoder and queries.**

| arm | complete change | pilot |
|-|-|-|
| denoise | training-only denoising queries (hit drop 20%, swap 10%) with one shared learned content vector, isolated attention, a layerwise denoising loss on decoder layers 1 to 8; no loss on the pre-decoder masks | blocks_denoise_nodn0 |
| dec4 | decoder layers 0 to 3 of the default only | r3_dec4 |
| tied_decoder | 2 distinct decoder layers applied 4 times | r3_tieddec |
| own_attention | decoder attention by detached argmax ownership over queries and a noise slot (attend-all fallback for a query owning no hit); loss and writer unchanged | loss_ownattn |
| own_decoding | inference only: ownership decoding on the default checkpoints | new |

The round-1 denoising block also supervised the pre-decoder masks, which are identical for all denoising queries
while their targets differ (round1-blocks review, summary.md:65); that term is dropped.

**F6. Encoder objectives.** All weights by convention 3.

| arm | complete change | pilot |
|-|-|-|
| infonce | InfoNCE on a projection head, HEPTv2 log-sum reduction, tau 0.1 | r3_infonce_paper |
| hinge | pairwise hinge on the same head | r3_hinge |
| oc_aux | object-condensation potential plus beta head | r3_ocaux |
| influencer_aux | influencer loss, CHEP23 form | r3_influencer |
| bg_head | per-hit "belongs to a target" BCE | r3_bghead |
| firsthit_head | per-hit "innermost hit of a target" BCE | r3_firsthit |

**F7E. Encoder attention on EdgeGeo.** isab (32 latents read and written every 4 encoder layers; adds modules and
compute), dyn_knn (union of the graph mask with kNN, k 16, on hidden states every 2 layers).

**F7F. Window attention on FlexGeo (against D-F).** gauss_kernel, geo_bias, mixed_rope, head_windows, gravnet_bias,
stratified, vertex_eta, window_1024 (pilot r3_gausskernel, r3_geobias, r3_mixrope, r3_headwin, r3_gravnet,
r3_stratified, r3_vertexeta; window_1024 new). D-F is not at its plateau at 60k (eval1000 84.98 at 60k against 88.57
at 100k, tables.md), so F7F measures fixed-budget changes on a model still gaining, not asymptotic FlexGeo capacity;
the appendix states this beside the F7F table.

**F8. Training recipe.** lr_half, lr_double, no_guard (only if the lock has a guard).

### 2.3 Bundles (family B) and direct contrasts (family C)

| bundle | what it changes |
|-|-|
| feat_meas (D3) | feat_meas_unc + feat_meas_frame |
| feat_d1nc (D1nocharge) | feat_size + feat_meas |
| feat_d1 (D1) | feat_d1nc + feat_charge |
| no_dice_rescaled | no_dice + focal weight rescaled to the default's initial mask-loss magnitude (pilot: one of three seeds collapsed; round2.md) |
| softmax_full | CE loss with learned noise logit + ownership attention + ownership decoding; locked solver |
| ce_tracknorm | CE + per-target hit weights + no object BCE + ownership attention and decoding |
| pairwise | matching-free co-assignment loss + learned noise + ownership attention + existence decoding |
| hit_seeded | first-hit head (convention 3 weight) + detached top-256 hit selection with zero-initialised projected feedback into the queries, kept at inference |
| hit_params | per-hit parameter regression (convention 3 weight) + detached feedback into the mask head |
| optimizer_swap | the optimizer the lock does not use, with LR and weight decay from a dev grid (below) |
| symmetry_aug | phi rotation + z reflection + phi reflection |

optimizer_swap grid, fixed now: LR x {0.5, 1, 2} of that optimizer's conventional match to the locked LR (AdamW: 10x
Lion's LR; Lion: 0.1x AdamW's), weight decay 0.01 for AdamW and 1e-5 for Lion, development seeds 901 and 902 at the
full budget, objective dev1000 tight seed mean, ties to the lower LR. These 6 runs are tuning runs, not appendix data.

Direct contrasts (family C), paired per seed:

| contrast | question, and the complete difference |
|-|-|
| feat_d1 - shuffle_d1 | aligned per-hit cluster values vs the same columns permuted across hits within each event (event-level distributions kept; hit_features.py:83-101) |
| feat_d1 - feat_d1nc | charge, given size and measurement model |
| no_dice_rescaled - no_dice | loss magnitude, given no Dice |
| softmax_full - ce_loss_only | ownership attention + ownership decoding + learned (not fixed) noise logit |
| hit_seeded - firsthit_head | hit selection and feedback into the queries, given the first-hit head |
| ls_encoder_side - ls_encoder | sensor side, together with one more input net's parameters |
| infonce - hinge | InfoNCE structure vs a pair loss on the same head |

**Family L. Two-block composite (named now from the pilot, not from appendix results).** composite = default +
feat_d1nc + denoise (the two largest pilot effects; this combination composes in the current code: the round-2 combo
ran D1nocharge with denoising). Two contrasts, both paired per seed against arms already in the registry:
composite - feat_d1nc (does denoise still add, given the features) and composite - denoise (do the features still add,
given denoise). Its seeds come from the per-hypothesis allocation (section 3.1, item 5), so both contrasts use the seeds it
shares with feat_d1nc and denoise. Committed (Daniel, 2026-11-03).

### 2.4 Calibration and diagnostic arms (outside every family)

| arm | role |
|-|-|
| default_repeat | the default run twice per seed, in lanes fixed before launch (lane parity decides which is "default"). A reproducibility control: same-seed run-to-run spread under the locked recipe. It is one null comparison, not a calibration of the false-positive rate |
| shuffle_d1 | used only in contrast C1 |
| truth_residual (D4) | D1 plus the truth position residual. Not deployable; diagnostics table only |

### 2.5 Pilot arms not carried forward

| pilot arm | reason |
|-|-|
| loss_shared (Dice-free shared cost), loss_sinkhorn and loss_sinkhornconv (Dice-free costs) | each removes Dice as well as changing matching; replaced by shared_cost and sinkhorn on the full default cost. Their pilot results compare to no_dice, not to the default |
| R1 loss_sinkhorn (50 iterations) | not a feasible plan (round1-loss review, finding 1) |
| R1 blocks_infonce (our reduction) | replaced by the HEPTv2 reduction (round1-blocks review, finding 3) |
| R1 blocks_denoise (with the pre-decoder loss) | replaced by denoise without that term (section 2.2, F5) |
| r3_exclude (electrons and secondaries) | removes evaluated prompt electrons from training; replaced by exclude_secondaries |
| combo D1nc + denoise + softmax | a combination (section 4.8) |
| query count 128 | 73 training events have more than 128 targets (max 181; astra/query_capacity.txt); needs an overflow policy. Not tested |
| query count 512 | needs re-padded caches and matcher arrays; not tested (Daniel, 2026-11-03) |
| FlexGeo transfer arms (feat_d1nc, denoise on D-F) | not run (Daniel, 2026-11-03) |
| Hough coordinates, filter-embedding reuse, metric-learning graph, LSH, Hilbert, Mamba, LSCA, point-sampled loss, phi-sector decoding, k-means cross-attention (= own_attention) | not built, or PU0 cannot rank them (BUILDING_BLOCKS.md section 3; TRIAGE.md). Listed as not tested |
| orphan attachment with InfoNCE embeddings | inference-only post-processing; reported as a separate note |

### 2.6 Dispositions of failed, collapsed and buggy runs

Fixed now; applied the same way to every arm, including the defaults.

| state | definition | disposition |
|-|-|-|
The unit of analysis is the training procedure at the budget, including its outcome when it fails. A run ends in one
of these states:

| state | definition | counts as | disposition |
|-|-|-|-|
| completed | checkpoint at the budget, inference valid, test1000 tight at least 10% | success | endpoint T |
| degraded | completed, skipped updates above 25% of attempted updates | success, flagged | endpoint T |
| collapsed | checkpoint at the budget, test1000 tight below 10% | failure | endpoint F; never rerun; failure mode described from the logs |
| numerical termination | the run stops before the budget with non-finite parameters or loss | failure | endpoint F; not scored at an earlier checkpoint |
| capacity failure | OOM that recurs when the same seed is rerun once alone on an exclusive GPU | failure | endpoint F (if the rerun passes, the OOM was infrastructure and the rerun is used) |
| irrecoverable evaluation | a valid budget checkpoint whose deterministic inference or scoring fails three times | failure | endpoint F; flagged |
| infrastructure interruption | node failure, wall time, file system, preemption | neither | resume from the newest checkpoint (resume validated, section 5.5) or rerun the same seed; arms at most 2 retries, then the seed is missing for that arm; the two defaults retry until they finish |
| implementation bug | a reproducible violation of the arm's recorded specification, shown by a test | void | every affected run void and rerun, including defaults if shared code is affected; all seeds, never a subset |

Missing pairs: a seed whose arm run is missing after its retries is dropped from that arm's endpoints T and F; n' is the
number of seeds left; endpoint T uses df = n' - 1, the event bootstrap over the remaining pairs, and the crossed
bootstrap over the remaining seeds; every table prints n'. Endpoint T needs at least max(5, planned pairs - 2) pairs (planned pairs from design.json) with no failure on either
side; with fewer, the arm's endpoint T is "not estimable" and stays in its Holm family as a non-rejection.

The collapse threshold is a metric on the run's own readout, fixed now; it is the only state decided from a metric.
All other states are decided from logs and tests before the run's metrics are read. Every transition is written to the
deviations log. One independent code review covers every arm before launch and a second covers every arm before the
test readout, regardless of results.

## 3. Seeds and power

Confirmation seeds are 1001, 1002, ... in that order; a condition with allocation k uses the first k of them, so arms
and defaults share nested seed sets. They are never used in the pilot (42 to 46) or for tuning and calibration
(development seeds 901 onward, convention 4). Allocations come from the rule below, are fixed before any arm result
exists, and no condition gets extra seeds after any result.

Variance evidence from the pilot (eval1000, 30k; scripts/delta_sd.py, output scripts/delta_sd.txt). Deltas are
recomputed from per-event files, stratified by round, excluding D4 and arms with a collapsed seed:

| quantity | value |
|-|-|
| pooled sd of paired per-seed deltas, round 1 (pre-fix guard) | 0.74 pt, 34 nominal df |
| pooled sd of paired per-seed deltas, round 2 (fixed guard) | 1.29 pt, 19 nominal df |
| event-bootstrap sd of the mean delta over seeds, non-collapsed arms | 0.06 to 0.17 pt (collapsed arms 0.11 to 0.25) |
| single-run control seed sd | 0.55 (round 1, 5 seeds), 0.99 (round 2, 5 seeds) |

Arms share their controls, so the nominal df are not independent chi-square df, and the two rounds used different
recipes. These numbers are planning evidence, not estimates of the appendix variance under the locked recipe.

### 3.1 Sample-size rule (Daniel, 2026-11-03), implemented in scripts/sample_size.py

The pilot variance came from other recipes and the 30k budget, so n is set from the locked recipe at 60k:

1. **Intake manifest, frozen before the planning runs** (design/intake_edgegeo.json and design/intake_flexgeo.json):
   the locked recipe sha256; the backbone; the ordered seed list 901 to 910; the failure criteria, decided from dev
   data only (numerical termination, recurring capacity failure, dev1000 tight below 10%, irrecoverable evaluation);
   the replacement order (the next unused seed from 911 upward, in order, one replacement per failure, every failure
   and replacement recorded with its reason); no other exclusion is allowed. A change of the recipe after any planning
   run starts voids the whole batch on both backbones, and all 20 runs are redone.
2. Train the EdgeGeo default and the FlexGeo default D-F at 60k on the manifest's seeds (20 runs; the EdgeGeo runs are
   also the start of convention 3 and the optimizer grid). Score each on dev1000 (never test1000). The script refuses
   an intake that does not have 10 unique ordered seeds, 10 finite percentages and a recipe hash.
3. Per backbone, sigma_run = sample sd of the 10 values (9 df); sigma_U = 1.293 sigma_run, the one-sided 80% upper
   confidence bound under independent normal outcomes. It is a budget-risk choice: it leaves 20% chance that the
   true single-run sd is larger.
4. s_pair = sqrt(2) x sigma_U. **This is a working variance scenario, not a bound for every arm.** It assumes an arm's
   single-run sd equals the default's and that same-seed runs are uncorrelated. The pilot supports this only roughly:
   paired-delta sd over sqrt(2) x control sd is 0.95 (round 1) and 0.92 (round 2) with all control seeds, and 1.14 and
   0.80 when controls are matched to the arms' seed subsets (Astra round 3, astra3/checks.txt); single arms ranged
   widely (delta_sd.txt), and no FlexGeo, composite or new arm has pilot pairs. Registered sensitivity (section 3.2):
   achieved power if an arm's single-run sd is 1.5 times the default's, and if the same-seed correlation is -0.3.
5. **Per-hypothesis allocation** (scripts/sample_size.py, output design.json, one row per registered hypothesis: 4 + 6
   + 5 + 7 + 2 + 6 + 5 + 6 + 2 + 8 + 3 + 11 arm-vs-default tests, 7 family-C and 2 family-L contrasts = 74). For a
   hypothesis h in a family of declared size m_h, the required pairs r_h are the smallest p in 6..14 with

       power(p, m_h) = P(|T| > t_{1 - 0.025 / m_h, p - 1}) >= 0.80,
       T ~ noncentral t with p - 1 df and noncentrality 1.5 / sqrt(s_pair^2 / p + 0.12^2)

   (s_pair of FlexGeo for F7F, of EdgeGeo otherwise), else 14 with the achieved power recorded. Every trained
   condition gets the largest r_h among the hypotheses it is in; seeds are nested (1001 onward), so the planned pairs
   of h are the smaller allocation of its two conditions, and planned pairs are at least r_h. Defaults: the EdgeGeo
   default and default_repeat get the largest EdgeGeo allocation; D-F the largest F7F allocation; truth_residual gets
   feat_d1's allocation; own_decoding runs on the default's checkpoints. Family C and L contrasts are sized like any
   other hypothesis, which raises the allocation of the arms they involve where needed.
6. Each hypothesis's minimum successful pairs is max(5, planned pairs - 2) (section 2.6, 4.2).
7. design.json (s_pair per backbone, allocation, runs, GPU-h, and per hypothesis: required, planned and minimum pairs,
   family-scope and study-scope power, sensitivity) goes into LOCK.json before any arm run starts. Daniel approves the
   GPU-h; if he does not, arms are cut before lock (a protocol revision, not a deviation), never seeds.

Resulting design for equal s_pair on both backbones (sample_size.txt; 60k, 7.7 GPU-h per run, 5% failure
contingency, plus about 250 GPU-h for the 20 planning runs, the optimizer grid and checks):

| s_pair | sigma_run point value giving it | EdgeGeo default n | runs | GPU-h | family power at 1.5 pt (min, median) | study-scope power at 1.5 pt (range) |
|-|-|-|-|-|-|-|
| 0.6 | 0.33 | 7 | 456 | about 3,950 | 0.82, 0.89 | 0.27 to 0.46 |
| 0.8 | 0.44 | 9 | 566 | about 4,850 | 0.81, 0.84 | 0.13 to 0.49 |
| 1.0 | 0.55 | 12 | 733 | about 6,200 | 0.81, 0.85 | 0.20 to 0.57 |
| 1.2 | 0.66 | 14 | 901 | about 7,550 | 0.80, 0.83 | 0.23 to 0.51 |
| 1.5 | 0.82 | 14 | 975 | about 8,150 | 0.58, 0.68 (ceiling) | 0.24 to 0.28 |
| 1.8 | 0.98 | 14 | 980 | about 8,200 | 0.39, 0.49 (ceiling) | 0.16 |

For reference, the pilot control sd was 0.55 (round 1) and 0.99 (round 2, 5 seeds each, 30k); at 60k the pilot
EdgeGeo branches gave 0.52 on eval1000 (3 seeds).

### 3.2 Operating characteristics

Per-hypothesis power comes from the allocation (sample_size.txt now, design.json at lock). Registered sensitivity of
family power at the planned pairs (equal s_pair on both backbones; min and median over the 74 hypotheses):

| s_pair | as planned | arm sd x 1.5 | correlation -0.3 | both |
|-|-|-|-|-|
| 0.8 | 0.81, 0.84 | 0.60, 0.63 | 0.70, 0.73 | 0.48, 0.51 |
| 1.0 | 0.81, 0.85 | 0.59, 0.63 | 0.70, 0.74 | 0.48, 0.50 |
| 1.2 | 0.80, 0.83 | 0.56, 0.61 | 0.68, 0.72 | 0.43, 0.48 |

If arms are noisier than the default or anticorrelated with it, family power at 1.5 pt falls to about 0.5 to 0.7; the
appendix reports the achieved paired sd of every arm beside its result, so a reader can see which case applied.

Historical (revision 2, fixed n), kept for the record; not the design. From scripts/design_sim.py part A, a Gaussian
summary-level planning approximation; Bonferroni at 0.05/m is a lower bound on Holm's power:

| sd | n | 1.5 pt, m = 8 | 1.5 pt, m = 12 | 1.5 pt, m = 72 (all tests) | 2.0 pt, m = 12 | 2.0 pt, m = 72 |
|-|-|-|-|-|-|-|
| 1.0 | 14 | 0.95 | 0.93 | 0.73 | 1.00 | 0.98 |
| 1.2 | 14 | 0.85 | 0.80 | 0.51 | 0.98 | 0.88 |
| 1.2 | 16 | 0.91 | 0.88 | 0.64 | 0.99 | 0.95 |
| 1.285 (round 2) | 14 | 0.78 | 0.73 | 0.43 | 0.96 | 0.82 |
| 1.4 | 14 | 0.71 | 0.64 | 0.34 | 0.92 | 0.72 |

Sensitivity (sd 1.2, n 14, 1.5 pt, m 12): event sd 0.17 gives 0.74; interaction sd 0.15 gives 0.78; both larger
(0.25, 0.15) give 0.58.

Failures (simulation C and D):

Failures (design_sim.py parts C and D, rerun with the minimum-pair rule max(5, n - 2), at n 6, 10, 14):

- Under a zero-mean mixture (per seed +1 with probability 0.95, -19 with probability 0.05) the t rule applied to all
  seeds rejects in 0.74, 0.60 and 0.49 of experiments at nominal 0.05. This is why the confirmatory tight claim is
  endpoint T, on pairs without failure, and not the mean over all trainings.
- Endpoint T under its own null (kept-pair mean 0, failure probability 0.1 per arm run, sd 1.2) rejects at 0.037,
  0.041 and 0.038; it is "not estimable" (too few kept pairs) in 0.12, 0.07 and 0.16 of experiments.
- Endpoint F (default failure probability 0.01) flags an arm whose failure probability is 0.5 in 0.10, 0.59 and 0.88
  of experiments, and one at 0.3 in 0.01, 0.14 and 0.38. With 0 failures in n the exact one-sided 95% upper bound on
  the failure probability is 0.39, 0.26 and 0.19. At the smaller n the rule may allocate, endpoint F detects only
  very frequent failure modes; the appendix says so beside every failure result.

The rule targets power 0.80 at 1.5 pt within each family (family scope). Study-scope power at 1.5 pt for the planned
allocation is 0.13 to 0.57 depending on s_pair and hypothesis (table above); the protocol makes no uniform claim of
the effect size study-scope sentences are powered for. Each study-scope result is printed with its own power at its
planned pairs from design.json.

## 4. Metrics and analysis plan

### 4.1 Primary endpoint

Tight efficiency on test1000: ACTS pre-fit (proto) efficiency of technical targets (pT > 1 GeV, |eta| < 3, charged,
primary, prompt, at least 7 measurements) under the candidate cut (a candidate counts only if it has at least 7 hits
and ACTS can build a seed from its pixel and short-strip hits), 90% double matching, pooled over targets. Tight is
primary because double-majority efficiency is near saturation (98.9 to 99.1% for EdgeGeo).

### 4.2 Estimator and test

**Endpoint T.** S_a is the set of seeds where both the arm's run and the default's run are successes (section 2.6),
n' = |S_a| (at least max(5, planned pairs - 2), else "not estimable"). With T_{r,e} the tight-matched targets of run r in event e and N_e the
technical targets of event e (identical for all runs; asserted):

    d_s     = 100 * sum_e (T_{a,s,e} - T_{0,s,e}) / sum_e N_e,               s in S_a
    D       = (1/n') sum_{s in S_a} d_s
    D^(b)   = (1/n') sum_{s in S_a} 100 * sum_e w_e^(b) (T_{a,s,e} - T_{0,s,e}) / sum_e w_e^(b) N_e
    v_E     = sample variance of D^(b) over b = 1..10,000, where w^(b) are multinomial event counts, the same draws for
              every arm, seed and default
    se      = sqrt( var_s(d_s) / n' + v_E )
    t       = D / se, df = n' - 1, two-sided p from Student t

**Endpoint F.** Over the n seeds with both runs present: b = seeds where the arm failed and the default did not, c =
seeds where the default failed and the arm did not. One-sided exact sign test of b against Binomial(b + c, 0.5)
(p = 1 when b + c = 0). An arm is "flagged for failures" when p < 0.05, per arm, not corrected: a flag is a caution,
never a gain claim, and correcting it would hide failure modes. Every arm also gets k of n failures with the exact
one-sided 95% upper bound on its failure probability. A contrast between two arms (family C, L) uses the seeds where
all four runs (two arms, two defaults) are present, and endpoint T on the seeds where both arms succeeded.

var_s(d_s) carries training randomness and the seed-by-event interaction; v_E carries the event sample and the
interaction a second time (expected excess sigma_int^2 / (nE); the measured inflation of se from this ranges from 1.01
to 1.36 in the pilot, astra/supplement.txt:9-12). df is fixed at n - 1, so the rule cannot become more permissive when
v_E is small or seeds agree by chance.

Sensitivity analyses specified now (reported, never used to change a decision): (1) a crossed bootstrap that resamples
seeds and events, defined per hypothesis (contrast-local): for hypothesis h, resample with replacement the seeds of
its own successful paired set S_h (each draw keeps a seed's two runs together), and, independently, the events, using
the same 10,000 event draws as v_E; D recomputed per draw from pooled counts; percentile interval. There is no joint
seed resampling across arms (the sets S_h differ between hypotheses, and Holm does not need a joint bootstrap); (2) the inclusive mean over all n seeds, failed runs scored at their test1000
tight (collapsed) or 0 (no budget checkpoint), labelled descriptive; (3) the median of d_s with its sign-flip interval,
labelled descriptive (the shared event term makes the seed deltas dependent, so this is not a test of the population
null).

Error control claimed: endpoint T controls its family-wise error under the Gaussian model of section 3 among
non-failed pairs, including when failures occur (simulation C). Nothing is claimed about heavier tails within
non-failed runs beyond the crossed-bootstrap sensitivity.

### 4.3 Multiplicity

Two scopes, both registered:

1. **Family scope.** Holm at 0.05 on endpoint T within each family (F0, F1, F2, F3, F3T, F4, F5, F6, F7E, F7F, F8, B,
   C, L). Labels
   "gain" or "loss" in the family tables are family-scoped: "within the mask-loss family, no_dice is a loss".
2. **Study scope.** Holm at 0.05 on endpoint T over all registered superiority tests together (74 in the current
   registry, including the two family-L contrasts). Any appendix-wide sentence ("these blocks help") uses only
   study-scope results, each printed with its own study-scope power at its planned pairs (design.json); study-scope
   power at 1.5 pt is 0.13 to 0.57 in the planning table, so a study-scope non-rejection says little.

Family membership is a field of the machine-readable registry (`registry.json`, generated from section 2 at lock),
not inferred from row ids. Registered hypotheses stay in their family if an arm fails or is dropped after lock; a
dropped arm counts as untested, not removed. Membership changes after lock are deviations.

### 4.4 Equivalence and non-inferiority

Band: 1.0 pt tight (decided 2026-11-03), chosen before the power calculation. Context only, not a requirement: the PU0
model gaps the paper reports are larger (EdgeGeo minus FlexGeo on eval1000: 5.35 pt at 60k, 2.46 pt at 100k;
tables.md).

Preserving a model ranking is not a tracking-performance requirement, and no downstream requirement (a physics analysis that needs a
stated technical efficiency) exists for this study. So the margin is **descriptive**: the plus or minus 1 pt band is
drawn in the forest plots and every arm gets its 90% interval and a TOST annotation labelled "exploratory, not
corrected". There are no confirmatory equivalence or non-inferiority claims (v1's list of four is withdrawn; with Holm
over four at a 1 pt margin it was also weakly powered, Argon round 2, blocker 1). If Daniel supplies a downstream requirement before lock, a confirmatory
non-inferiority family can be added by amendment, with its power simulated first.

- The TOST annotation is separate from the gain/loss decision: an arm can be both a significant gain and inside the
  band.
- Cost reductions (dec4, tied_decoder) are reported with the cost measure that changed (parameters, step time or
  inference time); tied parameters need not reduce execution time.
- An arm with neither a decision nor an annotation is "not resolved: the 95% interval is [a, b]", never "no effect".

### 4.5 Secondary endpoints (descriptive: unadjusted intervals, no decisions)

Each seed's rate uses its own numerator and its own denominator; d_s is the difference of the two rates; the same
event draws and formula as section 4.2. A rate with a zero denominator (a run with no candidate tracks) is undefined,
reported as such, never as zero.

1. Double-majority (0.5) and perfect (1.0) efficiency.
2. **Fake rate (Daniel, 2026-11-03)**: candidate-cut tracks matching no particle, over all candidate-cut tracks.
   "Matching" is the ACTS TrackTruthMatcher classification at the working point, evaluated against all truth particles
   (no pT, eta, charge or origin selection); a track with no truth hit, or whose hits belong only to particles absent
   from the truth table, matches no particle. ACTS keys a track to its majority particle and then applies purity and
   completeness; at an exact 0.5 tie this can differ from "no particle satisfies the inequalities", and we adopt the
   ACTS rule and state it. Definition and working points as R/reports/FAKE_RATE.md (Daniel, 2026-11-03): the
   **main-table number is very loose** (0.5 double matching, all particles eligible); tight (0.9 double) is secondary;
   0.5 single matching is a reference column. R/reports/fake_rate/scripts/track_classes_all.py already computes this
   per track from the frozen evaluator's containers; the appendix uses that route or the evaluator extension below,
   whichever passes the fixtures, and states which. The ledger's current fake
   (tracks whose majority particle is a technical target and that fail matching, over all tracks;
   histogram_counts.py:37-78) is a lower bound on this. The undercount is measured on the pilot before lock and
   reported. Implementation: an identity particle selection (not a new name with default cuts:
   tracking_core eval.py:55-67 applies kinematic and origin cuts), counts that do not reject overflow outside the
   technical eta range (histogram_counts.py:29-34 does), and synthetic fixtures for a valid non-technical track, an
   impure non-technical track, an all-noise candidate, absent truth ids, eta overflow, duplicates and a 0.5 majority tie.
   A fake rate over associated tracks is never reported.
3. Duplicate rate: duplicate tracks of technical targets over all candidate-cut tracks.
4. Tight by truth pT (1-2, 2-5, 5-10, 10-20, > 20 GeV) and |eta| (six bins of 0.5), with target counts; bins under 500
   targets marked; no "uniform in pT" statement from per-bin means.
5. Above 10 GeV: targets classified as tight-matched, best majority candidate failing tight, or no majority candidate;
   for the middle class, missing hits per target by region with its denominator; paired transitions against the
   default on the same targets.
6. Cost: trainable parameters; median seconds per update over updates 200 to 700 alone on an A100; peak memory;
   inference ms per event on dev1000. Packed step times are never quoted as cost.
7. Stability: attempted, skipped and applied updates; guard adoptions from the guard's own event log; non-finite events.
8. Writer sensitivity: per arm, object and mask thresholds chosen on dev1000 from object {0.1, 0.2, 0.3, 0.5} x mask
   {0.4, 0.5, 0.6} to maximise the seed-mean tight subject to the seed-mean fake rate (item 2, very loose) not exceeding
   the default's by more than 1 pt; ties first to the smallest Euclidean distance from (0.3, 0.5) in threshold units,
   then to the higher object threshold, then to the higher mask threshold; if no grid point has a defined fake rate
   meeting the constraint, the arm keeps (0.3, 0.5) and the table says so; one pair per arm, chosen on the confirmation
   runs' dev1000 readout (other events than test1000, same trainings; labelled so), then applied once to test1000.
   Choosing on separate development trainings would cost 3 runs per arm (about 1,600 GPU-h); not planned. For ownership-decoding arms the thresholds act on their transformed scores, which the table states.
9. Failures: k of n per arm by state (section 2.6), with the exact one-sided 95% upper bound (endpoint F is
   confirmatory and reported in the main tables).

### 4.6 Persistence

None: every arm runs at 60k (decided 2026-11-03).

### 4.7 Combinations

Outside this appendix. A combination is chosen from dev1000 results and written down before test1000 is unblinded,
or it needs its own fresh test set.

### 4.8 What goes in the appendix

Tables: (1) the default (model, data, splits, recipe, budget, evaluator, writer); (2) the registry (family, arm,
complete change, single or bundle, literature source, pilot source, provenance); (3) one table per family: D tight
(endpoint T) with 95% interval and n', family-scope and study-scope Holm p, decision, failures k of n against the
default's with the endpoint-F p and flag, 90% interval and exploratory equivalence annotation,
D DM, D perfect, D fake, D duplicate, D tight above 10 GeV, skipped updates, parameters
and step time relative to the default; (4) bundles and contrasts; (5) calibration and diagnostics; (6) pilot history
and deviations.

Figures (step axes log scale): budget curves of the three baselines with seed bands; one forest plot per family with
the plus or minus 1 pt band shaded, same x range throughout; D tight by pT and |eta| per arm with bin counts;
default_repeat per-seed deltas; above-10 GeV failure classes for F2 and the F1 gains. Captions describe only what is
plotted.

## 5. Compute budget, schedule and reuse

### 5.1 Cost per run

Round 1 charged 243.03 GPU-h over four 16-GPU windows (gpu_budget.json; astra/supplement.txt:13) for about 64
30k-run equivalents: 3.8 GPU-h each. Planning: 3.85 GPU-h per 30k run and 7.7 per 60k run, including a factor 1.1 for
slower arms. Each arm's 100-update smoke measures its own step time before lock and puts it in a cost class; the
worksheet (`cost.json`, written at lock from charged allocations) replaces these planning numbers.

### 5.2 Totals

Trained conditions: EdgeGeo default, default_repeat, F0 4, F1 6, F2 5, F3 7, F3T 2, F4 6, F5 4 (own_decoding needs no
training), F6 6, F7E 2, F8 3, B 11, L 1 (the composite), shuffle_d1, truth_residual (61); D-F and F7F 8 (9): 70
conditions.

Decided design (Daniel, 2026-11-03): 60k, full arm list without query count 512 and without FlexGeo transfer arms,
seeds from the per-hypothesis allocation of section 3.1. Runs and GPU-h depend on the measured s_pair (table in
section 3.1): from about 460 runs and 3,950 GPU-h at s_pair 0.6 to about 980 runs and 8,200 GPU-h at the 14-seed
ceiling, including the 20 planning runs on both backbones. Extra development replacements (section 3.1, item 1) cost
7.7 GPU-h each on top.

For scale: all jobs named pu0* in gpu_budget.json charged 451 GPU-h by 2026-11-03 (astra/audit.txt).

### 5.3 Slots and schedule

Regular batch QOS, account <gpu account>, 4- or 8-node jobs, 3 to 4 runs per GPU, DataLoader workers at most 4, walls of 12
to 24 h; interactive slots via workstream A when free, chained with mltr-chain-train. Every job through mltr-budget
run; the nersc-job skill loaded before each submission; W&B group ablation-appendix.

Lane assignment: runs are ordered seed block by seed block (a block is every run of one confirmation seed; later seeds
have smaller blocks, because only conditions with larger allocations use them), with a recorded random permutation inside each
block, and filled into lanes in that order. A block can span two consecutive waves; the two defaults of a seed are
placed first in their block, so they always run in the first wave the block touches, and the analysis records each
run's wave. With 112 lanes, 451 to 980 runs need 5 to 9 waves. Unused lane-hours in the last wave are charged in
cost.json.

Order: recipe lock; development-seed defaults; sample-size rule applied and GPU-h approved; lock; all appendix
training; dev readouts during training for health only; second code review; test1000 scoring of all runs in one job;
tables and figures from the frozen analysis executable. At 60k with 8 nodes (112 concurrent runs at about 14 h each):
3 to 6 days of node time for 5 to 9 waves, 2 to 4 weeks with the queue.

### 5.4 Reuse of pilot runs

None. The appendix uses fresh seeds (section 3), so no pilot run can enter it. (v0 said round-2 resume dropped guard
state; Astra found that repaired in the current trainer, lightning_fresh.py:558-565. Resume equivalence is still
tested before lock, section 5.5.)

### 5.5 Checks before launch, each with a stored artifact and a pass criterion

Code changes that must exist before lock (none of them exists today; the pilot code is the starting point):

| change | where it starts | test |
|-|-|-|
| no_edge_features, no_mask_attention | maskformer_options.py (KNOWN at line 13 of the round-3 copy) | shapes unchanged; forward differs only in the declared path |
| shared_cost and sinkhorn on the square cost of section 2.2 (F4), locked solver, cap 5,000, cap-hit logging | loss_variants.py (round-2 worktree; today Dice-free at :99-150, SciPy at :108-126, cap 1,000 at :78) | enumeration fixture of section 2.2 |
| secondary-only exclusion key | hit_meta.py:31 and blocks_r3.py:250 (round-3 copy) | no prompt electron removed on dev128 |
| feat_meas_unc, feat_meas_frame, feat_charge column sets | hit_features.py:32-41 | columns equal the D3 and D1 columns they come from |
| denoise without the pre-decoder loss | building_blocks.py (round-1 option used for nodn0) | no dn loss on the pre-decoder output |
| mapped initialisation, canonical init store | trainer | init check below |
| auxiliary calibration procedure (convention 3) | blocks_r3.py and building_blocks.py heads | aux check below |
| all-particle classification | tracking_core eval.py, histogram_counts.py | fixtures of section 4.5 |
| strict deterministic inference, test1000 mapping, keyed cache | infer_ckpt.py:20-42 | determinism check below |
| analysis executable: endpoints T and F, two Holm scopes, missing pairs, writer tuning | new | selftest below |

| check | pass criterion | artifact |
|-|-|-|
| recipe slot filled, health requirements on dev | all requirements met | recipe/lock_report.json |
| sample-size rule | intake manifests for EdgeGeo and FlexGeo frozen before their planning runs (section 3.1, item 1); 10 values each, failures replaced only as the manifest says; scripts/sample_size.py run on both; design.json with per-hypothesis allocation approved by Daniel | design/intake_edgegeo.json, design/intake_flexgeo.json, design/design.json |
| test1000 built; extended exposure audit | zero overlap; sidecars complete for every arm (ids and row alignment checked, not only file counts) | data/test1000_audit.json |
| all-particle evaluator | every fixture of section 4.5 passes; pilot undercount measured | eval/fixtures_report.json |
| registry vs code | every arm builds; plan diff = declared key; behaviour invariants hold (unit tests per arm) | arms/registry_check.json |
| mapped initialisation | every arm's surviving tensors equal the canonical default init through its map | arms/init_check.json |
| determinism | two 100-update runs of the same arm and seed give identical initial loss; two inference repeats give identical prediction hashes | arms/determinism.json |
| resume | a default run interrupted at update 2,000 and resumed matches an uninterrupted run (loss, guard state, optimizer, schedule, event cursor, RNG) over 500 updates; repeated for every arm with stochastic or stateful blocks (denoise, symmetry_aug, dyn_knn, group_detr, sinkhorn) | arms/resume.json |
| aux weights | convention 3 applied; values stored | arms/aux_weights.json |
| optimizer_swap grid | 6 tuning runs done; LR chosen by the rule | arms/optimizer_choice.json |
| analysis executable | frozen; on synthetic per-event counts (heterogeneous targets per event) it recovers planted effects, gives the nominal rate under a null, handles failures and missing pairs as section 2.6 says, and reproduces the pilot dev1000 deltas | analysis/selftest.json |
| code reviews | one independent review of every arm and of the analysis, findings answered | reviews/ |
| lanes | permutation written | lanes/assignment.json |

LOCK.json: protocol sha256, registry.json sha256, recipe template sha256, the source tree (trainer commit, hepattn
pin, LAP library, package versions, file sha256s), evaluator source and wheel hashes, analysis executable sha256,
test1000 event list sha256, seed list, and the hashes of every artifact above.

Blinding: the test1000 summaries are written by one scoring job after all runs finish and the second code review is
answered. Nobody opens a test1000 file before that.

Ledger: rows with prefix APX-, eval_set test1000 or dev1000, fields family, registry_id, protocol_sha256, and per-event
files. The renderer reads family from the field and implements section 4.2 to 4.4.

## 6. Decisions (Daniel, 2026-11-03)

1. Final readout: the new test1000; eval1000 is dev1000.
2. Budget: 60k for every arm; no persistence stage.
3. Seeds: the sample-size rule of section 3.1, not a fixed n.
4. Equivalence: the 1 pt band is descriptive; no confirmatory equivalence or non-inferiority.
5. Family L: the two-block composite default + feat_d1nc + denoise, committed.
6. Query count 512: not tested.
7. Fake rate: very loose (0.5 double matching, all particles eligible; R/reports/FAKE_RATE.md) in the main tables;
   tight secondary.
8. FlexGeo transfer arms: not run.
9. Arm list: the full list of section 2 (no trimming).

Still open: the recipe slot (spike-fix workstream) and approval of the GPU-h that the sample-size rule gives.

Removed from the registry by these decisions: none of the arms in section 2.2 or 2.3 (query count 512 and the
transfer arms were never registered).

## 7. Deviations log

Empty until the lock.
