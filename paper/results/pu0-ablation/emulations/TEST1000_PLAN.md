# Final scoring plan for the PU0 literature emulations (DEVIATIONS 15, rank 1)

Written 2026-11-22 12:35 PST, before any writer-grid or test1000 output exists. Nothing here changes after a result it
governs exists; a change is a new DEVIATIONS entry.

## 1. Rows and their confirmation runs (step 60,000)

| row | runs | writer / readout chosen on |
|-|-|-|
| EdgeGeo default (reference) | ab_default_eg_s1001-s1008 | writer grid, 8-seed mean |
| D-F default (reference of HEPTv2-Lego) | ab_default_flex_fg_s1001-s1006 | writer grid, 6-seed mean |
| no_graph (backbone of the token head) | ab_no_graph_eg_s1001-s1003, when wave 3 completes them | writer grid, 3-seed mean |
| vanilla 2411 | le1_va2411_s1001-s1003 (litemu1) | writer grid |
| vanilla 2606, registered | le1_v62606_s1001-s1003 (litemu1) | writer grid |
| vanilla 2606, tuned (entry 15) | le3_v6_* stage 3, if trained | writer grid |
| HEPTv2-Lego | litemu1 stage-3 runs | writer grid |
| EGT-Lego | litemu1 stage-3 runs | writer grid |
| OC-Lego | le2_oc_b_lr05_s1001-s1003 (and le3_oc_* seeds if trained) | OC readout chosen on seed 901 (entries 12, 14 b, 15) |
| edge classifier (Exa.TrkX/GNN4ITk-inspired) | le2_edge_c_lr05_s1001-s1003 or the entry-14 retrained runs | edge readout of entry 14 a |
| binned-token head (AlphaHits backbone inspired, no Refiner) | le2_tok_b_lr1_s1001-s1003 or the entry-15 stage-3 runs | token readout of entry 15 rank 3 |
| OC readout of oc_aux | ab_oc_aux_eg_s1001-s1008 | registered (entry 12), descriptive |
| TrackFormers EncCla 15, native code and recipe | trackformers-pu0/enccla15_400ep last checkpoint | native argmax, no tuning |
| extra seeds (entry 15 rank 6) | s1004, s1005 of the rows listed there, if run | as the row |

## 2. Writer sensitivity (decoder rows)

PROTOCOL 4.5 item 8: object {0.1, 0.2, 0.3, 0.5} x mask {0.4, 0.5, 0.6} on dev1000 (litemu3/wg_dump.py on GPU, then
wg_write.py with the unchanged writer); per row the pair with the highest seed-mean tight whose seed-mean very-loose
fake rate is not above the EdgeGeo default's (its 8-seed mean at (0.3, 0.5)) by more than 1 pt; ties first to the
smallest Euclidean distance from (0.3, 0.5) in threshold units, then the higher object threshold, then the higher mask
threshold; with no pair meeting the cap the row keeps (0.3, 0.5). Implemented in pick3.py (writer grid).

## 3. Freeze and test1000

1. All rows above complete (or reported as failed / not run), every choice file written (picks/*.json).
2. litemu3/FREEZE.json: per row the runs, checkpoint sha256, readout or writer pair, code tree, and the sha256 of the
   test1000 scripts (dump3.py, readout3.py, wg_dump.py, wg_write.py, score3.py, analysis script). The analysis script
   (paired differences, PROTOCOL 4.2 estimator, unadjusted 95% intervals, against the EdgeGeo default of the same seed;
   HEPTv2 also against D-F; token head also against no_graph) is written and run on dev1000 before the freeze.
3. litemu3/TEST1000_UNBLINDED written (the scripts refuse test1000 before it exists).
4. One inference pass per checkpoint on test1000 (GPU for decoder rows via wg_dump.py; CPU dump3.py for decoder-free
   rows), every row written at its frozen readout or writer and at the common (0.3, 0.5) writer, one scoring job,
   one run of the frozen analysis script. Reported once. dev1000 numbers stay labelled as development placements.
