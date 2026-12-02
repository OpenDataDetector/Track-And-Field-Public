#!/usr/bin/env bash
# Run guide: paper/results/compute-performance/README.md
# Network columns: ID, architecture, checkpoint, optional filter calibration or all-hits.
exec "${PYTHON:-python}" "$(dirname "$0")/run_paper_latency.py" "$@" <<'COMPONENTS'
network gnn128 acorn checkpoint.acorn.9n4w1opj.step1616000
network edge_filter filter checkpoint.hitfilter.pu200_edgeaware_newgraphs.step023000
network flex_filter filter checkpoint.hitfilter.pu200_flexgeo.step024000
network published_filter flash-filter checkpoint.hitfilter.pu200_published_filter_lr3x_s42_decay_best
network edgegeo edgegeo checkpoint.maskformer.pl_eg_pu200_bg2_s42 calibration.hitfilter.pu200_edgeaware_newgraphs.r97
network edgegeo_dynknn edgegeo checkpoint.maskformer.pl_eg_pu200_dynknn_ft63k84k calibration.hitfilter.pu200_edgeaware_newgraphs.r97
network edgegeo_nofilter edgegeo checkpoint.maskformer.pl_eg_pu200_ft_nofilter all-hits
network flexgeo_nofilter flexgeo checkpoint.maskformer.pl_fg_pu200_ft_nofilter all-hits
network flexgeo flexgeo checkpoint.maskformer.pl_fg_pu200_bg2_s42 calibration.hitfilter.pu200_flexgeo.thr0055
network flexgeo_edge flexgeo checkpoint.maskformer.pl_fg_pu200_ft_edgefilter calibration.hitfilter.pu200_edgeaware_newgraphs.r97
network vanilla512 vanilla checkpoint.maskformer.pl_va_pu200_bg2_s42 calibration.hitfilter.pu200_published_newgraphs.r97
network vanilla2048 vanilla checkpoint.maskformer.pl_va_pu200_bg2_s42_w2048 calibration.hitfilter.pu200_published_newgraphs.r97

algorithm modulemap
algorithm cc
algorithm ccjr
algorithm fastwalk
COMPONENTS
