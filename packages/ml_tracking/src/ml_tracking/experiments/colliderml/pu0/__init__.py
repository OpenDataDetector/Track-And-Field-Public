"""The PU0 configuration study: the variations, emulations, Refiner and LSH rows of configs/pu0_ablation.

Ported from the private trees that trained the released PU0 checkpoints (commit 5061ca0 plus the code patches of the
model release: code.maskformer.pu0.wave2, wave2_influencer, wave2_sinkhorn, wave3, litemu2, litemu3, refiner and
alphahits, and the tree of the LSH runs). `build` connects them to mltr-train (pilot.train.lightning_fresh) and to inference
(pilot.infer.checkpoint.load_model):

  loss_variants, appendix_matching  plan key `loss_variant` (loss and matching variations)
  building_blocks                   plan key `blocks`: denoising, InfoNCE, ... and the dispatch of the modules below
  blocks_r3                         blocks ignore_nontarget, hinge, oc_aux, influencer_aux
  encoder_blocks                    blocks dynamic_knn, flex_headwin, graph_free, flex_knn (encoder attention patterns)
  lsh_blocks                        block lsh: HEPTv2-style LSH attention in place of the FlexGeo box
  litemu_blocks                     block decoder_free: edge, condensation and token heads (decoder-free emulations)
  refiner_blocks                    block refiner: frozen token tracker plus a local MaskFormer Refiner
  mapped_init                       plan key `mapped_init` (dec4: surviving tensors from the 12/8-layer default)
  model_options                     maskformer options edge_features and mask_attention

Every module changes the model only when its key is in the plan; a plan without them builds the PU200 trainer's model.
"""
