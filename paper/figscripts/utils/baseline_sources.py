"""Run plans of the PU50 MaskFormer variants that `config_macros` reads (configs/historical)."""

# MaskFormer variants at a pileup of 50 (pareto-v1, eight decoder layers, seed 42).
MASKFORMER = {
    'window': ('pareto-v1', 'pu50_window512_dec8_s42'),
    'window_rope': ('pareto-v1', 'pu50_window512rope_dec8_s42'),
    'box': ('pareto-v1', 'pu50_flexgeo15eta30_dec8_s42'),
    'edgegeo': ('pareto-v1', 'pu50_edgegeo_dec8_s42'),
}
