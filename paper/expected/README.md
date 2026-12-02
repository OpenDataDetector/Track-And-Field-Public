# Manuscript copies of the generated assets

Figures, tables and macros as installed in the manuscript at the revision in `REVISION`. The regression test
`tests/test_paper_assets.py` and `paper/figscripts/utils/paper_asset_identity.py` regenerate each mapped asset
(`paper/paper-assets.json`) from `paper/results/` and compare it with the copy here. Do not edit these files by
hand: replace them with the manuscript's files when the manuscript changes, and update `REVISION`.

Files without a generator mapping are kept for reference; `AUDIT.md` says where their numbers come from:

| File | Source |
|---|---|
| `macros/architecture.tex` | `plot.py config_macros` (needs the historical PU50 plans) |
| `macros/gnn.tex`, `macros/module_map_cuts.tex` | `plot.py gnn_macros` with the released GNN checkpoint |
| `macros/dynknn.tex` | typed in the manuscript |
| `tables/matching_tolerance.tex`, `tables/gpu_norm.tex` | scripts outside this repository |
| `tables/module_map_cuts.tex` | manuscript text around `macros/module_map_cuts.tex` |
| `tables/emulation_scope_gpuh.tsv` | the GPU-h column typed in `tab:emulation_scope`, checked against `macros/emulation_gpuh.tex` |
