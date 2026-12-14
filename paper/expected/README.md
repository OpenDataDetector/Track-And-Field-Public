# Manuscript copies of the generated assets

Figures, tables and macros as installed in the manuscript at the revision in `REVISION`. The regression test
`tests/test_paper_assets.py` and `paper/figscripts/utils/paper_asset_identity.py` regenerate each mapped asset
(`paper/paper-assets.json`) from `paper/results/` and compare it with the copy here. Do not edit these files by
hand: replace them with the manuscript's files when the manuscript changes, and update `REVISION`.

Files without a generator mapping are kept for reference; `AUDIT.md` says where their numbers come from:

| File | Source |
|---|---|
| `macros/gnn.tex`, `macros/module_map_cuts.tex` | `plot.py gnn_macros` with the released GNN checkpoint (`tests/test_paper_assets.py` compares them when the checkpoint is available) |
| `tables/module_map_cuts.tex` | manuscript text around `macros/module_map_cuts.tex` |
| `fig/pipelines_*.pdf` | `paper/figscripts/architecture/build.sh` (needs tectonic; the test compares them when tectonic is on the path) |
| `tables/emulation_scope_gpuh.tsv` | not a manuscript file: the four GPU-h cells typed in `tab:emulation_scope` (the other four cells are macros of `macros/study_gpuh.tex`), checked against `macros/emulation_gpuh.tex` |

Some copies are files of the manuscript repository that the compiled paper does not include at this revision
(`AUDIT.md` lists them); they are compared like the others.
