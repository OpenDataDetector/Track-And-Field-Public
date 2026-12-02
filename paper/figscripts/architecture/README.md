# Pipeline figures

TikZ sources of the four pipeline figures in the paper. They need no data: every icon is drawn from one toy event
(six detector layers, three particles and some background hits) defined in `make_icons.py`.

| Paper file | Source | Content |
|---|---|---|
| `fig/pipelines_baselines.pdf` | `pipelines_baselines.tex` | baseline pipelines: CKF, GNN, published MaskFormer |
| `fig/pipelines_losses.pdf` | `pipelines_losses.tex` | training losses of the MaskFormer pipelines |
| `fig/pipelines_variants.pdf` | `pipelines_variants.tex` | MaskFormer variants at a pileup of 200 |
| `fig/pipelines_emulations.pdf` | `pipelines_emulations.tex` | PU0 emulations of published track finders, one row each |

Shared files:

- `pipeline_style.tex`: colours (the pipeline colours of the result plots), stage geometry and the macros
  `\pipestage`, `\pipestagefaded`, `\pipestageremoved`, `\flowcount` and `\pipelegend`.
- `make_icons.py`: writes `pipeline_icons.tex`, the icon macros (`\IconGraph`, `\IconFilterEdge`,
  `\IconAttnGraph`, ...). Edit the icons here; the `.tex` file is generated at build time and is not committed.

## Regenerate

From the repository root:

```bash
bash paper/figscripts/architecture/build.sh                      # all four
bash paper/figscripts/architecture/build.sh OUT pipelines_variants  # one figure into OUT
```

Outputs go to `.artifacts/paper/architecture/<figure>.pdf` with a 200 dpi `<figure>.png` preview. Copy the PDF to
`fig/` of the paper to install it.

Requirements: `python3` (standard library only), [tectonic](https://tectonic-typesetting.github.io) on `PATH` or
named by `TECTONIC`, and ghostscript for the previews. The font is the `fontspec` default, Latin Modern, as in the
paper. tectonic fetches its TeX bundle on the first run. The script puts that cache in `$SCRATCH/tectonic_cache`
when `SCRATCH` is set, since home on Perlmutter has a small quota; otherwise set `TECTONIC_CACHE_DIR`.

`SOURCE_DATE_EPOCH` is fixed in the script, so two builds of the same sources give the same PDF bytes. The PDFs in
the paper before this directory existed were built without it; builds from these sources render pixel-identical
to them at 200 dpi (ghostscript), apart from the module-map stage added to `pipelines_variants`.

## Layout notes

- `pipelines_baselines` is as wide as the iopart text and goes in unscaled, with stage names in `\small` and
  annotations in `\scriptsize`. `pipelines_variants` is taller than wide and is scaled by its height in the paper.
- In `pipelines_variants` the stages of each variant are in its colour; the removed hit filter is a dashed box that
  the arrow passes through. The EdgeGeo rows start with the module-map graph stage of the GNN pipeline, since the
  edge-aware filter and the graph attention both use its edges. The published and FlexGeo rows pass that column.
  All rows share the decoder and the track output.
- Loss weights are left out of `pipelines_losses` on purpose: plans can override them, so they belong in the
  caption or a table.
