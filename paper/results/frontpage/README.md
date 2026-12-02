# Front-page event display

Inputs of the front-page figure `fig/frontpage_event6709.jpg` of `main.tex`: one ttbar PU200 event of the
diagnostic events `pu200-newcuts-paper1000-v1`, in the transverse plane of the tracker. These are the same events
as the `paper/` groups of `highpt/event-ids.json`.

| File | Content |
|---|---|
| `dijet-scan.csv` | the two leading hard-scatter cone jets of each of the 1,000 events: pT [GeV], eta, phi and constituents of each jet, and their azimuthal separation |
| `dijet-top5.csv` | the five events with both jets at \|eta\| < 1 and the highest softer-jet pT, with the charged hard-scatter content of each jet cone (R = 0.4): number of particles above 1 GeV, leading pT and summed pT |
| `event6709.npz` | the charged particles of event 6709 with at least one hit (47,318 of 133,168) and their 234,991 hits: true position and time of each hit; charge, momentum, production vertex and time, energy, `primary` and `vertex_primary` of each particle, in the dtypes of the ColliderML tables |
| `frontpage.json` | event, chunk, jet axes, extract counts, render settings, and the size and sha256 of every source file |

Jet inputs are the primary particles of the hard scatter (`vertex_primary` 1) that are leaves of the listed record,
charged and neutral, without neutrinos. Jets are iterative cones of R = 0.4, seeded by the highest-pT remaining
particle above 5 GeV. The axis is the pT-weighted centroid after three iterations. Event 6709 has the highest
softer-jet pT of the central events. Its two jets have 935 and 1,375 GeV and are back to back. Jet 1 is the jet of
the first seed, which here is the softer jet.

The figure draws every particle of `event6709.npz` as a helix through its true hits. The paths are for display only; they are not fitted.
Particles without a hit are not drawn. The settings of `figscripts/figures/frontpage_event.py`:

- ink weight per pT bin, and eta weight max(exp(-eta^2), 0.15);
- charge balance per pT bin;
- jet weight 1 + 2 exp(-(dR/0.1)^2) on hard-scatter particles;
- inks #A0522D (positive) and #1C3F6D (negative) at equal OKLab lightness;
- a halo on particles above 1.2 GeV;
- a 3,600 px image, downsampled to the 2,400 px paper JPEG (settings in `frontpage.json`).

Regenerate the figure from the repository root (about one minute and 6 GB of memory on one CPU):

```bash
PYTHONPATH=packages/tracking_core/src uv run --locked --only-group paper-test \
  python paper/plot.py frontpage_event --out .artifacts/paper/fig [--png]
```

It writes `frontpage_event6709.jpg`, the paper file, and `frontpage_event6709.json` (sample count and the per-bin
positive to negative ink ratio before balance). With `--png` it also writes the 3,600 px PNG. The JPEG is
byte-identical to `fig/frontpage_event6709.jpg` of the manuscript (sha256 `d703fead...8a9b`), and the PNG is
pixel-identical to `jets_6709_b_A2_s01.png` of the original render
(`$SCRATCH/event-displays/twenty/palettes/refine`), both with the `paper-test` environment of `uv.lock`.

`collect_frontpage.py` rebuilds this directory on NERSC from the raw chunks of the 1,000 events
(`$SCRATCH/newgraphs/paper1000_raw_chunks`), in about one minute:

```bash
uv run --locked --only-group dataset-analysis python paper/collect_frontpage.py
```

The npz is written with fixed zip time stamps, so a rerun gives the same bytes. Update all files and `SHA256SUMS`
together.
