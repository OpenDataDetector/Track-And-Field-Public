# Notices

This repository is distributed under the GNU General Public License, version 3 or (at your option) any later
version (`LICENSE`). Copyright (c) 2026 Daniel Murnane and contributors.

## Third-party code and files

| What | Where | Origin | License |
|---|---|---|---|
| hepattn (MaskFormer engine), a dependency pinned to commit `7cfdeebcbede7406cffd72d5df8691ca8f5331f2` | installed by `uv sync`, not vendored | https://github.com/samvanstroud/hepattn | GPL-3.0-or-later |
| Two TrackML configs copied verbatim from that hepattn commit | `packages/ml_tracking/src/ml_tracking/experiments/colliderml/reference_configs/` | hepattn | GPL-3.0-or-later |
| Model code that builds on, subclasses or adapts hepattn modules (`paper_model.py`, `repair_model.py`, `graph_attention.py`, `geometric_flex.py`, `rotary_window.py`, ...) | `packages/ml_tracking/` | this project, derived from hepattn | GPL-3.0-or-later |
| OpenDataDetector geometry and material maps | `config/odd.json.zst`, `config/material_map.json.zst` | https://gitlab.cern.ch/acts/OpenDataDetector | MPL-2.0 (ODD) |
| GNN (Acorn) adapter and configs; Acorn itself is not vendored | `baselines/acorn/` | adapter: this project; Acorn: https://gitlab.cern.ch/gnn4itkteam/acorn | adapter GPL-3.0-or-later; Acorn under its own license |

The released checkpoints (see `models/manifest.json`) are trained weights of models built with hepattn and are
distributed under the same license as this repository unless stated otherwise at the download location.
