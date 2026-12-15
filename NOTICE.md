# Notices

This repository is distributed under the GNU General Public License, version 3 or (at your option) any later
version (`LICENSE`). Copyright (c) 2026 Benjamin Huth, Daniel Murnane and contributors.

## Data

The models are trained and evaluated on the ColliderML Release 1 dataset
([CERN/ColliderML-Release-1](https://huggingface.co/datasets/CERN/ColliderML-Release-1)), distributed under the
Creative Commons Attribution 4.0 International license (CC-BY-4.0). The dataset is described in

> D. Elitez, P. Gessinger, D. Murnane, M. S. Raaholt, A. Salzburger, S. K. Skov, A. Stefl and A. Zaborowska,
> *ColliderML: The first release of an OpenDataDetector high-luminosity physics benchmark dataset*, 2025,
> [arXiv:2512.15230](https://arxiv.org/abs/2512.15230).

These files of this repository are derived from ColliderML Release 1 and are distributed under CC-BY-4.0 with the
same attribution: `config/geoid_map.csv.zst` and `config/surface_map.csv.gz` (geometry-ID and surface maps built
from its hits), `paper/results/frontpage/event6709.npz` (the truth particles and hits of one event), and the condensed results
in `paper/results/` (counts, efficiencies and histograms computed on its events). The ColliderML events themselves
are not distributed here; `docs/dataset.md` describes how to download them.

## Third-party code and files

| What | Where | Origin | License |
|---|---|---|---|
| hepattn (MaskFormer engine), a dependency pinned to commit `7cfdeebcbede7406cffd72d5df8691ca8f5331f2` | installed by `uv sync`, not vendored | https://github.com/samvanstroud/hepattn | GPL-3.0-or-later |
| Two TrackML configs copied verbatim from that hepattn commit | `packages/ml_tracking/src/ml_tracking/experiments/colliderml/reference_configs/` | hepattn | GPL-3.0-or-later |
| Model code that builds on, subclasses or adapts hepattn modules (`paper_model.py`, `repair_model.py`, `graph_attention.py`, `geometric_flex.py`, `rotary_window.py`, ...) | `packages/ml_tracking/` | this project, derived from hepattn | GPL-3.0-or-later |
| OpenDataDetector geometry and material maps | `config/odd.json.zst`, `config/material_map.json.zst` | https://gitlab.cern.ch/acts/OpenDataDetector | MPL-2.0 (ODD) |
| GNN (Acorn) adapter and configs | `baselines/acorn/` | this project | GPL-3.0-or-later |

## Software used but not distributed here

The GNN baseline and the module-map graph construction run in the following programs, which are not vendored. The
paper used these tags of the public mirrors:

| Program | Tag, commit | License (file of the tagged tree) |
|---|---|---|
| Acorn, GNN training and inference | [OpenDataDetector/acorn](https://github.com/OpenDataDetector/acorn/tree/colliderml-paper-gnn) `colliderml-paper-gnn`, `7e10a43` | Apache-2.0 (`LICENCE`, `NOTICE`) |
| Acorn, track builders | [OpenDataDetector/acorn](https://github.com/OpenDataDetector/acorn/tree/colliderml-paper-track-building) `colliderml-paper-track-building`, `48b703b` | Apache-2.0 (`LICENCE`, `NOTICE`) |
| ModuleMapGraph | [OpenDataDetector/ModuleMapGraph](https://github.com/OpenDataDetector/ModuleMapGraph/tree/colliderml-paper) `colliderml-paper`, `20ef7e1` | MPL-2.0 (`license.html`) |
| PyMMG, Python bindings of ModuleMapGraph | [OpenDataDetector/pymodulemapgraph](https://github.com/OpenDataDetector/pymodulemapgraph/tree/colliderml-paper) `colliderml-paper`, `9ae3a7a` | MPL-2.0 (`LICENCE`) |

The Acorn mirror is a fork of https://gitlab.cern.ch/gnn4itkteam/acorn, and PyMMG a fork of
`gnn4itkteam/pymodulemapgraph`.

## Released checkpoints

The released checkpoints (see `models/manifest.json`) are trained weights of models built with hepattn and trained
on ColliderML Release 1. They are distributed under the same license as this repository unless stated otherwise at
the download location; work that uses them should also cite the dataset as above.
