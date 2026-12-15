# HEP-Attention baseline reference

We follow official hepattn as closely as possible, preferring
an author-identified paper configuration over our own earlier modifications.

## Selected tracking reference

- Upstream: https://github.com/samvanstroud/hepattn
- Full commit: `7cfdeebcbede7406cffd72d5df8691ca8f5331f2`.
- Author evidence: [PR #213](https://github.com/samvanstroud/hepattn/pull/213),
  titled "config that matches paper performance," authored by Philippa
  Duckett and merged by Samuel Van Stroud on 2025-11-24.
- Config: `src/hepattn/experiments/trackml/configs/tracking.yaml` at that commit.
- The code and `pixi.lock` are those of the same commit.
- How it is consumed: `packages/ml_tracking/pyproject.toml` declares hepattn
  as a uv git dependency at that commit (python 3.12 floor). `paper_model`
  imports the installed package; the two author YAMLs are copied verbatim to
  `packages/ml_tracking/src/ml_tracking/experiments/colliderml/reference_configs/`
  with their checksums in that directory's README. To move the pin, bump
  `pyproject.toml` and copy the files again.
- No code or environment variable points at a local hepattn checkout
  (`HEPATTN_REFERENCE` is no longer read); the installed package at the pinned
  commit is the only source.
- Machine-readable provenance: [config/hepattn_reference.json](../config/hepattn_reference.json).

This is an explicit author-provided paper-performance configuration. It is
not a claim that we have recovered every original training artifact or have
independently reproduced the paper.

The tracking paper describes a learned hit filter followed by local-attention
MaskFormer tracking. The paper-based reference keeps that pipeline; tracker-only
shortcuts used for initial debugging are labelled as diagnostic variants.
Source: [tracking paper, sections 3 and 4](https://arxiv.org/html/2411.07149v2).

## What is pinned and what is adapted

The selected tracking config has width 256, 12 encoder layers, wrapped
phi-sorted attention of width 512, eight decoder layers and 2,100 queries.
Its object BCE weight is 0.1, Dice weight 2 and focal weight 50. It uses Lion,
bf16 mixed precision and a 30-epoch training specification. These values are
the source recipe; a shorter training here is recorded as such.

Adaptations to ColliderML:

- ColliderML graph reader, measured feature definitions, normalisation and
  canonical output mapping. TrackML's 17 input features include cell/charge
  descriptors; only features available in ColliderML are used, and no truth
  features stand in for missing ones.
- Full ODD versus the source's pixel-only detector selection, plus common
  target cuts for our comparison. These are dataset/task changes, not an
  exact reproduction on TrackML.
- Query capacity based on training multiplicities; a change from 2,100 is
  recorded, and targets are not truncated silently.
- Local paths, logging and hardware settings. Numerical and model behaviour
  is kept where possible, and a backend change is validated explicitly.

Two caveats in the pinned files:

1. `tracking.yaml` targets pT >= 0.6 GeV, |eta| <= 2.5 and consumes previously
   evaluated hit-filter files. The sibling `filtering.yaml` uses pT >= 0.9 GeV,
   |eta| <= 4 and a different encoder recipe, so it is not by itself the
   matching filter configuration of `tracking.yaml`; the authors' matching
   filter artifact or config would settle this.
2. The tracking paper also has a regression task; this tracking config enables the
   object-valid and hit-mask tasks only. The reference follows the checked-in
   recipe (no regression head), and a claim of complete paper reproduction
   would need this difference resolved.

When two trackers are compared behind a hit filter, they share the hit-filter
configuration, checkpoint and working point, and differ only in the
neighbourhood rule of the tracking hit encoder. With filtering enabled, the
original module-map edges are remapped to the retained hits. Both full-pipeline
reports include the cost and the losses of the front end.

## GLOW alternative

Upstream exposes tag `clic-paper`, resolving to
`fb903901c13dec287f2124e14ff6885f964fa3ba` (2025-08-11, "update clic").
The [GLOW paper](https://arxiv.org/html/2508.20092v1) cites software DOI
`10.5281/zenodo.16880940`. The Zenodo record was unavailable during inspection,
so its equivalence to this tag is not established.

GLOW's public task consumes reconstructed tracks and calorimeter clusters.
The author-matched TrackML tracking configuration is the closer anchor for
our hit-to-track study, so GLOW stays a documented alternative and its
particle-flow tasks are not part of the tracking baseline.
