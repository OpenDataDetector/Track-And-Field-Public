# HEP-Attention baseline reference

Decision, 2026-09-10: follow official hepattn as closely as possible, preferring
an author-identified paper configuration over our July LRT modifications.

## Selected tracking reference

- Upstream: https://github.com/samvanstroud/hepattn
- Full commit: `7cfdeebcbede7406cffd72d5df8691ca8f5331f2`.
- Author evidence: [PR #213](https://github.com/samvanstroud/hepattn/pull/213),
  titled "config that matches paper performance," authored by Philippa
  Duckett and merged by Samuel Van Stroud on 2025-11-24.
- Config: `src/hepattn/experiments/trackml/configs/tracking.yaml` at that commit.
- Use the same commit's code and `pixi.lock`, not a paper config on moving main.
- How it is consumed: `packages/ml_tracking/pyproject.toml` declares hepattn
  as a uv git dependency at that commit (python 3.12 floor). `paper_model`
  imports the installed package; the two author YAMLs are copied verbatim to
  `packages/ml_tracking/src/ml_tracking/experiments/colliderml/reference_configs/`
  with their checksums in that directory's README. To move the pin, bump
  `pyproject.toml` and copy the files again.
- Provenance only: the unmodified worktree at
  `$USER_ROOT/Side_Work/ExaTrkX/hepattn-paper`
  remains for inspection and diffing. No code or environment variable
  (`HEPATTN_REFERENCE` is no longer read) points at it.
- Machine-readable provenance: [config/hepattn_reference.json](../config/hepattn_reference.json).

This is an explicit author-provided paper-performance configuration. It is
not a claim that we have recovered every original training artifact or have
independently reproduced the paper.

The tracking paper describes a learned hit-filter followed by local-attention
MaskFormer tracking. Preserve that pipeline for the paper-based reference;
label tracker-only shortcuts used for initial debugging as diagnostic variants.
Source: [tracking paper, sections 3 and 4](https://arxiv.org/html/2411.07149v2).

## What is pinned and what must be adapted

The selected tracking config has width 256, 12 encoder layers, wrapped
phi-sorted attention of width 512, eight decoder layers and 2,100 queries.
Its object BCE weight is 0.1, Dice weight 2 and focal weight 50. It uses Lion,
bf16 mixed precision and a 30-epoch training specification. These values are
the source recipe; the pilot's shorter duration must be recorded as such.

Mandatory adaptation record:

- ColliderML graph reader, measured feature definitions, normalisation and
  canonical output mapping. TrackML's 17 input features include cell/charge
  descriptors; verify availability rather than substituting truth features.
- Full ODD versus the source's pixel-only detector selection, plus common
  target cuts for our comparison. These are dataset/task changes, not an
  exact reproduction on TrackML.
- Query capacity based on training multiplicities; record any change from
  2,100 and prohibit silent target truncation.
- Local paths, logging and hardware settings. Preserve numerical/model
  behaviour where possible; explicitly validate any backend change.

Two concrete caveats discovered in the pinned files:

1. `tracking.yaml` targets pT >= 0.6 GeV, |eta| <= 2.5 and consumes previously
   evaluated hit-filter files. The sibling `filtering.yaml` uses pT >= 0.9 GeV,
   |eta| <= 4 and a different encoder recipe. It is not automatically the
   matching filter configuration; align it with the selected task and obtain
   the authors' matching artifact/config if available.
2. The paper discusses a regression task; this particular tracking config
   enables object-valid and hit-mask tasks only. Record the author's checked-in
   recipe faithfully and resolve this difference before claiming complete
   paper reproduction. Do not silently add or omit heads based on memory.

For B/C, share the same hit-filter configuration/checkpoint and working point.
Change only the tracking hit encoder's neighbourhood rule for C. Remap the
original module-map edges to the retained hits when filtering is enabled.
Include the front-end cost and losses in both full-pipeline reports.

## GLOW alternative

Upstream exposes tag `clic-paper`, resolving to
`fb903901c13dec287f2124e14ff6885f964fa3ba` (2025-08-11, "update clic").
The [GLOW paper](https://arxiv.org/html/2508.20092v1) cites software DOI
`10.5281/zenodo.16880940`. The Zenodo record was unavailable during inspection,
so its equivalence to this tag is not established.

GLOW's public task consumes reconstructed tracks and calorimeter clusters.
The author-matched TrackML tracking configuration is the closer anchor for
our hit-to-track study. Retain GLOW as a documented alternative rather than
mixing its particle-flow tasks into the tracking baseline.
