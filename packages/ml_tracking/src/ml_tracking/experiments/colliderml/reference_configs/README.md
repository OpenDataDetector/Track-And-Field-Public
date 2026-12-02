# Pinned hepattn reference configs

Verbatim copies of two author TrackML configs from the hepattn commit that
`ml_tracking` depends on (see `packages/ml_tracking/pyproject.toml`):

- Upstream: https://github.com/samvanstroud/hepattn
- Commit: `7cfdeebcbede7406cffd72d5df8691ca8f5331f2`
  (PR #213, "config matches paper performance", merged 2025-11-24)
- `tracking.yaml` <- `src/hepattn/experiments/trackml/configs/tracking.yaml`
  (sha256 `3d2a416cc02e5c1727277472c5c04bcb58cbb4312499b96ccac45875be411e8f`)
- `filtering.yaml` <- `src/hepattn/experiments/trackml/configs/filtering.yaml`
  (sha256 `349c1ac584d20c6db8664e2fb523f044207a47063e98d378c22ad7213ceb1708`)

`paper_model.build_model` and `paper_model.build_filter` read the
`model.model.init_args` block of each file and rewrite only the ColliderML
boundary (input fields, query count, task names, checkpointing wrappers). The
`data`, `trainer` and path entries are the authors' and are not used here.

Do not edit these files. To move to another upstream commit, bump the pin in
`pyproject.toml` and copy the files again from that commit.

hepattn is GPL-3.0-or-later; these files carry that license.
