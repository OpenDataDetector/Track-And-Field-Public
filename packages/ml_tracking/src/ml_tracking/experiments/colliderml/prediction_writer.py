"""Write ColliderML MaskFormer predictions in tracking_core's canonical format.

Assignment policies (`CanonicalPredictionWriter(assignment_policy=...)`):

- `shared` (default from 2026-11-20): the upstream hepattn rule. Every query with object probability >=
  object_threshold is a track, and every hit with mask probability >= mask_threshold in that query is on it.
  A hit may be on several tracks (a shared hit): it then has one row per track, the same hit_id with different
  predicted_track_id. Hits on no track have one row with -1.
- `legacy`: exclusive. Each hit goes to the valid query with its highest mask probability, if that probability is
  >= mask_threshold. This was the default (and the paper predictions) before 2026-11-20; it is not part of
  upstream hepattn.
- `object_weighted`: exclusive. Ranks valid queries by mask probability times object probability, and drops queries
  with fewer than 3 hits above mask_threshold.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import polars as pl
import torch
from lightning import Callback
from tracking_core.schema import RunMeta, write_predictions

SHARED = 'shared'
EXCLUSIVE_POLICIES = ('legacy', 'object_weighted')
ASSIGNMENT_POLICIES = (SHARED, *EXCLUSIVE_POLICIES)
DEFAULT_ASSIGNMENT_POLICY = SHARED
SCORE_SEMANTICS = {
    SHARED: 'Mask probability of this (hit, query) pair; one row per pair.',
    'legacy': 'Winning raw mask probability; assignment policy controls ranking.',
    'object_weighted': 'Winning raw mask probability; assignment policy controls ranking.',
}


def shared_assignments(object_probs, mask_probs, object_threshold, mask_threshold):
    """Upstream hepattn rule: every (hit, query) pair with a valid query and mask prob >= mask_threshold.

    Returns (hit_index, track, score): hit_index indexes the last axis of mask_probs, track is the query index.
    """
    valid = torch.nonzero(object_probs >= object_threshold, as_tuple=False).flatten()
    values = mask_probs[valid]
    local_query, hit_index = torch.nonzero(values >= mask_threshold, as_tuple=True)
    return hit_index, valid[local_query].to(torch.int64), values[local_query, hit_index].to(torch.float32)


def assign_hits(object_probs, mask_probs, object_threshold, mask_threshold, policy='legacy'):
    """Exclusive assignment (one track per hit) without truth; scores retain the winning mask probability."""
    if policy == SHARED:
        raise ValueError('assign_hits is exclusive; use shared_assignments for the shared policy.')
    if policy not in EXCLUSIVE_POLICIES:
        raise ValueError('Unknown hit-assignment policy.')
    valid_queries = object_probs >= object_threshold
    if policy == 'object_weighted':
        valid_queries &= (mask_probs >= mask_threshold).sum(-1) >= 3
    n_hits = mask_probs.shape[-1]
    assignments = torch.full((n_hits,), -1, dtype=torch.int64, device=mask_probs.device)
    scores = torch.full((n_hits,), torch.nan, dtype=torch.float32, device=mask_probs.device)
    if bool(valid_queries.any()) and n_hits:
        indices = torch.nonzero(valid_queries, as_tuple=False).flatten()
        values = mask_probs[valid_queries]
        if policy == 'legacy':
            winning_scores, local_indices = values.max(dim=0)
            assigned = winning_scores >= mask_threshold
        else:
            ranking = values * object_probs[valid_queries, None]
            ranking = ranking.masked_fill(values < mask_threshold, -torch.inf)
            maximum, local_indices = ranking.max(dim=0)
            assigned = torch.isfinite(maximum)
            winning_scores = values[local_indices, torch.arange(n_hits, device=values.device)]
        assignments[assigned] = indices[local_indices[assigned]]
        scores[assigned] = winning_scores[assigned]
    return assignments, scores


class CanonicalPredictionWriter(Callback):
    """Convert query classification and hit-mask probabilities to tracks.

    A query with object probability >= `object_threshold` is a track; its hits are those with mask probability
    >= `mask_threshold`, resolved between tracks by `assignment_policy` (shared: a hit may be on several tracks).
    Use it as a Lightning prediction callback, or call add_batch and write directly.
    """

    def __init__(
        self,
        out_dir: str,
        object_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        assignment_policy: str = DEFAULT_ASSIGNMENT_POLICY,
    ):
        super().__init__()
        if not 0.0 <= object_threshold <= 1.0:
            raise ValueError("object_threshold must be in [0, 1]")
        if not 0.0 <= mask_threshold <= 1.0:
            raise ValueError("mask_threshold must be in [0, 1]")
        self.out_dir = Path(out_dir)
        self.object_threshold = object_threshold
        self.mask_threshold = mask_threshold
        if assignment_policy not in ASSIGNMENT_POLICIES:
            raise ValueError('Unknown hit-assignment policy.')
        self.assignment_policy = assignment_policy
        self._frames: list[pl.DataFrame] = []

    def on_predict_start(self, trainer, pl_module) -> None:
        """Lightning hook: start with no tracks."""
        self._frames = []

    @staticmethod
    def _final_predictions(outputs: dict) -> dict:
        predictions = outputs.get("preds", outputs)
        if "final" in predictions:
            predictions = predictions["final"]
        return predictions

    @staticmethod
    def _find_probabilities(predictions: dict) -> tuple[torch.Tensor, torch.Tensor]:
        values = [value for task in predictions.values() if isinstance(task, dict) for value in task.items()]
        object_probs = [value for key, value in values if key.endswith("_valid_prob") and "_sihit_" not in key]
        mask_probs = [value for key, value in values if key.endswith("_sihit_valid_prob")]
        if len(object_probs) != 1 or len(mask_probs) != 1:
            raise KeyError(
                "expected exactly one query validity probability and one sihit mask probability "
                f"in final predictions; found {len(object_probs)} and {len(mask_probs)}"
            )
        return object_probs[0], mask_probs[0]

    def add_batch(self, outputs: dict, batch: tuple[dict, dict]) -> None:
        """Convert and accumulate a prediction batch (public for focused tests)."""
        inputs, targets = batch
        object_probs, mask_probs = self._find_probabilities(self._final_predictions(outputs))
        event_ids = targets["event_id"].reshape(-1)
        hit_valid = inputs.get("sihit_valid")

        for batch_index, event_id in enumerate(event_ids):
            event_masks = mask_probs[batch_index].detach().float().cpu()
            n_hits = int(hit_valid[batch_index].sum().item()) if hit_valid is not None else event_masks.shape[-1]
            event_masks = event_masks[:, :n_hits]
            event_objects = object_probs[batch_index].detach().float().cpu()
            original_hit_ids = inputs.get("sihit_original_hit_id")
            if original_hit_ids is None:
                event_hit_ids = torch.arange(n_hits)
            else:
                event_hit_ids = original_hit_ids[batch_index, :n_hits].detach().cpu().long()

            raw_ids = None
            if "raw_hit_ids" in inputs:
                raw_ids = inputs["raw_hit_ids"][batch_index].detach().cpu().long()
                raw_positions = self._raw_positions(raw_ids, event_hit_ids)

            if self.assignment_policy == SHARED:
                hit_index, tracks, scores = shared_assignments(
                    event_objects, event_masks, self.object_threshold, self.mask_threshold
                )
                hit_ids = event_hit_ids[hit_index]
                # Hits on no track (retained or, with raw_hit_ids, filtered out) get one -1 row each.
                universe = raw_ids if raw_ids is not None else event_hit_ids
                free = universe[~torch.isin(universe, hit_ids)]
                hit_ids = torch.cat([hit_ids, free])
                assignments = torch.cat([tracks, torch.full((len(free),), -1, dtype=torch.int64)])
                scores = torch.cat([scores, torch.full((len(free),), torch.nan, dtype=torch.float32)])
                event_hit_ids, n_rows = hit_ids, len(hit_ids)
            else:
                assignments, scores = assign_hits(
                    event_objects, event_masks, self.object_threshold, self.mask_threshold, self.assignment_policy
                )
                n_rows = n_hits
                if raw_ids is not None:
                    full_assignments = torch.full((len(raw_ids),), -1, dtype=torch.int64)
                    full_scores = torch.full((len(raw_ids),), torch.nan, dtype=torch.float32)
                    full_assignments[raw_positions] = assignments
                    full_scores[raw_positions] = scores
                    assignments, scores, event_hit_ids = full_assignments, full_scores, raw_ids
                    n_rows = len(raw_ids)

            self._frames.append(
                pl.DataFrame(
                    {
                        "event_id": pl.Series([int(event_id)] * n_rows, dtype=pl.UInt64),
                        "hit_id": pl.Series(
                            event_hit_ids.numpy(),
                            dtype=pl.UInt64,
                        ),
                        "predicted_track_id": pl.Series(assignments.numpy(), dtype=pl.Int64),
                        "score": pl.Series(scores.numpy(), dtype=pl.Float32),
                    }
                )
            )

    @staticmethod
    def _raw_positions(raw_ids: torch.Tensor, event_hit_ids: torch.Tensor) -> torch.Tensor:
        """Index into raw_ids of each retained hit; raises unless retained hits are a unique subset of unique raw hits."""
        sorted_ids, order = raw_ids.sort()
        if len(torch.unique(raw_ids)) != len(raw_ids):
            raise ValueError("Raw hit IDs must be unique.")
        positions = torch.searchsorted(sorted_ids, event_hit_ids)
        if bool((positions >= len(raw_ids)).any()):
            raise ValueError("Retained hit is absent from the raw event.")
        if not torch.equal(sorted_ids[positions], event_hit_ids):
            raise ValueError("Retained hit is absent from the raw event.")
        if len(torch.unique(event_hit_ids)) != len(event_hit_ids):
            raise ValueError("Retained hit IDs must be unique.")
        return order[positions]

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        """Lightning hook: add the tracks of one batch (add_batch)."""
        self.add_batch(outputs, batch)

    def on_predict_end(self, trainer, pl_module) -> None:
        """Lightning hook: write every collected track to `out_dir` (single process only)."""
        if getattr(trainer, "world_size", 1) > 1:
            raise NotImplementedError("CanonicalPredictionWriter is single-process only; run predict with devices=1")
        ckpt_path = getattr(trainer, "ckpt_path", None)
        config = {"object_threshold": self.object_threshold, "mask_threshold": self.mask_threshold}
        if ckpt_path:
            config["ckpt_path"] = str(ckpt_path)
        meta = RunMeta(
            run_id=str(uuid4()),
            implementation="ml_tracking:colliderml_maskformer",
            config=config,
            wrote_at=datetime.now(UTC).isoformat(),
        )
        self.write(meta)

    def to_frame(self) -> pl.DataFrame:
        """Return canonical rows for validation aggregation without writing intermediate files."""
        return (
            pl.concat(self._frames)
            if self._frames
            else pl.DataFrame(
                schema={"event_id": pl.UInt64, "hit_id": pl.UInt64, "predicted_track_id": pl.Int64, "score": pl.Float32}
            )
        )

    def write(self, meta: RunMeta) -> Path:
        """Flush accumulated predictions with caller-supplied provenance."""
        if meta.config.get('assignment_policy', self.assignment_policy) != self.assignment_policy:
            raise ValueError('Metadata disagrees with the assignment policy actually used.')
        meta = replace(
            meta,
            config={
                **meta.config,
                'assignment_policy': self.assignment_policy,
                'minimum_proposal_mask_hits': 3 if self.assignment_policy == 'object_weighted' else 0,
                'score_semantics': SCORE_SEMANTICS[self.assignment_policy],
            },
        )
        return write_predictions(self.to_frame(), self.out_dir, meta)
