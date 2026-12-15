"""Explicit curriculum weight transfer, distinct from resuming training state."""

import hashlib
from pathlib import Path

import torch

from .checkpoint_format import contents


def initialize_weights(model, checkpoint, config, *, expand_queries=False):
    checkpoint = Path(checkpoint)
    # Hash and load the same inode even if a producer atomically replaces its
    # checkpoint path. The next-stage optimizer/scheduler/RNG are never loaded.
    with checkpoint.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=False)
    source, source_step, source_weights = contents(state)
    if source.get("contiguous_decoder_masks", True) != config.get("contiguous_decoder_masks", True):
        raise ValueError("Initialization cannot silently switch decoder attention implementations.")
    keys = ("mode", "dim", "encoder_layers", "decoder_layers", "backend", "truth_scope")
    for key in keys:
        if source.get(key) != config.get(key):
            raise ValueError(f"Curriculum initialization requires matching {key}.")
    source_queries = source["cache_config"]["queries"]
    target_queries = config["cache_config"]["queries"]
    if source_queries != target_queries and not (expand_queries and target_queries > source_queries):
        raise ValueError("Curriculum initialization must preserve query capacity unless expansion is explicit.")
    if source.get("scope") != "complete_events" or config.get("scope") != "complete_events":
        raise ValueError("Curriculum weight transfer requires complete collision-selected events.")
    transferred = dict(source_weights)
    destination = model.state_dict()
    if transferred.keys() != destination.keys():
        raise ValueError("Curriculum state tensor names differ.")
    expansion = None
    if target_queries > source_queries:
        key = "decoder.initial_queries"
        if key not in transferred:
            raise ValueError("Query expansion requires the author decoder.initial_queries parameter.")
        old, fresh = transferred[key], destination[key]
        if (
            old.ndim != 2
            or fresh.ndim != 2
            or old.shape[0] != source_queries
            or fresh.shape[0] != target_queries
            or old.shape[1] != fresh.shape[1]
        ):
            raise ValueError("Decoder query tensor shapes disagree with declared capacities.")
        expanded = fresh.detach().clone()
        expanded[:source_queries].copy_(old)
        transferred[key] = expanded
        expansion = {
            "parameter": key,
            "source_queries": source_queries,
            "target_queries": target_queries,
            "policy": "preserve learned prefix; retain freshly seeded additional rows",
            "target_seed": config.get("seed"),
            "prediction_equivalence": False,
        }
    # Validate every shape before copying anything into the destination model.
    if any(value.shape != destination[key].shape for key, value in transferred.items()):
        raise ValueError("Curriculum state tensor shapes differ outside the permitted query expansion.")
    provenance = {
        "kind": "weights_only",
        "checkpoint": str(checkpoint),
        "sha256": checksum,
        "source_step": source_step,
        "source_cache": source["cache"],
        "source_target_vertices": source["cache_config"].get("target_vertices"),
        "target_vertices": config["cache_config"].get("target_vertices"),
        "optimizer_scheduler_rng": "fresh next-stage state; not restored from source",
        "prior_initialization": source.get("initialization"),
        "query_expansion": expansion,
        "decoder_chunk_rows": {
            "source": source.get("decoder_chunk_rows", 0),
            "target": config.get("decoder_chunk_rows", 0),
        },
    }
    model.load_state_dict(transferred, strict=True)
    return provenance
