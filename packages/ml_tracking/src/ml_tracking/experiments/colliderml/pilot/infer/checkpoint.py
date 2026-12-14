"""Rebuild a trained tracker from a pilot checkpoint's recorded configuration."""
from pathlib import Path

import torch

from ml_tracking.experiments.colliderml import encoder_blocks, maskformer_options
from ml_tracking.experiments.colliderml.checkpoint_format import contents
from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.repair_model import configure_repair


def checkpoint_of(run_dir: Path) -> Path | None:
    """The newest checkpoint of a run: checkpoint.pt (train.fresh) or checkpoints/last.ckpt (train.lightning_fresh)."""
    for candidate in (run_dir / "checkpoint.pt", run_dir / "checkpoints" / "last.ckpt"):
        if candidate.exists():
            return candidate
    return None


def read_checkpoint(ckpt: Path) -> dict:
    """Plan config, update count and tracker weights of either checkpoint format (checkpoint_format.contents)."""
    config, step, weights = contents(torch.load(ckpt, map_location="cpu", weights_only=False))
    return {"config": config, "step": step, "weights": weights}


DECODER_MASKS = ("contiguous", "as-trained")


def decoder_mask_options(config: dict, decoder_masks: str = "contiguous") -> dict:
    """build_model's decoder attention arguments for a checkpoint config.

    "contiguous" (default) makes the decoder's boolean attention masks contiguous before torch SDPA
    (graph_attention.contiguous_mask_sdpa), so CUDA uses a fused kernel instead of the math path for the transposed
    kv_ca mask. Same weights, same permitted connections; outputs agree up to bf16 rounding. It replaces native row
    chunking (decoder_chunk_rows), which only bounds the math path's memory. "as-trained" rebuilds the decoder
    attention the checkpoint config records (contiguous_decoder_masks, decoder_chunk_rows).
    """
    if decoder_masks not in DECODER_MASKS:
        raise ValueError(f"decoder_masks must be one of {DECODER_MASKS}, got {decoder_masks!r}.")
    if decoder_masks == "contiguous":
        return {"contiguous_decoder_masks": True, "decoder_chunk_rows": 0}
    return {"contiguous_decoder_masks": config.get("contiguous_decoder_masks", True),
            "decoder_chunk_rows": config.get("decoder_chunk_rows", 0)}


def require_flash_attention(what: str) -> None:
    """Stop with an explanation when `what` needs hepattn's windowed flash attention and flash-attn is missing.

    VanillaMF trackers (mode "vanilla", backend "flash") and the window hit filters attend through flash-attn, which
    the lock file does not install; without it hepattn's flash attention function is None and the first forward
    fails with "'NoneType' object is not callable"."""
    from hepattn.models import attention

    if attention.flash_attn_func is None:
        raise SystemExit(f"{what} uses windowed flash attention, which needs the flash-attn package: install a "
                         "flash-attn 2.8 build for the installed torch and CUDA (packages/ml_tracking/README.md).")


def load_model(ckpt: Path, device: str, decoder_masks: str = "contiguous"):
    """Tracker, plan config and update count of a checkpoint; `decoder_masks` as in decoder_mask_options."""
    checkpoint = read_checkpoint(ckpt)
    config, step, weights = checkpoint["config"], checkpoint["step"], checkpoint["weights"]
    if config["mode"] == "vanilla" and config["backend"] == "flash" and torch.device(device).type == "cuda":
        require_flash_attention(f"{Path(ckpt).name} (mode vanilla)")
    model = build_model(mode=config["mode"], num_queries=config["cache_config"]["queries"], dim=config["dim"],
                        encoder_layers=config["encoder_layers"], decoder_layers=config["decoder_layers"],
                        backend=config["backend"], sparse_matching_costs=config.get("sparse_matching_costs", False),
                        **decoder_mask_options(config, decoder_masks),
                        **encoder_mask_arguments(config.get("encoder_mask"), config["mode"]))
    if config.get("repair"):
        configure_repair(model, config["repair"])
    maskformer_options.apply(model, config.get("maskformer"))
    # Forward-changing, parameter-free encoder blocks (dynamic_knn): the strict load below cannot detect a missing one,
    # so they are applied from the config and an unknown key raises.
    encoder_blocks.apply(model, config.get("blocks"))
    model.to(device).eval()
    model.load_state_dict(weights, strict=True)
    return model, config, int(step)
