"""Build the paper's MaskFormer trackers from their released run plans, and load released checkpoints into them.

A run plan (`configs/maskformer/<name>.json`) records the architecture of a released tracker. `build_tracker` turns
a plan into the model: `paper_model.build_model` for the base MaskFormer, then the plan's repair (relational encoder
or geometric attention), MaskFormer options, pT-weighted mask loss, cluster-feature adapter and encoder blocks, in the
order of the trainer (pilot.train.lightning_fresh.build_tracker). `load_tracker` builds the tracker that a checkpoint
records and loads its weights strictly.

    from ml_tracking.models import PAPER_PLANS, build_tracker, load_tracker, read_plan

    plan = read_plan(PAPER_PLANS["GraphMF"])
    model = build_tracker(plan, backend="torch")   # random weights, CPU attention
    model, plan, step = load_tracker("pl_eg_pu200_ext84k.ckpt", "cuda")   # released weights

`python scripts/models.py fetch checkpoint.maskformer.<plan name>` downloads a released checkpoint.
"""
import json
from pathlib import Path

import torch

from ml_tracking.experiments.colliderml import encoder_blocks, maskformer_options, target_weights
from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.pilot.infer.checkpoint import (
    decoder_mask_options,
    read_checkpoint,
    require_flash_attention,
)
from ml_tracking.experiments.colliderml.pilot.train import hit_features
from ml_tracking.experiments.colliderml.repair_model import configure_repair

# The PU200 trackers of the paper's main tables: paper name -> run plan (configs/maskformer/<plan>.json) and
# checkpoint (manifest ID checkpoint.maskformer.<plan>).
PAPER_PLANS = {
    "GraphMF": "pl_eg_pu200_ext84k",
    "RopeMF": "pl_fg_pu200_ext84k",
    "RopeMF, GraphMF filter": "pl_fg_pu200_ft_edgefilter",
    "GraphMF-kNN": "pl_eg_pu200_dynknn_ft63k84k",
    "VanillaMF": "pl_va_pu200_w2048_ft_published",
}
# configs/maskformer of the repository checkout that this package is installed from (uv workspace).
RELEASED_PLANS = Path(__file__).resolve().parents[4] / "configs" / "maskformer"


def read_plan(name: str, directory: Path | str = RELEASED_PLANS) -> dict:
    """The run plan `<directory>/<name>.json`; `name` may also be a path to a plan file."""
    path = Path(name) if str(name).endswith(".json") else Path(directory) / f"{name}.json"
    return json.loads(path.read_text())


def build_tracker(plan: dict, backend: str | None = None, decoder_masks: str = "as-trained"):
    """The untrained tracker that a run plan describes.

    Args:
        plan: a run plan (read_plan) or the config stored in a checkpoint.
        backend: attention backend of hepattn; None keeps the plan's ("flash", which needs a GPU). "torch" runs on CPU.
        decoder_masks: "as-trained" (default) rebuilds the decoder attention the plan records; "contiguous" uses the
            faster contiguous masks of the paper inference (pilot.infer.checkpoint.decoder_mask_options).
    """
    model = build_model(mode=plan["mode"], num_queries=plan["cache_config"]["queries"], dim=plan["dim"],
                        encoder_layers=plan["encoder_layers"], decoder_layers=plan["decoder_layers"],
                        backend=backend or plan["backend"], sparse_matching_costs=plan.get("sparse_matching_costs", False),
                        **decoder_mask_options(plan, decoder_masks),
                        **encoder_mask_arguments(plan.get("encoder_mask"), plan["mode"]))
    if plan.get("repair"):
        configure_repair(model, plan["repair"])
    maskformer_options.apply(model, plan.get("maskformer"))
    if plan.get("switches"):  # pT-weighted mask loss: changes the training loss only, adds no parameter
        target_weights.apply(model, plan["switches"])
    if plan.get("hit_features"):  # cluster-feature adapter of the hit input net, initialised from the plan's seed
        hit_features.apply(model, plan["hit_features"], plan["seed"], plan["dim"])
    encoder_blocks.apply(model, plan.get("blocks"))
    return model


def load_tracker(checkpoint: Path | str, device: str = "cpu", decoder_masks: str = "contiguous"):
    """Tracker with the weights of a checkpoint (strict load), the plan the checkpoint records and its update count.

    The tracker is built by build_tracker from the plan stored in the checkpoint, with the plan's attention backend,
    so the cluster-feature trackers load as well. `decoder_masks` as in build_tracker; the default is the contiguous
    masks of the paper inference.
    """
    checkpoint = Path(checkpoint)
    contents = read_checkpoint(checkpoint)
    plan, step = contents["config"], int(contents["step"])
    if plan["mode"] == "vanilla" and plan["backend"] == "flash" and torch.device(device).type == "cuda":
        require_flash_attention(f"{checkpoint.name} (mode vanilla)")
    model = build_tracker(plan, decoder_masks=decoder_masks).to(device).eval()
    model.load_state_dict(contents["weights"], strict=True)
    return model, plan, step
