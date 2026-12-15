"""Build each MaskFormer tracker of the paper from its released run plan and print its size; with --checkpoint, load
released weights into the tracker of one plan.

    python examples/paper_models.py
    python scripts/models.py fetch checkpoint.maskformer.pl_eg_pu200_ext84k
    python examples/paper_models.py --model GraphMF --checkpoint <path printed by the fetch>

The trackers are built with the CPU attention backend ("torch"); the plans record "flash", which needs a GPU.
"""

import argparse

import torch
from ml_tracking.experiments.colliderml.pilot.infer.checkpoint import read_checkpoint
from ml_tracking.models import PAPER_PLANS, build_tracker, read_plan

# Plan keys that fix the architecture; the plan stored in the checkpoint must agree with the released plan on these.
ARCHITECTURE = ("mode", "dim", "encoder_layers", "decoder_layers", "encoder_mask", "repair", "maskformer", "blocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(PAPER_PLANS), help="build only this tracker (default: all)")
    parser.add_argument("--checkpoint", help="released checkpoint of --model to load strictly into the tracker")
    parser.add_argument("--backend", default="torch", help="hepattn attention backend (default: torch, CPU)")
    args = parser.parse_args()
    if args.checkpoint and not args.model:
        parser.error("--checkpoint needs --model")

    for model in [args.model] if args.model else PAPER_PLANS:
        plan = read_plan(PAPER_PLANS[model])
        tracker = build_tracker(plan, backend=args.backend)
        parameters = sum(p.numel() for p in tracker.parameters())
        print(f"{model:24s} {PAPER_PLANS[model]:34s} {parameters:>12,d} parameters")
        if args.checkpoint:
            checkpoint = read_checkpoint(args.checkpoint)
            recorded = checkpoint["config"]
            if any(recorded.get(key) != plan.get(key) for key in ARCHITECTURE):
                raise SystemExit(
                    f"{args.checkpoint} does not record the architecture of {model} ({PAPER_PLANS[model]})"
                )
            tracker.load_state_dict(checkpoint["weights"], strict=True)
            tracker.eval().to("cuda" if torch.cuda.is_available() else "cpu")
            print(f"loaded {args.checkpoint}: update {checkpoint['step']}")


if __name__ == "__main__":
    main()
