"""Dump the encoder attention matrices of one event for a trained tracker.

No hook exists upstream, so this script swaps the kernels for equivalents that
keep the softmax weights:

* vanilla (flash phi-window): the flash call is replaced by an explicit masked
  softmax on the same wrap-replicated sequence, with window |i-j| <= W/2 (the
  flash semantics). Rows/columns are folded back to the N event hits.
* hybrid graph layers: `edge_attention` already materialises per-edge weights;
  a capturing copy replaces both the eager and compiled names.
* hybrid union layers: `UnionAttention.forward` is replaced by a masked softmax.
* angle / graph_angle (AngleEncoder, either mode): every layer is a union layer
  and is captured the same way; the patch is chosen by encoder type, not mode.

Everything is stored in phi-sorted index space (the order the encoder sees).
Run in the ml_tracking environment: mltr-attention-dump ...
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from hepattn.models import attention as upstream_attention

from ml_tracking.experiments.colliderml import graph_attention

from ..train.loop import move
from .checkpoint import load_model

CAPTURE: dict = {"layers": [], "encoder_attn_ids": set(), "half_window": None}


def encoder_attention_modules(encoder):
    mods = []
    for wrapped in encoder.layers:
        layer = wrapped.layer if isinstance(wrapped, graph_attention.CheckpointLayer) else wrapped
        mods.append(layer.attn.fn)
    return mods


def masked_softmax_rows(q, k, allowed_fn, chunk=512):
    """q,k: (H, S, Dh). allowed_fn(row_start, row_stop) -> bool (rows, S). Returns (H, S, S) fp32 probs."""
    heads, seq, dh = q.shape
    out = torch.empty((heads, seq, seq), dtype=torch.float32, device=q.device)
    scale = 1.0 / math.sqrt(dh)
    for start in range(0, seq, chunk):
        stop = min(start + chunk, seq)
        scores = torch.einsum("hqd,hkd->hqk", q[:, start:stop].float(), k.float()) * scale
        scores = scores.masked_fill(~allowed_fn(start, stop).unsqueeze(0), float("-inf"))
        out[:, start:stop] = torch.softmax(scores, dim=-1)
    return out


def patch_vanilla(half_window: int):
    """Replace flash attention in the encoder by an explicit windowed softmax that records weights."""
    original = upstream_attention.Attention.forward

    def forward(
        self,
        q,
        kv=None,
        attn_mask=None,
        kv_mask=None,
        q_mask=None,
        attn_bias=None,
        initial_values=None,
        score_mod=None,
        **kwargs,
    ):
        if self.attn_type != "flash" or id(self) not in CAPTURE["encoder_attn_ids"] or kv is not None:
            return original(
                self,
                q,
                kv,
                attn_mask=attn_mask,
                kv_mask=kv_mask,
                q_mask=q_mask,
                attn_bias=attn_bias,
                initial_values=initial_values,
                score_mod=score_mod,
                **kwargs,
            )
        qh, kh, vh = self._prepare_qkv(q, None, initial_values)  # flash layout (B, S, H, Dh)
        assert qh.shape[0] == 1
        qh, kh, vh = (t[0].transpose(0, 1) for t in (qh, kh, vh))  # (H, S, Dh)
        seq = qh.shape[1]
        idx = torch.arange(seq, device=qh.device)

        def allowed(start, stop):
            rows = idx[start:stop, None]
            return (idx[None, :] - rows).abs() <= half_window

        probs = masked_softmax_rows(qh, kh, allowed)
        CAPTURE["layers"].append({"kind": "window", "probs": probs})
        out = torch.einsum("hqk,hkd->hqd", probs, vh.float()).to(vh.dtype)  # (H, S, Dh)
        out = out.transpose(0, 1).unsqueeze(0)  # (1, S, H, Dh) flash layout
        return self.out_proj(self.recombine_heads(out))

    upstream_attention.Attention.forward = forward
    return lambda: setattr(upstream_attention.Attention, "forward", original)


def patch_hybrid():
    original_edge = graph_attention.edge_attention
    original_compiled = graph_attention.compiled_edge_attention
    original_union = graph_attention.UnionAttention.forward

    def edge_attention(q, k, v, edges):
        source, target = edges
        scores = (q[source].float() * k[target].float()).sum(-1) / math.sqrt(q.shape[-1])
        index = source.unsqueeze(-1).expand_as(scores)
        maximum = torch.full((q.shape[0], q.shape[1]), -torch.inf, device=q.device, dtype=torch.float32)
        maximum.scatter_reduce_(0, index, scores.detach(), reduce="amax", include_self=True)
        weights = torch.exp(scores - maximum[source])
        denominator = torch.zeros_like(maximum).scatter_add_(0, index, weights)
        weights = weights / denominator[source].clamp_min(1e-20)
        CAPTURE["layers"].append({"kind": "graph", "edges": edges.clone(), "weights": weights.clone()})  # (E, H)
        result = torch.zeros(v.shape, device=v.device, dtype=torch.float32)
        result.index_add_(0, source, weights.unsqueeze(-1) * v[target].float())
        return result.to(v.dtype)

    def union_forward(self, q, kv=None, edge_index=None, initial_values=None, kv_mask=None, attn_mask=None, **kwargs):
        qh, kh, vh = self._prepare_qkv(q, None, initial_values)  # torch layout (1, H, S, Dh)
        qh, kh, vh = qh[0], kh[0], vh[0]
        probs = masked_softmax_rows(qh, kh, lambda a, b: attn_mask[a:b])
        CAPTURE["layers"].append({"kind": "union", "probs": probs})
        out = torch.einsum("hqk,hkd->hqd", probs, vh.float()).to(vh.dtype).unsqueeze(0)
        return self.out_proj(self.recombine_heads(out))

    graph_attention.edge_attention = edge_attention
    graph_attention.compiled_edge_attention = edge_attention
    graph_attention.UnionAttention.forward = union_forward

    def restore():
        graph_attention.edge_attention = original_edge
        graph_attention.compiled_edge_attention = original_compiled
        graph_attention.UnionAttention.forward = original_union

    return restore


def dense_from_layer(layer, n: int, half_window: int | None):
    """Return (H, n, n) fp32 attention in phi-sorted space, plus the boolean allowed mask (n, n)."""
    if layer["kind"] == "graph":
        src, dst = layer["edges"]
        w = layer["weights"]  # (E, H)
        dense = torch.zeros((w.shape[1], n, n), dtype=torch.float32, device=w.device)
        dense[:, src, dst] = w.t()
        allowed = torch.zeros((n, n), dtype=torch.bool, device=w.device)
        allowed[src, dst] = True
        return dense, allowed
    probs = layer["probs"]
    if layer["kind"] == "window":
        # rows: central block; columns: fold the replicated sequence back onto the n hits
        rows = probs[:, half_window : half_window + n]  # (H, n, S)
        s = rows.shape[-1]
        col = (torch.arange(s, device=probs.device) - half_window) % n
        dense = torch.zeros((rows.shape[0], n, n), dtype=torch.float32, device=probs.device)
        dense.index_add_(2, col, rows)
        allowed = dense.sum(0) > 0
        return dense, allowed
    allowed = probs.sum(0) > 0
    return probs, allowed


def block_mean(mat: torch.Tensor, bins: int) -> np.ndarray:
    n = mat.shape[-1]
    edges = torch.linspace(0, n, bins + 1).long()
    out = torch.zeros((bins, bins), dtype=torch.float32)
    rows = torch.zeros((bins, n), dtype=torch.float32, device=mat.device)
    for i in range(bins):
        rows[i] = mat[edges[i] : edges[i + 1]].float().mean(0)
    for j in range(bins):
        out[:, j] = rows[:, edges[j] : edges[j + 1]].mean(1).cpu()
    return out.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--event", required=True, type=Path, help="prepared validation-XXXX.pt")
    ap.add_argument("--out", required=True, type=Path, help="output .npz")
    ap.add_argument("--label", required=True)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--bins", type=int, default=512)
    ap.add_argument("--full-layers", default="0,5,11", help="layers whose full head-mean matrix is saved (fp16)")
    ap.add_argument("--query-hits", type=int, default=4, help="number of on-track query hits whose full rows are saved")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, config, step = load_model(args.checkpoint, args.device)
    half = args.window // 2
    CAPTURE["half_window"] = half
    CAPTURE["encoder_attn_ids"] = {id(m) for m in encoder_attention_modules(model.encoder)}
    # The angular window (either mode) runs on the union machinery, so patch by encoder type.
    dense_masked = isinstance(model.encoder, graph_attention.GraphEncoder)
    restore = patch_hybrid() if dense_masked else patch_vanilla(half)

    inputs, targets = move(torch.load(args.event, mmap=True, weights_only=True), args.device)
    n = inputs["sihit_valid"].shape[1]
    phi = inputs["sihit_phi"][0]
    perm = torch.argsort(phi)  # the encoder's sort (non-stable, as upstream)
    with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
        model(inputs)
    restore()
    layers = CAPTURE["layers"]
    print(
        f"{args.label}: step {step}, {n} hits, captured {len(layers)} encoder layers ({[layer['kind'] for layer in layers]})"
    )

    # truth in phi-sorted space: particle index per hit (-1 = none)
    masks = targets["particle_sihit_valid"][0]  # (P, N)
    hit_particle = torch.full((n,), -1, dtype=torch.long, device=args.device)
    pidx, hidx = masks.nonzero(as_tuple=True)
    hit_particle[hidx] = pidx
    hit_particle = hit_particle[perm]
    on_valid = targets["sihit_on_valid_particle"][0][perm]
    same = (hit_particle[:, None] == hit_particle[None, :]) & (hit_particle[:, None] >= 0)
    same.fill_diagonal_(False)
    eye = torch.eye(n, dtype=torch.bool, device=args.device)
    rank = torch.arange(n, device=args.device)
    near = ((rank[:, None] - rank[None, :]).abs() <= 8) | ((rank[:, None] - rank[None, :]).abs() >= n - 8)
    near &= ~eye

    # query hits: the first hit (in phi rank) of the first few particles with >= 5 hits
    counts = torch.bincount(hit_particle[hit_particle >= 0], minlength=masks.shape[0])
    chosen_particles = torch.nonzero(counts >= 5)[: args.query_hits, 0]
    query_ranks = [
        int(torch.nonzero(hit_particle == p)[len(torch.nonzero(hit_particle == p)) // 2, 0]) for p in chosen_particles
    ]

    full_layers = {int(x) for x in args.full_layers.split(",") if x}
    stats = {
        k: []
        for k in [
            "self",
            "same_particle",
            "same_particle_baseline",
            "near8",
            "eff_keys",
            "allowed_per_row",
            "max_weight",
        ]
    }
    head_stats = {k: [] for k in ["self", "same_particle", "eff_keys"]}
    binned, full, allowed_binned = [], {}, None
    query_rows = np.zeros((len(layers), len(query_ranks), n), dtype=np.float32)
    for li, layer in enumerate(layers):
        dense, allowed = dense_from_layer(layer, n, half)  # (H, n, n), (n, n)
        mean = dense.mean(0)
        if allowed_binned is None:
            allowed_binned = block_mean(allowed.float(), args.bins)
            allowed_rowsum = allowed.sum(1).cpu().numpy()
            allowed_same_rowsum = (allowed & same).sum(1).cpu().numpy()
            stats["allowed_per_row"] = float(allowed.sum(1).float().mean())
        rowsum = mean.sum(1)
        assert torch.allclose(rowsum, torch.ones_like(rowsum), atol=1e-3), (
            f"layer {li} rows do not sum to one: {rowsum.min()} {rowsum.max()}"
        )
        ent = -(mean.clamp_min(1e-30) * mean.clamp_min(1e-30).log()).sum(1)
        on = on_valid
        stats["self"].append(float(mean.diagonal().mean()))
        stats["same_particle"].append(float((mean * same).sum(1)[on].mean()))
        stats["same_particle_baseline"].append(
            float(((allowed & same).sum(1).float() / allowed.sum(1).float())[on].mean())
        )
        stats["near8"].append(float((mean * near).sum(1).mean()))
        stats["eff_keys"].append(float(ent.exp().mean()))
        stats["max_weight"].append(float(mean.max(1).values.mean()))
        hent = -(dense.clamp_min(1e-30) * dense.clamp_min(1e-30).log()).sum(2)
        head_stats["self"].append(dense.diagonal(dim1=1, dim2=2).mean(1).cpu().numpy())
        head_stats["same_particle"].append(((dense * same).sum(2)[:, on]).mean(1).cpu().numpy())
        head_stats["eff_keys"].append(hent.exp().mean(1).cpu().numpy())
        binned.append(block_mean(mean, args.bins))
        if li in full_layers:
            full[f"full_layer{li}"] = mean.half().cpu().numpy()
        query_rows[li] = mean[query_ranks].cpu().numpy()
        del dense, mean
    sorted_geo = {k: inputs[f"sihit_{k}"][0][perm].cpu().numpy() for k in ["x", "y", "z", "r", "phi", "eta"]}
    np.savez_compressed(
        args.out,
        label=args.label,
        checkpoint=str(args.checkpoint),
        step=step,
        event=str(args.event),
        n_hits=n,
        mode=config["mode"],
        repair=json.dumps(config.get("repair")),
        kinds=np.array([layer["kind"] for layer in layers]),
        binned=np.stack(binned),
        allowed_binned=allowed_binned,
        allowed_per_row=stats.pop("allowed_per_row"),
        allowed_rowsum=allowed_rowsum,
        allowed_same_rowsum=allowed_same_rowsum,
        hit_particle=hit_particle.cpu().numpy(),
        on_valid=on_valid.cpu().numpy(),
        perm=perm.cpu().numpy(),
        query_ranks=np.array(query_ranks),
        query_rows=query_rows,
        **{f"stat_{k}": np.array(v) for k, v in stats.items()},
        **{f"head_{k}": np.stack(v) for k, v in head_stats.items()},
        **{f"geo_{k}": v for k, v in sorted_geo.items()},
        **full,
    )
    print(json.dumps({k: [round(x, 4) for x in v] for k, v in stats.items()}, indent=1))


if __name__ == "__main__":
    main()
