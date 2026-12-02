"""Construct the pinned author's model with explicit ColliderML boundary changes."""
import importlib
import math
from copy import deepcopy
from functools import partial
from importlib import resources

import torch
import yaml
from hepattn.models import Encoder, HitFilter, MaskFormerDecoder
from hepattn.models.attention import Attention
from torch import nn

from .angle_window import DEFAULT_MAX_DENSE_HITS, AngleEncoder
from .graph_attention import (
    GRAPH,
    HIT_COORDINATES,
    CheckpointedDecoderLayer,
    CheckpointLayer,
    GraphAwareMaskFormer,
    GraphEncoder,
    contiguous_mask_sdpa,
)
from .graph_data import FEATURES
from .reference_window import WrappedTorchEncoder


def reference_config(name):
    """Author TrackML config copied verbatim from the pinned hepattn commit (see reference_configs/README.md)."""
    text = resources.files(__package__).joinpath("reference_configs", name).read_text()
    return yaml.safe_load(text)


def instantiate(value):
    if isinstance(value, list):
        return [instantiate(item) for item in value]
    if isinstance(value, dict):
        if "class_path" in value:
            module, name = value["class_path"].rsplit(".", 1)
            cls = getattr(importlib.import_module(module), name)
            return cls(**{key: instantiate(item) for key, item in value.get("init_args", {}).items()})
        return {key: instantiate(item) for key, item in value.items()}
    return value


ENCODER_MASK_KINDS = {"window": {"size"}, "full": set(), "graph": {"hops"}, "graph_window": {"hops", "size"},
                      "angle": {"half_width"}, "graph_angle": {"hops", "half_width"}}
VANILLA_MASK_KINDS = {"window", "full", "angle"}


def encoder_mask_arguments(encoder_mask, mode):
    """Translate a plan-level `encoder_mask` into build_model keyword arguments.

    Absent (None) keeps the historical behaviour of `mode` untouched. Every kind
    fixes the attention pattern of all encoder layers from a fresh start:
    window/full use the vanilla flash path, graph/graph_window the hybrid one.
    angle (vanilla, no graph) and graph_angle (hybrid) use a fixed angular phi
    window of `half_width` radians through the dense masked SDPA path.
    """
    if encoder_mask is None:
        return {}
    kind = encoder_mask.get("kind")
    if kind not in ENCODER_MASK_KINDS or set(encoder_mask) - {"kind"} != ENCODER_MASK_KINDS[kind]:
        raise ValueError(f"Encoder mask {encoder_mask} must be one of {ENCODER_MASK_KINDS}.")
    expected_mode = "vanilla" if kind in VANILLA_MASK_KINDS else "hybrid"
    if mode != expected_mode:
        raise ValueError(f"Encoder mask kind {kind} requires mode {expected_mode}.")
    size, hops, half_width = encoder_mask.get("size"), encoder_mask.get("hops"), encoder_mask.get("half_width")
    if size is not None and (int(size) != size or size < 2 or size % 2):
        raise ValueError("Window size must be an even integer of at least two ranks.")
    if hops is not None and (int(hops) != hops or hops < 1):
        raise ValueError("Graph hops must be a positive integer.")
    if half_width is not None and (isinstance(half_width, bool) or not 0 < float(half_width) <= math.pi):
        raise ValueError("Angular half width must be a number in (0, pi] radians.")
    if kind == "window":
        return {"window_size": int(size)}
    if kind == "full":
        return {"window_size": None}
    if kind == "graph":
        return {"graph_hops": int(hops)}
    if kind == "angle":
        return {"angle_half_width": float(half_width)}
    if kind == "graph_angle":
        return {"graph_hops": int(hops), "angle_half_width": float(half_width)}
    return {"graph_hops": int(hops), "union_window_size": int(size)}


def build_model(mode="vanilla", num_queries=2100, dim=256, encoder_layers=12,
                decoder_layers=8, window_size=512, backend="flash", checkpoint_encoder=True,
                checkpoint_decoder=True, checkpoint_losses=True, contiguous_decoder_masks=False,
                unified_single_input=True, sparse_matching_costs=False, assignment_solver="scipy", decoder_chunk_rows=0,
                graph_hops=1, union_window_size=None, angle_half_width=None, max_dense_hits=DEFAULT_MAX_DENSE_HITS):
    if decoder_chunk_rows < 0 or (decoder_chunk_rows and contiguous_decoder_masks):
        raise ValueError("Native row chunking cannot use the contiguous-mask replacement.")
    if assignment_solver not in {"scipy", "lap1015_late", "lap1015_late64"}:
        raise ValueError("Unknown assignment solver.")
    if assignment_solver == "lap1015_late64":
        from .reference_matcher import register_double_solver
        register_double_solver()
    if sparse_matching_costs and not unified_single_input:
        raise ValueError("Sparse matching cost currently requires the single-input adapter.")
    source = reference_config("tracking.yaml")
    spec = deepcopy(source["model"]["model"]["init_args"])
    inputs = spec["input_nets"]["init_args"]["modules"][0]["init_args"]
    inputs["input_name"] = "sihit"
    inputs["fields"] = list(FEATURES)
    inputs["net"]["init_args"].update(input_size=len(FEATURES), output_size=dim)
    inputs["posenc"]["init_args"].update(input_name="sihit", dim=dim)
    input_nets = instantiate(spec["input_nets"])
    if unified_single_input and len(input_nets) != 1:
        raise ValueError("The unified ColliderML adapter is restricted to a single hit stream.")
    encoder_args = spec["encoder"]["init_args"]
    encoder_args.update(dim=dim, num_layers=encoder_layers)
    if angle_half_width is not None and mode in {"hybrid", "vanilla"}:
        # Fixed angular window (hybrid: in union with the k-hop graph) in every
        # layer through the dense masked SDPA path, fixed before the first update.
        if union_window_size is not None or (mode == "vanilla" and graph_hops != 1):
            raise ValueError("The angular window replaces the rank window; graph hops apply only to the hybrid union.")
        encoder = AngleEncoder(**encoder_args, half_width=angle_half_width, use_graph=mode == "hybrid",
                               hops=graph_hops, max_dense_hits=max_dense_hits)
    elif mode == "hybrid":
        encoder = GraphEncoder(**encoder_args, hops=graph_hops)
        if union_window_size is not None:
            # Graph/window union in every layer, fixed before the first update.
            encoder.configure_window_union(0, union_window_size)
    elif mode == "vanilla":
        if graph_hops != 1 or union_window_size is not None:
            raise ValueError("Graph hops and the graph/window union apply only to the hybrid encoder.")
        encoder_args.update(attn_type=backend, window_size=window_size)
        if window_size is None:
            # Full attention: the pinned flash path passes window (-1, -1) and
            # the sequence must not be wrap-replicated.
            encoder_args.update(window_wrap=False)
        if backend == "torch":
            # Pinned Attention's constructor only accepts a window for FlashAttention.
            # Its Encoder supports a dense window mask for the tiny CPU reference.
            encoder_args.update(window_size=None, window_wrap=False)
            encoder = WrappedTorchEncoder(**encoder_args)
            encoder.window_size = window_size
            encoder.window_wrap = window_size is not None
        else:
            encoder = Encoder(**encoder_args)
    else:
        raise ValueError(f"Unknown model mode: {mode}")
    if checkpoint_encoder:
        encoder.layers = nn.ModuleList([CheckpointLayer(layer) for layer in encoder.layers])
    decoder_args = spec["decoder"]
    decoder_args.update(num_queries=num_queries, num_decoder_layers=decoder_layers)
    decoder_args["decoder_layer_config"]["dim"] = dim
    decoder = MaskFormerDecoder(**decoder_args)
    if checkpoint_decoder:
        replacements = []
        for depth, layer in enumerate(decoder.decoder_layers):
            with torch.random.fork_rng(devices=[]):
                replacement = CheckpointedDecoderLayer(depth=depth, **decoder_args["decoder_layer_config"])
            replacement.load_state_dict(layer.state_dict())
            replacements.append(replacement)
        decoder.decoder_layers = nn.ModuleList(replacements)
    if contiguous_decoder_masks:
        for module in decoder.modules():
            if isinstance(module, Attention) and module.attn_type == "torch":
                module.attn = contiguous_mask_sdpa
    if decoder_chunk_rows:
        from .native_attention import chunked_native_sdpa
        for module in decoder.modules():
            if isinstance(module, Attention) and module.attn_type == "torch":
                module.attn = partial(chunked_native_sdpa, chunk_rows=decoder_chunk_rows)
    tasks = spec["tasks"]["init_args"]["modules"]
    for task in tasks:
        args = task["init_args"]
        args.update(dim=dim, output_object="flow")
        if args["name"] == "track_valid":
            args["name"] = "flow_valid"
            if checkpoint_losses:
                task["class_path"] = "ml_tracking.experiments.colliderml.graph_attention.CheckpointedObjectValidTask"
        else:
            args.update(name="flow_sihit_assignment", input_constituent="sihit")
            if unified_single_input:
                cls = "CheckpointedSingleInputObjectHitMaskTask" if checkpoint_losses else "SingleInputObjectHitMaskTask"
                if sparse_matching_costs:
                    cls = "Sparse" + cls
                task["class_path"] = "ml_tracking.experiments.colliderml.graph_attention." + cls
            elif checkpoint_losses:
                task["class_path"] = "ml_tracking.experiments.colliderml.graph_attention.CheckpointedObjectHitMaskTask"
    # Keep the solver fixed across a matched comparison. The optional native
    # implementation is built from the same pinned author source as the model.
    # It is numerically close to SciPy, not promised to choose identical ties.
    spec["matcher"]["init_args"]["adaptive_solver"] = False
    spec["matcher"]["init_args"]["default_solver"] = assignment_solver
    if assignment_solver.startswith("lap1015_"):
        spec["matcher"]["class_path"] = "ml_tracking.experiments.colliderml.reference_matcher.EmptySafeMatcher"
    return GraphAwareMaskFormer(input_nets=input_nets, encoder=encoder, decoder=decoder,
                               tasks=instantiate(spec["tasks"]), dim=dim,
                               input_sort_field=spec["input_sort_field"],
                               matcher=instantiate(spec["matcher"]), unified_decoding=unified_single_input)


FILTER_ENCODERS = ("window", "edgegeo", "flexgeo")
# FlexGeo filter encoder: the tracker's geometric box mask (|dphi| < 0.15, |deta| < 0.30, 32 eta bands, phi/eta RoPE).
FLEXGEO_FILTER = {"dphi": 0.15, "deta": 0.3, "bands": 32, "rotary": True}


class GraphAwareHitFilter(HitFilter):
    """HitFilter whose encoder may read the event graph and hit coordinates (edge-aware graph filter)."""

    def forward(self, inputs):
        token = GRAPH.set(inputs.get("graph_edge_index"))
        coordinates_token = None
        try:
            if getattr(self.encoder, "relative_geometry", False):
                coordinates = torch.stack([inputs[f"sihit_{field}"] for field in ("r", "phi", "z")], dim=-1)
                coordinates_token = HIT_COORDINATES.set(coordinates)
            return super().forward(inputs)
        finally:
            if coordinates_token is not None:
                HIT_COORDINATES.reset(coordinates_token)
            GRAPH.reset(token)


def build_filter(checkpoint_encoder=True, window_size=1024, encoder="window"):
    """Author hit filter. encoder="edgegeo" swaps the phi-window encoder for the finder's edge-aware
    one-hop graph encoder (relational_encoder, relative geometry, reset edge state); encoder="flexgeo" swaps it for
    the FlexGeo geometric box mask with RoPE (graph-free); layers, width, input net and head are unchanged."""
    if encoder not in FILTER_ENCODERS:
        raise ValueError(f"Unknown filter encoder {encoder}.")
    source = reference_config("filtering.yaml")
    spec = deepcopy(source["model"]["model"]["init_args"])
    spec["encoder"]["init_args"]["window_size"] = window_size
    inputs = spec["input_nets"]["init_args"]["modules"][0]["init_args"]
    inputs.update(input_name="sihit", fields=list(FEATURES))
    inputs["net"]["init_args"]["input_size"] = len(FEATURES)
    inputs["posenc"]["init_args"]["input_name"] = "sihit"
    for task in spec["tasks"]["init_args"]["modules"]:
        task["init_args"]["input_object"] = "sihit"
    if encoder == "edgegeo":
        from .relational_encoder import RelationalEncoder
        graph = GraphEncoder(**spec.pop("encoder")["init_args"], hops=1)
        built = {key: instantiate(value) for key, value in spec.items()}
        built["encoder"] = RelationalEncoder(graph, "edge", edge_dim=32, checkpoint_layers=checkpoint_encoder,
                                             persistent_edge_state=False, relative_geometry=True)
        return GraphAwareHitFilter(**built)
    model = HitFilter(**{key: instantiate(value) for key, value in spec.items()})
    if checkpoint_encoder:
        model.encoder.layers = nn.ModuleList([CheckpointLayer(layer) for layer in model.encoder.layers])
    if encoder == "flexgeo":
        # Graph-free: the published filter (same input net, 10 layers, width, head) with the FlexGeo tracker's
        # geometric box attention and RoPE instead of the phi-rank window. GraphAwareHitFilter only provides the
        # hit coordinates (r, phi, z) to the encoder; callers pass no graph_edge_index.
        from .geometric_flex import GeometricFlexEncoder
        flex = GraphAwareHitFilter(input_nets=model.input_nets, encoder=GeometricFlexEncoder(model.encoder, **FLEXGEO_FILTER),
                                   tasks=model.tasks, input_sort_field=model.input_sort_field)
        return flex
    return model


def filter_from_checkpoint(state):
    model = build_filter(window_size=state["config"].get("window_size", 1024),
                         encoder=state["config"].get("encoder", "window"))
    model.load_state_dict(state["model"], strict=True)
    return model
