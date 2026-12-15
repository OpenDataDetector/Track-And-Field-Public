"""Load comparable histogram bundles for single-run or multi-pipeline reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isclose
from pathlib import Path

from .summary import load_bundle

PROVENANCE_FIELDS = {
    "version",
    "hits_dir",
    "particles_dir",
    "tracks_dir",
    "geoid_map",
    "odd_json",
    "material_map",
    "bfield_tesla",
    "skip_events",
    "event_id_remap",
    "prediction_event_ids",
    "reco_pt_cut",
    "truth_matching_ratio",
}
BASELINE_LABELS = {"truth": "Truth", "reference": "ColliderML reference"}
BASELINE_COLORS = {"truth": "tab:green", "reference": "tab:orange", "input": "tab:blue"}
ReportInputs = Path | str | Mapping[str, Path | str] | Sequence[tuple[Path | str, str | None]]


def _compare_histograms(left, right, context: str, *, values: bool = False) -> None:
    import numpy as np

    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise ValueError(f"Incompatible histogram keys: {context}")
        for key in left:
            _compare_histograms(left[key], right[key], f"{context}/{key}", values=values)
        return
    if isinstance(right, dict) or left.axes != right.axes:
        raise ValueError(f"Incompatible histogram axes: {context}")
    if left.storage_type != right.storage_type:
        raise ValueError(f"Incompatible histogram storage: {context}")
    if values:
        a, b = left.view(flow=True), right.view(flow=True)
        fields = a.dtype.names
        pairs = [(a[field], b[field]) for field in fields] if fields else [(a, b)]
        if any(not np.allclose(x, y, rtol=1e-10, atol=1e-12, equal_nan=True) for x, y in pairs):
            raise ValueError(f"Incompatible shared baseline histograms: {context}")


def _load(path):
    bundle = load_bundle(path)
    for sample, windows in bundle.get("resolution_windows", {}).items():
        for name, window in windows.items():
            bundle["hists"][sample]["window:" + name] = {
                k: h for k, h in window["hists"].items() if k.startswith("reswidth_") and k.endswith("_vs_eta")
            }
    return bundle


def _same_statistics(left, right):
    """Allow floating-point reduction-order differences in native quality means."""
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_same_statistics(value, right[key]) for key, value in left.items())
        )
    if isinstance(left, float) and isinstance(right, float):
        return isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)
    return left == right


def select_report_samples(bundle, labels, colors, *, reference_label=None, include_baselines=True):
    """Choose displayed samples and assign the requested ratio denominator."""
    reference = 'reference' if 'reference' in bundle['samples'] else None
    if reference_label is not None:
        matches = [sample for sample in bundle['samples'] if labels[sample] == reference_label]
        if len(matches) != 1:
            raise ValueError(f'Unknown reference or ambiguous label: {reference_label!r}')
        reference = matches[0]
    samples = [s for s in bundle['samples'] if include_baselines or s not in BASELINE_LABELS]
    if reference_label is not None and reference not in samples:
        raise ValueError('Requested reference is excluded by the baseline selection')
    keys = {s: ('reference' if s == reference else 'published_reference' if s == 'reference' else s) for s in samples}
    selected = dict(bundle, samples=[keys[s] for s in samples])
    for field in ('hists', 'track_stats', 'prefit_classification', 'native_statistics', 'inclusive_native_statistics'):
        selected[field] = {keys[s]: bundle[field][s] for s in samples if s in bundle.get(field, {})}
    return selected, {keys[s]: labels[s] for s in samples}, {keys[s]: colors[s] for s in samples}


def load_report_inputs(inputs: ReportInputs) -> tuple[dict, dict, dict]:
    """Return one report bundle with unique pipeline keys, labels, and colors."""
    if isinstance(inputs, (str, Path)):
        inputs = [(inputs, None)]
    elif isinstance(inputs, Mapping):
        inputs = [(path, label) for label, path in inputs.items()]
    if not inputs:
        raise ValueError("At least one nonempty pipeline label is required")
    bundles = []
    for path, label in inputs:
        bundle = _load(path)
        label = bundle["meta"]["implementation"] if label is None else label
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Pipeline labels must be nonempty strings")
        if any(label == existing for existing, _ in bundles):
            raise ValueError(f"Pipeline labels must be unique; supply an explicit label for {label!r}")
        bundles.append((label, bundle))
    if len(bundles) == 1:
        label, bundle = bundles[0]
        return bundle, dict(BASELINE_LABELS, input=label), dict(BASELINE_COLORS)
    first = bundles[0][1]
    for label, bundle in bundles:
        provenance = bundle.get("provenance", {})
        if not provenance.keys() >= PROVENANCE_FIELDS or provenance["version"] != 1:
            raise ValueError(f"{label}: missing evaluation provenance; regenerate with run_eval.py or mltr-evaluate")
        if bundle["eval_kwargs"] != first["eval_kwargs"]:
            raise ValueError(f"{label}: incompatible evaluation settings")
        if bundle.get("selections") != first.get("selections"):
            raise ValueError(f"{label}: incompatible particle selections")
        if provenance != first["provenance"]:
            raise ValueError(f"{label}: incompatible evaluation provenance")
        if set(bundle["samples"]) != set(first["samples"]) or set(bundle["hists"]) != set(first["hists"]):
            raise ValueError(f"{label}: incompatible shared samples")
        _compare_histograms(first["hists"]["input"], bundle["hists"]["input"], label)
        for sample in BASELINE_LABELS:
            if sample in first["hists"]:
                _compare_histograms(first["hists"][sample], bundle["hists"][sample], f"{label}/{sample}", values=True)
                if first["track_stats"][sample] != bundle["track_stats"][sample]:
                    raise ValueError(f"{label}: incompatible shared {sample} statistics")
                for field in ("native_statistics", "inclusive_native_statistics"):
                    if not _same_statistics(first.get(field, {}).get(sample), bundle.get(field, {}).get(sample)):
                        raise ValueError(f"{label}: incompatible shared {sample} native statistics ({field})")

    shared = [s for s in BASELINE_LABELS if s in first["hists"]]
    merged = dict(
        first,
        samples=list(shared),
        hists={s: first["hists"][s] for s in shared},
        track_stats={s: first["track_stats"][s] for s in shared},
        pipelines=[],
    )
    classification = first.get("prefit_classification", {})
    merged["prefit_classification"] = {s: classification[s] for s in shared if s in classification}
    for field in ("native_statistics", "inclusive_native_statistics"):
        native = first.get(field, {})
        merged[field] = {s: native[s] for s in shared if s in native}
    labels, colors = dict(BASELINE_LABELS), dict(BASELINE_COLORS)
    palette = ["tab:blue", "tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"]
    for i, (label, bundle) in enumerate(bundles):
        key = f"pipeline:{i}"
        merged["samples"].append(key)
        merged["hists"][key] = bundle["hists"]["input"]
        merged["track_stats"][key] = bundle["track_stats"]["input"]
        if "input" in bundle.get("prefit_classification", {}):
            merged["prefit_classification"][key] = bundle["prefit_classification"]["input"]
        for field in ("native_statistics", "inclusive_native_statistics"):
            if "input" in bundle.get(field, {}):
                merged[field][key] = bundle[field]["input"]
        merged["pipelines"].append({"label": label, **bundle["meta"]})
        labels[key] = label
        if i < len(palette):
            colors[key] = palette[i]
        else:
            from matplotlib import colormaps

            colors[key] = colormaps["hsv"]((i * 0.61803398875) % 1)
    return merged, labels, colors
