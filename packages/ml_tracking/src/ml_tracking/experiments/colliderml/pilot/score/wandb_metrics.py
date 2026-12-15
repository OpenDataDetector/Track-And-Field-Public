"""W&B naming for ACTS evaluation summaries; no upload side effects."""

from tracking_core.summary import DEFAULT_SELECTION, DEFAULT_WORKING_POINT, TRACK_LEVELS, load, rates, split_level


def log_name(level: str, default_point: str | None = None) -> str:
    """Metric name of a level for W&B and the in-loop logs: physics levels are the main names ("proto@tight"),
    the others carry their selection as a prefix ("technical/proto@tight", "physics_hs/proto"). `default_point`
    (e.g. "very_loose") writes the default levels' working point out; None leaves it out as the level does."""
    base, selection, point = split_level(level)
    point = point or default_point
    name = f"{base}@{point}" if point else base
    return name if selection == DEFAULT_SELECTION else f"{selection}/{name}"


def wandb_metrics(summary_or_dir, set_name: str, sample: str = "input") -> dict[str, float]:
    """Flat W&B summary keys for one evaluated set: ``eval/<set>/<name>/{efficiency,fake_rate,duplicate_rate}``
    plus ``_accepted``/``_total`` counts, for every proto and kf level, with the working point written out. Physics
    levels are the main names (``proto@very_loose``, ``proto@tight``, ...); the others carry their selection
    (``technical/proto@tight``, ``physics_hs/kf@loose``; see :func:`log_name`). Rates without entries are left out
    rather than written as NaN."""
    summary = load(summary_or_dir)
    levels = summary["inclusive_metrics"].get(sample, {})
    default_point = summary.get("default_working_point", DEFAULT_WORKING_POINT)
    out = {}
    for level in levels:
        name, _, point = level.partition("@")
        if split_level(level)[0] not in TRACK_LEVELS or (point == DEFAULT_WORKING_POINT and name in levels):
            continue  # a version-1 duplicate of the default level
        for metric, counts in rates(summary, level, sample, split_level(level)[1]).items():
            if not counts["total"]:
                continue
            prefix = f"eval/{set_name}/{log_name(level, default_point)}/{metric}"
            out[prefix] = counts["accepted"] / counts["total"]
            out[f"{prefix}_accepted"] = counts["accepted"]
            out[f"{prefix}_total"] = counts["total"]
    out[f"eval/{set_name}/events"] = len(summary.get("events", []))
    out[f"eval/{set_name}/min_measurements"] = summary.get("min_measurements")
    return out
