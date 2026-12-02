"""Choose an inset in axes fractions, measuring marker separation in printed points."""

import numpy as np


def choose_detail(points, selected, axis_size):
    points = np.asarray(points)
    axis_size = np.asarray(axis_size)
    for width, height in ((0.46, 0.37), (0.38, 0.29)):
        inset_size = np.array([width, height])
        for y in np.linspace(0.94 - height, 0.10, 11):
            for x in np.linspace(0.98 - width, 0.09, 11):
                origin = np.array([x, y])
                # Reserve room for inset tick labels and the heading, too.
                occupied = np.all(
                    (points >= origin - [0.085, 0.09]) & (points <= origin + inset_size + [0.025, 0.055]), axis=1
                )
                if not occupied.any():
                    break
            else:
                continue
            break
        else:
            continue
        break
    else:
        return None
    best = None
    for anchor in points[np.asarray(selected)]:
        nearby = points[np.all(np.abs(points - anchor) <= [0.089, 0.071], axis=1)]
        distinct = np.unique(nearby, axis=0)
        if len(distinct) < 3:
            continue
        low, high = distinct.min(axis=0), distinct.max(axis=0)
        span = np.maximum((high - low) * 1.35, inset_size / 12)
        gain = inset_size / span
        if gain.min() < 2:
            continue
        lo = (low + high - span) / 2
        bounds = np.array([lo, lo + span])
        delta = (distinct[:, None, :] - distinct[None, :, :]) * axis_size
        # A readable pair goes from overlapping main markers to separate inset markers.
        pairs = np.triu((np.linalg.norm(delta, axis=2) < 10) & (np.linalg.norm(delta * gain, axis=2) > 10), k=1)
        resolved = pairs.any(axis=0) | pairs.any(axis=1)
        if resolved.sum() < 3:
            continue
        score = (resolved.sum(), pairs.sum(), len(distinct))
        if best is None or score > best[0]:
            best = (score, [*origin, *inset_size], bounds)
    return None if best is None else best[1:]
