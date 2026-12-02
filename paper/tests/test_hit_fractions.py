import json

import numpy as np
import pytest
import zstandard
from figscripts.figures.hit_fractions import (
    COHORT,
    SNAPSHOT,
    count_hits,
    macro_text,
    raw_volume_regions,
    technical_hit_mask,
)


def test_counts_are_pooled_hits_not_mean_event_fractions():
    groups = {'pixel': {16}, 'shortstrip': {23}, 'longstrip': {28}}
    first = count_hits(np.array([16, 23]), groups)
    second = count_hits(np.array([28] * 8), groups)
    counts = {key: first[key] + second[key] for key in groups}
    text = macro_text({'num_events': 2, 'counts': {'all': counts, 'technical': counts}})
    assert r'\newcommand{\ColliderMLPixelHitPercent}{10.0}' in text
    assert r'\newcommand{\ColliderMLShortStripHitPercent}{10.0}' in text
    assert r'\newcommand{\ColliderMLLongStripHitPercent}{80.0}' in text


def test_unknown_or_ambiguous_volumes_fail():
    with pytest.raises(ValueError, match='exactly one'):
        count_hits(np.array([99]), {'pixel': {16}})
    with pytest.raises(ValueError, match='exactly one'):
        count_hits(np.array([16]), {'pixel': {16}, 'shortstrip': {16}})


def test_geometry_mapping_matches_colliderml_regions():
    groups = raw_volume_regions()
    assert groups == {'pixel': {16, 17, 18}, 'shortstrip': {23, 24, 25},
                      'longstrip': {28, 29, 30}}


def test_technical_selection_excludes_secondaries_neutrals_and_short_particles():
    particles = {'particle_id': np.arange(1, 6, dtype=np.uint64),
                 'charge': np.array([1, 1, 0, 1, 1]),
                 'primary': np.array([True, False, True, True, True]),
                 'px': np.array([1., 2., 2., 0.5, 2.]), 'py': np.zeros(5),
                 'pz': np.zeros(5), 'vx': np.zeros(5), 'vy': np.zeros(5), 'vz': np.zeros(5)}
    hits = np.repeat(np.arange(1, 6), [7, 7, 7, 7, 6])
    hits = np.r_[hits, 0, 999]
    assert np.array_equal(technical_hit_mask(particles, hits), hits == 1)


def test_stored_raw_total_agrees_with_existing_cohort_extraction():
    data = json.loads(SNAPSHOT.read_text())
    cohort = json.loads(zstandard.ZstdDecompressor().decompress(COHORT.read_bytes()))
    assert data['num_events'] == len(cohort['datasets']['ColliderML']['event_ids']) == 100
    assert sum(data['counts']['all'].values()) == cohort['datasets']['ColliderML']['totals']['hits']
    assert all(0 < data['counts']['technical'][region] < count
               for region, count in data['counts']['all'].items())
