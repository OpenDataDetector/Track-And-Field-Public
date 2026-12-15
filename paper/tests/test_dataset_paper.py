import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from export_dataset_comparison import accumulate, histogram, match_ids, signal_particles, zip_events


def test_zip_inventory_requires_complete_events(tmp_path):
    path = tmp_path / 'events.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        for kind in ('hits', 'truth', 'particles'):
            archive.writestr(f'train/event000000002-{kind}.csv', 'a\n1\n')
        archive.writestr('train/event000000001-hits.csv', 'a\n1\n')
    with zipfile.ZipFile(path) as archive, pytest.raises(ValueError, match='Incomplete'):
        zip_events(archive)


def test_join_preserves_large_ids_and_rejects_missing():
    ids = np.array([2**60 + 3, 2**60 + 1], dtype=np.uint64)
    assert match_ids(ids, ids[::-1]).tolist() == [1, 0]
    with pytest.raises(ValueError, match='missing'):
        match_ids(ids, np.array([17], dtype=np.uint64))


def test_histogram_retains_flow_and_nonfinite_counts():
    result = histogram(np.array([-1, 0, 1, 2, 3, np.nan]), np.array([0, 1, 2]))
    assert result['counts'] == [1, 2]
    assert (result['underflow'], result['overflow'], result['nonfinite']) == (1, 1, 1)


def test_signal_cuts_are_strict_and_use_absolute_z():
    pt = np.array([2.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    eta = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0, -3.0])
    radius = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
    z = np.array([-199.0, 0.0, 0.0, 0.0, -200.0, 200.0, 0.0])
    assert signal_particles(pt, eta, radius, z).tolist() == [True, False, False, False, False, False, False]


def test_minimal_counts_include_missing_hits_but_not_missing_particle_properties():
    particles = {
        'particle_id': np.array([2**60 + 1, 2**60 + 2], dtype=np.uint64),
        'charge': np.array([1, 0]),
        'px': np.array([2.0, 3.0]),
        'py': np.zeros(2),
        'pz': np.zeros(2),
        'vx': np.zeros(2),
        'vy': np.zeros(2),
        'vz': np.zeros(2),
    }
    hits = {
        'particle_id': np.array([2**60 + 1, 2**60 + 1, 2**60 + 2, 0, 99], dtype=np.uint64),
        'x': np.ones(5),
        'y': np.zeros(5),
        'z': np.zeros(5),
    }
    histograms = {}
    totals = accumulate(particles, hits, histograms)
    assert totals == {
        'hits': 5,
        'signal_hits': 3,
        'charged_contributors': 1,
        'unassigned_hits': 1,
        'missing_particle_hits': 1,
    }
    assert set(histograms) == {
        'all_hits/hit_eta',
        'signal_hits/hit_eta',
        'charged_contributors/pt',
        'charged_contributors/vertex_r_linear',
    }
    assert sum(histograms['all_hits/hit_eta']['counts']) == 5
    assert sum(histograms['signal_hits/hit_eta']['counts']) == 3
    assert sum(histograms['charged_contributors/pt']['counts']) == 1


def test_paper_snapshot_contract_and_rendering(tmp_path):
    from figscripts.figures.dataset_comparison import load_counts, render

    root = Path(__file__).parents[1] / 'results/dataset-comparison'
    snapshot = root / 'counts.json.zst'
    data = load_counts(snapshot)
    assert all(len(d['event_ids']) == 100 for d in data['datasets'].values())
    output = tmp_path / 'comparison.pdf'
    fig = render(snapshot, root / 'atlas-itk-fig09-pu200.json', output)
    assert len(fig.axes) == 3
    assert fig.axes[0].get_yscale() == 'log'
    assert fig.axes[0].get_ylim()[0] == 100
    assert fig.axes[2].get_xscale() == 'linear'
    assert output.stat().st_size > 1000


def test_paper_reader_rejects_inconsistent_totals(tmp_path):
    import zstandard
    from figscripts.figures.dataset_comparison import load_counts

    root = Path(__file__).parents[1] / 'results/dataset-comparison'
    data = load_counts(root / 'counts.json.zst')
    data['datasets']['TrackML']['totals']['hits'] += 1
    broken = tmp_path / 'broken.json.zst'
    broken.write_bytes(zstandard.ZstdCompressor().compress(json.dumps(data).encode()))
    with pytest.raises(ValueError, match='total'):
        load_counts(broken)
