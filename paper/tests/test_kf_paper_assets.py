import hashlib

import numpy as np
import pytest
from figscripts.figures.kf_paper_assets import load_inputs, make_tables
from figscripts.utils.kf_paper import INPUT


def test_current_cohort_and_inclusive_fake_counts(tmp_path):
    data = load_inputs(INPUT)
    assert len(set(data['events'])) == len(data['events']) == 9998
    assert data['settings']['pyacts'] == '48.5.0'
    assert data['settings']['fake_rate_matching'] == 'all_particles'
    _, effects = make_tables(data, tmp_path)
    for model in data['models']:
        row = next(r for r in effects if r['model'] == model['family'] and r['metric'] == 'Fake')
        duplicates = next(r for r in effects if r['model'] == model['family'] and r['metric'] == 'Duplicate')
        for stage, column in (('proto', 'proto_percent'), ('fit', 'fitted_percent')):
            target = model['statistics'][stage]
            assert duplicates[column] == pytest.approx(
                100 * target['nTotalDuplicateTracks'] / target['nTotalMatchedTracks']
            )
            stats = model['inclusive_statistics'][stage]
            assert stats['nTotalUnmatchedTracks'] == 0
            assert stats['nTotalTracks'] == target['nTotalTracks']
            tracks = model['tracks'][stage]
            assert len(tracks) == len(data['events'])
            assert sum(tracks) == stats['nTotalTracks']
            assert row[column] == pytest.approx(100 * stats['nTotalFakeTracks'] / stats['nTotalTracks'])


def test_selected_tables_and_macros(tmp_path):
    data = load_inputs(INPUT)
    rows, effects = make_tables(data, tmp_path)
    assert len(rows) == 72 and len(effects) == 18
    gnn = next(r for r in effects if r['model'] == 'acorn' and r['metric'] == 'Efficiency')
    assert gnn['proto_percent'] == pytest.approx(100 * 8048843 / 8084608)
    assert gnn['fitted_percent'] == pytest.approx(100 * 7836872 / 8084608)
    assert all(r['core_percent'] is not None for r in rows)
    for name in ('kf_resolutions.tex', 'kf_fitting_effects.tex'):
        text = (tmp_path / name).read_text()
        assert '\\caption' not in text and '\\textcolor' not in text
        assert 'parquet' not in text.lower()
        assert r'\newtext' not in text
    effects_table = (tmp_path / 'kf_fitting_effects.tex').read_text().splitlines()
    assert effects_table[5] == r' & Pre-fit & Post-fit & Pre-fit & Post-fit & Pre-fit & Post-fit \\'
    # The best ML model of each column is bold (paper Table 4); truth tracks are never bold.
    bold = {line.split(' & ')[0]: line.count(r'\textbf') for line in effects_table if ' & ' in line}
    assert bold['GNN'] == 3 and bold['GraphMF-kNN'] == 3 and bold['Truth tracks'] == 0
    assert sum(bold.values()) == 6
    macros = (tmp_path / 'kf_macros.tex').read_text()
    for name in (
        'KFFitChiSquaredCut',
        'KFFitPtMinGeV',
        'KFMaxHoles',
        'KFMaxOutliers',
        'KFMatchingFraction',
        'KFTruthPtMinGeV',
        'KFCoreNSigma',
        'KFGaussianFits',
        'KFLowPtMinGeV',
        'KFHighPtMaxGeV',
        'KFProfileMaxHoles',
    ):
        assert '\\newcommand{\\' + name + '}' in macros


def test_corrupt_input_rejected(tmp_path):
    path = tmp_path / 'inputs.json.zst'
    path.write_bytes(INPUT.read_bytes() + b'broken')
    (tmp_path / 'SHA256SUMS').write_text(f'{hashlib.sha256(INPUT.read_bytes()).hexdigest()}  {path.name}\n')
    with pytest.raises(ValueError, match='hash'):
        load_inputs(path)


def test_fitting_table_uses_prepared_metrics_not_writer_statistics(tmp_path):
    data = load_inputs(INPUT)
    for model in data['models']:
        for stage in ('proto', 'fit'):
            model['integrated_metrics'][stage]['fake_ratio']['value'] = 0.125
        del model['inclusive_statistics']
        del model['statistics']
    _, effects = make_tables(data, tmp_path)
    for model in data['models']:
        row = next(r for r in effects if r['model'] == model['family'] and r['metric'] == 'Fake')
        assert row['proto_percent'] == 12.5
        assert row['fitted_percent'] == 12.5


def test_macros_read_effective_evaluation_settings(tmp_path):
    data = load_inputs(INPUT)
    data['settings'].update(
        resolution_fit=dict(nsigma=2, iterations=4),
        bfield_tesla=2,
        fitter=dict(chi2Cut=100),
        profile_selection=dict(pt_min=0.8, max_holes=None, max_outliers=None),
    )
    make_tables(data, tmp_path)
    macros = (tmp_path / 'kf_macros.tex').read_text()
    for name, value in {'KFCoreNSigma': 2, 'KFGaussianFits': 4, 'KFFieldTesla': 2, 'KFProfilePtMinGeV': 0.8}.items():
        assert '\\newcommand{\\' + name + '}{' + str(value) + '}' in macros


def test_split_panel_layout(tmp_path, monkeypatch):
    from figscripts.figures.kf_paper_draft import render
    from matplotlib.figure import Figure

    data = load_inputs(INPUT)
    data['models'] = [m for m in data['models'] if m['family'] != 'window']
    bounds = {}

    def record(fig, path, **kwargs):
        bounds[path.name] = len(fig.axes)
        if path.name == 'kf-paper-draft.pdf':
            assert [p.get_linestyle() for p in fig.axes[0].patches] == ['--', '-'] * 5

    monkeypatch.setattr(Figure, 'savefig', record)
    render(data, tmp_path)
    assert bounds == {
        'kf-paper-draft.pdf': 1,
        'kf-paper-draft.png': 1,
        'kf-quality-profiles.pdf': 4,
        'kf-resolutions.pdf': 10,
    }


def test_resolution_plot_masks_missing_and_uncertain_widths():
    from figscripts.figures.kf_paper_draft import usable_resolution

    hist = usable_resolution({'y': [1, np.nan, 2], 'error': [0.1, np.nan, 3]})
    np.testing.assert_equal(hist['y'], [1, np.nan, np.nan])
    np.testing.assert_equal(hist['error'], [0.1, np.nan, np.nan])
