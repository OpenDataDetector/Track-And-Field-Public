import numpy as np
import pytest
from figscripts.utils.report_data import efficiency_bins


def test_detailed_models_exclude_vanilla_but_preserve_baseline():
    from figscripts.figures.paper_review_assets import detailed_models

    models = [
        {'family': f, 'tag': t}
        for f, t in zip(
            ('acorn', 'window', 'edgegeo', 'box', 'reference'),
            ('NewGNN', 'MaskFormer', 'EdgeGeo', 'FlexGeo', 'Published'),
            strict=True,
        )
    ]
    assert [m['family'] for m in detailed_models(models)] == ['acorn', 'edgegeo', 'box', 'reference']
    assert len(models) == 5


def test_paper_review_series_share_efficiency_colours():
    from figscripts.figures.paper_review_assets import paper_models
    from figscripts.utils import style

    models = [
        {'label': label, 'color': 'wrong'}
        for label in (
            'GNN hidden128, step 2,424,000',
            'MaskFormer, step 84,000',
            'EdgeGeo, step 84,000',
            'FlexGeo, step 84,000',
            'EdgeGeo + dynamic kNN, step 84,000',
            'Published tracks',
        )
    ]
    selected = paper_models(models)
    assert [m['color'] for m in selected] == [
        *(style.COLOURS[f] for f in ('acorn', 'edgegeo', 'box')),
        style.COLOURS['edgegeo_dynknn'],
        style.COLOURS['reference'],
    ]
    assert all(m['color'] == 'wrong' for m in models)


def test_fitted_models_use_tight_physics_counts():
    from figscripts.figures.paper_review_assets import fitted_models

    h = {'edges': [1.0, 2.0], 'accepted': [3], 'total': [4], 'y': [0.75], 'error': [np.sqrt(0.75 * 0.25 / 4)]}
    data = {
        'models': [
            {
                'label': 'GNN new cuts, step 2,768,000',
                'histograms': {f'kf[physics]@tight/{name}': h for name in ('trackeff_vs_LogPt', 'trackeff_vs_eta')},
            }
        ]
    }
    model = fitted_models(data['models'])[0]
    assert list(model['values']['physics']) == ['tight']
    assert model['values']['physics']['tight']['bins']['trackeff_vs_eta']['accepted'] == [3]


def test_baseline_table_uses_technical_rates_and_mean_selected_count():
    from figscripts.figures.paper_review_assets import baseline_table

    rates = {
        'efficiency': {'accepted': 80, 'total': 100},
        'fake_rate': {'accepted': 20, 'total': 100},
        'duplicate_rate': {'accepted': 1, 'total': 90},
    }
    model = {
        'plot_label': 'GNN\n2.8M steps; 8k train events',
        'per_event': [{'n_prototracks': 10}, {'n_prototracks': 30}],
        'values': {'technical': {p: {'rates': rates} for p in ('very_loose', 'tight')}},
    }
    table = baseline_table([model])
    assert r'$80.000\pm4.000$' in table  # loose efficiency and fake rate: three decimals, error at the same place
    assert r'$20.000\pm4.000$' in table
    assert r'$1.2346\pm1.2269$' in table  # duplicate rate: four decimals
    assert r'$80.00\pm4.00$' in table  # tight efficiency: two decimals
    assert table.count(' & 20.0 ' + r'\\') == 1
    assert 'Loose DM' in table and 'Tight' in table
    assert 'train events' not in table and 'steps' not in table  # model name only
    assert table.count('\nGNN & ') == 1
    assert 'Model & Efficiency & Fake rate & Duplicate rate & Efficiency & Tracks/event' in table


def test_two_decimal_cells_floor_the_error():
    from figscripts.utils.plot_helpers import metric_cell

    rates = {'efficiency': {'accepted': 934570, 'total': 1000000}}
    assert metric_cell(rates, 'efficiency', two_decimals=True) == r'$93.46\pm0.02$'
    rates = {'efficiency': {'accepted': 93457000, 'total': 100000000}}
    assert metric_cell(rates, 'efficiency', two_decimals=True) == r'$93.46\pm0.01$'  # 0.002 shown as the floor


def test_duplicate_table_cell_is_undefined_without_matched_tracks():
    from figscripts.utils.plot_helpers import metric_cell

    rates = {'efficiency': {'accepted': 0, 'total': 100}, 'duplicate_rate': {'accepted': 0, 'total': 50}}
    assert metric_cell(rates, 'duplicate_rate') == '--'


def test_one_figure_cells_round_the_error_first():
    from figscripts.utils.plot_helpers import cell_digits, metric_cell

    assert cell_digits('efficiency', 0.0094, one_figure=True) == 3
    assert cell_digits('efficiency', 0.0096, one_figure=True) == 2  # rounds to 0.01
    rates = {'efficiency': {'accepted': 934570, 'total': 1000000}}
    assert metric_cell(rates, 'efficiency', one_figure=True) == r'$93.46\pm0.02$'
    assert metric_cell(rates, 'efficiency', bold=True) == r'$\mathbf{93.46}\pm0.02$'


def test_best_rows_bold_each_column_once_unless_tied():
    from figscripts.figures.paper_review_assets import best_rows

    def model(eff, fake, dup):
        loose = {
            'efficiency': {'accepted': eff, 'total': 1000},
            'fake_rate': {'accepted': fake, 'total': 1000},
            'duplicate_rate': {'accepted': dup, 'total': eff},
        }
        return {
            'rates': {
                'proto/technical/very_loose': loose,
                'proto/technical/tight': {'efficiency': {'accepted': eff - 100, 'total': 1000}},
            }
        }

    best = best_rows([model(900, 10, 5), model(950, 10, 9), model(800, 30, 1)], 'technical')
    assert best == [{1}, {0, 1}, {2}, {1}]


def test_current_gnn_matches_release_inventory():
    import hashlib
    import json
    from pathlib import Path

    from figscripts.figures.paper_review_assets import MODELS
    from figscripts.utils.provenance import load_manifest
    from figscripts.utils.report_data import load_snapshot

    root = Path(__file__).resolve().parents[2]
    checkpoint = json.loads((root / 'models/manifest.json').read_text())['artifacts'][
        'checkpoint.acorn.9n4w1opj.step2424000'
    ]
    provenance = load_manifest(root / 'paper/results/pattern-recognition/provenance.json')
    paper = next(m for m in provenance['models'] if m['label'] == MODELS[0][0])
    assert checkpoint['sha256'] == paper['checkpoint_sha256']
    assert checkpoint['training']['global_step'] == 2424000
    assert checkpoint['training']['data_split']['train'] == 80000
    assert checkpoint['training']['hidden'] == 128
    assert paper['artifact_id'] == 'checkpoint.acorn.9n4w1opj.step2424000'
    results = root / 'paper/results'
    snapshot = load_snapshot(results / 'pattern-recognition/counts.json.zst')
    events = json.dumps(snapshot['events'], separators=(',', ':')).encode()
    model = next(m for m in snapshot['models'] if m['family'] == 'acorn')
    assert model['evaluation_cohort'] == paper['evaluation_cohort']
    assert hashlib.sha256(events).hexdigest() == paper['evaluation_cohort']['sha256']
    assert 'event_id_remap' not in model['evaluation_arguments']
    assert all(m[-1] != 'OldGNN' for m in MODELS)


def test_multiplicity_bins_keep_every_event_and_share_edges():
    from figscripts.figures.paper_review_assets import multiplicity_bins

    edges, counts = multiplicity_bins([[0, 1, 5], [2, 5, 100]])
    assert len(counts) == 2
    assert all(c.sum() == 3 for c in counts)
    assert edges[0] < 0 and edges[-1] > 100


def test_track_lengths_keep_sparse_counts_and_normalize_each_model():
    from figscripts.figures.paper_review_assets import measurement_bins

    edges, counts = measurement_bins([{'7': 2, '9': 6}, {'8': 3, '12': 1}])
    np.testing.assert_array_equal(edges, np.arange(6.5, 13))
    expected = [np.array([2, 0, 6, 0, 0, 0]), np.array([0, 3, 0, 0, 0, 1])]
    for actual, raw in zip(counts, expected, strict=True):
        np.testing.assert_allclose(actual, raw / raw.sum())


def test_track_lengths_reject_empty_normalization():
    from figscripts.figures.paper_review_assets import measurement_bins

    with pytest.raises(ValueError, match='empty'):
        measurement_bins([{'7': 0}])


def test_pt_quality_and_measurements_layout(tmp_path, monkeypatch):
    import copy

    from figscripts.figures import paper_review_assets as plots
    from test_paper_requirements import synthetic_snapshot

    requirements = copy.deepcopy(plots.REQUIREMENTS)
    requirements['quality']['histograms'] = {m: f'{m}_vs_pT' for m in ('completeness', 'purity')}
    requirements['measurements'] = {'role': 'detailed', 'group': 'total'}
    data = synthetic_snapshot(requirements)
    for source in data['models']:
        for metric in ('completeness', 'purity'):
            source['histograms'][f'proto[physics]/{metric}_vs_pT'] = {
                'edges': [0.5, 2.0, 8.0],
                'y': [0.8, 0.9],
                'error': [0.01, 0.02],
            }
        total = sum(row['n_prototracks'] for row in source['track_stats']['per_event'])
        source['track_stats']['proto_measurements'] = {'total': {'7': total}}
    models = plots.detailed_models(plots.prepare(data, requirements=requirements))
    close = plots.diffeff.plt.close
    monkeypatch.setattr(plots.diffeff.plt, 'close', lambda fig: None)
    plots.detailed_figure(models, data, tmp_path / 'preview.pdf', requirements=requirements)
    fig = plots.diffeff.plt.gcf()
    assert len(fig.axes) == 4
    assert fig.axes[-1].get_ylabel() == 'Fraction of tracks'
    assert fig.axes[-1].get_xlim() == (6.5, 20.5)
    assert len(fig.axes[-1].patches) == 5
    close(fig)
    plots.quality_figure(models, data, tmp_path / 'quality.pdf', requirements=requirements)
    fig = plots.diffeff.plt.gcf()
    assert len(fig.axes) == 2
    for ax in fig.axes:
        assert ax.get_xscale() == 'log'
        assert ax.get_xlim() == (1.0, 100.0)
        np.testing.assert_allclose(ax.lines[0].get_xdata(), [np.sqrt(2), 4])
    close(fig)
    # with the |z0| panel in the headline figure, the measurements panel is the third panel of the quality figure
    plots.detailed_figure(models, data, tmp_path / 'preview.pdf', requirements=requirements, impact=True)
    fig = plots.diffeff.plt.gcf()
    assert len(fig.axes) == 4 and fig.axes[-1].get_xlabel() == 'Particle $|z_0|$ [mm]'
    close(fig)
    plots.quality_figure(models, data, tmp_path / 'quality.pdf', requirements=requirements, measurements=True)
    fig = plots.diffeff.plt.gcf()
    assert len(fig.axes) == 3 and fig.axes[-1].get_ylabel() == 'Fraction of tracks'
    close(fig)


def test_combined_efficiency_keeps_both_working_points():
    from figscripts.utils.diffeff import render_differential

    bins = {
        'lo': [1.0, 2.0],
        'hi': [2.0, 3.0],
        'accepted': [8, 9],
        'total': [10, 10],
        'eff': [0.8, 0.9],
        'err': [0.1, 0.09],
    }
    model = dict(
        plot_label='Test',
        family='acorn',
        values={
            'technical': {
                p: {'bins': {h: bins for h in ('trackeff_vs_LogPt', 'trackeff_vs_eta')}}
                for p in ('very_loose', 'tight')
            }
        },
    )
    fig = render_differential([model], 'technical', loose_point='very_loose')
    try:
        assert len(fig.axes) == 2
        for ax in fig.axes:
            assert [line.get_linestyle() for line in ax.lines] == ['--', '-']
            assert all(np.allclose(line.get_ydata(), [0.8, 0.9]) for line in ax.lines)
        assert 'Loose DM' in [t.get_text() for leg in fig.legends for t in leg.texts]
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)


def test_bins_preserve_snapshot_counts_and_empty_bins():
    source = {
        'edges': [0.0, 1.0, 2.0],
        'accepted': [3, 0],
        'total': [4, 0],
        'y': [0.75, float('nan')],
        'error': [0.21650635094610965, float('nan')],
    }
    bins = efficiency_bins(source)
    assert bins['lo'] == [0.0, 1.0]
    assert bins['hi'] == [1.0, 2.0]
    assert bins['accepted'] == [3, 0]
    assert bins['total'] == [4, 0]
    assert bins['eff'][0] == 0.75
    assert np.isnan(bins['eff'][1])


def test_rejects_inconsistent_snapshot_rate():
    with pytest.raises(ValueError, match='counts'):
        efficiency_bins({'edges': [0.0, 1.0], 'accepted': [3], 'total': [4], 'y': [0.9], 'error': [0.1]})
