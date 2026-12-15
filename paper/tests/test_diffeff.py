import json
import pickle

import numpy as np
import pytest
from figscripts.figures import paper_artifacts
from figscripts.utils import common, diffeff
from test_report_extraction import synthetic_report


def test_shared_reader_returns_complete_bin_grid():
    _, bundle = synthetic_report()
    full = common.binned(bundle, 'proto', 'trackeff_vs_eta')
    assert full['total'].tolist() == [4, 4, 2, 0]
    assert np.isnan(full['eff'][-1]) and np.isnan(full['err'][-1])
    reference = common.binned(bundle, 'proto', 'trackeff_vs_eta', sample='reference', selection='physics')
    assert reference['accepted'].tolist() == [2, 4, 1, 0]


def test_render_uses_counts_and_log_bin_positions_without_writing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bins = dict(
        lo=[0.5, 1, 2], hi=[1, 2, 4], accepted=[1, 2, 0], total=[2, 4, 0], eff=[0.5, 0.5, 0], err=[0.35, 0.25, 0]
    )
    series = [
        {
            'label': 'Acorn',
            'fam': 'acorn',
            'bins': {row: {name: bins for name in diffeff.HISTOGRAMS} for row in diffeff.ROWS},
        }
    ]
    fig = diffeff.render(series, annotation='ColliderML Internal, 3 events')
    line = fig.axes[0].lines[0]
    np.testing.assert_allclose(line.get_xdata(), [np.sqrt(2)])
    np.testing.assert_allclose(line.get_ydata(), [0.5])
    assert fig.axes[2].get_xscale() == 'log'
    assert not list(tmp_path.iterdir())
    diffeff.plt.close(fig)


def test_legacy_wrapper_preserves_outputs_and_uses_shared_renderer(tmp_path, monkeypatch):
    _, bundle = synthetic_report()
    bundle['eval_kwargs'] = {'num_events': 3}
    report = tmp_path / 'report'
    report.mkdir()
    (report / 'histograms.pkl').write_bytes(pickle.dumps(bundle))
    monkeypatch.setattr(common, 'FIG', tmp_path / 'fig')
    monkeypatch.setattr(common, 'FIGTEX', tmp_path / 'figures')
    calls = []
    original = diffeff.render

    def capture(series, **kwargs):
        calls.append(series)
        return original(series, **kwargs)

    monkeypatch.setattr(diffeff, 'render', capture)
    meta, missing = diffeff.draw(
        'legacy',
        [
            {'label': 'Acorn', 'fam': 'acorn', 'dir': str(report)},
            {'label': 'Missing', 'fam': 'box', 'dir': str(tmp_path / 'absent'), 'pending': 'evaluation'},
        ],
        lambda meta, missing: 'Legacy caption',
        'fig:legacy',
    )
    assert meta == {'num_events': 3} and len(missing) == 1
    assert len(calls) == 1
    assert (tmp_path / 'fig/legacy.pdf').is_file()
    assert 'Legacy caption' in (tmp_path / 'figures/legacy.tex').read_text()
    rows = json.loads((tmp_path / 'fig/legacy.json').read_text())['rows']
    assert len(rows) == 10  # Two pT bins and three eta bins per matching point.
    assert [r['total'] for r in rows if r['histogram'] == 'trackeff_vs_LogPt'] == [4, 2, 4, 2]
    with pytest.raises(ValueError, match='pre-fit'):
        common.binned(bundle, 'kf', 'trackeff_vs_eta')


@pytest.mark.parametrize(
    'kind,include_maskformer,expected',
    [
        ('baseline', False, ['acorn', 'reference']),
        ('baseline', True, ['acorn', 'window', 'reference']),
        ('variations', False, ['acorn', 'edgegeo', 'box']),
    ],
)
def test_new_entrypoints_use_shared_renderer(kind, include_maskformer, expected, tmp_path, monkeypatch):
    from test_paper_artifacts import synthetic_data

    calls = []
    original = diffeff.render

    def capture(series, **kwargs):
        calls.append(series)
        return original(series, **kwargs)

    monkeypatch.setattr(diffeff, 'render', capture)
    data = synthetic_data()
    if include_maskformer:
        data['models'].append(dict(data['models'][0], family='window', label='Synthetic MaskFormer'))
    paper_artifacts.write_plot(kind, data, tmp_path / f'{kind}.pdf', sample='Synthetic')
    assert len(calls) == 1
    assert [series['fam'] for series in calls[0]] == expected
