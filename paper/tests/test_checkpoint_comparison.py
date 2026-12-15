import copy

import matplotlib.pyplot as plt
from figscripts.figures import paper_review_assets as assets
from figscripts.utils import style
from figscripts.utils.diffeff import render_differential
from figscripts.utils.paper_requirements import load_requirements
from test_paper_requirements import synthetic_snapshot


def comparison_inputs():
    requirements = load_requirements()
    data = synthetic_snapshot(requirements)
    source = next(m for m in data['models'] if m['label'] == 'EdgeGeo, step 84,000')
    data['models'].append({**copy.deepcopy(source), 'label': 'EdgeGeo, step 70,000', 'color': style.COLOURS['edgegeo']})
    spec = copy.deepcopy(next(m for m in requirements['models'] if m['tag'] == 'EdgeGeo'))
    spec.update(
        source_label='EdgeGeo, step 70,000',
        label='EdgeGeo (new)',
        tag='EdgeGeoNew',
        color='#16457f',
        plot_label='EdgeGeo (new)\n70k steps; 80k train events',
    )
    requirements['models'].append(spec)
    return data, requirements


def test_comparison_roster_preserves_both_checkpoints_and_labels():
    data, requirements = comparison_inputs()
    original_colour = data['models'][-1]['color']
    models = assets.prepare(data, requirements=requirements)
    selected = assets.detailed_models(models, requirements=requirements)
    assert [m['tag'] for m in selected][-1] == 'EdgeGeoNew'
    assert {'EdgeGeo', 'EdgeGeoNew'} <= {m['tag'] for m in selected}
    assert selected[-1]['plot_label'] == 'GraphMF (new)\n70k updates; 80k train events'  # printed name
    raw = assets.paper_models(data['models'], requirements=requirements)
    assert raw[-1]['color'] == '#16457f'
    assert data['models'][-1]['color'] == original_colour


def test_checkpoint_colours_match_curves_and_legend_without_changing_matching_styles():
    data, requirements = comparison_inputs()
    models = assets.prepare(data, requirements=requirements)
    selected = [m for m in models if m['tag'] in ('EdgeGeo', 'EdgeGeoNew')]
    fig = render_differential(selected, 'technical')
    try:
        for ax in fig.axes:
            assert [line.get_color() for line in ax.lines] == [style.COLOURS['edgegeo']] * 2 + ['#16457f'] * 2
            assert [line.get_linestyle() for line in ax.lines] == ['--', '-', '--', '-']
        assert [h.get_color() for h in style.model_handles(selected)] == [style.COLOURS['edgegeo'], '#16457f']
    finally:
        plt.close(fig)


def test_custom_requirements_cli_generates_comparison_assets(tmp_path, monkeypatch):
    import json

    import fitz
    import yaml
    import zstandard
    from figscripts.utils.paper_requirements import select_snapshot

    data, requirements = comparison_inputs()
    contract = tmp_path / 'requirements.yaml'
    contract.write_text(yaml.safe_dump(requirements))
    snapshot = tmp_path / 'counts.json.zst'
    snapshot.write_bytes(zstandard.ZstdCompressor().compress(json.dumps(select_snapshot(data, requirements)).encode()))
    output = tmp_path / 'plots'
    monkeypatch.setattr(
        'sys.argv',
        ['paper_review_assets', '--requirements', str(contract), '--snapshot', str(snapshot), '--output', str(output)],
    )
    assets.main()
    assert {p.stem for p in output.glob('*.pdf')} == {
        'variations_physics',
        'pu200_comparison',
        'pu200_quality',
        'matching_tolerances',
        'selection_comparison',
    }
    assert 'EdgeGeoNewTechnicalTightEfficiency' in (output / 'macros/results.tex').read_text()
    assert 'GraphMF (new)' in (output / 'selection_metrics.tabular.tex').read_text()
    with fitz.open(output / 'pu200_comparison.pdf') as pdf:
        assert '70k updates; 80k train events' in pdf[0].get_text()
    for name in ('variations_physics', 'selection_comparison', 'matching_tolerances'):
        with fitz.open(output / f'{name}.pdf') as pdf:
            text = pdf[0].get_text()
            assert 'PU200, 1 event' in text
            assert 'ColliderML Internal' not in text
