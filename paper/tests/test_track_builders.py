import json
from pathlib import Path


def test_builder_appendix_matches_selected_gnn():
    from figscripts.utils.report_data import load_snapshot

    results = Path(__file__).resolve().parents[1] / 'results'
    data = json.loads((results / 'appendix/acorn-track-builder.json').read_text())
    fit = load_snapshot(results / 'pattern-recognition/counts.json.zst')
    model = next(row for row in fit['models'] if row['family'] == 'acorn')
    assert data['checkpoint'] == model['artifact_id']
    assert data['events'] == len(set(fit['events'])) == 1000
    assert [b['name'] for b in data['builders']] == ['FastWalkthrough', 'CC&JR', 'Pure CC']
    pre = load_snapshot(results / 'pattern-recognition/counts.json.zst')
    pre_model = next(row for row in pre['models'] if row['family'] == 'acorn')
    for axis in ('eta', 'LogPt'):
        pre_hist = pre_model['histograms']['proto[physics]@tight/trackeff_vs_' + axis]
        hist = model['histograms']['kf[physics]@tight/trackeff_vs_' + axis]
        assert pre_hist['edges'] == hist['edges'] and pre_hist['total'] == hist['total']
        for builder in data['builders'][1:]:
            for field in ('prefit_accepted', 'accepted'):
                assert all(0 <= a <= n for a, n in zip(builder[field][axis], hist['total'], strict=True))


def test_builder_plots_show_stage_matched_published_tracks(tmp_path, monkeypatch):
    from figscripts.figures import track_builders
    from figscripts.utils import diffeff, style
    from figscripts.utils.report_data import load_snapshot

    results = Path(__file__).resolve().parents[1] / 'results'
    counts = json.loads((results / 'appendix/acorn-track-builder.json').read_text())
    observed = []
    draw = diffeff.draw_efficiency

    def record(ax, bins, name, *, color, **kwargs):
        if color == style.COLOURS['reference']:
            observed.append((name, bins['accepted'], bins['total']))
        return draw(ax, bins, name, color=color, **kwargs)

    monkeypatch.setattr(diffeff, 'draw_efficiency', record)
    track_builders.render(counts, tmp_path)
    table = (tmp_path / 'gnn_track_builders.tex').read_text()
    assert r'\multicolumn{3}{c}{Loose DM [\%]} & \multicolumn{1}{c}{Tight DM [\%]}' in table
    assert 'Stage & Track builder & Efficiency & Fake rate & Duplicate rate & Efficiency' in table
    rows = [line.split(' & ') for line in table.splitlines() if r'\pm' in line]
    assert len(rows) == 6
    assert rows[0][3] == r'$1.12\pm0.01$'
    assert rows[3][3] == r'$0.45\pm0.01$'
    expected = []
    for source, stage in [('pattern-recognition/counts', 'proto'), ('pattern-recognition/counts', 'kf')]:
        models = load_snapshot(results / (source + '.json.zst'))['models']
        (published,) = [model for model in models if model['family'] == 'reference']
        for name in diffeff.HISTOGRAMS:
            h = published['histograms'][f'{stage}[physics]@tight/{name}']
            expected.append((name, h['accepted'], h['total']))
    assert observed == expected
