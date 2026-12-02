from figscripts.figures import paper_review_assets as paper
from figscripts.utils.report_data import load_snapshot


def test_detailed_cohort_and_pt_boundaries():
    data = load_snapshot(paper.DEFAULT_PATH.with_name('detailed-pu200.json.zst'))
    for model in data['models']:
        for rows in model['pt_bins'].values():
            assert [row[:2] for row in rows] == [[1, 2], [2, 5], [5, 15], [15, 50]]
        rows = model['track_stats']['per_event']
        assert [r['event_id'] for r in rows] == data['events']
        assert sum(r['n_prototracks'] for r in rows) == model['rates']['proto/technical/very_loose']['fake_rate']['total']
    assert len(set(data['events'])) == len(data['events']) == 9998
    assert paper.pt_value([15, 50, 1000, 80, 20], 'duplicates') == '20.000'


def test_fitting_reference_and_table_roster(tmp_path):
    from figscripts.figures.kf_paper_assets import MODEL_TAGS, make_tables
    from figscripts.utils.kf_paper import INPUT, load_inputs

    data = load_inputs(INPUT.with_name('selected-pu200.json.zst'))
    models = {m['family']: m for m in data['models']}
    prefit = load_snapshot(paper.DEFAULT_PATH.with_name('detailed-pu200.json.zst'))
    assert data['events'] == prefit['events']
    assert data['cohort_sha256'] == prefit['cohort_sha256']
    for family in models.keys() - {'truth'}:
        counts = models[family]['statistics']['proto']
        tag = 'NewGNN' if family == 'acorn' else MODEL_TAGS[family]
        source = next(m for m in prefit['models'] if m['tag'] == tag)
        efficiency = source['rates']['proto/technical/very_loose']['efficiency']
        assert (counts['nTotalMatchedParticles'], counts['nTotalParticles']) == (efficiency['accepted'], efficiency['total'])
        rows = source['track_stats']['per_event']
        assert models[family]['tracks']['proto'] == [r['n_prototracks'] for r in rows]
    assert 'published' not in models
    assert set(data['quality_pt']['models']) == set(models)-{'window'}
    resolutions, effects = make_tables(data, tmp_path)
    assert len(resolutions) == 72
    assert len(effects) == 18
    assert models['truth']['statistics']['fit']['nTotalDuplicateTracks'] == 0
