from figscripts.figures import paper_review_assets as paper
from figscripts.utils.report_data import load_snapshot


def test_detailed_cohort_and_pt_boundaries():
    data = load_snapshot(paper.DEFAULT_PATH.with_name('detailed-pu200.json.zst'))
    for model in data['models']:
        for rows in model['pt_bins'].values():
            assert [row[:2] for row in rows] == [[1, 2], [2, 5], [5, 15], [15, 50]]
        rows = model['track_stats']['per_event']
        assert [r['event_id'] for r in rows] == data['events']
        assert (
            sum(r['n_prototracks'] for r in rows) == model['rates']['proto/technical/very_loose']['fake_rate']['total']
        )
    assert len(set(data['events'])) == len(data['events']) == 9998
    assert paper.pt_value([15, 50, 1000, 80, 20], 'duplicates') == '20.000'


def test_technical_table_uses_the_standard_pt_ranges(tmp_path):
    """tab:highpt_technical: rows 1 to 2.3, 2.3 to 8.1, 8.1 to 15.2 and 15.2 to 100 GeV from the log-pT histograms;
    the last two rows together are the high pT of the paper. VanillaMF comes from the companion file."""
    import json

    import pytest

    snapshot = paper.DEFAULT_PATH.with_name('detailed-pu200.json.zst')
    data = load_snapshot(snapshot)
    logpt = json.loads(snapshot.with_name('logpt-pu200.json').read_text())
    bins = paper.technical_pt_bins(data, logpt)
    for tag, levels in bins.items():
        for level, rows in levels.items():
            assert [r[:3] for r in rows] == [
                ['1', '2.3', 6880747],
                ['2.3', '8.1', 1136429],
                ['8.1', '15.2', 42164],
                ['15.2', '100', 24525],
            ], (tag, level)
    stored = {m['tag']: m for m in data['models']}
    assert not stored['MaskFormer']['histograms'] and len(stored['DynKnn']['histograms']) > 0
    # high pT on these events: GraphMF-kNN 90.90 %, CKF tracks 93.21 % (tight DM)
    for tag, expected in (('DynKnn', 90.90), ('Published', 93.21)):
        rows = bins[tag]['proto@tight'][2:]
        assert 100 * sum(r[3] for r in rows) / sum(r[2] for r in rows) == pytest.approx(expected, abs=0.005)
    paper.tables(data, tmp_path, logpt)
    text = (tmp_path / 'highpt_technical.tex').read_text()
    assert r'Tight DM & 1--2.3 & 92.67 & 90.04 & 87.13 & \textbf{93.08} & 64.99 & 81.89 \\' in text
    assert r' & 15.2--100 & \textbf{99.12} & 98.45 & 96.81 & 98.88 & 95.32 & 98.42 \\' in text
    assert '15--50' in (tmp_path / 'highpt_hardscatter.tex').read_text()  # stored table bins, stated in the caption
    macros = '\n'.join(paper.pt_range_macros(bins))
    for line in (
        r'\newcommand{\PtBinsCkfTightLowest}{81.9}',
        r'\newcommand{\PtBinsCkfTightHighest}{93.1}',
        r'\newcommand{\PtBinsVanillaTightMin}{63.7}',
        r'\newcommand{\PtBinsVanillaTightMax}{74.6}',
        r'\newcommand{\PtBinsTopMin}{15.2}',
        r'\newcommand{\PtBinsEdgeGeoLooseTop}{98.45}',
        r'\newcommand{\PtBinsCkfLooseTop}{98.42}',
    ):
        assert line in macros
    changed = json.loads(json.dumps(logpt))
    changed['models']['DynKnn']['proto@tight/trackeff_vs_LogPt']['accepted'][7] += 1
    with pytest.raises(ValueError, match='differ from the snapshot'):
        paper.technical_pt_bins(data, changed)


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
        assert (counts['nTotalMatchedParticles'], counts['nTotalParticles']) == (
            efficiency['accepted'],
            efficiency['total'],
        )
        rows = source['track_stats']['per_event']
        assert models[family]['tracks']['proto'] == [r['n_prototracks'] for r in rows]
    assert 'published' not in models
    assert set(data['quality_pt']['models']) == set(models) - {'window'}
    resolutions, effects = make_tables(data, tmp_path)
    assert len(resolutions) == 72
    assert len(effects) == 18
    assert models['truth']['statistics']['fit']['nTotalDuplicateTracks'] == 0
