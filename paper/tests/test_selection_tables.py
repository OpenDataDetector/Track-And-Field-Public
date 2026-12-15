from figscripts.figures import selection_tables
from tracking_core import definitions, eval


def test_tables_follow_selection_code(monkeypatch):
    original = eval.selection_cuts

    def changed(name):
        return {**original(name), 'ptMin': 2.25, 'rhoMax': 4.5}

    monkeypatch.setattr(eval, 'selection_cuts', changed)
    table = selection_tables.particle_table()
    assert table.count('$2.25$') == 3
    assert table.count('$4.5$') == 3
    assert 'Technical' in table
    assert 'Charged primary' in table


def test_matching_macros_follow_code(monkeypatch):
    monkeypatch.setattr(definitions, 'WORKING_POINTS', {'very_loose': (0.6, True), 'loose': (0.8, False)})
    text = selection_tables.selection_macros()
    assert r'\newcommand{\MatchingVeryLoosePercent}{60}' in text
    assert r'\newcommand{\MatchingLoosePercent}{80}' in text


def test_manuscript_matching_assumptions():
    assert definitions.DEFAULT_WORKING_POINT == 'very_loose'
    assert {name: double for name, (_, double) in definitions.WORKING_POINTS.items()} == {
        'very_loose': True,
        'loose': False,
        'tight': True,
        'perfect': True,
    }


def test_track_thresholds_follow_code(monkeypatch):
    monkeypatch.setattr(definitions, 'DEFAULT_MIN_MEASUREMENTS', 11)
    monkeypatch.setattr(definitions, 'SEED_MIN_TRANSVERSE_DISTANCE_MM', 12.5)
    monkeypatch.setattr(definitions, 'RECO_PT_CUT', 0.75)
    text = selection_tables.selection_macros()
    assert r'\newcommand{\SelectionMinMeasurements}{11}' in text
    assert r'\newcommand{\SelectionSeedSeparationMm}{12.5}' in text
    assert r'\newcommand{\SelectionRecoPtGeV}{0.75}' in text
    assert all(line.startswith((r'% ', r'\newcommand{')) for line in text.splitlines())


def test_truth_cuts_follow_selection_code(monkeypatch):
    original = eval.selection_cuts
    monkeypatch.setattr(eval, 'selection_cuts', lambda name: {**original(name), 'ptMin': 2.25, 'absEtaMax': 2.7})
    text = selection_tables.selection_macros()
    assert r'\newcommand{\SelectionTruthPtGeV}{2.25}' in text
    assert r'\newcommand{\SelectionAbsEtaMax}{2.7}' in text


def test_vertex_id_is_rendered_as_integer_selection(monkeypatch):
    assert 'Primary vertex ID & All & $1$ & All' in selection_tables.particle_table()
    original = eval.selection_cuts

    def changed(name):
        cuts = original(name)
        if name == 'physics_hs':
            cuts.update(minPrimaryVertexId=4, maxPrimaryVertexId=7)
        return cuts

    monkeypatch.setattr(eval, 'selection_cuts', changed)
    assert r'$4 \leq v \leq 6$' in selection_tables.particle_table()


def test_cli_writes_reproducible_tables(tmp_path):
    selection_tables.main(['--output-dir', str(tmp_path)])
    expected = {
        'evaluation_particles.tex': selection_tables.particle_table(),
        'macros/selections.tex': selection_tables.selection_macros(),
    }
    assert {str(p.relative_to(tmp_path)): p.read_text() for p in tmp_path.rglob('*.tex')} == expected
