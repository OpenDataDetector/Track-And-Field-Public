import hashlib
import json
import math
import re
from pathlib import Path

import pytest
from figscripts.figures import kf_paper_assets, paper_review_assets
from figscripts.utils.paper_requirements import load_requirements
from figscripts.utils.report_data import load_snapshot

RESULTS = Path(__file__).resolve().parents[1] / 'results'


def test_shared_hit_counts_cover_both_stages_and_reproduce_the_paper_rates():
    directory = RESULTS / 'pattern-recognition'
    models = load_snapshot(directory / 'detailed-pu200.json.zst')['models']
    for model in models:
        for row in model['rates'].values():
            efficiency = row['efficiency']
            assert 0 < efficiency['accepted'] <= efficiency['total']
            if 'duplicate_rate' in row:
                assert efficiency['accepted'] + row['duplicate_rate']['accepted'] <= row['fake_rate']['total']
    fits = kf_paper_assets.load_inputs()
    for m in fits['models']:
        for stage in ('proto', 'fit'):
            assert m['statistics'][stage]['nTotalTracks'] == m['inclusive_statistics'][stage]['nTotalTracks']


def test_exporter_receipts_match_current_compressed_results():
    folder = RESULTS / 'pattern-recognition'
    receipt = json.loads((folder / 'counts.provenance.json').read_text())['snapshot']
    path = folder / receipt['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt['sha256']
    assert path.stat().st_size == receipt['size_bytes']
    kf_paper_assets.load_inputs()


def test_current_results_share_the_recorded_cohort():
    controls = load_snapshot(RESULTS / 'pattern-recognition/counts.json.zst')
    assert len(set(controls['events'])) == len(controls['events']) == 1000
    for m in controls['models']:
        if m['family'] in ('acorn', 'reference'):
            for axis in ('eta', 'LogPt'):
                pre, fit = (m['histograms'][s + '[physics]@tight/trackeff_vs_' + axis] for s in ('proto', 'kf'))
                assert pre['edges'] == fit['edges'] and pre['total'] == fit['total']


@pytest.mark.parametrize('metric', ['fake_rate', 'duplicate_rate'])
def test_all_displayed_quality_ratios_are_derived_from_current_counts(tmp_path, metric):
    data = load_snapshot(RESULTS / 'pattern-recognition/detailed-pu200.json.zst')
    requirements = load_requirements(detailed=True)
    models = paper_review_assets.prepare(data, requirements=requirements)
    sources = {model['label']: model for model in data['models']}

    def expected(spec, selection, point):
        rates = sources[spec['source_label']]['rates'][f'proto/{selection}/{point}']
        accepted = rates[metric]['accepted']
        total = rates[metric]['total'] if metric == 'fake_rate' else rates['efficiency']['accepted'] + accepted
        ratio = accepted / total
        error = math.sqrt(ratio * (1 - ratio) / total)
        digits = 3 if metric == 'fake_rate' else 4  # paper_review_assets.COLUMN_DIGITS
        return rf'${100 * ratio:.{digits}f}\pm{100 * error:.{digits}f}$'

    def rows(text):
        return [
            line.removesuffix(r' \\').split(' & ') for line in text.splitlines() if re.search(r'\$[\d.]+\\pm', line)
        ]

    baseline = [spec for spec in requirements['models'] if 'baseline' in spec['roles']]
    tags = {spec['tag'] for spec in baseline}
    table = paper_review_assets.baseline_table([m for m in models if m['tag'] in tags])
    actual = [row[2 if metric == 'fake_rate' else 3] for row in rows(table)]
    assert actual == [expected(spec, 'technical', 'very_loose') for spec in baseline]
    checked = len(actual)
    fitting = kf_paper_assets.load_inputs()
    kf_paper_assets.make_tables(fitting, tmp_path)
    macros = (tmp_path / 'kf_macros.tex').read_text()
    for model in fitting['models']:
        tag = kf_paper_assets.MODEL_TAGS[model['family']]
        for stage, label in [('proto', 'Proto'), ('fit', 'Fit')]:
            if metric == 'fake_rate':
                stats = model['inclusive_statistics'][stage]
                value = 100 * stats['nTotalFakeTracks'] / stats['nTotalTracks']
                suffix, digits = 'Fake', 2
            else:
                stats = model['statistics'][stage]
                value = 100 * stats['nTotalDuplicateTracks'] / stats['nTotalMatchedTracks']
                suffix, digits = 'Duplicate', 3
            assert rf'\newcommand{{\KF{tag}{label}{suffix}}}{{{value:.{digits}f}}}' in macros
            checked += 1
    assert checked == 15
