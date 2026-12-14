import csv
import hashlib
import shutil

import collect_study_gpuh as cs
import pytest
from figscripts.figures import study_gpuh_macros as sm
from figscripts.figures import text_macros as tm
from figscripts.utils.pu0_results import NOT_SHOWN

EXPECTED_RUNS = (264, 492, 581)   # final runs of the tables, runs of the paper configurations, study directory
EXPECTED_PU0 = {'table': 1397, 'paper': 1760, 'study': 2139}
EXPECTED_FILTERS = {'VanillaMF filter': 41.2, 'GraphMF filter': 11.4, 'RopeMF filter': 11.5}
EXPECTED_PU200 = 2002
EXPECTED_MACROS = (r'\newcommand{\PuZeroStudyGPUHours}{2139}', r'\newcommand{\PuZeroStudyGPUHoursAbout}{2100}',
                   r'\newcommand{\PuZeroStudyPaperGPUHoursAbout}{1800}', r'\newcommand{\PuZeroStudyFinalGPUHoursAbout}{1400}',
                   r'\newcommand{\PuZeroStudyFinalRuns}{264}', r'\newcommand{\PuZeroTuningOutsideStudyGPUHoursAbout}{430}',
                   r'\newcommand{\PuZeroStudyWithTuningGPUHoursAbout}{2600}', r'\newcommand{\DynKnnLoggedGPUHours}{249.1}',
                   r'\newcommand{\HitFilterTrainGPUHours}{64}', r'\newcommand{\PuTwoHundredTrackerGPUHours}{1938}',
                   r'\newcommand{\PuTwoHundredTrainGPUHours}{2002}', r'\newcommand{\PuTwoHundredTrainGPUHoursAbout}{2000}',
                   r'\newcommand{\AcornTrainGPUHoursAbout}{400}', r'\newcommand{\PuTwoHundredFilterSwapGPUHoursAbout}{1400}',
                   r'\newcommand{\PuTwoHundredHighPtGPUHoursAbout}{880}')


def test_classification_of_study_runs():
    arms = cs.paper_arms()
    assert len(set(arms.values()) - set(cs.DEFAULTS.values())) == 30   # 29 variations and the composite
    assert cs.NOT_SHOWN == NOT_SHOWN
    assert cs.classify('ab_final_only_eg_s1001', arms)[1:] == ('', 'final', False)   # configuration not shown
    assert cs.classify('ab_no_dice_eg_s1003', arms) == ('variation no_dice_eg', 'no_dice', 'final', True)
    assert cs.classify('ab_norope_fg_s1006', arms) == ('variation norope_fg', 'norope_fg', 'final', True)
    assert cs.classify('ab_lr_quarter_eg_s1001', arms)[1] == 'lr_half'
    assert cs.classify('ab_default_flex_fg_s1002', arms) == ('default default_flex_fg', 'default_ropemf', 'final', True)
    assert cs.classify('smoke_w3ref_default_flex_fg_s1001', arms)[1:] == ('default_ropemf', 'smoke', False)
    assert cs.classify('time2_ab_dec4_eg_s1001', arms)[1:] == ('dec4', 'smoke', False)
    assert cs.classify('ab_default_repeat_eg_s1001', arms)[1:] == ('', 'final', False)   # arm not in the paper
    assert cs.classify('ab_box_eg_s1001', arms)[1:] == ('', 'final', False)
    assert cs.classify('le1_egt_a_lr05_s1002', arms) == ('EGT-inspired', 'egt', 'final', True)
    assert cs.classify('le1_egt_a_lr1_s901', arms) == ('EGT-inspired', 'egt', 'screen', False)
    assert cs.classify('ahr_d_lion05_60k_s1001', arms) == ('AlphaHits-inspired', 'tok', 'final', True)
    assert cs.classify('ahr_d_lion1_60k_s1001', arms) == ('AlphaHits-inspired', 'tok', 'final', False)   # other scales
    assert cs.classify('ahr_d_adamw05_120k_s1001', arms) == ('AlphaHits-inspired', 'tok', 'final', False)
    assert cs.classify('ref_c_lion08_60k_s1001', arms) == ('TrackFormers-inspired with Refiner', 'tok', 'final', True)
    assert cs.classify('ref_c_lion02_60k_s1001', arms) == ('TrackFormers-inspired with Refiner', 'tok', 'final', False)
    assert cs.classify('ref_c_lr2_s1001', arms) == ('TrackFormers-inspired with Refiner', 'tok', 'final', False)
    assert cs.classify('aht_e_lion1_60k_s1001', arms) == ('AlphaHits-inspired', 'tok', 'final', True)   # first stage
    assert cs.classify('hf_c_s1001', arms)[1:] == ('', 'final', False)


def test_totals_and_cross_checks():
    n = sm.numbers()
    hours, runs = n['pu0']['hours'], n['pu0']['runs']
    assert hours['table'] < hours['paper'] < hours['study']
    assert n['pu0']['table_configurations'] == 38   # 37 configurations less own_decoding (a readout), plus two defaults
    assert (runs['table'], runs['paper'], runs['study']) == EXPECTED_RUNS
    assert {k: round(v) for k, v in hours.items() if k != 'marginal_upper'} == EXPECTED_PU0
    for value, reference in n['pu0']['emulations'].values():   # tab:emulation_scope, to the nearest 10
        assert round(value/10) == round(reference/10) or abs(value - reference) < sm.TOLERANCE
    trackers = n['pu200']['trackers']
    rows = tm.read_csv(sm.RESULTS/'training-cost/logged-step-seconds.csv')
    for name, tag in (('GraphMF', 'EdgeGeo'), ('RopeMF', 'FlexGeo'), ('VanillaMF', 'MaskFormer')):
        assert trackers[name] == tm.chain_hours(rows, tm.CHAINS[tag])   # the numbers of text_numbers.tex
    assert {k: round(v, 1) for k, v in trackers.items()} == {'GraphMF': 277.4, 'GraphMF-kNN': 249.1, 'RopeMF': 722.0,
                                                             'VanillaMF': 689.7}
    assert {k: round(v, 1) for k, v in n['pu200']['filters'].items()} == EXPECTED_FILTERS
    assert round(n['pu200']['total']) == EXPECTED_PU200
    assert round(n['pu200']['gnn'], 1) == 401.8 and n['pu200']['gnn_gpu'] == 'NVIDIA H100 NVL'


def test_macros():
    text = sm.macros(sm.numbers())
    for line in EXPECTED_MACROS:
        assert line in text
    assert text.count(r'\newcommand') == 25
    # GPU-h cell of the TrackFormers- and AlphaHits-inspired row of tab:emulation_scope (sections/appendix_ablation.tex)
    groups = sm.numbers()['pu0']['groups']
    assert round(groups['TrackFormers-inspired token'] + groups['TrackFormers-inspired with Refiner'], 1) == 98.8
    assert round(groups['AlphaHits-inspired'], 1) == 123.3
    assert r'\newcommand{\EmuScopeTrackFormersGPUHours}{100}' in text
    assert r'\newcommand{\EmuScopeAlphaHitsGPUHours}{120}' in text
    assert r'\newcommand{\EmuScopeVanillaMFGPUHours}{160}' in text
    assert r'\newcommand{\EmuScopeDynamicQueryGPUHours}{120}' in text
    # the printed totals do not contain the earlier PU0 runs of the two scope cells
    assert r'\newcommand{\PuZeroTuningOutsideStudyGPUHoursAbout}{430}' in text
    assert r'\newcommand{\PuZeroStudyWithTuningGPUHoursAbout}{2600}' in text


def test_changed_inputs_fail(tmp_path):
    shutil.copytree(sm.RESULTS/'study-gpuh', tmp_path/'r/study-gpuh')
    for folder in ('training-cost', 'emulation-gpuh'):
        shutil.copytree(sm.RESULTS/folder, tmp_path/'r'/folder)
    path = tmp_path/'r/study-gpuh/pu0-runs.csv'
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError, match='sha256'):
        sm.numbers(tmp_path/'r')
    with open(sm.RESULTS/'study-gpuh/pu0-runs.csv', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:   # an emulation row that no longer agrees with tab:emulation_scope
        if r['group'] == 'EGT-inspired':
            r['gpu_hours'] = f"{2*float(r['gpu_hours']):.6f}"
    with open(path, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    folder = tmp_path/'r/study-gpuh'
    (folder/'SHA256SUMS').write_text(''.join(
        f'{hashlib.sha256((folder/f).read_bytes()).hexdigest()}  {f}\n' for f in sm.FILES))
    with pytest.raises(ValueError, match='EGT-inspired'):
        sm.numbers(tmp_path/'r')
