import hashlib
import json
import shutil

import pytest
from figscripts.figures import emulation_gpuh_macros as gm

# sections/appendix_ablation.tex (tab:emulation_scope and caption) and sections/lego.tex, Overleaf commit 761b41c
PAPER = {
    'emulation_gpu_hours': {
        'TrackFormers-inspired': 10,
        'HEPTv2-inspired': 80,
        'EGT-inspired': 70,
        'Edge classification': 30,
        'Object condensation': 30,
        'Default MaskFormer': 10,
        'Dynamic-query MaskFormer': 40,
    },
    'maskformer_outside_study': {'Default MaskFormer': 90, 'Dynamic-query MaskFormer': 80},
    'default_pu0_tuning_before_study': {'EdgeGeo': 160, 'FlexGeo': 110},
    'emulation_with_earlier_pu0_runs': {'Default MaskFormer': 160, 'Dynamic-query MaskFormer': 120},
}


def test_numbers_equal_the_paper_text():
    n = gm.numbers()
    assert {s: {k: r for k, (_, r) in v.items()} for s, v in n.items()} == PAPER


def test_macros():
    text = gm.macros(gm.numbers())
    for line in (
        r'\newcommand{\EmuGPUhTrackFormers}{10}',
        r'\newcommand{\EmuGPUhHeptv}{80}',
        r'\newcommand{\EmuGPUhDynamicQueryOutside}{80}',
        r'\newcommand{\EmuGPUhEdgeGeoTuning}{160}',
        r'\newcommand{\EmuGPUhFlexGeoTuning}{110}',
        r'\newcommand{\EmuGPUhMin}{10}',
        r'\newcommand{\EmuGPUhMaskFormerWithEarlier}{160}',
        r'\newcommand{\EmuGPUhDynamicQueryWithEarlier}{120}',
        r'\newcommand{\EmuGPUhMax}{80}',
    ):
        assert line in text
    assert text.count(r'\newcommand') == 15


def test_changed_inputs_fail(tmp_path):
    shutil.copytree(gm.RESULTS, tmp_path / 'r')
    (tmp_path / 'r/runs.csv').write_text((tmp_path / 'r/runs.csv').read_text() + ' ')
    with pytest.raises(ValueError, match='sha256'):
        gm.numbers(tmp_path / 'r')
    shutil.copy(gm.RESULTS / 'runs.csv', tmp_path / 'r/runs.csv')
    paper = json.loads((tmp_path / 'r/paper.json').read_text())
    paper['default_pu0_tuning_before_study']['EdgeGeo']['rounded'] = 150
    (tmp_path / 'r/paper.json').write_text(json.dumps(paper))
    (tmp_path / 'r/SHA256SUMS').write_text(
        ''.join(f"{hashlib.sha256((tmp_path / 'r' / f).read_bytes()).hexdigest()}  {f}\n" for f in gm.FILES)
    )
    with pytest.raises(ValueError, match='recomputed'):
        gm.numbers(tmp_path / 'r')
