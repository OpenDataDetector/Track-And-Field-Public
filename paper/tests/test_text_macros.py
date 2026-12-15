import hashlib
from pathlib import Path

import pytest
from figscripts.figures import text_macros

RESULTS = Path(__file__).resolve().parents[1] / 'results'
TOPICS = ('window-cost', 'training-cost', 'dynknn', 'gpu-profile', 'shared-hits', 'neighbourhoods')

# Values the committed results give (2026-11-28). A change here changes a number in the paper text.
EXPECTED = {
    'WindowStepIncreaseDefaultPercent': '18',
    'WindowStepIncreaseContiguousPercent': '29',
    'WindowStepIncreaseMaxPercent': '29',
    'WindowPeakMemoryChangePercent': '0.4',
    'FilterWindowStepIncreasePercent': '69',
    'ReachPublishedNarrowPercent': '13',
    'ReachPublishedWidePercent': '41',
    'ReachPublishedWiderPercent': '64',
    'ReachEdgeWiderPercent': '96',
    'EdgeGeoLoggedGPUHours': '277.4',
    'EdgeGeoLoggedGPUHoursAbout': '280',
    'FlexGeoLoggedGPUHours': '722.0',
    'FlexGeoLoggedGPUHoursAbout': '720',
    'FlexGeoEdgeFilterLoggedGPUHours': '639.0',
    'FlexGeoEdgeFilterLoggedGPUHoursAbout': '640',
    'MaskFormerNarrowLoggedGPUHours': '562.9',
    'MaskFormerNarrowLoggedGPUHoursAbout': '560',
    'MaskFormerLoggedGPUHours': '689.7',
    'MaskFormerLoggedGPUHoursAbout': '690',
    'MaskFormerLedgerGPUHoursNarrowPart': '443',
    'MaskFormerLedgerGPUHoursWidePart': '128',
    'MaskFormerLedgerGPUHoursContinuation': '204',
    'MaskFormerLedgerGPUHours': '775.4',
    'DynKnnStepIncreaseDefaultPercent': '17',
    'DynKnnStepIncreaseContiguousPercent': '23',
    'DynKnnTrackerLatencyMs': '247',
    'DynKnnPlainTrackerLatencyMs': '83',
    'DynKnnTrackerLatencyRatio': '3.0',
    'KnnInspectionEvents': '117',
    'KnnAddedDifferentMinPercent': '98.4',
    'KnnAddedDifferentMaxPercent': '99.9',
    'KnnLastSearchSamePercent': '1.6',
    'ModuleMapConsecutivePercent': '99.5',
    'KnnSwapAllTightEff': '91.8',
    'KnnSwapNoSameTightEff': '91.0',
    'KnnSwapOnlySameTightEff': '0',
    'KnnSameParticleGainSharePercent': '25',
    'KnnNoLastSearchGainSharePercent': '35',
    'KnnVolumeSearchComparisonsPercent': '15',
    'KnnVolumeSearchTightEff': '90.9',
    'GNNScatterKernelMs': '160',
    'GNNBfKernelMs': '204',
    'GNNNoAutocastMs': '104',
    'CKFSharedHitPercent': '0.69',
    'CKFTracksWithSharedHitPercent': '14',
    'CKFPaperThousandSharedHitPercent': '0.68',
    'CKFPaperThousandTracksWithSharedHitPercent': '14',
    'NbhdTrackHits': '13',
    'NbhdWindowHits': '513',
    'NbhdBandHits': '597',
    'NbhdWindowOther': '1',
    'NbhdBandOther': '2',
    'NbhdBoxHits': '124',
    'NbhdBoxOther': '7',
    'NbhdGraphNeighbours': '7',
    'NbhdGraphOther': '3',
}


def test_committed_results_give_the_recorded_values():
    entries = text_macros.macros()
    names = [name for _, name, _ in entries]
    assert len(names) == len(set(names))
    assert all(name.isalpha() for name in names)
    assert {name: value for _, name, value in entries} == EXPECTED


def test_rendered_file_comments_every_macro(tmp_path):
    text = text_macros.render(text_macros.macros())
    lines = text.splitlines()[1:]
    assert all(
        c.startswith('% ') and m.startswith(r'\newcommand{') for c, m in zip(lines[::2], lines[1::2], strict=True)
    )


@pytest.mark.parametrize('topic', TOPICS)
def test_new_collections_match_their_checksums(topic):
    directory = RESULTS / topic
    listed = set()
    for line in (directory / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        listed.add(name)
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
    assert {p.name for p in directory.iterdir()} - {'SHA256SUMS', 'README.md'} == listed


@pytest.mark.parametrize(
    'value, digits, text',
    [
        (204.5, 0, '205'),
        (82.504, 0, '83'),
        (18.47, 0, '18'),
        (0.6863, 2, '0.69'),
        (91.04, 1, '91.0'),
        (12345.0, 0, '12{,}345'),
    ],
)
def test_fixed_rounds_half_up(value, digits, text):
    assert text_macros.fixed(value, digits) == text


@pytest.mark.parametrize(
    'value, text',
    [
        (562.9, '560'),
        (722.0, '720'),
        (277.4, '280'),
        (95.0, '95'),
        (9.45, '9.5'),
        (1234.0, '1200'),
        (0.995, '1.0'),
        (99.5, '100'),
    ],
)
def test_about_keeps_two_significant_figures(value, text):
    assert text_macros.about(value) == text


def test_chain_hours_weights_each_row_by_the_updates_since_the_previous_row():
    rows = [
        {'run': 'a', 'step': '50', 'step_seconds': '1.0'},
        {'run': 'a', 'step': '100', 'step_seconds': '2.0'},
        {'run': 'a', 'step': '150', 'step_seconds': '9.0'},
        {'run': 'b', 'step': '150', 'step_seconds': '3.0'},
        {'run': 'b', 'step': '200', 'step_seconds': '3.0'},
    ]
    hours = text_macros.chain_hours(rows, [('a', 0, 100), ('b', 100, 200)])
    assert hours == pytest.approx((50 * 1 + 50 * 2 + 50 * 3 + 50 * 3) * 4 / 3600)
    with pytest.raises(ValueError, match='ends at 150, expected 300'):
        text_macros.chain_hours(rows, [('a', 0, 300)])
    with pytest.raises(
        ValueError, match='ends at 100, expected 120'
    ):  # the parent's last row before the branch is missing
        text_macros.chain_hours(rows, [('a', 0, 120), ('b', 120, 200)])
    gap = [r for r in rows if r['step'] != '50']
    with pytest.raises(ValueError, match='not 50 updates apart'):  # a missing first row
        text_macros.chain_hours(gap, [('a', 0, 100), ('b', 100, 200)])
