from types import SimpleNamespace

import numpy as np
import pytest
from tracking_core.eval_helpers import pooled_resolution


def native(values, edges):
    return SimpleNamespace(
        histogram=SimpleNamespace(
            values=lambda: np.asarray(values), axis=lambda _: SimpleNamespace(edges=np.asarray(edges))
        )
    )


def test_matched_count_includes_tails_without_flow_bins():
    histogram = native([1, 2, 3, 4], [-2, -1, 0, 1, 2])
    calls = []

    def fitter(hist, interval):
        calls.append(interval)
        assert hist.histogram.values().sum() == 10
        return 0, 0.5, 0.01, 0.02

    result = pooled_resolution(histogram, matched_tracks=26, fit_function=fitter)
    assert calls == [None, (-1.5, 1.5), (-1.5, 1.5)]
    assert result['entries'] == 26
    assert result['core_fraction_min'] == 5 / 26
    assert result['core_fraction_max'] == 10 / 26
    assert result['sigma'] == 0.5
    assert result['outside_range'] == 16


def test_native_gaussian_fit_on_complete_histogram():
    pytest.importorskip('acts.examples.scipy')
    edges = np.linspace(-2, 2, 801)
    centres = (edges[:-1] + edges[1:]) / 2
    counts = np.round(1000 * np.exp(-0.5 * (centres / 0.02) ** 2))
    result = pooled_resolution(native(counts, edges), matched_tracks=counts.sum() + 30)
    assert result['sigma'] == pytest.approx(0.02, rel=0.01)
    assert result['entries'] == counts.sum() + 30
    assert 0 < result['core_fraction_min'] <= result['core_fraction_max'] < 1


def test_fit_failure_is_explicit():
    with pytest.raises(ValueError, match='fit failed'):
        pooled_resolution(native([1, 2], [-1, 0, 1]), matched_tracks=3, fit_function=lambda *_: None)


def test_standard_export_keeps_finite_bins():
    bh = pytest.importorskip('boost_histogram')
    from tracking_core import eval_helpers

    hist = bh.Histogram(bh.axis.Variable([-1, 0, 1]), storage=bh.storage.Weight())
    hist.fill([-5, -0.5, 0.5, 0.5, 5, 10])
    exported = eval_helpers._to_bh(hist)
    assert exported.axes[0].edges.tolist() == [-1, 0, 1]
    assert exported.values().tolist() == [1, 2]
    assert exported.values(flow=True).tolist() == [1, 1, 2, 2]
    assert exported.variances(flow=True).tolist() == [1, 1, 2, 2]


def test_pooled_export_uses_complete_counts_and_reports_sparse_windows():
    from tracking_core.eval_helpers import SampleWriters, collect_resolutions

    bh = pytest.importorskip('boost_histogram')
    hist = bh.Histogram(bh.axis.Regular(4, -2, 2))
    hist.fill([-10, -0.5, 0.5, 10])
    hists = {'res_' + p: hist for p in ('d0', 'z0', 'phi', 'theta', 'qop', 'qopt_rel')}
    writers = {'input': SampleWriters(performance={'fit': object()})}
    stats = {'input': {'kf': {'nTotalMatchedTracks': 4}}}
    pooled, _ = collect_resolutions(writers, stats, {'input': {'fit': hists}})
    assert all(
        r == dict(entries=4, outside_range=2, status='insufficient_entries') for r in pooled['input']['fit'].values()
    )
    stats['input']['kf']['nTotalMatchedTracks'] = 1
    with pytest.raises(ValueError, match='exceeds matched count'):
        collect_resolutions(writers, stats, {'input': {'fit': hists}})


def test_pooled_export_fits_regular_histogram_with_flow():
    bh = pytest.importorskip('boost_histogram')

    hist = bh.Histogram(bh.axis.Regular(4, -2, 2))
    hist.fill([-10, -0.5, 0.5, 10])
    result = pooled_resolution(hist, matched_tracks=4, fit_function=lambda *_: (0, 0.5, 0.01, 0.01))
    assert result['entries'] == 4
    assert result['core_fraction_min'] == result['core_fraction_max'] == 0.5


@pytest.mark.parametrize('matched', [0, -1, 2, float('nan'), float('inf')])
def test_invalid_matched_denominator_is_rejected(matched):
    with pytest.raises(ValueError, match='counts'):
        pooled_resolution(
            native([1, 2], [-1, 0, 1]), matched_tracks=matched, fit_function=lambda *_: (0, 0.1, 0.01, 0.01)
        )


def test_core_outside_histogram_cannot_be_counted():
    with pytest.raises(ValueError, match='beyond finite residual range'):
        pooled_resolution(native([1, 2], [-1, 0, 1]), matched_tracks=10, fit_function=lambda *_: (0, 1, 0.01, 0.01))
