import boost_histogram as bh
import pytest
from figscripts.utils.report_data import extract_values, summary


def synthetic_report():
    record = {'inclusive_metrics': {}, 'prefit_classification': {}}
    bundle = {'hists': {}}
    for sample, accepted in [('input', [1, 1, 0, 0]), ('reference', [2, 4, 1, 0])]:
        record['inclusive_metrics'][sample] = {}
        record['prefit_classification'][sample] = {}
        bundle['hists'][sample] = {}
        for selection in ('physics', 'physics_hs', 'technical'):
            for point in ('very_loose', 'tight'):
                key = summary.level_key('proto', selection, point)
                counts = {'accepted': sum(accepted), 'total': 10}
                record['inclusive_metrics'][sample][key] = {
                    'trackeff_vs_eta': counts,
                    'fakeRatio_vs_phi': {'accepted': 0, 'total': 0},
                    'duplicationRatio_vs_phi': {'accepted': 0, 'total': 0},
                }
                record['prefit_classification'][sample][key] = {'matched': sum(accepted), 'fake': 1, 'duplicate': 0}
                total = bh.Histogram(bh.axis.Regular(4, 0, 4))
                total[...] = [4, 4, 2, 0]
                passed = total.copy()
                passed[...] = accepted
                bundle['hists'][sample][key] = {
                    name: {'accepted': passed, 'total': total}
                    for name in ('trackeff_vs_LogPt', 'trackeff_vs_eta')
                }
    return record, bundle


def test_reference_tracks_use_reference_counts_and_classification():
    record, bundle = synthetic_report()
    values = extract_values(record, bundle, sample='reference')
    for selection in values.values():
        for entry in selection.values():
            assert entry['rates']['efficiency'] == {'accepted': 7, 'total': 10}
            assert entry['rates']['fake_rate'] == {'accepted': 1, 'total': 8}
            assert entry['bins']['trackeff_vs_eta']['accepted'] == [6, 1]
            assert entry['bins']['trackeff_vs_LogPt']['total'] == [4, 4, 2, 0]


def test_missing_reference_is_not_replaced_with_input_tracks():
    record, bundle = synthetic_report()
    del record['inclusive_metrics']['reference']
    with pytest.raises(ValueError, match='reference'):
        extract_values(record, bundle, sample='reference')
