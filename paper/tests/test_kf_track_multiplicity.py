from copy import deepcopy

import numpy as np
import pytest
from figscripts.figures.kf_paper_draft import histogram_counts
from figscripts.utils.kf_paper import load_inputs, validate


def test_histograms_preserve_events_and_include_zero_and_maximum():
    model = {'tracks': {'proto': [0, 100, 200], 'fit': [0, 70, 130]}}
    edges, counts = histogram_counts([model])
    assert edges[0] == 0 and edges[-1] >= 200
    assert [int(hist.sum()) for hist in counts[0]] == [3, 3]
    np.testing.assert_array_equal(counts[0][0], np.histogram([0, 100, 200], edges)[0])


def test_inconsistent_event_counts_rejected():
    data = load_inputs()
    broken = deepcopy(data)
    broken['models'][0]['statistics']['proto']['nTotalTracks'] += 1
    with pytest.raises(ValueError, match='total'):
        validate(broken)
    broken = deepcopy(data)
    broken['models'][0]['tracks']['proto'].pop()
    with pytest.raises(ValueError, match='event'):
        validate(broken)
