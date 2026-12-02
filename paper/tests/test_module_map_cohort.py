import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('collector', Path(__file__).parents[1] / 'collect_module_map_counts.py')
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def test_explicit_cohort_preserves_order_and_requires_both_maps():
    candidates = {'meanrms4': {'3': '', '10': ''}, 'new_cuts': {'3': '', '10': ''}}
    assert collector.select_ids(candidates, 2, [3, 10]) == ['3', '10']
    assert collector.select_ids(candidates, 2, None) == ['10', '3']
    with pytest.raises(ValueError):
        collector.select_ids(candidates, 2, [3, 3])
    with pytest.raises(ValueError):
        collector.select_ids(candidates, 2, [3, 12])
