import pickle

import pytest
from tracking_core.summary import load_bundle


@pytest.mark.parametrize('location', ['directory', 'original_name', 'compressed_name'])
def test_load_saved_compressed_histograms_without_expanding_to_disk(tmp_path, location):
    zstd = pytest.importorskip('zstandard')
    bundle = {'events': [35, 46], 'hists': {'input': {}, 'reference': {}}}
    compressed = tmp_path / 'histograms.pkl.zst'
    compressed.write_bytes(zstd.ZstdCompressor().compress(pickle.dumps(bundle)))
    path = {'directory': tmp_path, 'original_name': tmp_path / 'histograms.pkl', 'compressed_name': compressed}[
        location
    ]
    assert load_bundle(path) == bundle
    assert not (tmp_path / 'histograms.pkl').exists()
