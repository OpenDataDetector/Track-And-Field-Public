"""load_tracking_geometry_from_json with a fake `acts` (no pyacts needed)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

from tracking_core.colliderml_readers import load_tracking_geometry_from_json


def test_innermost_pixel_group_uses_layer_name(tmp_path):
    import json

    from tracking_core.colliderml_readers import detector_subregion_volumes

    path = tmp_path / 'geometry.json'
    path.write_text(
        json.dumps(
            {
                'volumes': [
                    {'volume_id': 9, 'name': 'OpenDataTracker|Pixels|PixelBarrel|PixelLayer0'},
                    {'volume_id': 10, 'name': 'OpenDataTracker|Pixels|PixelBarrel|PixelLayer1'},
                    {'volume_id': 21, 'name': 'OpenDataTracker|Pixels|PixelEndcapN|PixelEndcapN0'},
                ]
            }
        )
    )
    assert 'innermost_pixel' not in detector_subregion_volumes(path)
    groups = detector_subregion_volumes(path, include_innermost_pixel=True)
    assert groups['innermost_pixel'] == {9}
    assert groups['pixel'] == {9, 10, 21}


def fake_acts(monkeypatch):
    calls = []

    class Converter:
        Config = object

        def __init__(self, config):
            pass

        def fromFile(self, gctx, path):
            calls.append((gctx, path))
            return "geometry"

    pj = SimpleNamespace(TrackingGeometryJsonConverter=Converter)
    acts = SimpleNamespace(
        ActsPluginsPythonBindingsJson=pj,
        GeometryContext=SimpleNamespace(dangerouslyDefaultConstruct=lambda: "gctx"),
    )
    monkeypatch.setitem(sys.modules, "acts", acts)
    monkeypatch.setitem(sys.modules, "acts.ActsPluginsPythonBindingsJson", pj)
    return calls


def test_geometry_loads_via_from_file(tmp_path, monkeypatch):
    geometry = tmp_path / "odd.json"
    geometry.write_text("{}")
    calls = fake_acts(monkeypatch)
    assert load_tracking_geometry_from_json(geometry) == "geometry"
    assert calls == [("gctx", str(geometry))]
