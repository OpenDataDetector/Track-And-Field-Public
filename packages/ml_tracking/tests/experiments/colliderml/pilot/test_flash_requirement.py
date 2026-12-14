"""VanillaMF trackers and window hit filters need flash-attn, which uv.lock does not install: inference stops with an
explanation instead of "'NoneType' object is not callable" in the first attention call."""
import pytest

attention = pytest.importorskip("hepattn.models.attention")

from ml_tracking.experiments.colliderml.pilot.infer.checkpoint import require_flash_attention  # noqa: E402


def test_missing_flash_attn_stops_with_an_explanation(monkeypatch):
    monkeypatch.setattr(attention, "flash_attn_func", None)
    with pytest.raises(SystemExit, match="flash-attn"):
        require_flash_attention("a VanillaMF checkpoint")


def test_installed_flash_attn_passes(monkeypatch):
    monkeypatch.setattr(attention, "flash_attn_func", lambda *args, **kwargs: None)
    require_flash_attention("a VanillaMF checkpoint")
