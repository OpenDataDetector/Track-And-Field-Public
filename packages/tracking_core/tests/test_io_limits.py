"""A bounded smoke run must not request a complete dataset or unrelated tables."""
import polars as pl
from tracking_core import io


def test_missing_bounded_config_uses_bounded_download(monkeypatch):
    downloads = []
    loads = []
    monkeypatch.setattr(io, "list_local_configs", lambda *_: [])
    monkeypatch.setattr(io, "download_config", downloads.append)

    def load(config, **kwargs):
        loads.append((config, kwargs))
        return {"particles": pl.DataFrame({"event_id": range(20)}).lazy()}

    monkeypatch.setattr(io.colliderml, "load", load)
    frame = io.load_split(max_events=20)
    assert len(downloads) == 1
    assert downloads[0].config == "ttbar_pu0_particles"
    assert downloads[0].max_events == 20
    assert loads == [("ttbar_pu0", {"tables": ["particles"], "max_events": 20,
                                   "lazy": True, "auto_download": False})]
    assert frame["event_id"].to_list() == [event for event in range(20) if io._bucket(event) < 90]


def test_cached_bounded_config_needs_no_download(monkeypatch):
    monkeypatch.setattr(io, "list_local_configs", lambda *_: ["ttbar_pu0_particles"])

    def unexpected_download(*args, **kwargs):
        raise AssertionError("Cached bounded input must not download again")

    monkeypatch.setattr(io, "download_config", unexpected_download)
    monkeypatch.setattr(io.colliderml, "load", lambda *_, **__: {
        "particles": pl.DataFrame({"event_id": range(20)}).lazy()})
    assert len(io.load_split(max_events=20)) > 0
