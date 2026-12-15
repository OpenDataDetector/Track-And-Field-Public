"""Small released files live inside tar archives of the Zenodo record. A local copy of the record (the archives next
to the individual files) named by MODEL_SEARCH_PATH must be enough for `fetch` and `verify`, without the network."""

import hashlib
import io
import json
import tarfile

import pytest
from tracking_core.released_models import Manifest, main


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def record(tmp_path):
    """A two-file release: one file of its own and one member of `small.tar`; the record copy is in `download/`."""
    member, single = b"plan contents\n", b"checkpoint bytes"
    download = tmp_path / "download"
    download.mkdir()
    (download / "model.ckpt").write_bytes(single)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        info = tarfile.TarInfo("plan.json")
        info.size = len(member)
        tar.addfile(info, io.BytesIO(member))
    archive = buffer.getvalue()
    (download / "small.tar").write_bytes(archive)
    url = "https://zenodo.invalid/records/1/files/"
    manifest = {
        "schema_version": 1,
        "doi": "10.5281/zenodo.1",
        "archives": {"small.tar": {"url": url + "small.tar", "size_bytes": len(archive), "sha256": digest(archive)}},
        "artifacts": {
            "config.plan": {
                "filename": "plan.json",
                "member": "plan.json",
                "kind": "config",
                "url": url + "small.tar",
                "size_bytes": len(member),
                "sha256": digest(member),
            },
            "checkpoint.model": {
                "filename": "model.ckpt",
                "kind": "checkpoint",
                "url": url + "model.ckpt",
                "size_bytes": len(single),
                "sha256": digest(single),
                "depends_on": ["config.plan"],
            },
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path, download, tmp_path / "cache", member


def no_network(*args, **kwargs):
    raise AssertionError("no download expected: the archive is in MODEL_SEARCH_PATH")


def test_fetch_takes_a_member_from_an_archive_in_the_search_path(record, monkeypatch):
    path, download, cache, member = record
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    manifest = Manifest(path, cache=cache, search=str(download))
    resolved = manifest.resolve("config.plan", download=True)
    assert resolved == cache / "plan.json" and resolved.read_bytes() == member


def test_verify_all_passes_on_a_local_copy_of_the_record(record, monkeypatch, capsys):
    path, download, cache, _ = record
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    monkeypatch.setenv("MODEL_SEARCH_PATH", str(download))
    assert main(["--manifest", str(path), "--cache", str(cache), "verify", "--all"]) == 0
    assert capsys.readouterr().out.count("ok\t") == 2


def test_an_archive_with_other_bytes_is_not_used(record, monkeypatch):
    path, download, cache, _ = record
    (download / "small.tar").write_bytes(b"not the released archive")
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    with pytest.raises(FileNotFoundError):
        Manifest(path, cache=cache, search=str(download)).resolve("config.plan")
