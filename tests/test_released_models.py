"""Released models: the manifest is consistent, every PU200 run plan in configs/maskformer builds its tracker, and,
when the checkpoint files are available (MODEL_SEARCH_PATH or MODEL_CACHE), each loads strictly into that tracker."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/tracking_core/src"))

from tracking_core.released_models import Manifest  # noqa: E402

MANIFEST = Manifest(ROOT / "models/manifest.json", search=os.environ.get("MODEL_SEARCH_PATH", ""))
CONFIGS = sorted((ROOT / "configs/maskformer").glob("*.json"))
# Trackers of the paper's main tables and figures (AUDIT.md).
PAPER_TRACKERS = [
    "checkpoint.acorn.9n4w1opj.step2424000",
    "checkpoint.maskformer.pl_eg_pu200_ext84k",
    "checkpoint.maskformer.pl_fg_pu200_ext84k",
    "checkpoint.maskformer.pl_fg_pu200_ft_edgefilter",
    "checkpoint.maskformer.pl_eg_pu200_dynknn_ft63k84k",
    "checkpoint.maskformer.pl_va_pu200_w2048_ft_published",
    "checkpoint.maskformer.pl_va_pu200_bg2_s42",
    "checkpoint.maskformer.pu0.default_eg",
    "checkpoint.maskformer.pu0.default_flex_fg",
]
CLUSTER_FEATURES = "the cluster-feature adapter (hit_features) is built only by the training trees of release v8"


def test_manifest_records_are_complete_and_point_to_the_zenodo_record(monkeypatch):
    names = [record["filename"] for record in MANIFEST.artifacts.values()]
    assert len(names) == len(set(names)), "filenames must be unique: the cache and the record are keyed by filename"
    record_id = MANIFEST.doi.removeprefix("10.5281/zenodo.")
    assert record_id.isdigit()
    for name, record in MANIFEST.artifacts.items():
        assert record["url"] == f"https://zenodo.org/records/{record_id}/files/{record['filename']}?download=1", name
        assert record["used_by"], name
    MANIFEST.closure(list(MANIFEST.artifacts))
    name = PAPER_TRACKERS[1]
    monkeypatch.delenv("MODEL_BASE_URL", raising=False)
    assert MANIFEST.url(name) == MANIFEST.artifacts[name]["url"]
    monkeypatch.setenv("MODEL_BASE_URL", "https://mirror.example.org/models/")
    assert MANIFEST.url(name) == "https://mirror.example.org/models/" + MANIFEST.artifacts[name]["filename"]
    monkeypatch.setenv("MODEL_BASE_URL", "https://example.invalid/models")
    with pytest.raises(ValueError, match="placeholder"):
        MANIFEST.url(name)


def test_fetch_keeps_only_bytes_with_the_manifest_size_and_sha256(tmp_path, monkeypatch):
    import hashlib

    source = tmp_path / "host"
    source.mkdir()
    content = b"released model bytes"
    record = {"filename": "model.bin", "kind": "checkpoint", "size_bytes": len(content),
              "sha256": hashlib.sha256(content).hexdigest(), "url": "https://example.invalid/model.bin"}
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": 1, "artifacts": {"model": record}}))
    manifest = Manifest(tmp_path / "manifest.json", cache=tmp_path / "cache", search="")
    monkeypatch.setenv("MODEL_BASE_URL", source.as_uri())
    (source / "model.bin").write_bytes(b"other bytes, same host")
    with pytest.raises(ValueError, match="differ from the manifest"):
        manifest.resolve("model", download=True)
    assert not list((tmp_path / "cache").iterdir())  # neither the file nor a partial download is left
    (source / "model.bin").write_bytes(content)
    assert manifest.resolve("model", download=True) == tmp_path / "cache/model.bin"
    assert (tmp_path / "cache/model.bin").read_bytes() == content


@pytest.mark.parametrize("name", PAPER_TRACKERS)
def test_paper_trackers_are_released_with_their_dependencies(name):
    record = MANIFEST.artifacts[name]
    assert record["kind"] in ("checkpoint", "checkpoint-bundle")
    for dependency in MANIFEST.closure([name]):
        assert MANIFEST.artifacts[dependency]["size_bytes"] > 0


def test_every_run_plan_has_a_released_checkpoint():
    assert CONFIGS
    for path in CONFIGS:
        assert f"checkpoint.maskformer.{path.stem}" in MANIFEST.artifacts, path.name
        assert f"config.maskformer.{path.stem}" in MANIFEST.artifacts, path.name


def build(config):
    from ml_tracking.experiments.colliderml import encoder_blocks, maskformer_options
    from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
    from ml_tracking.experiments.colliderml.pilot.infer.checkpoint import decoder_mask_options
    from ml_tracking.experiments.colliderml.repair_model import configure_repair

    model = build_model(mode=config["mode"], num_queries=config["cache_config"]["queries"], dim=config["dim"],
                        encoder_layers=config["encoder_layers"], decoder_layers=config["decoder_layers"],
                        backend="torch", sparse_matching_costs=config.get("sparse_matching_costs", False),
                        **decoder_mask_options(config, "as-trained"),
                        **encoder_mask_arguments(config.get("encoder_mask"), config["mode"]))
    if config.get("repair"):
        configure_repair(model, config["repair"])
    maskformer_options.apply(model, config.get("maskformer"))
    encoder_blocks.apply(model, config.get("blocks"))
    return model


def configs(loading=False):
    for path in CONFIGS:
        config = json.loads(path.read_text())
        marks = [pytest.mark.torch]
        if loading and config.get("hit_features"):
            marks.append(pytest.mark.xfail(reason=CLUSTER_FEATURES, strict=True))
        yield pytest.param(path, id=path.stem, marks=marks)


@pytest.mark.parametrize("path", configs())
def test_run_plan_builds_the_released_architecture(path):
    """Weights plus one Lion momentum per parameter in float32: the checkpoint is 8 bytes per parameter (+ <0.5% for keys and buffers)."""
    pytest.importorskip("hepattn")
    model = build(json.loads(path.read_text()))
    parameters = sum(p.numel() for p in model.parameters())
    size = MANIFEST.artifacts[f"checkpoint.maskformer.{path.stem}"]["size_bytes"]
    assert 1.0 <= size / (8 * parameters) < 1.005


@pytest.mark.data
@pytest.mark.parametrize("path", configs(loading=True))
def test_released_checkpoint_loads_strictly(path):
    pytest.importorskip("hepattn")
    name = f"checkpoint.maskformer.{path.stem}"
    try:
        checkpoint = MANIFEST.resolve(name)
    except FileNotFoundError:
        pytest.skip(f"{name} not available locally (python scripts/models.py fetch {name})")
    from ml_tracking.experiments.colliderml.pilot.infer.checkpoint import load_model

    model, config, step = load_model(checkpoint, "cpu", decoder_masks="as-trained")
    assert step == MANIFEST.artifacts[name]["training"]["global_step"]
    assert config["encoder_layers"] == json.loads(path.read_text())["encoder_layers"]
    del model
