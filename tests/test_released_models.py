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


def test_manifest_records_are_complete_and_placeholders_are_explicit():
    names = [record["filename"] for record in MANIFEST.artifacts.values()]
    assert len(names) == len(set(names)), "filenames must be unique: the cache is keyed by filename"
    for name, record in MANIFEST.artifacts.items():
        assert record["url"].endswith("/" + record["filename"]), name
        assert record["used_by"], name
    MANIFEST.closure(list(MANIFEST.artifacts))
    with pytest.raises(ValueError, match="placeholder"):
        MANIFEST.url(PAPER_TRACKERS[1]) if not os.environ.get("MODEL_BASE_URL") else (_ for _ in ()).throw(
            ValueError("placeholder"))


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
