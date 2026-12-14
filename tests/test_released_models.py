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
BINARY_KINDS = {"checkpoint", "checkpoint-bundle", "module-map"}  # released as files of their own
CLUSTER_FEATURES = ("mltr-infer (checkpoint.load_model) does not build the cluster-feature adapter (hit_features); "
                    "mltr-train builds it (pilot/train/hit_features.py)")


def test_manifest_records_are_complete_and_point_to_the_zenodo_record(monkeypatch):
    names = [record["filename"] for record in MANIFEST.artifacts.values()]
    assert len(names) == len(set(names)), "filenames must be unique: the cache and the record are keyed by filename"
    record_id = MANIFEST.doi.removeprefix("10.5281/zenodo.")
    assert record_id.isdigit()
    files = f"https://zenodo.org/records/{record_id}/files/"
    released = set()  # file names in the Zenodo record, which takes at most 100 files
    for name, record in MANIFEST.artifacts.items():
        assert record["used_by"], name
        if "member" in record:  # a small file inside one of the tar archives
            archive = MANIFEST.archive_of(name)
            assert record["kind"] not in BINARY_KINDS, name
            assert record["member"] == record["filename"], name
            assert archive.endswith(".tar") and record["url"] == f"{files}{archive}?download=1", name
            assert archive in MANIFEST.archives, name
            released.add(archive)
        else:
            assert record["kind"] in BINARY_KINDS, name
            assert record["url"] == f"{files}{record['filename']}?download=1", name
            released.add(record["filename"])
    assert len(released) <= 100
    for archive, entry in MANIFEST.archives.items():
        assert archive in released and len(entry["sha256"]) == 64 and entry["size_bytes"] > 0, archive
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


def test_fetch_extracts_a_member_of_a_tar_archive_and_checks_its_sha256(tmp_path, monkeypatch):
    import hashlib
    import io
    import tarfile

    source = tmp_path / "host"
    source.mkdir()
    contents = {"plan_a.json": b'{"steps": 1}', "plan_b.json": b'{"steps": 2}', "plan_c.json": b'{"steps": 3}'}

    def write_archive(members):
        with tarfile.open(source / "run_plans.tar", "w") as tar:
            for member, content in members.items():
                info = tarfile.TarInfo(member)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))

    def record(member):
        content = contents[member]
        return {"filename": member, "member": member, "kind": "config", "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(), "url": (source / "run_plans.tar").as_uri()}

    write_archive({**contents, "plan_c.json": b'{"steps": 4}'})  # plan_c differs from its record; no plan_d
    artifacts = {"a": record("plan_a.json"), "b": record("plan_b.json"), "c": record("plan_c.json"),
                 "d": {**record("plan_a.json"), "filename": "plan_d.json", "member": "plan_d.json"}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "artifacts": artifacts}))
    monkeypatch.delenv("MODEL_BASE_URL", raising=False)
    manifest = Manifest(path, cache=tmp_path / "cache", search="")
    assert manifest.archive_of("a") == "run_plans.tar" and manifest.url("a") == (source / "run_plans.tar").as_uri()
    assert manifest.resolve("a", download=True).read_bytes() == contents["plan_a.json"]
    with pytest.raises(ValueError, match="plan_c.json of .* differ from the manifest"):
        manifest.resolve("c", download=True)
    with pytest.raises(ValueError, match="has no file named plan_d.json"):
        manifest.resolve("d", download=True)
    (source / "run_plans.tar").unlink()  # the archive is downloaded once: the second member comes from the cache
    assert manifest.resolve("b", download=True).read_bytes() == contents["plan_b.json"]
    assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == ["plan_a.json", "plan_b.json", "run_plans.tar"]
    # MODEL_BASE_URL names another host of the same files: the archive, not the member, is requested there
    monkeypatch.setenv("MODEL_BASE_URL", "https://mirror.example.org/models")
    assert manifest.url("a") == "https://mirror.example.org/models/run_plans.tar"

    # an archive listed under `archives` is kept only if its own size and SHA-256 agree
    write_archive(contents)
    good = (source / "run_plans.tar").read_bytes()
    listed = {"schema_version": 1, "artifacts": artifacts,
              "archives": {"run_plans.tar": {"sha256": hashlib.sha256(good).hexdigest(), "size_bytes": len(good)}}}
    path.write_text(json.dumps(listed))
    monkeypatch.delenv("MODEL_BASE_URL")
    checked = Manifest(path, cache=tmp_path / "cache2", search="")
    assert checked.resolve("c", download=True).read_bytes() == contents["plan_c.json"]
    listed["archives"]["run_plans.tar"]["sha256"] = "0" * 64
    path.write_text(json.dumps(listed))
    refused = Manifest(path, cache=tmp_path / "cache3", search="")
    with pytest.raises(ValueError, match="run_plans.tar differs from the manifest"):
        refused.resolve("a", download=True)
    assert not list((tmp_path / "cache3").iterdir())
    with pytest.raises(ValueError, match="bare file name inside the archive"):
        path.write_text(json.dumps({"schema_version": 1, "artifacts": {"a": {**artifacts["a"], "member": "x/y.json"}}}))
        Manifest(path)


@pytest.mark.parametrize("name", PAPER_TRACKERS)
def test_paper_trackers_are_released_with_their_dependencies(name):
    record = MANIFEST.artifacts[name]
    assert record["kind"] in ("checkpoint", "checkpoint-bundle")
    for dependency in MANIFEST.closure([name]):
        assert MANIFEST.artifacts[dependency]["size_bytes"] > 0


def checkpoint_id(run):
    """Manifest id of the released checkpoint of a run plan: the run's final checkpoint, or, for a run that is
    released only as a restart parent (hsc_fg_pu200_bg2_s42), its one `<run>.stepNNNNNN` record."""
    name = f"checkpoint.maskformer.{run}"
    if name in MANIFEST.artifacts:
        return name
    (parent,) = [n for n in MANIFEST.artifacts if n.startswith(f"{name}.step")]
    return parent


def test_every_run_plan_has_a_released_checkpoint():
    assert len(CONFIGS) == 24
    for path in CONFIGS:
        assert checkpoint_id(path.stem) in MANIFEST.artifacts, path.name
        assert f"config.maskformer.{path.stem}" in MANIFEST.artifacts, path.name


def test_restart_parents_are_released_checkpoints():
    """Every parent of configs/restart_parents.json is a checkpoint record with the table's sha256, and its
    `restart_parent` lists the plans that start from it. A plan in configs/maskformer/stage1 is the plan of a run up
    to the update where it was continued from its own checkpoint with contiguous decoder masks."""
    table = json.loads((ROOT / "configs/restart_parents.json").read_text())["parents"]
    plans = {}
    for child, row in table.items():
        record = MANIFEST.artifacts[row["asset"]]
        assert record["kind"] == "checkpoint" and record["sha256"] == row["checkpoint_sha256"], child
        assert (record["restart_parent"]["run"], record["restart_parent"]["step"]) == (row["run"], row["step"]), child
        assert record["training"]["global_step"] == row["step"] and row["parent_plan_released"], child
        assert f"config.maskformer.{row['run']}" in MANIFEST.artifacts, child
        plans.setdefault(row["asset"], []).append(child)
    parents = {n: r["restart_parent"]["plans"] for n, r in MANIFEST.artifacts.items() if "restart_parent" in r}
    assert parents == plans and len(parents) == 8
    stage1 = sorted((ROOT / "configs/maskformer/stage1").glob("*.json"))
    assert len(stage1) == 4
    for path in stage1:
        first, later = json.loads(path.read_text()), json.loads((path.parents[1] / path.name).read_text())
        assert first["name"] == later["name"] == path.stem and not first["contiguous_decoder_masks"]
        assert later["contiguous_decoder_masks"] and later["restart_from"]["run"] == path.stem
        if path.stem in table:  # started from another run: the same parent as in the table
            assert first["restart_from"]["checkpoint_sha256"] == table[path.stem]["checkpoint_sha256"]
            assert later["restart_from"]["step"] == table[path.stem]["continued_at"]["step"]
        else:  # started from random weights
            assert "restart_from" not in first


def test_released_plans_and_calibrations_are_the_files_of_this_repository():
    """A released small file with a copy here has these bytes (site paths and account names written as variables);
    `original_sha256` names the file as it was used, which is not released."""
    import hashlib

    copies = {f"config.maskformer.{path.stem}": path for path in CONFIGS}
    copies.update({f"config.maskformer.{path.stem}.stage1": path
                   for path in (ROOT / "configs/maskformer/stage1").glob("*.json")})
    copies.update({f"calibration.hitfilter.{path.stem}": path for path in (ROOT / "configs/hit_filters").glob("*.json")})
    copies.update({f"config.hitfeatures.{path.stem}": path for path in (ROOT / "configs/hit_features").glob("*.json")})
    copies["config.modulemap.newcuts.selected996-clean"] = (
        ROOT / "paper/results/module-maps/provenance/selected_996_python_clean.resolved.yaml")
    assert len(copies) == 34
    for name, path in copies.items():
        record = MANIFEST.artifacts[name]
        data = path.read_bytes()
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (record["sha256"], record["size_bytes"]), name
    for name, record in MANIFEST.artifacts.items():
        if "original_sha256" in record:
            assert "member" in record and len(record["original_sha256"]) == 64, name
            assert record["original_sha256"] != record["sha256"] and record["original_size_bytes"] > 0, name


def test_run_plans_record_the_code_that_trained_the_checkpoint():
    """`training_code_sha256` of a plan is the record of the training run (the values stored in the checkpoint and
    in its manifest record), not the hashes of the files in this repository."""
    for path in CONFIGS:
        plan = json.loads(path.read_text())["training_code_sha256"]
        training = MANIFEST.artifacts[checkpoint_id(path.stem)]["training"]
        assert plan == training["training_code_sha256"], path.name


# Model and loss files of this repository that are byte-identical to the files that trained the released checkpoints.
# The expected hashes are those the run plans record. Not pinned: pilot/train/loop.py, which the plans record but
# whose public copy is not the file that trained the checkpoints (the plans keep the hash of the training file);
# graph_attention.py, parallel_matching.py, schedule.py and lightning_fresh.py, which have changed since training;
# and encoder_blocks.py, which differs from the four plans that record it.
PINNED_TRAINING_CODE = ("paper_model.py", "repair_model.py", "audited_losses.py", "maskformer_options.py",
                        "relational_encoder.py", "geometric_flex.py", "rotary_window.py")


def test_pinned_model_code_is_the_code_that_trained_the_released_checkpoints():
    import hashlib

    package = ROOT / "packages/ml_tracking/src/ml_tracking/experiments/colliderml"
    checked = dict.fromkeys(PINNED_TRAINING_CODE, 0)
    for path in CONFIGS:
        recorded = json.loads(path.read_text())["training_code_sha256"]
        for name in PINNED_TRAINING_CODE:
            if name in recorded:
                digest = hashlib.sha256((package / name).read_bytes()).hexdigest()
                assert digest == recorded[name], f"{name} differs from the file that trained {path.stem}"
                checked[name] += 1
    assert all(checked.values()), checked  # every pinned file is recorded by at least one plan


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
    size = MANIFEST.artifacts[checkpoint_id(path.stem)]["size_bytes"]
    assert 1.0 <= size / (8 * parameters) < 1.005


@pytest.mark.data
@pytest.mark.parametrize("path", configs(loading=True))
def test_released_checkpoint_loads_strictly(path):
    pytest.importorskip("hepattn")
    name = checkpoint_id(path.stem)
    try:
        checkpoint = MANIFEST.resolve(name)
    except FileNotFoundError:
        pytest.skip(f"{name} not available locally (python scripts/models.py fetch {name})")
    from ml_tracking.experiments.colliderml.pilot.infer.checkpoint import load_model

    model, config, step = load_model(checkpoint, "cpu", decoder_masks="as-trained")
    assert step == MANIFEST.artifacts[name]["training"]["global_step"]
    assert config["encoder_layers"] == json.loads(path.read_text())["encoder_layers"]
    del model
