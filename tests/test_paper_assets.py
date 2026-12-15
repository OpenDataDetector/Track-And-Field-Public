"""Regression: regenerate every paper table, macro and figure from the committed condensed results and compare it
with the manuscript copy in paper/expected/ (the revision in paper/expected/REVISION).

Tables and macros run by default (about a minute on one CPU core). Figures are marked `slow`; run them with
`pytest -m slow tests/test_paper_assets.py`. Needs the `paper-test` dependency group only (no torch, ACTS or data).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))

import assets  # noqa: E402
from figscripts.utils.paper_asset_identity import compare_file  # noqa: E402

MANIFEST = json.loads((ROOT / "paper/paper-assets.json").read_text())
EXPECTED = ROOT / "paper/expected"
FIGURE = {"pdf"}
PIPELINES = ("pipelines_baselines", "pipelines_variants", "pipelines_losses", "pipelines_emulations")
GNN_CHECKPOINT = "checkpoint.acorn.9n4w1opj.step2424000"


def params():
    out = []
    for item in MANIFEST["assets"]:
        marks = [pytest.mark.slow] if item["comparison"] in FIGURE or item["paper"].endswith(".jpg") else []
        if item.get("known_gap"):
            marks.append(pytest.mark.xfail(reason=item["known_gap"], strict=True))
        out.append(pytest.param(item, id=item["paper"], marks=marks))
    return out


@pytest.fixture(scope="session")
def generated(tmp_path_factory):
    """Run each generator at most once per session, into its own directory."""
    cache = {}

    def get(name):
        if name not in cache:
            target = tmp_path_factory.mktemp(name)
            assets.run(name, target, capture=True)
            cache[name] = target
        return cache[name]

    return get


@pytest.mark.parametrize("item", params())
def test_asset_matches_manuscript(item, generated):
    source = generated(item["generator"]) / item["generated"]
    assert source.is_file(), f"{item['generator']} did not write {item['generated']}"
    assert compare_file(source, EXPECTED / item["paper"], item["comparison"]), (
        f"{item['generated']} differs from paper/expected/{item['paper']}; run "
        f"`python paper/figscripts/utils/paper_asset_identity.py` for a diff"
    )


def test_every_generator_and_manuscript_asset_is_mapped():
    generators = {name for name, _, _ in assets.GENERATORS}
    assert {item["generator"] for item in MANIFEST["assets"]} <= generators
    expected_files = {str(p.relative_to(EXPECTED)) for p in EXPECTED.rglob("*") if p.is_file()}
    mapped = {item["paper"] for item in MANIFEST["assets"]}
    # Manuscript files kept for reference whose generator needs inputs outside this repository (AUDIT.md).
    reference_only = {
        "REVISION",
        "README.md",
        "macros/gnn.tex",
        "macros/module_map_cuts.tex",
        "tables/module_map_cuts.tex",
        "tables/emulation_scope_gpuh.tsv",
        *(f"fig/{name}.pdf" for name in PIPELINES),
    }
    assert expected_files - mapped == reference_only


def test_emulation_gpu_hours_match_the_typed_table(generated):
    """tab:emulation_scope types four cells of its GPU-h column; they must equal the generated macros.

    The other four cells (TrackFormers- and AlphaHits-inspired, VanillaMF, dynamic-query MaskFormer) are macros of
    macros/study_gpuh.tex, compared as a mapped asset.
    """
    text = (generated("emulation_gpuh_macros") / "macros/emulation_gpuh.tex").read_text()
    names = {
        "HEPTv2-inspired": "Heptv",
        "EGT-inspired": "Egt",
        "Edge classification": "Edge",
        "Object condensation": "Oc",
    }
    lines = (EXPECTED / "tables/emulation_scope_gpuh.tsv").read_text().splitlines()
    assert {line.split("\t")[0] for line in lines} == set(names)
    for line in lines:
        row, hours = line.split("\t")
        assert f"\\newcommand{{\\EmuGPUh{names[row]}}}{{{hours}}}" in text, row


@pytest.mark.slow
@pytest.mark.skipif(shutil.which(os.environ.get("TECTONIC", "tectonic")) is None, reason="needs tectonic")
def test_pipeline_diagrams_match_manuscript(tmp_path):
    """The four TikZ pipeline figures (paper/figscripts/architecture/build.sh, no data)."""
    subprocess.run(
        ["bash", str(ROOT / "paper/figscripts/architecture/build.sh"), str(tmp_path)], check=True, capture_output=True
    )
    for name in PIPELINES:
        assert compare_file(tmp_path / f"{name}.pdf", EXPECTED / f"fig/{name}.pdf", "pdf"), name


@pytest.mark.data
@pytest.mark.torch
def test_gnn_macros_from_the_released_checkpoint(tmp_path):
    """macros/gnn.tex and macros/module_map_cuts.tex need the released GNN checkpoint (MODEL_SEARCH_PATH/MODEL_CACHE)."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "packages/tracking_core/src"))
    from tracking_core.released_models import Manifest

    try:
        Manifest(ROOT / "models/manifest.json").resolve(GNN_CHECKPOINT)
    except FileNotFoundError:
        pytest.skip(f"{GNN_CHECKPOINT} not available locally")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "paper/plot.py"),
            "gnn_macros",
            "--artifact-id",
            GNN_CHECKPOINT,
            "--output-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        env=assets.environment(tmp_path),
        check=True,
        capture_output=True,
    )
    for name in ("gnn", "module_map_cuts"):
        assert compare_file(tmp_path / f"macros/{name}.tex", EXPECTED / f"macros/{name}.tex", "bytes"), name
