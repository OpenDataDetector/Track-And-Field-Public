"""The public tree holds no site-specific paths, accounts, W&B entities, credentials or coding-assistant names."""

import gzip
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Some names are split so that this file does not spell them; the test skips this file anyway.
FORBIDDEN = re.compile(
    rb"((?<![\w.])/global/|/pscratch\b|(?<![\w.$}-])/scratch/|/eos/(user|project|home)|eos/user|eos-space/|"
    rb"(?<![\w$])/shared/[A-Za-z]|"
    rb"\bm"
    + b"4958"
    + rb"\b|\bm"
    + b"3443"
    + rb"\b|\bm"
    + b"5386"
    + rb"\b|murnane"
    + b"daniel"
    + rb"|daniel"
    + b"tm"
    + rb"|bhu"
    + b"th"
    + rb"|git\.overleaf\.com|ghp_[A-Za-z0-9]{20}|github_pat_|"
    rb"WANDB_API_KEY=\S|OVERLEAF_TOKEN=\S|"
    # Working directories of coding-assistant sessions.
    rb"worktree-agent)"
)
# Names of the coding assistant and its maker, in any case and in every tracked file, this one included (split so
# that this file does not spell them).
ASSISTANT = re.compile(rb"(?i)cla" + rb"ude|anthro" + rb"pic")
LARGE = 20 * 1024 * 1024


def tracked_files():
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / name for name in out.decode().split("\0") if name]


def contents(path):
    data = path.read_bytes()
    if path.suffix == ".zst":
        import zstandard

        return zstandard.ZstdDecompressor().stream_reader(data).read()
    if path.suffix == ".gz":
        return gzip.decompress(data)
    return data


def test_no_site_specific_paths_accounts_or_credentials():
    hits = []
    for path in tracked_files():
        if not path.is_file() or path.name == "test_repository_hygiene.py":
            continue
        name = path.relative_to(ROOT).as_posix()
        hits += [f"{name}: {m.group(0).decode(errors='replace')}" for m in FORBIDDEN.finditer(contents(path))]
    assert not hits, "\n".join(hits[:50])


def test_no_assistant_names():
    hits = []
    for path in tracked_files():
        if not path.is_file():
            continue
        name = path.relative_to(ROOT).as_posix()
        hits += [f"{name}: {m.group(0).decode(errors='replace')}" for m in ASSISTANT.finditer(contents(path))]
    assert not hits, "\n".join(hits[:50])


@pytest.mark.parametrize(
    "text",
    [
        b"/scratch/someone-maps/x",
        b'"/pscratch"',
        b"on /pscratch.",
        b"eos-space/full/configs",
        b"gitlab.cern.ch/bhu" + b"th/acorn",
        b"$SHARED_ROOT/a/.worktree-agent-1/b",
    ],
)
def test_forbidden_patterns(text):
    assert FORBIDDEN.search(text)


@pytest.mark.parametrize(
    "text",
    [
        b"$SHARED_ROOT/a/.cla" + b"ude-scratch/b",
        b"set by the CLA" + b"UDE session running",
        b"Co-Authored-By: x <noreply@anthro" + b"pic.com>",
    ],
)
def test_assistant_patterns(text):
    assert ASSISTANT.search(text)


@pytest.mark.parametrize("text", [b"$SCRATCH/scratch/sprint/x", b"--work /local/scratch/latency", b"${SCRATCH}/x"])
def test_symbolic_roots_pass(text):
    assert not FORBIDDEN.search(text)


def test_compressed_files_are_read(tmp_path):
    path = tmp_path / "a.json.gz"
    path.write_bytes(gzip.compress(b"/pscratch/x"))
    assert FORBIDDEN.search(contents(path))


def test_no_large_binaries_in_git():
    large = [str(p.relative_to(ROOT)) for p in tracked_files() if p.is_file() and p.stat().st_size > LARGE]
    assert not large, f"files above {LARGE // 2**20} MiB belong in the model/data release: {large}"


def test_no_checkpoints_in_git():
    suffixes = {".ckpt", ".pt", ".pth", ".safetensors", ".root"}
    found = [str(p.relative_to(ROOT)) for p in tracked_files() if p.suffix in suffixes]
    assert not found, found
