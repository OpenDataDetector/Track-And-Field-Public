"""The public tree holds no site-specific paths, accounts, W&B entities or credentials."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(
    rb"(/global/(cfs|homes|u1|u2)/|/pscratch/|/eos/(user|project|home)|(?<![\w$])/shared/[A-Za-z]|"
    rb"\bm"
    + b"4958"
    + rb"\b|\bm"
    + b"3443"
    + rb"\b|murnane"
    + b"daniel"
    + rb"|git\.overleaf\.com|ghp_[A-Za-z0-9]{20}|github_pat_|"
    rb"WANDB_API_KEY=\S|OVERLEAF_TOKEN=\S|"
    # Working directories of coding-assistant sessions.
    rb"\.claude/|worktree-agent-)"
)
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
    return data


def test_no_site_specific_paths_accounts_or_credentials():
    hits = []
    for path in tracked_files():
        if not path.is_file() or path.name == "test_repository_hygiene.py":
            continue
        for match in FORBIDDEN.finditer(contents(path)):
            hits.append(f"{path.relative_to(ROOT)}: {match.group(0).decode(errors='replace')}")
    assert not hits, "\n".join(hits[:50])


def test_no_large_binaries_in_git():
    large = [str(p.relative_to(ROOT)) for p in tracked_files() if p.is_file() and p.stat().st_size > LARGE]
    assert not large, f"files above {LARGE // 2**20} MiB belong in the model/data release: {large}"


def test_no_checkpoints_in_git():
    suffixes = {".ckpt", ".pt", ".pth", ".safetensors", ".root"}
    found = [str(p.relative_to(ROOT)) for p in tracked_files() if p.suffix in suffixes]
    assert not found, found
