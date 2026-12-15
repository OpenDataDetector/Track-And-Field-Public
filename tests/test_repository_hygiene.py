"""The public tree holds no site-specific paths, accounts, W&B entities or credentials."""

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
    # Working directories and records of coding-assistant sessions.
    rb"\.claude\b|worktree-agent|Claude session)"
)
# Matches that stay until the author decides how to publish the PU0 protocol records (PROTOCOL.md and DEVIATIONS.md
# of paper/results/pu0-ablation/protocol, kept as they were registered): DEVIATIONS.md names the assistant session
# that set two pick rules. PROTOCOL.md has no match at present. Remove the entry once the records are settled.
ALLOWED = {
    "paper/results/pu0-ablation/protocol/DEVIATIONS.md": {"Claude session"},
}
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
        for match in FORBIDDEN.finditer(contents(path)):
            text = match.group(0).decode(errors="replace")
            if text not in ALLOWED.get(name, ()):
                hits.append(f"{name}: {text}")
    assert not hits, "\n".join(hits[:50])


@pytest.mark.parametrize(
    "text",
    [
        b"/scratch/someone-maps/x",
        b'"/pscratch"',
        b"on /pscratch.",
        b"$SHARED_ROOT/a/.claude-scratch/b",
        b"eos-space/full/configs",
        b"gitlab.cern.ch/bhu" + b"th/acorn",
        b"set by the Claude session running",
    ],
)
def test_forbidden_patterns(text):
    assert FORBIDDEN.search(text)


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
