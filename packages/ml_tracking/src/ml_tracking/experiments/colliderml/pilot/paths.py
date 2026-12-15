"""Run-root and repository locations shared by the pilot recipe. Torch-free."""

import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Every location is an environment variable with a default under the working directory (see .env.example).
ROOT = Path(os.environ.get("PILOT_RUN_ROOT", "work")).resolve()
PREPARED = Path(os.environ.get("COLLIDERML_PREPARED_ROOT", str(ROOT / "prepared")))
CALIBRATION = Path(os.environ.get("PILOT_CALIBRATION", str(ROOT / "runs/hs10000-expansion/filter/calibration-final")))
EVAL_PYTHON = Path(os.environ.get("PILOT_EVAL_PYTHON", sys.executable))


def _repo():
    """The checkout this package runs from: $PILOT_REPO or the source tree above it."""
    if os.environ.get("PILOT_REPO"):
        return Path(os.environ["PILOT_REPO"]).resolve()
    candidate = Path(__file__).resolve().parents[7]
    if not (candidate / "packages" / "ml_tracking" / "src").is_dir():
        raise RuntimeError("Set PILOT_REPO: the pilot package is not running from a repository checkout.")
    return candidate


REPO = _repo()
SCRIPTS = REPO / "scripts"
SRC_PYTHONPATH = f"{REPO / 'packages/ml_tracking/src'}:{REPO / 'packages/tracking_core/src'}"


def now():
    # Login-node control shells can still use Python 3.8; training uses 3.12.
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expand(value):
    """Plan values with `$DATA_ROOT`, `$RUN_ROOT` or other environment variables expanded (the released plans name
    their prepared data relative to these roots; see .env.example). Unset variables raise."""
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand(item) for item in value]
    if isinstance(value, str) and '$' in value:
        expanded = os.path.expandvars(value)
        if '$' in expanded:
            raise KeyError(f'Set the environment variable named in {value!r}')
        return expanded
    return value
