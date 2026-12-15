"""List, download and verify the released checkpoints (models/manifest.json). Stdlib only; see
tracking_core.released_models for the options and environment variables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages/tracking_core/src"))

from tracking_core.released_models import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
