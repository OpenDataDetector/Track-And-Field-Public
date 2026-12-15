"""Output directory of generators that write manuscript files directly: $PAPER_OUTPUT (default .artifacts/paper)."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PAPER = Path(os.environ.get("PAPER_OUTPUT", REPO / ".artifacts/paper"))
