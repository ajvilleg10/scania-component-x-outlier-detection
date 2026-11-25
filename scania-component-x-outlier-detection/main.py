"""Internal development preparation worker, launched by the study orchestrator.

Use `scania-outliers` for the public experimental interface.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from scania_outliers.pipelines.development_worker import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
