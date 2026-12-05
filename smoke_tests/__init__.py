"""Engineering tests for the Teeny brain, run against the agent-gz-version checkout pinned in brain/ (a submodule).

Importing this package puts brain/v1.0 first on sys.path, so `python -m smoke_tests.<tool>` and the tests run the
pinned brain code, never an installed or sibling copy."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRAIN = ROOT / "brain" / "v1.0"

if not (BRAIN / "brain_v2").is_dir():
    raise ImportError(f"{BRAIN} is missing: run scripts/setup.sh (git submodule update --init)")
if str(BRAIN) not in sys.path:
    sys.path.insert(0, str(BRAIN))
