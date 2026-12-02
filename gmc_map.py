#!/usr/bin/env python3
"""Root CLI launcher forwarding to skills/game-map-creator/scripts/map_cli.py."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent / "skills" / "game-map-creator" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from map_cli import main  # noqa: E402

if __name__ == "__main__":
    main()
