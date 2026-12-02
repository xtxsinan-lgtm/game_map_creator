#!/usr/bin/env python3
"""Install or symlink the `game-map-creator` skill into any target project or global skill root.

Examples:
  python3 install.py --project /path/to/my_game            # copies into <project>/.agents/skills/game-map-creator
  python3 install.py --project /path/to/my_game --symlink  # symlink (auto-tracks repo updates)
  python3 install.py --global                              # installs to ~/.gemini/config/skills/game-map-creator
  python3 install.py --project /path/to/my_game --target claude   # installs to .claude/skills/game-map-creator
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SKILL_NAME = "game-map-creator"
SRC = REPO_ROOT / "skills" / SKILL_NAME

TARGET_SUBDIRS = {
    "agents": Path(".agents") / "skills",
    "claude": Path(".claude") / "skills",
    "cursor": Path(".cursor") / "skills",
}


def install_skill(dst: Path, *, symlink: bool = False, force: bool = False) -> None:
    if not SRC.is_dir() or not (SRC / "SKILL.md").is_file():
        raise SystemExit(f"Source skill missing: {SRC}")
    if dst.is_symlink() or dst.exists():
        if not force:
            raise SystemExit(f"Destination already exists: {dst} (re-run with --force to replace)")
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if symlink:
        os.symlink(SRC, dst)
        print(f"symlinked {dst} -> {SRC}")
    else:
        shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
        print(f"copied {SRC} -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--project", help="Target game repository root")
    grp.add_argument("--global", dest="is_global", action="store_true",
                     help="Install into ~/.gemini/config/skills/game-map-creator")
    grp.add_argument("--dest", help="Explicit destination directory path")
    ap.add_argument("--target", choices=sorted(TARGET_SUBDIRS), default="agents",
                    help="Workspace skill folder convention when using --project (default: agents)")
    ap.add_argument("--symlink", action="store_true", help="Create symlink instead of copying files")
    ap.add_argument("--force", action="store_true", help="Overwrite existing installation")
    a = ap.parse_args()

    if a.dest:
        dst = Path(a.dest).expanduser().resolve()
    elif a.is_global:
        dst = Path.home() / ".gemini" / "config" / "skills" / SKILL_NAME
    else:
        dst = Path(a.project).expanduser().resolve() / TARGET_SUBDIRS[a.target] / SKILL_NAME

    install_skill(dst, symlink=a.symlink, force=a.force)


if __name__ == "__main__":
    main()
