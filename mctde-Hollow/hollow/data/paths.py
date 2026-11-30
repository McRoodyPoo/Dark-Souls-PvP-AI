"""Where the game's files are. Nothing from the game is kept in this repository.

PTDE_DATA points at the game's DATA folder (holding chr/, param/, paramdef/, msg/); the default is
the Steam install. Use the mctde install: its c0000.esd, TAE and params differ from vanilla.
"""
from __future__ import annotations

import os
from pathlib import Path

DATA = Path(os.environ.get("PTDE_DATA", Path.home() / "Games/Dark Souls Prepare to Die Edition/DATA"))
REPO = Path(__file__).resolve().parent.parent.parent


def chr_dir() -> Path:
    return DATA / "chr"


def have_game_files() -> bool:
    return (DATA / "chr/c0000.esd").exists() and (DATA / "param/GameParam/GameParam.parambnd").exists()
