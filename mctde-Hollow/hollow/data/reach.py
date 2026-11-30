"""Measured reach per weapon and move, from the community sheet "Effective Weapon Ranges".

data/reach.csv is that sheet's two tables (neutral attacks; running and rolling attacks): the
farthest distance, in game units between the two characters' positions, from which the first swing
still hit a frozen Hollow Soldier, in 0.05 steps. It includes the attack's step forward. Measured in
vanilla, straight ahead, locked on - so it says nothing about how wide a swing is, and the sheet's
author notes the neutral values may be slightly off. Its whip rows for running / rolling attacks held
the start position instead of a range and are blank here.
Source: https://docs.google.com/spreadsheets/d/1efEAz6ofer9W-kNd4g1k9Uqt8bBEHrSVWgN4paznSAc
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache

from . import paths

# sheet spelling -> the game's item name
ALIASES = {"Quelagg's Furysword": "Quelaag's Furysword", "Dark Sword": "Darksword", "Handaxe": "Hand Axe",
           "Butcher's Knife": "Butcher Knife", "Titanite Catchpole": "Titanite Catch Pole",
           "Silver Knight Straight Sword": "Silv. Knight Str. Sword", "Man-Serpent Greatsword": "Man-serpent Greatsword"}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


@lru_cache(maxsize=1)
def table() -> dict:
    out = {}
    with open(paths.REPO / "data" / "reach.csv", newline="") as f:
        for row in csv.DictReader(f):
            name = row.pop("weapon")
            out[_key(ALIASES.get(name, name))] = {k: float(v) for k, v in row.items() if v}
    return out


def reach(weapon_name: str, move_key: str) -> float | None:
    """Reach of e.g. ("Murakumo", "2h r1"); infusion prefixes are ignored. None if not measured."""
    t = table()
    if _key(weapon_name) in t:                         # "Chaos Blade", "Crystal Greatsword" are weapons, not infusions
        return t[_key(weapon_name)].get(move_key)
    base = re.sub(r"^(Crystal|Lightning|Raw|Magic|Enchanted|Divine|Occult|Fire|Chaos) ", "", weapon_name)
    return t.get(_key(base), {}).get(move_key)
