"""Builds: what a character at a soul level can legally be, and what that gives it.

A build is facts, not tactics: stats, a right-hand weapon, armour and rings. This module answers
"is it legal at this soul level?" and "what does it get?" (attack by type, poise, equip load and the
roll it gives). Choosing builds is the outer loop's job (hollow/buildsearch.py), judged by results.

Constants here that are NOT read from the game's files (marked UNVERIFIED) come from memory of
DS1: equip load = 40 + END, fast roll at <= 25% and mid roll at <= 50% of it, the Deprived starting
at level 6 with 11 in every stat. Check them in game before relying on roll thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

from . import param, paths, weapons
from .bnd import read_bnd3, read_fmg

STATS = ("VIT", "ATT", "END", "STR", "DEX", "RES", "INT", "FTH")
BASE_LEVEL, BASE_STAT = 6, 11                          # Deprived (UNVERIFIED constant)
EQUIP_BASE = 40.0                                      # equip load = 40 + END (UNVERIFIED)
ROLL_FAST, ROLL_MID = 0.25, 0.50                       # share of equip load (UNVERIFIED)
FLIP_STATE_INFO = 115                                  # SpEffect stateInfo of the Dark Wood Grain Ring
SLOTS = ("headEquip", "bodyEquip", "armEquip", "legEquip")


@dataclass(frozen=True)
class Build:
    level: int = 125
    stats: tuple = (40, 11, 40, 11, 11, 11, 11, 11)     # in STATS order
    weapon: int = 0                                    # EquipParamWeapon row (family*1000 + infusion*100)
    two_hand: bool = True
    armor: tuple = ()                                  # EquipParamProtector rows
    rings: tuple = ()                                  # EquipParamAccessory rows
    name: str = ""

    def stat(self, key: str) -> int:
        return self.stats[STATS.index(key)]

    def with_stat(self, key: str, value: int) -> "Build":
        s = list(self.stats)
        s[STATS.index(key)] = value
        return replace(self, stats=tuple(s))

    @property
    def attack_stats(self) -> tuple:
        return self.stat("STR"), self.stat("DEX"), self.stat("INT"), self.stat("FTH")


@lru_cache(maxsize=1)
def _armor():
    return param.rows("EquipParamProtector")


@lru_cache(maxsize=1)
def _rings():
    return param.rows("EquipParamAccessory")


@lru_cache(maxsize=1)
def _text(file_id: int):
    files = read_bnd3(paths.DATA / "msg/ENGLISH/item.msgbnd")
    return read_fmg(next(f["data"] for f in files if f["id"] == file_id))


def armor_id(name: str) -> int:
    return next(k for k, v in _text(12).items() if v == name and k in _armor())


def ring_id(name: str) -> int:
    return next(k for k, v in _text(13).items() if v == name and k in _rings())


def _ring_effect(ring: int) -> dict:
    return param.rows("SpEffectParam").get(_rings()[ring]["refId"], {})


def points_spent(b: Build) -> int:
    return sum(s - BASE_STAT for s in b.stats)


def problems(b: Build) -> list[str]:
    """Why this build isn't legal; empty if it is."""
    out = []
    if any(s < BASE_STAT or s > 99 for s in b.stats):
        out.append("a stat is below the starting value or above 99")
    if points_spent(b) > b.level - BASE_LEVEL:
        out.append(f"{points_spent(b)} stat points spent, {b.level - BASE_LEVEL} available at level {b.level}")
    if b.weapon:
        if not weapons.is_real(b.weapon):
            out.append("that weapon / infusion can't be made")
        for have, need, key in zip(b.attack_stats, weapons.requirements(b.weapon, b.two_hand), ("STR", "DEX", "INT", "FTH")):
            if have < need:
                out.append(f"{key} {have} is under the weapon's requirement of {need}")
    used = [slot for a in b.armor for slot in SLOTS if _armor()[a][slot]]
    if len(used) != len(set(used)):
        out.append("two armour pieces for the same slot")
    if len(b.rings) > 2 or len(set(b.rings)) != len(b.rings):
        out.append("at most two different rings")
    return out


def sheet(b: Build) -> dict:
    """What the build gets. Defenses are armour only (the level-based part isn't in the params)."""
    armor = [_armor()[a] for a in b.armor]
    effects = [_ring_effect(r) for r in b.rings]
    weight = sum(a["weight"] for a in armor) + (weapons.row(b.weapon)["weight"] if b.weapon else 0.0)
    capacity = EQUIP_BASE + b.stat("END")
    for e in effects:
        capacity *= e.get("equipWeightChangeRate", 1.0) or 1.0
    ratio = weight / capacity
    roll = "fast" if ratio <= ROLL_FAST else "mid" if ratio <= ROLL_MID else "fat" if ratio <= 1 else "over"
    if roll in ("fast", "mid") and any(e.get("stateInfo") == FLIP_STATE_INFO for e in effects) and ratio <= ROLL_FAST:
        roll = "flip"
    out = {"weight": round(weight, 1), "equip_load": round(capacity, 1), "load_ratio": round(ratio, 3), "roll": roll,
           "poise": sum(a["saDurability"] for a in armor) + sum(e.get("changeSuperArmorPoint", 0) for e in effects),
           "armor_defense": tuple(sum(a[k] for a in armor) for k in ("defensePhysics", "defenseMagic", "defenseFire", "defenseThunder"))}
    if b.weapon:
        out["attack"] = tuple(round(p) for p in weapons.attack_parts(b.weapon, b.attack_stats, b.two_hand))
        out["moves"] = weapons.move_sheet(b.weapon)
    return out


def spend_for_damage(b: Build, score) -> Build:
    """Meet the weapon's requirements, then put the remaining points one at a time where `score(build)`
    rises most (stops when nothing adds). VIT / ATT / END / RES are left as given."""
    for key, need in zip(("STR", "DEX", "INT", "FTH"), weapons.requirements(b.weapon, b.two_hand)):
        b = b.with_stat(key, max(b.stat(key), need, BASE_STAT))
    left = b.level - BASE_LEVEL - points_spent(b)
    if left < 0:
        return b
    while left > 0:
        now = score(b)
        best = max((b.with_stat(k, b.stat(k) + 1) for k in ("STR", "DEX", "INT", "FTH") if b.stat(k) < 99), key=score)
        if score(best) <= now + 1e-9:
            break
        b, left = best, left - 1
    return b
