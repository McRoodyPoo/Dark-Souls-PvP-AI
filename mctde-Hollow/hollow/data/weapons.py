"""Weapon facts from the params and TAE: what each weapon can do, how hard, how fast, how safe.

  python -m hollow.data.weapons 451000          # one weapon's move sheet
  python -m hollow.data.weapons --find murakumo # ids by name

A move pairs an attack state with frame data the way the game does (see esd.py): hand + action picks
the animation number, the weapon's spAtkcategory (override) or wepmotionCategory picks the TAE file,
and the animation's hit event carries an attack number that, with the weapon's behaviorVariationId,
picks the BehaviorParam_PC row -> AtkParam_Pc row (damage multipliers, stun level, stamina).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache

from . import esd, param, paths, tae
from .bnd import read_bnd3, read_fmg

MELEE_CATEGORIES = set(range(20, 44)) - {41}           # 41: spell tools
INFUSIONS = {0: "", 1: "Crystal ", 2: "Lightning ", 3: "Raw ", 4: "Magic ", 5: "Enchanted ", 6: "Divine ",
             7: "Occult ", 8: "Fire ", 9: "Chaos "}
# Action offsets worth a column in a move sheet (the wiki's attack animation schema).
ACTIONS = {"r1": 0, "r1b": 1, "kick": 100, "r2": 300, "running": 500, "jumping": 600, "rolling": 900}
HANDS = {"1h": 3000, "2h": 4000}
WHIFF_OFFSET = 40                                      # 040-042: the animation played when the swing misses


@lru_cache(maxsize=1)
def _weapons():
    return param.rows("EquipParamWeapon")


@lru_cache(maxsize=1)
def _names():
    files = read_bnd3(paths.DATA / "msg/ENGLISH/item.msgbnd")
    return read_fmg(next(f["data"] for f in files if f["id"] == 11))


def row(weapon_id: int) -> dict:
    return _weapons()[weapon_id]


def is_real(weapon_id: int) -> bool:
    """False for leftover infusion rows that can't be made: their upgrade path starts from another
    weapon (found 2026-11-30: the row labelled 'Crystal Grant' was a second Crystal Great Club)."""
    w = _weapons()[weapon_id]
    return not (weapon_id % 1000 and w["originEquipWep"] // 1000 != weapon_id // 1000)


def name(weapon_id: int) -> str | None:
    base = _names().get(weapon_id - weapon_id % 1000) or _names().get(weapon_id)
    return None if base is None else INFUSIONS.get(weapon_id % 1000 // 100, "?") + base


def melee_ids() -> list[int]:
    """Every makeable melee weapon row at its base upgrade (ids are family*1000 + infusion*100)."""
    return [wid for wid, w in _weapons().items()
            if wid % 100 == 0 and w["wepmotionCategory"] in MELEE_CATEGORIES and w["rightHandEquipable"]
            and name(wid) and is_real(wid)]


def find(text: str) -> list[tuple[int, str]]:
    t = text.lower()
    return [(wid, name(wid)) for wid in melee_ids() if t in name(wid).lower()]


def max_level(weapon_id: int) -> int:
    """Highest upgrade the weapon's own path allows: the last originEquipWepN that isn't -1."""
    w, lv = _weapons()[weapon_id], 0
    for n in range(16):
        if w["originEquipWep" + (str(n) if n else "")] != -1:
            lv = n
    return lv


def reinforce(weapon_id: int, level: int | None = None) -> tuple[dict, int]:
    w = _weapons()[weapon_id]
    table = param.rows("ReinforceParamWeapon")
    lv = max_level(weapon_id) if level is None else level
    while lv and w["reinforceTypeId"] + lv not in table:
        lv -= 1
    return table[w["reinforceTypeId"] + lv], lv


def _curve(graph_id: int, x: float) -> float:
    """CalcCorrectGraph: stat -> share of the scaling (0-1)."""
    graphs = param.rows("CalcCorrectGraph")
    g = graphs.get(graph_id, graphs[0])
    pts = [(g[f"stageMaxVal{i}"], g[f"stageMaxGrowVal{i}"], g[f"adjPt_maxGrowVal{i}"]) for i in range(5)]
    for (x0, y0, _), (x1, y1, adj) in zip(pts, pts[1:]):
        if x <= x1:
            t = 0 if x1 == x0 else (x - x0) / (x1 - x0)
            t = t ** adj if adj > 0 else 1 - (1 - t) ** (-adj) if adj < 0 else t
            return (y0 + (y1 - y0) * t) / 100
    return pts[-1][1] / 100


def attack_parts(weapon_id: int, stats, two_hand: bool, level: int | None = None) -> tuple:
    """(physical, magic, fire, lightning) attack rating. stats = (STR, DEX, INT, FTH); two-handing
    counts STR x1.5."""
    strength, dex, intel, faith = stats
    w = _weapons()[weapon_id]
    r, _lv = reinforce(weapon_id, level)
    g = w["correctType"]
    st = min(99, int(strength * 1.5)) if two_hand else strength
    phys = w["attackBasePhysics"] * r["physicsAtkRate"]
    phys *= 1 + (w["correctStrength"] * r["correctStrengthRate"] / 100 * _curve(g, st)
                 + w["correctAgility"] * r["correctAgilityRate"] / 100 * _curve(g, dex))
    mag = w["attackBaseMagic"] * r["magicAtkRate"]
    mag *= 1 + (w["correctMagic"] * r["correctMagicRate"] / 100 * _curve(g, intel)
                + w["correctFaith"] * r["correctFaithRate"] / 100 * _curve(g, faith))
    return phys, mag, w["attackBaseFire"] * r["fireAtkRate"], w["attackBaseThunder"] * r["thunderAtkRate"]


def requirements(weapon_id: int, two_hand: bool) -> tuple:
    """(STR, DEX, INT, FTH) needed; two-handing needs STR / 1.5, rounded up."""
    w = _weapons()[weapon_id]
    st = -(-w["properStrength"] * 2 // 3) if two_hand else w["properStrength"]
    return st, w["properAgility"], w["properMagic"], w["properFaith"]


@dataclass(frozen=True)
class Move:
    key: str                  # "2h r1", "1h rolling"...
    anim: int                 # aXX_YYYY as XX * 10000 + YYYY
    hits: tuple               # ((start ms, end ms), ...) of the attack's active frames
    recover_ms: int           # first moment anything can be done after it, for this weapon's weight rate
    recover_all_ms: int       # when every cancel is open
    swap_ms: int | None       # when the weapon-swap window opens
    miss_recover_ms: int      # the same as recover_ms if the swing misses (whiff animation where there is one)
    has_whiff: bool
    motion_value: float       # physical damage multiplier (1.0 = 100%)
    stun_level: int           # AtkParam dmgLevel (1 short, 2 medium, 3 long, 8 very short...)
    poise_damage: float
    stamina: int

    @property
    def startup_ms(self) -> int:
        return self.hits[0][0]

    @property
    def miss_punish_ms(self) -> int:
        """How long the user is open after the last active frame of a miss."""
        return self.miss_recover_ms - self.hits[-1][1]


def _anim_for(w: dict, num: int) -> int | None:
    anims = tae.all_anims()
    for cat in (w["spAtkcategory"], w["wepmotionCategory"]):
        if cat and cat * 10000 + num in anims:
            return cat * 10000 + num
    return None


def _opens(events, rate: float) -> list[int]:
    out = [esd.cancel_open_ms(events, j, rate) for j in esd.CANCEL_IDS if j != 32]
    return [o for o in out if o is not None]


@lru_cache(maxsize=4096)
def move(weapon_id: int, hand: str, action: str) -> Move | None:
    w = _weapons()[weapon_id]
    aid = _anim_for(w, HANDS[hand] + ACTIONS[action])
    if aid is None:
        return None
    ev = tae.events(aid)
    hits = sorted((e for e in ev if e["type"] == 1), key=lambda e: e["start"])
    opens = _opens(ev, w["weaponWeightRate"])
    if not hits or not opens:
        return None
    behavior = param.rows("BehaviorParam_PC").get(100000000 + w["behaviorVariationId"] * 1000 + hits[0]["params"][2])
    atk = param.rows("AtkParam_Pc").get(behavior["refId"]) if behavior else None
    if atk is None:
        return None
    whiff = aid + WHIFF_OFFSET if aid + WHIFF_OFFSET in tae.all_anims() else None
    miss = min(_opens(tae.events(whiff), w["weaponWeightRate"]), default=min(opens)) if whiff else min(opens)
    r, _lv = reinforce(weapon_id)
    return Move(key=f"{hand} {action}", anim=aid,
                hits=tuple((round(e["start"] * 1000), round(e["end"] * 1000)) for e in hits),
                recover_ms=min(opens), recover_all_ms=max(opens),
                swap_ms=esd.cancel_open_ms(ev, 32, w["weaponWeightRate"]),
                miss_recover_ms=miss, has_whiff=whiff is not None,
                motion_value=atk["atkPhysCorrection"] / 100, stun_level=atk["dmgLevel"],
                poise_damage=w["saWeaponDamage"] * r["saWeaponAtkRate"] * atk["atkSuperArmorCorrection"] / 100,
                stamina=behavior["stamina"])


def move_sheet(weapon_id: int) -> dict:
    """{move key: Move} for every move this weapon has frame data for."""
    out = {}
    for hand in HANDS:
        for action in ACTIONS:
            m = move(weapon_id, hand, action)
            if m:
                out[m.key] = m
    return out


def backstab_multiplier(weapon_id: int) -> float:
    return 1 + _weapons()[weapon_id]["throwAtkRate"] / 100


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--find"]:
        for wid, n in find(" ".join(args[1:])):
            print(wid, n)
    else:
        for a in args:
            wid = int(a)
            w = row(wid)
            print(f"{wid} {name(wid)}: weight {w['weight']:g}, max +{max_level(wid)}, needs STR/DEX/INT/FTH "
                  f"{'/'.join(map(str, requirements(wid, False)))} (two-handed STR {requirements(wid, True)[0]})")
            print(f"  {'move':12s} {'animation':10s} {'hit ms':16s} {'act':>5s} {'miss':>5s} {'open':>5s} {'mv':>5s} stun poise stamina")
            for m in move_sheet(wid).values():
                hits = ", ".join(f"{a}-{b}" for a, b in m.hits)
                print(f"  {m.key:12s} a{m.anim // 10000:02d}_{m.anim % 10000:04d}  {hits:16s} {m.recover_ms:5d} {m.miss_recover_ms:5d} "
                      f"{m.miss_punish_ms:5d} {m.motion_value:5.2f} {m.stun_level:4d} {m.poise_damage:5.0f} {m.stamina:7d}"
                      + ("  (whiff animation)" if m.has_whiff else ""))
