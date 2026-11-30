"""Weapon tiers from the game's files alone: a first sorting, not a verdict.

  python -m hollow.data.tiers            # SL 125
  python -m hollow.data.tiers 135 --md   # another level, as a markdown table

Method (each step a correction from the user, 2026-11-30):
  * a stat budget, not free stats: Deprived at the given level with VIT 40 / END 40; the weapon's
    requirements come first (two-handed STR x1.5), the rest goes where it adds damage
    ("Grant cannot fit in a 125-135 build");
  * damage after defense per damage type ("split damage is bad");
  * neutral and backstab are separate lists ("Great club is a backstab stick");
  * how long a miss leaves you open, from the whiff animations ("Halberds all have a whiff
    animation if you miss");
  * crystal infusions stay in ("Keep crystal in"), leftover rows that can't be made stay out.
The weights are a choice, and reach is straight-ahead only (see reach.py): the spear-heavy top is
what these weights give, not a finding. Not modelled: swing width, tracking, hyper armour, status
effects, slash / strike / thrust, R2s and other moves, durability.
"""
from __future__ import annotations

import statistics
import sys

from . import builds, defense, reach, weapons

WEIGHTS = {"hit": 1.0, "startup": -1.5, "reach": 1.5, "miss_punish": -2.5, "stun": 1.0, "poise": 0.5,
           "stamina": -0.5, "weight": -0.5}
STUN_VALUE = {8: 0.5, 1: 1, 2: 2, 5: 2}                 # everything else (3, 4, 6, 7, 9-11): 3
CUTS = (("S", 0.08), ("A", 0.25), ("B", 0.55), ("C", 0.80), ("D", 1.01))


def rows(level: int = 125) -> list[dict]:
    out = []
    for wid in weapons.melee_ids():
        for hand in ("1h", "2h"):
            m = weapons.move(wid, hand, "r1")
            if m is None:
                continue
            two = hand == "2h"
            hit = lambda b, mv=m.motion_value: defense.average_hit(weapons.attack_parts(b.weapon, b.attack_stats, b.two_hand), mv)
            b = builds.spend_for_damage(builds.Build(level=level, weapon=wid, two_hand=two), hit)
            if builds.problems(b):
                continue
            parts = weapons.attack_parts(wid, b.attack_stats, two)
            name = weapons.name(wid)
            out.append({"id": wid, "name": name, "family": name.split(" ", 1)[1] if wid % 1000 else name, "grip": hand,
                        "stats": b.attack_stats, "level": weapons.max_level(wid), "ar": round(sum(parts)),
                        "split": 1 - max(parts) / max(1.0, sum(parts)), "hit": hit(b), "startup": m.startup_ms,
                        "miss_punish": m.miss_punish_ms, "whiff": m.has_whiff, "reach": reach.reach(name, m.key),
                        "stun": STUN_VALUE.get(m.stun_level, 3), "stun_level": m.stun_level, "poise": m.poise_damage,
                        "stamina": m.stamina, "weight": weapons.row(wid)["weight"],
                        "backstab": defense.average_hit(parts, weapons.backstab_multiplier(wid))})
    known = [r["reach"] for r in out if r["reach"] is not None]
    for r in out:
        r["reach_measured"] = r["reach"] is not None
        if r["reach"] is None:
            r["reach"] = statistics.mean(known)
    return out


def neutral(level: int = 125) -> list[dict]:
    """One row per weapon (its best grip / infusion), best first, with a tier letter."""
    rs = rows(level)
    stats = {k: (statistics.mean(r[k] for r in rs), statistics.pstdev(r[k] for r in rs) or 1.0) for k in WEIGHTS}
    for r in rs:
        r["score"] = sum(w * (r[k] - stats[k][0]) / stats[k][1] for k, w in WEIGHTS.items()) / sum(map(abs, WEIGHTS.values()))
    best = {}
    for r in rs:
        if r["family"] not in best or r["score"] > best[r["family"]]["score"]:
            best[r["family"]] = r
    ranked = sorted(best.values(), key=lambda r: -r["score"])
    for i, r in enumerate(ranked):
        r["tier"] = next(t for t, q in CUTS if i < q * len(ranked))
    return ranked


def backstab(level: int = 125, top: int = 15) -> list[dict]:
    best = {}
    for r in rows(level):
        if r["family"] not in best or r["backstab"] > best[r["family"]]["backstab"]:
            best[r["family"]] = r
    return sorted(best.values(), key=lambda r: -r["backstab"])[:top]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    level = int(args[0]) if args else 125
    md = "--md" in sys.argv
    tier = None
    for r in neutral(level):
        if r["tier"] != tier:
            tier = r["tier"]
            print(f"\n## {tier}\n\n| Weapon | Grip | STR/DEX/INT/FTH | AR | Hit after defense | Reach | Hits at (ms) | Miss punish (ms) | Stun | Poise dmg | Weight |\n|---|---|---|---|---|---|---|---|---|---|---|"
                  if md else f"\n== {tier} ==")
        cells = (f"{r['name']} +{r['level']}", r["grip"], "/".join(map(str, r["stats"])), r["ar"], f"{r['hit']:.0f}",
                 f"{r['reach']:.2f}" + ("" if r["reach_measured"] else "?"), r["startup"],
                 f"{r['miss_punish']}" + (" w" if r["whiff"] else ""), r["stun_level"], f"{r['poise']:.0f}", f"{r['weight']:g}")
        print("| " + " | ".join(map(str, cells)) + " |" if md else "  " + "  ".join(f"{str(c):>6s}" if i else f"{c:34.34s}" for i, c in enumerate(cells)))
    print("\n## Backstab damage after defense\n" if md else "\n== backstab damage after defense ==")
    for r in backstab(level):
        print(f"{'| ' if md else '  '}{r['name']:34.34s} {'|' if md else ''} {r['grip']} {'|' if md else ''} {r['backstab']:.0f}{' |' if md else ''}")
