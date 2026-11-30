"""Techniques that fall out of the files: things a frame-exact player can do that the game allows.

  python -m hollow.data.techs                    # swap escapes from hit reactions
  python -m hollow.data.techs 503000 451000      # move swap: first weapon's animation, second's numbers

Swap escapes: every reaction state has exits through a weapon change that wait only on the
weapon-swap window (TAE jump table 32), not on the stun's normal cancels. Where TAE opens that window
early, a swap gets out early (the toggle escape).

Move swap (user 2026-11-30): "roll, store an R1 ... open up your menu and switch to a different
weapon as quickly as possible. This results in the first weapon's move, but the second weapon's
damage and multipliers". The files agree: the animation is chosen when the attack starts, a menu
equip never touches the state machine, and the animation's hit event only carries an attack number
that is looked up under whatever weapon is in hand on the hit frame.

Nothing here is tested in game.
"""
from __future__ import annotations

import re
import sys

from . import esd, param, tae, weapons

OTHER_CANCELS = tuple(j for j in esd.CANCEL_IDS if j != 32)
STUN_NAMES = {2000: "short stun", 2030: "short stun", 2004: "medium stun", 2034: "medium stun", 2010: "long stun",
              2054: "long stun", 2014: "knockback", 2050: "kick stun", 2020: "very short stun", 2024: "short knockback",
              2040: "pancaked", 2045: "launched", 2085: "long knockback", 2080: "headshot"}


def swap_escapes(min_gain_ms: int = 1) -> list[dict]:
    """Reaction animations where the swap window opens before any other cancel."""
    out, seen = [], set()
    for state in esd.groups()[0]["states"].values():
        text = esd.animation(state)
        m = re.match(r"\(*(\d+)", text)
        if not m:
            continue
        base = int(m.group(1))
        for aid in ([base + k for k in range(4)] if "f222" in text or "f1003" in text else [base]):
            if aid in seen or aid not in tae.all_anims():
                continue
            seen.add(aid)
            ev = tae.events(aid)
            swaps = sorted((e["start"], e["end"]) for e in ev if e["type"] == 0 and e["jt"] == 32)
            others = [e["start"] for e in ev if e["type"] == 0 and e["jt"] in OTHER_CANCELS]
            if not swaps or not others:
                continue
            gain = round((min(others) - swaps[0][0]) * 1000)
            if gain >= min_gain_ms:
                out.append({"anim": aid, "name": STUN_NAMES.get(base, ""), "state": state["id"],
                            "window_ms": (round(swaps[0][0] * 1000), round(swaps[0][1] * 1000)),
                            "normal_ms": round(min(others) * 1000), "gain_ms": gain})
    return sorted(out, key=lambda r: r["anim"])


def move_swap(animation_weapon: int, numbers_weapon: int) -> list[dict]:
    """For each move of `animation_weapon` that starts by itself from a stored input: what the hit
    becomes if `numbers_weapon` is in hand on the hit frame, and how long there is to swap."""
    out = []
    behaviors, attacks = param.rows("BehaviorParam_PC"), param.rows("AtkParam_Pc")
    b_var = weapons.row(numbers_weapon)["behaviorVariationId"]
    for hand in weapons.HANDS:
        for action in ("rolling", "running", "r1b"):
            m = weapons.move(animation_weapon, hand, action)
            if m is None:
                continue
            number = next(e["params"][2] for e in tae.events(m.anim) if e["type"] == 1)
            beh = behaviors.get(100000000 + b_var * 1000 + number)
            atk = attacks.get(beh["refId"]) if beh else None
            out.append({"move": m.key, "anim": m.anim, "swap_before_ms": m.startup_ms, "attack_number": number,
                        "has_row": atk is not None,
                        "stun_level": (m.stun_level, atk["dmgLevel"] if atk else None),
                        "motion_value": (m.motion_value, atk["atkPhysCorrection"] / 100 if atk else None),
                        "stamina": (m.stamina, beh["stamina"] if beh else None)})
    return out


if __name__ == "__main__":
    ids = [int(a) for a in sys.argv[1:]]
    if len(ids) == 2:
        a, b = ids
        print(f"{weapons.name(a)}'s animation with {weapons.name(b)} in hand on the hit frame:")
        for r in move_swap(a, b):
            print(f"  {r['move']:11s} a{r['anim'] // 10000:02d}_{r['anim'] % 10000:04d}: swap within {r['swap_before_ms']} ms; "
                  + (f"stun {r['stun_level'][0]} -> {r['stun_level'][1]}, multiplier {r['motion_value'][0]:.2f} -> {r['motion_value'][1]:.2f}, "
                     f"stamina {r['stamina'][0]} -> {r['stamina'][1]}" if r["has_row"] else f"no row for attack {r['attack_number']} (untested what happens)"))
    else:
        print("reaction            animation   swap window ms   normal exit ms   earlier by")
        for r in swap_escapes():
            print(f"{r['name']:19s} a00_{r['anim']:04d}    {r['window_ms'][0]:5d}-{r['window_ms'][1]:<5d}      {r['normal_ms']:6d}        {r['gain_ms']:5d} ms")
