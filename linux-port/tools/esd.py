"""Read the PTDE player state machine (chr/c0000.esd) - read-only.

The ESD is what the game consults every frame to decide what the player may do next: for each
state, an ordered list of transitions, each "this input is requested AND this window is open AND
this equipment / stance holds -> go to that state". TAE (tools/tae.py) is the frame data on top of
it: which windows are open on which frames of each animation.

c0000.esd holds two machines that run side by side:
  group 0  "reaction": guard hits, stuns (a00_2000-2085), knockdowns, falls, deaths
  group 1  "action":   idle, items, rolls, attacks, casts, weapon swaps, ladders, gestures
Walking and running are not in it (locomotion is handled outside the ESD), and the throw / backstab
victim animations (a00_9000-9491) are states nothing transitions into: the engine forces them.

  python tools/esd.py                  # both groups, one line per state
  python tools/esd.py 1:46             # every transition out of group 1 state 46 (one-handed R1)
  python tools/esd.py --options 1:46   # where state 46 can go, by target state
  python tools/esd.py --anim 3000      # states that play this animation number
  python tools/esd.py --weapon 200000  # this weapon's moves: state -> TAE animation -> hit and recovery times
  python tools/esd.py --check-tae      # ESD cancel gates vs TAE jump tables, per state

How a state becomes frame data (Souls Modding Wiki, "Attack Animation Schema" and EquipParamWeapon):
an attack state plays hand + action (3000 right hand, 4000 both hands, 5000 left hand; + 000 quick
attack A, 100 kick, 300 strong attack, 500 running, 600 jumping, 900 after a roll...), and the weapon
supplies the TAE file: its spAtkcategory (the override set) if that file has the animation, else its
wepmotionCategory. So Longsword R1 = state 1:46 = 3000 = a23_3000. Recovery differs per weapon too:
TAE event 300 opens a cancel early by up to its own length, scaled by the weapon's weaponWeightRate
(0 = the whole event early, 1 = not early at all).

The file names nothing: functions and commands are numbers. FUNCS / COMMANDS below are the names the
Souls Modding Wiki gives ("wiki"), else meanings inferred from how they are used in the mctde 0.88
c0000.esd (2026-11-30), each saying how sure. STATES / ACTIONS are the wiki's lists.
The game files are not in this repo: point PTDE_CHR at the folder holding c0000.esd / c0000.anibnd
(default: the Steam install's DATA/chr).
"""
from __future__ import annotations

import os
import re
import struct
import sys
from functools import lru_cache
from pathlib import Path

CHR = Path(os.environ.get("PTDE_CHR", Path.home() / "Games/Dark Souls Prepare to Die Edition/DATA/chr"))
ESD = CHR / "c0000.esd"
DATA = 0x6C                                            # every offset in the file is relative to this

# Condition functions, inferred. "sure": follows from the transitions it gates and their animations;
# "likely": fits everywhere it is used; anything not listed is unknown.
FUNCS = {
    0: "animation over (sure)",
    100: "IsAtkRequest (wiki): 0 R1, 2 / 3 cast left / right, 10 backstep, 14 item, 15-18 roll direction",
    101: "IsAtkReleaseRequest (wiki): the button was let go",
    102: "input requested while an action plays; same numbers as 100 (sure)",
    103: "GetAtkDuration (wiki)",
    104: "weapon change asked for: 1 two-hand toggle, 2 left swap, 3 right swap (likely)",
    108: "roll / backstep requested: 15-18 direction, 10 backstep (sure)",
    109: "equipment change pending, 1-6 by slot (likely)",
    111: "cancel gate: attacks (likely)",
    112: "cancel gate: rolls, items, and attacks too (sure it gates them; which TAE id feeds it: unknown)",
    115: "item menu open (likely, by analogy with 116)",
    116: "IsMagicUseMenuOpened (wiki)",
    207: "grip: 1 one-handed, 2 left weapon two-handed, 3 right weapon two-handed (sure)",
    212: "stick pushed forward, with 220(5): kick / jump attack (likely)",
    222: "direction the hit came from, 0-3 (sure)",
    225: "weapon motion category of a hand (0 right, 1 left, -1 either): the aXX of TAE (sure)",
    227: "spell animation type (sure)",
    231: "item animation type; 69 and 70 are mctde's (sure)",
    236: "damage level of the hit taken, 1-11: the wiki's dmgLevel table, 2 medium stun, 3 long... (sure)",
    237: "poise held (likely)",
    249: "IsRightHandMagic (wiki)",
    285: "attack attribute of the hit: 2 fire, 6 lightning (sure: matches the wiki's stun table)",
    300: "cancel gate: weapon change - TAE jump table 32 (likely: the weapon-change exits are the only "
         "ones a stun has that don't wait on 112, and the stun escape works in exactly 32's frames)",
    317: "stun lock: no rolling out while set (likely)",
    1000: "HP (sure)",
    1001: "stamina (sure)",
}
# Commands, inferred the same way.
COMMANDS = {
    1: "ChangeUpperBodyAnim (wiki)",
    3: "play animation: slot, number, layer, blend seconds",
    4: "play upper-body animation",
    13: "play upper-body animation (bows)",
    134: "set attack base animation",
    1001: "spend stamina",
    9000: "debug text",
}
ANIM_COMMANDS = (1, 3, 4, 7, 10, 12, 13)

# Attack action offsets (wiki, "Attack Animation Schema"); + 5 is the broken-weapon version.
ACTIONS = {0: "quick attack A", 1: "quick attack B", 2: "quick attack A (repeated)", 30: "stats not met",
           40: "quick attack A whiff", 41: "quick attack B whiff", 42: "quick attack A (repeated) whiff",
           100: "kick", 150: "deflected A", 200: "deflected B", 201: "riposte A", 202: "riposte B",
           203: "riposte C", 300: "strong attack A", 301: "strong attack after quick attack",
           310: "strong attack B", 400: "backstab A", 401: "backstab B", 402: "backstab C", 403: "backstab D",
           500: "running attack", 600: "jumping attack", 640: "jumping attack", 800: "plunging attack start",
           801: "plunging attack continue", 810: "plunging attack end", 900: "quick attack after a roll",
           940: "quick attack after a roll whiff", 980: "Hornet Ring riposte"}
HANDS = {3: "right hand", 4: "both hands", 5: "left hand"}
# Action-group states the wiki names (its "ESD State List"; the numbers hold for mctde's file where the
# animations agree). Ranges are spelled out in the wiki; this is the part a fight uses.
STATES = {0: "idle", 16: "estus start", 17: "estus empty", 18: "estus sip", 19: "estus end",
          32: "1H roll forward", 33: "1H roll back", 34: "1H roll right", 35: "1H roll left", 38: "1H backstep",
          41: "1H rolling R1", 45: "1H R1 while guarding", 46: "1H R1 A", 48: "1H R1 B", 49: "1H R1 A (repeated)",
          59: "1H running / backstep R1", 60: "2H running / backstep R1",
          75: "1H raise guard while moving", 76: "1H guard raise", 77: "1H guard hold", 78: "1H guard lower",
          86: "left hand special (parries)", 89: "1H R2 A", 90: "1H R2 B",
          94: "2H roll forward", 95: "2H roll back", 96: "2H roll right", 97: "2H roll left", 100: "2H backstep",
          103: "2H rolling R1", 107: "2H R1 A", 109: "2H R1 B", 110: "2H R1 A (repeated)",
          115: "2H R2 A", 116: "2H R2 B", 132: "unable to cast", 225: "backstabbing"}
# Jump tables with a known meaning (wiki; 32 from DSAnimStudio's template). The other cancel ids are unnamed.
JUMP_TABLES = {3: "guard type", 7: "turning disabled", 23: "AI combo cancel", 32: "cancel: weapon switch",
               49: "can't be locked onto"}
CANCEL_IDS = (4, 11, 16, 22, 26, 29, 31, 32)           # the cancels an attack's recovery opens (all of them)

_OPS = {0x8C: "+", 0x8E: "-", 0x8F: "*", 0x90: "/", 0x91: "<=", 0x92: ">=", 0x93: "<", 0x94: ">",
        0x95: "==", 0x96: "!=", 0x98: "and", 0x99: "or"}


def decode(bc: bytes) -> str:
    """ESD expression bytecode (a stack machine) as readable text."""
    try:
        return _decode(bc)
    except (IndexError, struct.error):
        return "raw:" + bc.hex()


def _decode(bc: bytes) -> str:
    st: list[str] = []
    i = 0
    while i < len(bc):
        c = bc[i]
        i += 1
        if c <= 0x7F:                                  # small integer, stored + 64
            st.append(str(c - 64))
        elif c == 0x80:
            st.append(f"{struct.unpack_from('<f', bc, i)[0]:g}")
            i += 4
        elif c == 0x81:
            st.append(f"{struct.unpack_from('<d', bc, i)[0]:g}")
            i += 8
        elif c == 0x82:
            st.append(str(struct.unpack_from("<i", bc, i)[0]))
            i += 4
        elif 0x84 <= c <= 0x8A:                        # call with 0-6 arguments; function id is under them
            n = c - 0x84
            args = st[len(st) - n:] if n else []
            del st[len(st) - n:]
            st.append(f"f{st.pop()}({', '.join(args)})")
        elif c in _OPS:
            r, l = st.pop(), st.pop()
            st.append(f"({l} {_OPS[c]} {r})")
        elif c == 0x8D:
            st.append(f"-{st.pop()}")
        elif c == 0x9A:
            st.append(f"not {st.pop()}")
        elif c == 0xA1:                                # end
            break
        elif c == 0xA5:                                # UTF-16 string
            j = i
            while bc[j:j + 2] != b"\0\0":
                j += 2
            st.append(repr(bc[i:j].decode("utf-16-le")))
            i = j + 2
        elif c == 0xA6:                                # "keep evaluating": no effect on the value
            pass
        elif 0xA7 <= c <= 0xAE:                        # store the value in a register (it stays on the stack)
            st.append(f"(r{c - 0xA7} := {st.pop()})")
        elif 0xAF <= c <= 0xB6:
            st.append(f"r{c - 0xAF}")
        elif c == 0xB7:                                # stop here if the value so far is false
            st.append(f"[{st.pop()}]")
        else:
            st.append(f"<op {c:02X}>")
    return " ; ".join(st)


def _commands(b: bytes, off: int, n: int) -> list:
    out = []
    for k in range(n if off != -1 else 0):
        bank, cid, ao, ac = struct.unpack_from("<4i", b, DATA + off + 16 * k)
        args = []
        for a in range(ac):
            bo, bl = struct.unpack_from("<2i", b, DATA + ao + 8 * a)
            args.append(decode(b[DATA + bo: DATA + bo + bl]))
        out.append((bank, cid, args))
    return out


def _condition(b: bytes, off: int) -> dict:
    toff, po, pc, so, sc, eo, el = struct.unpack_from("<7i", b, DATA + off)
    subs = [_condition(b, struct.unpack_from("<i", b, DATA + so + 4 * k)[0]) for k in range(sc)]
    return {"target_off": toff, "target": None, "do": _commands(b, po, pc), "sub": subs,
            "if": decode(b[DATA + eo: DATA + eo + el])}


def parse(b: bytes) -> dict:
    """{group id: {"init": state id, "states": {state id: state}}}.

    A state: {"id", "entry", "exit", "loop": command lists, "conds": [condition]}.
    A condition: {"if": text, "target": state id or None (a grouping node), "do": commands, "sub": [...]};
    conditions are tried in order and a grouping node's children only when it holds."""
    assert b[:4] == b"fSSL", "not an ESD"
    goff, gcount = struct.unpack_from("<2i", b, DATA + 0x14)
    groups = {}
    for g in range(gcount):
        gid, soff, scount, init = struct.unpack_from("<4i", b, DATA + goff + 16 * g)
        by_off, states = {}, {}
        for s in range(scount):
            o = soff + 0x24 * s
            sid, coo, cc, eo, ec, xo, xc, wo, wc = struct.unpack_from("<9i", b, DATA + o)
            conds = [_condition(b, struct.unpack_from("<i", b, DATA + coo + 4 * k)[0]) for k in range(cc)]
            st = {"id": sid, "conds": conds, "entry": _commands(b, eo, ec), "exit": _commands(b, xo, xc),
                  "loop": _commands(b, wo, wc)}
            by_off[o] = states[sid] = st

        def link(conds):
            for c in conds:
                if c["target_off"] != -1:
                    c["target"] = by_off[c["target_off"]]["id"]
                link(c["sub"])
        for st in states.values():
            link(st["conds"])
        groups[gid] = {"init": by_off[init]["id"], "states": states}
    return groups


@lru_cache(maxsize=1)
def groups() -> dict:
    return parse(ESD.read_bytes())


def walk(conds):
    """Every condition under these, depth first."""
    for c in conds:
        yield c
        yield from walk(c["sub"])


def targets(state) -> list:
    return sorted({c["target"] for c in walk(state["conds"]) if c["target"] is not None})


def functions(state) -> set:
    """Function numbers this state's conditions call."""
    return {int(n) for c in walk(state["conds"]) for n in re.findall(r"\bf(\d+)\(", c["if"])}


def animation(state) -> str:
    """What the state plays on entry, e.g. '3000' or '2020 + f1003(0, 2)' ('' if nothing)."""
    for _bank, cid, args in state["entry"]:
        if cid in ANIM_COMMANDS:
            a = args[0] if cid == 1 else args[1]
            return a.strip("()") if re.fullmatch(r"\(*-?\d+\)*", a) else a
    return ""


def _label(gid, state) -> str:
    a = animation(state)
    name = STATES.get(state["id"]) if gid == 1 else None
    return f"{gid}:{state['id']}" + (f" {name}" if name else "") + (f" (anim {a})" if a else "")


def summary() -> None:
    for gid, g in groups().items():
        indeg: dict = {}
        for s in g["states"].values():
            for t in targets(s):
                indeg[t] = indeg.get(t, 0) + 1
        print(f"group {gid}: {len(g['states'])} states, starts in {g['init']}")
        for s in g["states"].values():
            n = sum(1 for _ in walk(s["conds"]))
            print(f"  {s['id']:4d}  anim {animation(s) or '-':32.32s} {n:4d} conditions -> {len(targets(s)):3d} states,"
                  f" reached from {indeg.get(s['id'], 0):3d}")


def dump(gid: int, sid: int) -> None:
    s = groups()[gid]["states"][sid]
    print(_label(gid, s))
    for k in ("entry", "exit", "loop"):
        for bank, cid, args in s[k]:
            print(f"  on {k}: {cid}({', '.join(args)})" + (f"   # {COMMANDS[cid]}" if cid in COMMANDS else ""))

    def show(conds, ind):
        for c in conds:
            to = "" if c["target"] is None else f"-> {c['target']}  "
            do = "".join(f"  do {cid}({', '.join(a)})" for _b, cid, a in c["do"])
            print(f"{' ' * ind}{to}if {c['if']}{do}")
            show(c["sub"], ind + 4)
    show(s["conds"], 2)
    used = sorted(functions(s))
    print("  functions:", ", ".join(f"f{n}" + (f" = {FUNCS[n].split(' (')[0]}" if n in FUNCS else "") for n in used))


def options(gid: int, sid: int) -> None:
    g = groups()[gid]["states"]
    s = g[sid]
    print(f"{_label(gid, s)} can go to:")
    by_target: dict = {}
    for c in walk(s["conds"]):
        if c["target"] is not None:
            by_target.setdefault(c["target"], []).append(c["if"])
    for t, conds in sorted(by_target.items()):
        print(f"  {_label(gid, g[t]):28s} by {len(conds)} condition{'s' if len(conds) > 1 else ''}")


def find_anim(num: str) -> None:
    for gid, g in groups().items():
        for s in g["states"].values():
            if re.search(rf"(?<!\d){re.escape(num)}(?!\d)", animation(s)):
                print(_label(gid, s))


def action_name(num: int) -> str:
    hand, act = HANDS.get(num // 1000, ""), num % 1000
    name = ACTIONS.get(act) or (ACTIONS.get(act - 5, "") + " (broken weapon)" if act - 5 in ACTIONS else "")
    return f"{hand} {name}".strip()


def cancel_open_ms(events, jt: int, weight_rate: float):
    """When jump table `jt` opens in the animation's recovery, in ms, for a weapon of this weaponWeightRate.

    The recovery window is the last one for that id; a type 300 event naming the id opens it early, by
    (1 - rate) of the event's length when it is judged by weapon weight (type 2). Other judge types
    (1 equip load, 3 / 4, 5 dexterity) aren't modelled: the full window start is returned for those."""
    wins = [e for e in events if e["type"] == 0 and e["jt"] == jt]
    if not wins:
        return None
    start = max(e["start"] for e in wins)
    for e in events:
        if e["type"] == 300 and e["params"] and e["params"][0] & 0xFFFF == jt and e["params"][0] >> 16 == 2:
            if abs(e["end"] - start) < 0.05:           # the early event that runs into this window
                start = e["start"] + weight_rate * (e["end"] - e["start"])
    return round(start * 1000)


def weapon_moves(weapon_id: int) -> None:
    """Every attack state with the TAE animation this weapon plays in it, its hit and recovery times."""
    import souls_param                                 # noqa: PLC0415  (needs GameParam.parambnd)
    import tae                                         # noqa: PLC0415
    souls_param.DATA = CHR.parent
    tae.ANIBND = CHR / "c0000.anibnd"
    w = souls_param.rows("EquipParamWeapon").get(weapon_id)
    if w is None:
        print(f"EquipParamWeapon {weapon_id}: not found")
        return
    base, over, rate = w["wepmotionCategory"], w["spAtkcategory"], w["weaponWeightRate"]
    anims = tae.all_anims()
    print(f"weapon {weapon_id}: wepmotionCategory {base}, spAtkcategory {over}, weaponWeightRate {rate:g}")
    print(f"  {'state':6s} {'animation':31s} {'move':38s} {'hit ms':13s} cancels open ms (jump table)")
    seen = set()
    for s in groups()[1]["states"].values():
        m = re.match(r"\(*([345]\d{3})\b", animation(s))
        if not m:
            continue
        num = int(m.group(1))
        aid = next((c * 10000 + num for c in (over, base) if c and c * 10000 + num in anims), None)
        if aid is None or (num, aid) in seen:
            continue
        seen.add((num, aid))
        ev = tae.events(aid)
        hits = ", ".join(f"{e['start'] * 1000:.0f}-{e['end'] * 1000:.0f}" for e in ev if e["type"] == 1) or "-"
        opens = {j: cancel_open_ms(ev, j, rate) for j in CANCEL_IDS}
        known = {j: t for j, t in opens.items() if t is not None}
        if known:
            first = min(known, key=known.get)
            last = max(known.values())
            txt = f"first {known[first]} ({first}), all by {last}" + (f", weapon switch {known[32]}" if 32 in known else "")
        else:
            txt = "-"
        tag = " (override)" if aid // 10000 == over and over != base else ""
        ref = tae.all_refs().get(aid)
        if ref:
            tag += f" = a{ref // 10000:02d}_{ref % 10000:04d}"
        # the wiki's action table is for the right hand and both hands; left-hand numbers mean other things
        name = STATES.get(s["id"]) or (f"left hand {num}" if num // 1000 == 5 else action_name(num))
        print(f"  1:{s['id']:<4} a{aid // 10000:02d}_{aid % 10000:04d}{tag:22s} {name:38.38s} {hits:13s} {txt}")


def check_tae() -> None:
    """Do the ESD's cancel gates and TAE's jump tables agree about which states can be left early?

    The ESD never passes a jump-table id to a function (its arguments are input numbers), so the link
    from a TAE id to an ESD gate lives in the game's code, not in either file. What the files can show:
    a state that consults a gate should play an animation that carries jump tables, and one that
    doesn't shouldn't. Prints, for each gate and its best-matching jump-table ids, how many states agree."""
    import tae                                         # noqa: PLC0415  (needs c0000.anibnd)
    tae.ANIBND = CHR / "c0000.anibnd"
    anims = tae.all_anims()
    rows = []
    for gid, g in groups().items():
        for s in g["states"].values():
            a = animation(s)
            if not a.isdigit():
                continue
            ids = [int(a)] + [w * 10000 + int(a) for w in (23, 20, 25, 28, 35)]   # a00, else a common weapon
            aid = next((i for i in ids if i in anims), None)
            if aid is not None:
                rows.append((gid, s["id"], aid, functions(s), {e["jt"] for e in anims[aid] if e["type"] == 0}))
    jts = sorted(set().union(*(r[4] for r in rows)))
    print(f"{len(rows)} states play a fixed animation that TAE has")
    for f in (104, 109, 111, 112, 115, 116, 300, 317):
        scored = []
        for j in jts:
            both = sum(1 for r in rows if f in r[3] and j in r[4])
            neither = sum(1 for r in rows if f not in r[3] and j not in r[4])
            scored.append(((both + neither) / len(rows), j, both, neither))
        scored.sort(reverse=True)
        print(f"  f{f}: " + ", ".join(f"jump table {j} {p:.0%}" for p, j, _b, _n in scored[:4]))
    f, j = 300, 32
    only_esd = [f"{r[0]}:{r[1]}" for r in rows if f in r[3] and j not in r[4]]
    only_tae = [f"{r[0]}:{r[1]}" for r in rows if f not in r[3] and j in r[4]]
    print(f"  f{f} without jump table {j}: {only_esd or 'none'}")
    print(f"  jump table {j} without f{f}: {len(only_tae)} states"
          + (f" ({', '.join(only_tae[:6])}...)" if only_tae else ""))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    args = sys.argv[1:]
    if not args:
        summary()
    elif args[0] == "--check-tae":
        check_tae()
    elif args[0] == "--weapon":
        for a in args[1:]:
            weapon_moves(int(a))
    elif args[0] == "--anim":
        find_anim(args[1])
    elif args[0] == "--options":
        options(*map(int, args[1].split(":")))
    else:
        for a in args:
            dump(*map(int, a.split(":")))
