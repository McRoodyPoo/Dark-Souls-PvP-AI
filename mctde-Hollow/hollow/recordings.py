"""Turn King's fight recordings into rounds the learner can use: both players' sides.

  python -m hollow.recordings recordings/*.jsonl.gz --out runs/recordings.pt

A recording (hollow/game/recorder.py) is every tick of a fight read from memory: both characters'
position, facing, health, animation, weapon. Every fight therefore holds two teachers. For each
player, each game frame becomes: what they could see (hollow/obs.py), what they chose, and how the
round went (hollow/reward.py).

What they chose is read from the game's own state machine: memory's `animation_type` is the action
state of c0000.esd (46 = one-handed R1, 32-35 rolls, 38 backstep...), so a change of state IS a
choice. In neutral the choice is how they moved (from the change in position, relative to the
opponent). Frames inside a committed animation have no visible choice and are marked unknown (-1):
they still teach what happened, not what to pick.

Limits: the opponent's stamina isn't recorded; latency per tick isn't recorded (the default is
used); swaps and casts can't always be told apart and are left unknown; and the player's stick is
known but the camera isn't, so movement comes from positions for both sides alike.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

from . import actions as A
from . import obs
from .env import STEP_MS
from .latency import Latency, Trail
from .learn.replay import Episode
from .obs import Char, wrap
from .reward import ROUND_OVER_HP, Reward

# c0000.esd action states (mctde 0.88) -> the input that leads there. Rolls 32 / 94 ("forward roll in
# any direction") get their direction from where the player went.
STATE_ACTION = {}
for _s in (41, 45, 46, 47, 48, 49, 59, 60, 103, 107, 108, 109, 110, 225):
    STATE_ACTION[_s] = "r1"                    # R1 chains, rolling / running R1, backstab
for _s in (88, 89, 90, 91, 92, 93, 114, 115, 116, 117, 118, 119):
    STATE_ACTION[_s] = "r2"
for _s in (51, 52, 111, 112):
    STATE_ACTION[_s] = "kick"
for _s in (53, 113):
    STATE_ACTION[_s] = "jump_attack"
STATE_ACTION.update({33: "roll_away", 34: "roll_right", 35: "roll_left", 95: "roll_away", 96: "roll_right",
                     97: "roll_left", 38: "backstep", 100: "backstep", 86: "left_special"})
for _s in list(range(1, 32)) + list(range(277, 282)):
    STATE_ACTION[_s] = "item"
for _s in list(range(55, 59)) + list(range(75, 86)) + list(range(121, 132)):
    STATE_ACTION[_s] = "guard"                 # L1: guard, or the left weapon's attack
for _s in list(range(185, 209)):
    STATE_ACTION[_s] = "two_hand"
for _s in range(209, 217):
    STATE_ACTION[_s] = "swap_right"
for _s in range(217, 225):
    STATE_ACTION[_s] = "swap_left"
FREE_ROLLS = (32, 36, 94, 98)
NEUTRAL = 0
SPRINT_MPS, STILL_MPS = 4.2, 0.3


def load(path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def _char(raw: dict, max_hp: float, reach: float = 0.0) -> Char:
    return Char(x=raw.get("loc_x", 0.0), y=raw.get("loc_y", 0.0), h=raw.get("loc_h", 0.0),
                facing=wrap(raw.get("rotation", 0.0) + math.pi), hp=raw.get("hp", 0), max_hp=max_hp,
                stamina=raw.get("stamina"), poise=raw.get("poise", 0.0), anim=max(0, raw.get("anim_id", 0)),
                anim_ms=raw.get("anim_timer", 0.0) * 1000.0, weapon=raw.get("r_weapon", 0),
                two_hand=bool(raw["two_handing"]) if "two_handing" in raw else None, reach=reach)


def _direction(dx: float, dy: float, to_foe: float, names) -> str:
    """Nearest named direction (relative to the opponent) for a displacement."""
    rel = math.degrees(wrap(math.atan2(dx, dy) - to_foe))
    return min(names, key=lambda n: abs(wrap(math.radians(rel - A.DIRS[n]))))


def choices(states: list[int], chars: list[Char], foes: list[Char]) -> list[int]:
    """The action index chosen on each frame (-1: none visible)."""
    n = len(states)
    out = [-1] * n
    for t in range(n - 1):
        s, nxt = states[t], states[t + 1]
        me, foe = chars[t], foes[t]
        dx, dy = chars[t + 1].x - me.x, chars[t + 1].y - me.y
        to_foe = math.atan2(foe.x - me.x, foe.y - me.y)
        if nxt != s and nxt != NEUTRAL:                       # a new action state: that was the choice
            if nxt in FREE_ROLLS:
                k = min(n - 1, t + 7)                         # where the roll went over its first ~200 ms
                name = "roll_" + _direction(chars[k].x - me.x, chars[k].y - me.y, to_foe, ("toward", "right", "away", "left"))
            else:
                name = STATE_ACTION.get(nxt)
            out[t] = A.INDEX[name] if name else -1
        elif s == NEUTRAL and nxt == NEUTRAL:                 # free: how did they move?
            speed = math.hypot(dx, dy) / (STEP_MS / 1000.0)
            if speed < STILL_MPS:
                out[t] = A.INDEX["stand"]
            elif speed >= SPRINT_MPS:
                out[t] = A.INDEX["sprint_" + _direction(dx, dy, to_foe, ("toward", "right", "away", "left"))]
            else:
                out[t] = A.INDEX["move_" + _direction(dx, dy, to_foe, tuple(A.DIRS))]
    return out


def rounds(ticks: list[dict]) -> list[list[dict]]:
    """Cut a recording into rounds: stretches of fight ticks ending when either side reaches 1 HP (or
    dies); the next starts once both are back above half health. Resampled to one tick per game frame."""
    out, cur, last_t, waiting = [], [], -1e9, False
    for row in ticks:
        if "p" not in row or "e" not in row:
            continue
        p_hp, e_hp = row["p"].get("hp", 0), row["e"].get("hp", 0)
        if waiting:
            if p_hp > 0.5 * row["_pmax"] and e_hp > 0.5 * row["_emax"]:
                waiting = False
            else:
                continue
        if row["t"] - last_t < STEP_MS - 1.0:
            continue
        if cur and row["t"] - last_t > 2000.0:               # a gap: not the same round
            out.append(cur); cur = []
        last_t = row["t"]
        cur.append(row)
        if min(p_hp, e_hp) <= ROUND_OVER_HP:
            out.append(cur); cur, waiting = [], True
    if cur:
        out.append(cur)
    return [r for r in out if len(r) >= 30]


def convert(ticks: list[dict], reward: Reward | None = None, frames=None, latency: Latency | None = None) -> list[Episode]:
    """Episodes for both players of every round in one recording."""
    fight = [r for r in ticks if "p" in r and "e" in r]
    if not fight:
        return []
    pmax = max(r["p"].get("hp", 0) for r in fight) or 1.0
    emax = max(r["e"].get("hp", 0) for r in fight) or 1.0
    for r in fight:
        r["_pmax"], r["_emax"] = pmax, emax
    latency = latency or Latency()
    episodes = []
    for rnd in rounds(fight):
        p = [_char(r["p"], pmax) for r in rnd]
        e = [_char(r["e"], emax) for r in rnd]
        ended = min(rnd[-1]["p"].get("hp", 0), rnd[-1]["e"].get("hp", 0)) <= ROUND_OVER_HP
        for who, me, foe, key in (("p", p, e, "p"), ("e", e, p, "e")):
            states = [r[key].get("animation_type", 0) for r in rnd]
            acts = choices(states, me, foe)
            rw = Reward(reward.damage_weight_start, reward.fade_rounds, reward.rounds) if reward else Reward()
            trail, ep, last = Trail(), Episode(f"recording:{who}"), -1
            vecs = []
            for t in range(len(rnd)):
                trail.add(rnd[t]["t"], me[t].x, me[t].y, me[t].facing)
                vecs.append(obs.build(me[t], foe[t], latency, frames, seen_me=trail.as_seen(rnd[t]["t"], latency),
                                      last_action=last, n_actions=A.N))
                if acts[t] >= 0:
                    last = acts[t]
            for t in range(len(rnd) - 1):
                last_step = t == len(rnd) - 2
                if last_step and ended:
                    r = rw.end(me[t + 1].hp, foe[t + 1].hp, timed_out=False)
                else:
                    r = rw.step(me[t].hp, me[t + 1].hp, foe[t].hp, foe[t + 1].hp, me[t].max_hp, foe[t].max_hp)
                ep.add(vecs[t], A.mask(me[t].stamina), acts[t], r)
            episodes.append(ep.finish(vecs[-1], A.mask(me[-1].stamina), done=ended))
    return episodes


if __name__ == "__main__":
    import torch
    args = sys.argv[1:]
    out = Path(args[args.index("--out") + 1]) if "--out" in args else Path("runs/recordings.pt")
    files = [a for a in args if not a.startswith("--") and a != str(out)]
    frames = None
    try:
        from .data import paths
        if paths.have_game_files():
            from .frames import Frames
            frames = Frames()
    except Exception:                                        # no game files: kinds only
        pass
    eps = []
    for f in files:
        got = convert(load(f), frames=frames)
        eps += got
        print(f"{f}: {len(got) // 2} rounds, {sum(len(e) for e in got)} frames, "
              f"{sum(int((e.act_a >= 0).sum()) for e in got)} with a visible choice")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save([{"source": e.source, "obs": e.obs_a, "mask": e.mask_a, "action": e.act_a, "reward": e.rew_a, "done": e.done}
                for e in eps], out)
    print(f"wrote {len(eps)} episodes to {out}" + ("" if frames else " (no game files: without frame data)"))
