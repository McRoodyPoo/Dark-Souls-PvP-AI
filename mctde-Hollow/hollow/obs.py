"""What a bot sees each game frame: the state of the duel as numbers, plus the facts about it.

Inputs come from memory (not the screen), so it is a few dozen numbers. For each character: health,
stamina where known, where the other one is and which way everyone faces, what animation they are in
and how far into it - and, from the frame data, what that means: when its hit can land (already
widened by the animation-packet uncertainty), when it ends, when anything can be done again, whether
the weapon-swap window is open. Plus the connection's delay, and where WE are on THEIR screen, which
is the gap the latency tricks live in. No tactics: nothing here says what to do about any of it.

`Char` is the neutral description of one character; hollow/live.py fills it from memory,
hollow/recordings.py from King's recordings, hollow/toy.py from the test duel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .frames import FLAG_IDS, KINDS, AnimFacts, NoFrames
from .latency import Latency

TIME_SCALE = 1000.0               # ms values are divided by this (and clipped) to land around 0-2
DIST_SCALE = 5.0


@dataclass
class Char:
    x: float = 0.0
    y: float = 0.0
    h: float = 0.0
    facing: float = 0.0           # world heading in radians, atan2(dx, dy) (memory's raw rotation + pi)
    hp: float = 1.0
    max_hp: float = 1.0
    stamina: float | None = None  # None: unknown (the opponent's isn't read)
    max_stamina: float = 160.0
    poise: float = 0.0
    anim: int = 0                 # aXX_YYYY as XX * 10000 + YYYY
    anim_ms: float = 0.0          # how far into it
    weapon: int = 0
    two_hand: bool | None = None
    weight_rate: float = 0.0      # the weapon's weaponWeightRate (recovery timing)
    reach: float = 0.0            # measured reach of its R1 in this grip, 0 if unknown


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def bearing(a: Char, b: Char) -> float:
    """World heading from a toward b."""
    return math.atan2(b.x - a.x, b.y - a.y)


def off_back(attacker_x: float, attacker_y: float, target: Char) -> float:
    """0 = directly behind the target, pi = directly in front of it."""
    to_attacker = math.atan2(attacker_x - target.x, attacker_y - target.y)
    return abs(wrap(to_attacker - target.facing - math.pi))


def _clip(v: float, lo: float = -2.0, hi: float = 2.0) -> float:
    return max(lo, min(hi, v))


def _char_part(c: Char, facts: AnimFacts, hit_early_ms: float) -> list[float]:
    t = c.anim_ms
    nxt, ends = facts.next_hit_ms(t), facts.hit_ends_ms(t)
    out = [c.hp / max(1.0, c.max_hp),
           -1.0 if c.stamina is None else c.stamina / max(1.0, c.max_stamina),
           _clip(c.poise / 100.0),
           -1.0 if c.two_hand is None else float(c.two_hand),
           _clip(c.reach / DIST_SCALE), c.weight_rate,
           _clip(t / TIME_SCALE)]
    out += [1.0 if facts.kind == k else 0.0 for k in KINDS]
    out += [1.0 if nxt is not None else 0.0,
            _clip((nxt - hit_early_ms) / TIME_SCALE) if nxt is not None else 2.0,   # earliest its hit can land
            _clip(ends / TIME_SCALE) if ends is not None else 0.0,                  # until its active frames end
            1.0 if facts.act_ms is not None else 0.0,
            _clip((facts.act_ms - t) / TIME_SCALE) if facts.act_ms is not None else 0.0,   # until it can act (negative: already)
            1.0 if facts.swap_open(t) else 0.0]
    out += [1.0 if facts.flag(j, t) else 0.0 for j in FLAG_IDS]
    return out


def build(me: Char, foe: Char, latency: Latency, frames=None, seen_me=None, time_left: float = 1.0,
          last_action: int = -1, n_actions: int = 0) -> list[float]:
    """The observation vector, from `me`'s side.

    seen_me: (x, y, facing) of where `me` is on the opponent's screen (latency.Trail.as_seen); None
    means "the same as where I am". time_left: share of the round clock left. last_action is given
    one-hot when n_actions is set.
    """
    frames = frames or NoFrames()
    mf = frames.facts(me.anim, me.weight_rate)
    ff = frames.facts(foe.anim, foe.weight_rate)
    dist = math.hypot(foe.x - me.x, foe.y - me.y)
    to_foe = bearing(me, foe)
    sx, sy, sfacing = seen_me if seen_me is not None else (me.x, me.y, me.facing)
    rel = lambda a: (math.sin(a), math.cos(a))
    out = [_clip(dist / DIST_SCALE), _clip((foe.h - me.h) / 2.0),
           *rel(wrap(to_foe - me.facing)),                       # where they are, from my facing
           *rel(wrap(to_foe + math.pi - foe.facing)),            # where I am, from their facing
           off_back(me.x, me.y, foe) / math.pi,                  # how far round to their back I am
           off_back(foe.x, foe.y, me) / math.pi,                 # how far round to mine they are
           # the same two, for where they SEE me: the difference is what a fake-out plays with
           _clip(math.hypot(foe.x - sx, foe.y - sy) / DIST_SCALE),
           off_back(sx, sy, foe) / math.pi,
           _clip(math.hypot(sx - me.x, sy - me.y)),              # how far I've moved from where they see me
           _clip(latency.one_way_ms / 200.0), _clip(latency.anim_tick_ms / 333.0), _clip(latency.local_ms / 200.0),
           time_left]
    out += _char_part(me, mf, 0.0)
    out += _char_part(foe, ff, latency.anim_tick_ms)             # their hits can land a packet interval early
    if n_actions:
        out += [1.0 if i == last_action else 0.0 for i in range(n_actions)]
    return out


def size(n_actions: int = 0) -> int:
    return len(build(Char(), Char(x=1.0), Latency(), n_actions=n_actions))
