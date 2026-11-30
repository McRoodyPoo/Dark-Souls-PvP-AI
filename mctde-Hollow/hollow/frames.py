"""Frame facts at run time: what an animation is and what happens on which of its frames.

The bots are told facts, not tactics. For any animation either character is in, this gives: what
kind of thing it is, when its hits are active, when anything can be done again, when the weapon-swap
window is open, and a few raw TAE flags whose meaning nobody has named yet (they are still facts a
network can learn to use).

`Frames` reads the game's TAE (needs the game files); `NoFrames` knows only the kind, from the
animation number, so everything else runs and is testable without the game.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

KINDS = ("neutral", "roll", "reaction", "attack", "left", "death", "cast", "gesture", "ladder_fall", "item", "thrown", "other")
# raw jump tables exposed as on/off flags: 7 is "turning disabled" (wiki); 8, 41, 51 are unnamed but
# sit in rolls and attacks (8 covers a roll's first frames: a candidate for i-frames, unverified)
FLAG_IDS = (7, 8, 41, 51)
_RANGES = ((0, 599, "neutral"), (600, 799, "roll"), (1500, 2299, "reaction"), (3000, 4999, "attack"),
           (5000, 5999, "left"), (6000, 6199, "death"), (6200, 6799, "cast"), (6800, 6999, "gesture"),
           (7000, 7499, "ladder_fall"), (7500, 7999, "item"), (8000, 8999, "other"), (9000, 9999, "thrown"))


def kind(anim_id: int) -> str:
    """What sort of animation aXX_YYYY (as XX * 10000 + YYYY) is, by the game's numbering."""
    n = anim_id % 10000
    for lo, hi, k in _RANGES:
        if lo <= n <= hi:
            return k
    return "other"


@dataclass(frozen=True)
class AnimFacts:
    anim: int
    kind: str
    hits: tuple = ()                 # ((start ms, end ms), ...)
    act_ms: float | None = None      # first moment anything can be done (None: unknown / not cancellable)
    swap: tuple = ()                 # weapon-swap windows ((start ms, end ms), ...)
    flags: dict = field(default_factory=dict)   # {jump table id: ((start ms, end ms), ...)} for FLAG_IDS
    length_ms: float = 0.0

    def next_hit_ms(self, t_ms: float) -> float | None:
        """ms until the next active frame starts (0 while one is active); None if no more hits."""
        for s, e in self.hits:
            if t_ms <= e:
                return max(0.0, s - t_ms)
        return None

    def hit_ends_ms(self, t_ms: float) -> float | None:
        for s, e in self.hits:
            if t_ms <= e:
                return e - t_ms
        return None

    def swap_open(self, t_ms: float) -> bool:
        return any(s <= t_ms <= e for s, e in self.swap)

    def flag(self, jt: int, t_ms: float) -> bool:
        return any(s <= t_ms <= e for s, e in self.flags.get(jt, ()))


class NoFrames:
    """Kind only. For tests and for running without the game's files."""

    def facts(self, anim_id: int, weight_rate: float = 0.0) -> AnimFacts:
        return AnimFacts(anim=anim_id, kind=kind(anim_id))


class Frames:
    """From the game's TAE (hollow/data)."""

    def __init__(self):
        from .data import esd, tae                      # needs the game files: imported here, not at module load
        self._esd, self._tae = esd, tae

    def facts(self, anim_id: int, weight_rate: float = 0.0) -> AnimFacts:
        return self._facts(anim_id, round(weight_rate, 2))

    @lru_cache(maxsize=8192)
    def _facts(self, anim_id: int, weight_rate: float) -> AnimFacts:
        ev = self._tae.events(anim_id)
        if not ev:
            return AnimFacts(anim=anim_id, kind=kind(anim_id))
        ms = lambda e: (round(e["start"] * 1000), round(e["end"] * 1000))
        opens = [self._esd.cancel_open_ms(ev, j, weight_rate) for j in self._esd.CANCEL_IDS if j != 32]
        opens = [o for o in opens if o is not None]
        return AnimFacts(anim=anim_id, kind=kind(anim_id),
                         hits=tuple(sorted(ms(e) for e in ev if e["type"] == 1)),
                         act_ms=min(opens) if opens else None,
                         swap=tuple(sorted(ms(e) for e in ev if e["type"] == 0 and e["jt"] == 32)),
                         flags={j: tuple(sorted(ms(e) for e in ev if e["type"] == 0 and e["jt"] == j)) for j in FLAG_IDS},
                         length_ms=max(e["end"] for e in ev) * 1000)
