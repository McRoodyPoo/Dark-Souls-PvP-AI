"""Latency: one measurement under everything, not something learned per opponent.

User 2026-11-30: "latency ... should just be a filter over literally everything ... not per opponent
but rather per latency". So:

  * one live number per connection, kept up to date through the fight (it drifts and jitters);
    the source is mctde-Link's ping (hollow/link.py), plus a fixed local part (game frames, pad);
  * it is used as a number: timings are frame data shifted by it, and it is one of the things the
    bot sees. Rounding to 10 ms is for logs and for comparing results, not for separate tables;
  * two directions: what we see of them is one way old; when they see what we do is one way more
    (so anything that depends on their reaction to us is about a round trip).

On top of the ping sits a spread no measurement removes (user 2026-11-30: "animation and movement
packets are slightly desynchronized from hit packets ... They have a lower tick rate. I think it's
either every 5 frames or every 10"): a swing can begin anywhere inside one animation-packet
interval, so on our screen its hit can land up to one interval BEFORE the animation says. King's
hit memory agrees (hits 1-5 frames early, never more in the clean cases), which fits 5 frames;
ANIM_TICK_FRAMES is that reading, still to be measured (docs/ROADMAP.md).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

FRAME_MS = 1000.0 / 30.0
ANIM_TICK_FRAMES = 5              # animation / movement packet interval, in game frames (UNMEASURED: 5 or 10)
LOCAL_MS = 50.0                   # our own fixed delay: a game frame + pad to game (to be measured once)
LAN_FLOOR_MS = 15.0               # two instances on one machine still show ~15 ms (Steam relay, probably)


@dataclass
class Latency:
    """The connection's delay, smoothed. Feed it ping samples (one-way ms, i.e. RTT / 2)."""
    one_way_ms: float = LAN_FLOOR_MS
    local_ms: float = LOCAL_MS
    anim_tick_ms: float = ANIM_TICK_FRAMES * FRAME_MS
    keep: float = 0.9
    samples: int = 0

    def sample(self, one_way_ms: float) -> None:
        if one_way_ms < 0:
            return
        self.one_way_ms = one_way_ms if self.samples == 0 else self.keep * self.one_way_ms + (1 - self.keep) * one_way_ms
        self.samples += 1

    @property
    def seen_ms(self) -> float:
        """How old the opponent's position and animation are when we read them."""
        return self.one_way_ms + self.local_ms

    @property
    def round_trip_ms(self) -> float:
        """From our input to seeing their answer to it."""
        return 2 * self.one_way_ms + self.local_ms

    def bucket(self) -> int:
        """One-way delay rounded to 10 ms, for logs and for grouping results."""
        return int(round(self.one_way_ms / 10.0)) * 10

    def hit_window_ms(self, startup_ms: float, active_end_ms: float) -> tuple[float, float]:
        """When, on the animation clock WE see, a hit with these active frames can land: up to one
        animation-packet interval before the first active frame, through the last. I-frames should
        cover this whole window."""
        return startup_ms - self.anim_tick_ms, active_end_ms


class Trail:
    """Our own recent positions, to answer "where do they see me right now?"."""

    def __init__(self, seconds: float = 2.0):
        self.keep_ms = seconds * 1000.0
        self._q: deque = deque()

    def add(self, now_ms: float, x: float, y: float, rot: float) -> None:
        self._q.append((now_ms, x, y, rot))
        while self._q and now_ms - self._q[0][0] > self.keep_ms:
            self._q.popleft()

    def at(self, when_ms: float):
        """(x, y, rot) at that time (the nearest sample at or before it), or None if nothing that old."""
        best = None
        for t, x, y, rot in self._q:
            if t > when_ms:
                break
            best = (x, y, rot)
        return best

    def as_seen(self, now_ms: float, latency: Latency):
        """Where we are on the opponent's screen: where we were one one-way delay (and up to one
        animation-packet interval, on average half of it) ago. Falls back to the oldest sample."""
        when = now_ms - latency.one_way_ms - latency.anim_tick_ms / 2
        got = self.at(when)
        if got is None and self._q:
            _t, x, y, rot = self._q[0]
            return x, y, rot
        return got


class DelayLine:
    """Hold values back by a delay: used in training to play at a chosen latency, and by human-like
    partners for reaction time."""

    def __init__(self, delay_ms: float = 0.0):
        self.delay_ms = delay_ms
        self._q: deque = deque()
        self._out = None

    def push(self, now_ms: float, value):
        """Put the newest value in, get back the newest one that is at least delay_ms old (the
        first value until then)."""
        self._q.append((now_ms, value))
        if self._out is None:
            self._out = value
        while self._q and now_ms - self._q[0][0] >= self.delay_ms:
            self._out = self._q.popleft()[1]
        return self._out
