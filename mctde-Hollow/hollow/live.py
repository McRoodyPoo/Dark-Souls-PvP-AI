"""One bot's side of a duel in the running game: memory in, pad out.

UNTESTED: written against the plumbing carried over from King (hollow/game/, which was verified in
live duels there) but this file has never run against the game. Expect to fix things on first use;
docs/ROADMAP.md lists what to check. Run only in the mctde arena.

Each game frame: read both characters from memory, build the observation (frame data, latency from
mctde-Link, where the opponent sees us), take one action, press it through the virtual pad. A round
ends when either side reaches 1 HP (mctde's 1 HP mode) or the clock runs out; `reset` waits for both
to be healthy and apart again.
"""
from __future__ import annotations

import math
import time

from . import actions as A
from . import obs
from .env import STEP_MS
from .latency import Latency, Trail
from .obs import Char, wrap
from .reward import Reward, round_over
from .rules import Rules

ROUND_MS = 180_000.0
READY_HP_FRAC = 0.9


def to_char(snap, max_hp: float, reach: float = 0.0, weight_rate: float = 0.0) -> Char:
    """A memory snapshot (hollow/game/state.py) as a Char. Memory's raw rotation r faces (-sin r,
    -cos r), i.e. a world heading of r + pi."""
    v = snap.values
    return Char(x=v.get("loc_x", 0.0), y=v.get("loc_y", 0.0), h=v.get("loc_h", 0.0),
                facing=wrap(v.get("rotation", 0.0) + math.pi), hp=v.get("hp", 0), max_hp=max_hp,
                stamina=v.get("stamina"), poise=v.get("poise", 0.0), anim=max(0, v.get("anim_id", 0)),
                anim_ms=v.get("anim_timer", 0.0) * 1000.0, weapon=v.get("r_weapon", 0),
                two_hand=bool(v["two_handing"]) if "two_handing" in v else None, reach=reach, weight_rate=weight_rate)


class LiveDuel:
    def __init__(self, reader, pad, steering, frames=None, link=None, rules: Rules | None = None,
                 reward: Reward | None = None, foe_steam_id: str | None = None, clock=time.monotonic, sleep=time.sleep):
        self.reader, self.pad, self.steering = reader, pad, steering
        self.frames, self.link, self.rules = frames, link, rules or Rules()
        self.reward = reward or Reward()
        self.foe_steam_id = foe_steam_id
        self.clock, self.sleep = clock, sleep
        self.latency = Latency()
        self.driver = A.PadDriver()
        self.trail = Trail()
        self.obs_size, self.n_actions = obs.size(A.N), A.N
        self.my_max = self.foe_max = 1.0
        self.last_action = -1

    # ------------------------------------------------------------------ reading
    def _read(self):
        me_s, foe_s = self.reader.player(), self.reader.enemy()
        self.my_max = max(self.my_max, self.reader.max_hp() or 0, me_s.values.get("hp", 0))
        self.foe_max = max(self.foe_max, foe_s.values.get("hp", 0))
        me, foe = to_char(me_s, self.my_max), to_char(foe_s, self.foe_max)
        if self.link is not None:
            ping = self.link.ping_for(self.foe_steam_id)
            if ping is not None:
                self.latency.sample(ping)
        return me, foe

    def _observe(self, me: Char, foe: Char, now_ms: float):
        self.trail.add(now_ms, me.x, me.y, me.facing)
        vec = obs.build(me, foe, self.latency, self.frames, seen_me=self.trail.as_seen(now_ms, self.latency),
                        time_left=max(0.0, 1.0 - (now_ms - self.start_ms) / ROUND_MS), last_action=self.last_action, n_actions=A.N)
        mask = self.rules.apply({"me": me, "foe": foe, "latency": self.latency}, A.mask(me.stamina))
        return vec, mask

    # ------------------------------------------------------------------ the Env interface
    def reset(self):
        """Wait until both are healthy and standing (the next round is on), then start the clock."""
        self._release()
        while True:
            me, foe = self._read()
            if me.hp >= READY_HP_FRAC * self.my_max and foe.hp >= READY_HP_FRAC * self.foe_max and self.foe_max > 1:
                break
            self.sleep(0.1)
        self.start_ms = self.clock() * 1000.0
        self.me, self.foe = me, foe
        self.next_frame = self.clock() + STEP_MS / 1000.0
        self.last_action = -1
        return self._observe(me, foe, self.start_ms)

    def step(self, action: int):
        act = A.ACTIONS[action]
        cam = self.reader.camera().values.get("yaw", 0.0)
        state = self.driver.step(act, obs.bearing(self.me, self.foe), cam, self.steering.offset, self.steering.sign)
        self.pad.lx, self.pad.ly, self.pad.buttons, self.pad.hat = state.lx, state.ly, state.buttons, state.hat
        self.pad.send()
        wait = self.next_frame - self.clock()
        if wait > 0:
            self.sleep(wait)
        self.next_frame += STEP_MS / 1000.0
        before_me, before_foe = self.me, self.foe
        self.me, self.foe = self._read()
        now_ms = self.clock() * 1000.0
        timed_out = now_ms - self.start_ms >= ROUND_MS
        done = timed_out or round_over(self.me.hp, self.foe.hp)
        if done:
            r = self.reward.end(self.me.hp, self.foe.hp, timed_out)
            won = None if timed_out or max(self.me.hp, self.foe.hp) <= 1 else self.foe.hp <= 1
            self._release()
        else:
            r = self.reward.step(before_me.hp, self.me.hp, before_foe.hp, self.foe.hp, self.my_max, self.foe_max)
            won = None
        self.last_action = action
        vec, mask = self._observe(self.me, self.foe, now_ms)
        return vec, mask, r, done, {"won": won, "timed_out": timed_out and done, "ping_bucket": self.latency.bucket()}

    def _release(self) -> None:
        self.pad.reset()
        self.pad.send()
