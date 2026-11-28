"""Homing sorceries: Homing Crystal Soulmass and Pursuers (user 2026-11-25).

  "if the opponent has deployed hcsm within the last 20 seconds and is unlocked, keep maximum
  distance while strafing left/right. Spam roll if they come close and you have no choice but to
  roll past them, and if you have to do that, find a path that gets you as far away from them as
  possible. If they lock onto you, spam roll left/right or back 3-4 times if they get to close.
  Just get the hell away from them while they have hcsm active."
  "pursuers should be dealt with the same way but with more rolling"

Why it can't be reacted to (game data, BulletParam 3060/3070, NpcThinkParam 10000): the 5 orbs
live up to 120 s and fire on their own AI at a target within 10 m in a ~50 deg cone; each shot
leaves at 4 m/s, speeds up to 10 m/s and turns only 20 deg/s. The firing happens on the caster's
side, so the damage arrives before (or all at once with) what we see - live, 8 hits in 0.23 s.
Up close nothing can be timed; at range a sideways run beats the shots.

Which cast is homing: cast animations are a00_62xx/63xx (wind-up, left/right hand) and 64xx/65xx
(release); the last two digits are the spell family. Families 24 and 26 (anim types 159-162) are
homing casts. But the user's opponents' HCSM shows up as family 00 - the same as Soul Arrow
(player_783173: 12 of 16 such casts followed by a multi-hit burst; other casters' family-00 casts 15%).
So a family-00 caster is learned: a burst of BURST_HITS hits within BURST_MS on us within the
homing window after their family-00 cast marks them (hit memory "hcsm_user:<name>", kept across
nights); from then on their family-00 casts count too.

Their lock-on can't be read for another player, so it's inferred: locked on = they keep facing us
(within LOCK_FACE_DEG) while moving some other way, or while standing.

Pursuers' cast family isn't confirmed from a recording yet: family 26 is treated as Pursuers (the
"more rolling" variant), family 24 as soulmass.
"""
from __future__ import annotations

import math
from collections import deque

from . import geometry as G
from .gamepad import CIRCLE, R3
from .moves import ROLL_STAMINA, Atk

HOMING_MS = 20000                # "deployed hcsm within the last 20 seconds"
HOMING_FAMILIES = {24: "soulmass", 26: "pursuers"}
LEARNED_FAMILY = 0               # family-00 casts from a learned HCSM user
BURST_HITS = 3                   # this many hits on us...
BURST_MS = 400                   # ...within this long = a homing volley
HCSM_USER_MIN = 0.5
SEED_HCSM_USERS = ("player_783173",)     # seen live 2026-11-25
LOCK_WINDOW_MS = 600
LOCK_FACE_DEG = 25.0
STRAFE_FLIP_MS = (600, 1100)     # strafe one way this long, then the other
STRAFE_AWAY_DEG = 60.0           # strafe heading: this far off straight away from them
FAR_ENOUGH_M = 13.0              # this far: just strafe (the orbs reach ~10 m)
SPRINT_IN_M = 7.0                # closer than this: sprint away
ROLL_GAP_MS = 700                # roll again this soon (the roll's cancel point)
ROLL_TAP_MS = 60
ROLL_STICK_MS = 300
# per kind: (close = start rolling within this, rolls when they're locked on and close)
KIND = {"soulmass": {"close": 3.5, "rolls": (3, 4)},
        "pursuers": {"close": 5.0, "rolls": (4, 5)}}


class HomingMind:
    """Homing sorcery evasion. A mixin: Brain inherits it, so self is the Brain."""

    def _homing_init(self) -> None:
        self._homing_until = -1e9
        self._homing_kind = None
        self._last_00_cast = -1e9
        self._hit_times = deque()
        self._e_face = deque()           # (t, facing-us error deg, moving-away-from-facing deg or None)
        self._cast_seen = None           # (anim id) of the cast animation we've already handled
        self._ev = {}                    # evade routine state
        self._ev_last_roll = -1e9        # (kept across restarts of the routine: never two rolls < a roll apart)

    # ------------------------------------------------------------------ watching
    def _watch_homing(self, p, e, now_ms: float, got_hit: bool) -> None:
        """Every tick: spot homing casts, learn HCSM users from volleys, track their facing."""
        aid = e.anim_id if e.anim_id is not None else -1
        if 6200 <= aid < 6600 and aid != self._cast_seen:
            self._cast_seen = aid
            fam = aid % 100
            kind = HOMING_FAMILIES.get(fam)
            if kind is None and fam == LEARNED_FAMILY:
                self._last_00_cast = now_ms
                if self._is_hcsm_user():
                    kind = "soulmass"
            if kind is not None:
                if now_ms > self._homing_until:
                    self._say(f"{'Pursuers' if kind == 'pursuers' else 'homing soulmass'} cast "
                              f"(a00_{aid}): getting away from them for {HOMING_MS // 1000} s")
                self._homing_until, self._homing_kind = now_ms + HOMING_MS, kind
        elif not 6200 <= aid < 6600:
            self._cast_seen = None
        if got_hit:
            self._hit_times.append(now_ms)
            while self._hit_times and now_ms - self._hit_times[0] > BURST_MS:
                self._hit_times.popleft()
            if (len(self._hit_times) >= BURST_HITS and now_ms - self._last_00_cast <= HOMING_MS
                    and self.foe and not self._is_hcsm_user()):
                self.hits.record_value(f"hcsm_user:{self.foe}", 1.0, keep=0.0)
                self._say(f"{self.foe} uses homing crystal soulmass (a volley of {len(self._hit_times)} "
                          "hits): their sorceries count as homing from now on")
                self._homing_until, self._homing_kind = self._last_00_cast + HOMING_MS, "soulmass"
        # their facing vs us, for the lock-on guess
        to_us = G.heading_to(e, p)
        face = G.facing_heading(e)
        err = abs(math.degrees((face - to_us + math.pi) % (2 * math.pi) - math.pi))
        vx, vy = self._e_vel
        mv = None
        if math.hypot(vx, vy) > 1.0:
            mv = abs(math.degrees((math.atan2(vx, vy) - face + math.pi) % (2 * math.pi) - math.pi))
        self._e_face.append((now_ms, err, mv))
        while self._e_face and now_ms - self._e_face[0][0] > LOCK_WINDOW_MS:
            self._e_face.popleft()

    def _is_hcsm_user(self) -> bool:
        if not self.foe:
            return False
        default = 1.0 if self.foe in SEED_HCSM_USERS else 0.0
        return self.hits.value(f"hcsm_user:{self.foe}", default) >= HCSM_USER_MIN

    def homing_active(self) -> bool:
        return self.now < self._homing_until

    def _they_locked_on(self) -> bool:
        """Facing us the whole window, and either standing or moving some other way than they face."""
        s = list(self._e_face)
        if len(s) < 5:
            return False
        facing = sum(1 for _, err, _ in s if err <= LOCK_FACE_DEG) >= 0.8 * len(s)
        if not facing:
            return False
        moving = [mv for _, _, mv in s if mv is not None]
        return not moving or max(moving) >= 45.0

    # ------------------------------------------------------------------ evading
    def _best_escape(self, p, e, candidates) -> float:
        """The heading (from candidates) that ends furthest from them after ~2 rolls."""
        walls = self._walls(p)
        best, best_d = candidates[0], -1.0
        for h in candidates:
            run = walls.free_run(p.loc_x, p.loc_y, h, limit=5.0) if walls is not None else 5.0
            x, y = p.loc_x + math.sin(h) * run, p.loc_y + math.cos(h) * run
            d = math.hypot(x - e.loc_x, y - e.loc_y)
            if d > best_d:
                best, best_d = h, d
        return best

    def _evade(self, p, e, t, pad):
        """Keep max distance while strafing; roll past them / away when they're on us."""
        v = self._ev
        dist = G.distance(p, e)
        if t == 0.0:
            v.clear()
            v.update(side=self.rng.choice([-1.0, 1.0]), flip_t=self.now + self.rng.uniform(*STRAFE_FLIP_MS),
                     roll_t=None, roll_h=0.0, rolls_left=0)
            self._say(f"evading their homing sorcery ({dist:.1f} m, they look "
                      f"{'locked on' if self._they_locked_on() else 'unlocked'})")
        if not self.homing_active():
            return self._finish("atk", Atk.EVADE)
        if p.locked_on and t < 40:
            pad.buttons |= R3                      # unlocked: run and roll freely
        k = KIND[self._homing_kind or "soulmass"]
        away = G.heading_to(e, p)                  # straight away from them
        walls = self._walls(p)
        room_away = walls.free_run(p.loc_x, p.loc_y, away, limit=3.0) if walls is not None else 3.0
        locked = self._they_locked_on()
        # a roll in progress: hold its direction, tap B once
        if v["roll_t"] is not None:
            tr = self.now - v["roll_t"]
            if tr < ROLL_TAP_MS:
                pad.buttons |= CIRCLE
            if tr < ROLL_STICK_MS:
                self._set_stick(pad, self.steer.stick_for_heading(v["roll_h"], self.cam_yaw))
                return
            v["roll_t"] = None
        can_roll = p.stamina >= ROLL_STAMINA and self.now - self._ev_last_roll >= ROLL_GAP_MS
        if can_roll and dist <= k["close"]:
            if locked:
                # "spam roll left/right or back 3-4 times": whichever of those has the most room
                if v["rolls_left"] <= 0:
                    v["rolls_left"] = self.rng.randint(*k["rolls"])
                cands = [away + math.radians(a) for a in (90.0, -90.0, 0.0, 135.0, -135.0)]
                h = self._best_escape(p, e, cands)
                v["rolls_left"] -= 1
                why = f"they're locked on at {dist:.1f} m: rolling away ({v['rolls_left']} more)"
            elif room_away < 1.5 or self._homing_kind == "pursuers":
                # no room to back off: roll past them, on the path that ends furthest from them
                cands = [G.heading_to(p, e) + math.radians(a) for a in range(-150, 181, 30)]
                h = self._best_escape(p, e, cands)
                why = f"they're on us ({dist:.1f} m, no room behind): rolling past them"
            else:
                h = None
                why = ""
            if h is not None:
                v["roll_t"], v["roll_h"], self._ev_last_roll = self.now, h, self.now
                self._say(why)
                pad.buttons |= CIRCLE
                self._set_stick(pad, self.steer.stick_for_heading(h, self.cam_yaw))
                return
        elif locked and v["rolls_left"] > 0 and can_roll and dist <= k["close"] + 2.0:
            v["rolls_left"] = 0                    # (kept rolling them out of range: done)
        # keep max distance, strafing left/right
        if self.now >= v["flip_t"]:
            v["side"] = -v["side"]
            v["flip_t"] = self.now + self.rng.uniform(*STRAFE_FLIP_MS)
        if dist >= FAR_ENOUGH_M or room_away < 1.0:
            h = away + v["side"] * math.radians(90.0)          # far / against a wall: pure strafe
            if walls is not None and walls.free_run(p.loc_x, p.loc_y, h, limit=1.0) < 0.8:
                v["side"] = -v["side"]
                h = away + v["side"] * math.radians(90.0)
        else:
            h = away + v["side"] * math.radians(STRAFE_AWAY_DEG)
            if walls is not None and walls.free_run(p.loc_x, p.loc_y, h, limit=1.5) < 1.0:
                h = self._best_escape(p, e, [away + math.radians(a) for a in (-90, -60, -30, 0, 30, 60, 90)])
        self._set_stick(pad, self.steer.stick_for_heading(h, self.cam_yaw))
        if dist < SPRINT_IN_M and p.stamina >= 2 * ROLL_STAMINA and self.now - self._ev_last_roll >= ROLL_GAP_MS:
            self._sprint(pad)                      # (not during a roll: a B there queues another roll)
