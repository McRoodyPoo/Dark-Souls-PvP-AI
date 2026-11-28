"""The wall/corner brain (user 2026-11-25: "I really think he needs like a whole brain for the
walls/corners").

Everything the bot does because someone is on a wall or in a corner lives here, as a mixin the
Brain class inherits (the methods use the Brain's state through self, exactly as before):

  - wall backstab (their shoulder to a wall: wedge in shoulder to shoulder, slip behind, flick + R1)
  - corner campers: poison knives after 5 s in a corner, the corner mix-up (wall bs / kick / jump),
    max-range jumping attacks at a poisoned blocker
  - map helpers: the arena polygon, corner / wall distances, the far corner to flee toward

Step 1 (2026-11-25) only moved this code out of brain.py - no behaviour change. situation() names
the four wall/corner situations the user's rules will be built on; nothing decides on it yet:

  THEY_CORNERED   their back to a wall / in a corner, we're out in the open
  WE_CORNERED     we're on a wall / in a corner, they're out in the open
  CLOSE_QUARTERS  both on walls / in corners, within CLOSE_QUARTERS_M of each other
  NEUTRAL         both out in the open (or both on walls but far apart)

Still in brain.py (they're woven into general routines): spacing drifting off the walls
(CENTER_PULL_M), roll directions that avoid walls, waiting in the middle when they're outside.
"""
from __future__ import annotations

import math

from . import geometry as G
from .character import Sub
from .gamepad import DDOWN, R1, R2, R3, SQUARE
from .moves import ATTACK_STAMINA, KICK_NEUTRAL_MS, ROLL_STAMINA, Atk

WALL_BS_M = 4.0                  # start from this close
WALL_BACK_M = 0.8                # no room for anyone this far behind them = back to the wall
# Wall backstab, from the user's diagram (2026-11-24): "When the opponent is facing 180 degrees,
# you face 0 degrees while standing shoulder to shoulder, relative to your opponent. The wall
# would ideally be 90 degrees in this example. If bot king can slip a shoulder behind them because
# the opponent is facing 190 degrees instead of 180, he can face 240 degrees and press r1 (he would
# ideally kick confirm) to sink a backstab. The mirror image applies. The input to go to 240 and
# backstab must be fast." With their facing F: stand at their shoulder on the wall side
# (F +- 90, wedged against the wall), facing F + 180; nudge along the wall toward their back; the
# moment we're WALL_SLIP_DEG past their shoulder, flick to F -+ 50 with R1 on the same tick.
# (Before: 30 tries, 0 backstabs, 164 plain R1s - it went for a spot behind them inside the wall.)
WALL_SHOULDER_M = 0.6            # shoulder to shoulder: this far from their centre
WALL_SIDE_M = 0.5                # the wall must be within this of that spot (we're wedged in)
# (was 0.5. User 2026-11-26: "player_6c42f0 is abusing the wall" - recordings: half his close-range
# time with his back within 1 m of a wall, where the bot raced for a back with no room behind it
# (21%) or stood idle (30%, 17% of those ended in a hit on us), while the wall backstab - 15% our
# backstab + 16% a hit on them vs 6% theirs + 11% on us there - ran 9%. Back to the wall is
# WALL_BACK_M, so any back-to-the-wall stance now has a wedge spot.) Back to 0.5 the same morning: live
# it then went shoulder to shoulder in neutral with a wall 1.6 m off their side and stood facing away
# for 2.5 s every few seconds, eating R1s (user: "He's just standing there and eating my R1s now").
WALL_ARRIVE_M = 0.3
WALL_CIRCLE_M = 1.0              # go round them this far out when they're between us and the spot
WALL_SLIP_DEG = 8.0              # this far past their shoulder (190 vs 180): go
WALL_TURN_DEG = 50.0             # (old aim: F -+ this; replaced 2026-11-25, see below)
# Wall backstab aim (user 2026-11-25): "he should first look at his opponent's back, then look 3 feet
# in front of his opponent's face before pressing kick". Once a shoulder's behind theirs: turn to
# face their back (a point WALL_BACK_POINT_M behind their centre), stick centred for a flick, then
# flick toward the point WALL_FACE_AIM_M (3 ft) in front of their face with R1 on the same tick.
WALL_BACK_POINT_M = 0.3
WALL_FACE_AIM_M = 0.91           # 3 feet
WALL_LOOK_TOL_DEG = 15.0         # facing their back to within this...
WALL_LOOK_MAX_MS = 250           # ...or this long turning, whichever comes first
WALL_NUDGE_MS = 70               # a tap along the wall toward their back (keeps us facing F+180)...
WALL_NUDGE_GAP_MS = 230          # ...then the stick centred, ready for an instant flick
WALL_WAIT_MAX_MS = 2500          # never slipped behind: give up for now
WALL_R1_MS = 60
WALL_BS_MAX_MS = 3500
WALL_BS_GAP_MS = (1200, 2500)    # between attempts
WALL_BS_GAP_BACK_MS = (1200, 2500)  # (was 500-1000: back to the normal gap, see WALL_SIDE_M)
# 2026-11-26, from the recordings and the day's log: with their back to the wall his damage fell ~75%;
# 690 wall-backstab starts, 143 "couldn't slip behind". Three fixes: (1) a wall 0.5-0.8 m behind them
# gave no wedge spot AND no race - footsie only: with their BACK to the wall the wedge spot may be up
# to WALL_BACK_M from it (only then - a wall off their side stays WALL_SIDE_M); (2) "arrived" at the
# shoulder only on the side he picked (with the wall behind them both shoulders are near it, and on
# the wrong side the slip can never happen: a 2.5 s wait for nothing); (3) two attempts in a row that
# never slipped behind: stop, back off toward the middle for WALL_PULL_MS to pull them off the wall.
WALL_FAILS_MAX = 2
WALL_PULL_MS = 4000
WALL_PULL_M = 6.0
# Corner campers (user 2026-11-24): back up and throw poison throwing knives until they leave the
# corner by 0.2 m.
CORNER_M = 2.2                   # within this of an arena corner (a polygon vertex)
CORNER_STILL_MS = 1500
# User 2026-11-25: "should wait until he's max lockon range before throwing knives". Max lock-on
# range is 15 m (LockCamParam chrLockRangeMaxRadius, the default rows; the player NpcParam rows
# leave lockDist 0 = default). The arena is ~13 x 9.4 m (16.1 m corner to corner), so from a
# corner camper that's the far corner: back off toward it, locked on, to KNIFE_RANGE_M, or as far
# as the walls allow (we haven't moved KNIFE_STALL_GAIN_M in KNIFE_STALL_MS - our own movement, not
# the distance to them: live, them stepping toward us read as "blocked" at 2.2 m - or we're at the
# far corner), then throw.
KNIFE_LOCK_RANGE_M = 15.0
# Live 2026-11-25 at 14.5 m (user: "his max lock on range is slightly too far and it's breaking
# him"): he let go of the stick at 14.5, slid on to 15.02-15.04 m, the lock broke there every time
# (7 of 7), re-locking can't work past 15 m, so 5 lock tries, give up, charge, repeat - no throws.
# Stop at 13.5 (he slides ~0.5 m), and walk back in if he drifts past KNIFE_DRIFT_M.
KNIFE_RANGE_M = 13.5             # (no longer the throw distance: see KNIFE_REACH_MARGIN_M)
KNIFE_DRIFT_M = 14.0
# User 2026-11-26: "he's backing up too far to throw poison knives and it's easy to exploit" -
# supersedes "wait until max lock-on range". Vs player_7cb19a 71 back-offs, 67 ended with them
# stepping out of the corner during the long walk, 4 poisoned. Now: locked on, back off only until
# we're out of their reach (their spacing reach + KNIFE_REACH_MARGIN_M, at least KNIFE_MIN_M), and
# throw; already that far out: throw as soon as we're locked on.
KNIFE_REACH_MARGIN_M = 1.5
KNIFE_MIN_M = 4.0
# Then (user 2026-11-26, after that went live): "he's now throwing knives from too close" - live: back
# to 5.0 m, throw 1 at 5.4 m, they walked in, throw 2 at 3.3 m. So: back off to KNIFE_THROW_M (between
# the 13.5 m that was too far and the 5 m that was too close), and if they close to within
# KNIFE_REBACK_M of us between throws, back off again before the next one.
KNIFE_THROW_M = 8.0
KNIFE_REBACK_M = 6.0
KNIFE_STALL_GAIN_M = 0.15
KNIFE_STALL_MS = 600
KNIFE_BACK_MAX_MS = 8000
KNIFE_LEFT_M = 0.2               # (corner-tracking hysteresis only: no longer a knife stop)
# User 2026-11-26: "He should call off his poison throwing knives if the opponent begins to approach
# him at all. Fuck the distance from the corner, focus on movement toward bot king." Replaces the
# "left the corner by KNIFE_LEFT_M" stop: any closing speed above KNIFE_APPROACH_MPS (their own
# movement toward us - our back-off doesn't count) held KNIFE_APPROACH_MS ends the knives, and they
# don't start while they're coming at us.
KNIFE_APPROACH_MPS = 0.5
KNIFE_APPROACH_MS = 100
# User 2026-11-25: "the poison throwing knives should happen anytime someone's been in the corner
# for more than 5 seconds" (still or not, any distance: the knives back off first). Replaces
# "standing still 1.5 s, from 3.5 m+"; the stop is now leaving the corner by 0.2 m (the user's
# words from 2026-11-24) instead of moving 0.2 m from their spot, so moving about inside the
# corner doesn't cut the knives short.
KNIFE_CORNER_MS = 5000
KNIFE_GAP_MS = 1300
# Blocking in a corner (user 2026-11-24): "back up and throw poison knives until the opponent is
# poisoned. Then, go for max range jumping attacks until they get away from the corner."
POISONED_MS = 30000              # count them as poisoned this long after it triggers
# Max range (user 2026-11-26: "Those jumping attacks are not max range jumping attacks"). Recordings, 82
# of his jumping attacks: started from 2.3 m (corner) / 2.0 m (turtles, some from under 1 m) and he
# ended 0.85 m from them every time - he ran into them mid-leap. The leap alone carries him 3.3 m when
# nothing's in the way (JUMP_MAX_M was 2.6), and the club lands beyond that. Nothing was ever started
# from further, so where it stops reaching is found by doing it: JUMP_MAX_M to start with, +JUMP_STEP_M
# each time a jump from the top of the band lands (their HP drops or it hits their guard), -2 steps
# after two in a row miss someone who stood still - kept in the hit memory ("jumpmax"), within
# JUMP_FLOOR_M..JUMP_CAP_M. Every jumping attack goes from there: the turtle's too (it used to go from
# wherever he stood) - he backs off, locked on, to that range first.
JUMP_MAX_M = 4.0                 # a jumping attack started from here just reaches them (the starting guess)
JUMP_BAND_M = 0.35               # ...jump from within this much inside that
JUMP_FLOOR_M, JUMP_CAP_M = 3.3, 4.9
JUMP_STEP_M = 0.1
JUMP_LAND_MS = 1500              # landed or not is decided this long after the press
JUMP_STOOD_M = 0.6               # a miss only counts if they moved less than this
CORNER_JUMP_GAP_MS = (350, 800)
CORNER_JUMP_MAX_MS = 6000        # one max-range jump (getting to range included)
# Corner campers (user 2026-11-24): "he's just plain R1ing corner campers when he should be jump
# attacking them, kicking them, and angling for a wall bs". Mix-up per move (jumps only at a
# raised shield; the wall backstab only with a good wedge spot); more jumps once they're poisoned.
CORNER_MIX = {"wall": 0.40, "kick": 0.35, "jump": 0.25}
CORNER_MIX_POISONED = {"wall": 0.25, "kick": 0.25, "jump": 0.50}
# Locked on for every throw (user 2026-11-24: "HE NEEDS TO BE LOCKED ON WHEN THROWING KNIVES"):
# hold R3 like the other lock-ons, check the game's lock flag, press again if it didn't take,
# re-lock if it drops, and never throw unlocked.
# Knife swap speed (user 2026-11-26: "He needs to do his throwing knife swap way fucking faster").
# Live it took 1.9 s from ready to the first throw: two d-pad presses at 100 ms + 700 ms each, then
# 300 ms - and only after the lock-on and back-off. Now the presses start at once (alongside the
# lock-on and back-off), KNIFE_CYCLE_GAP_MS between them, and the first throw KNIFE_FIRST_MS after.
KNIFE_CYCLE_GAP_MS = 70          # d-pad up this long between presses (2 frames: the game always sees it up)
KNIFE_FIRST_MS = 100
KNIFE_LOCK_HOLD_MS = 50
KNIFE_LOCK_RETRY_MS = 400
KNIFE_LOCK_TRIES = 5
KNIFE_TAP_MS = 120
KNIFE_MAX = 20
KNIFE_MAX_MS = 40000
KNIFE_COOLDOWN_MS = 4000
KNIFE_EMPTY_BACKOFF_MS = 300_000

# Who's cornered (user 2026-11-25: "he keeps thinking player_783173 is in the corner when he isn't or bot
# king himself is in the corner"). The corner tactics only asked "are THEY within CORNER_M of a
# corner?" - so with the bot pinned in a corner and them on top of him, they counted as camping it
# (knives: backing off into the walls). Now they're cornered only if they're deeper in that corner
# than we are by CORNER_DEPTH_M; if WE are the deeper one, with them close, we're trapped.
CORNER_DEPTH_M = 0.5
# Trapped in a corner (user 2026-11-25): "When he himself is trapped in a corner, mix up rolling
# attacks and kicks". Rolling attacks roll toward the side with more room (past them, out).
TRAPPED_M = 2.5                  # (was 3.0, and anywhere within CORNER_M of the corner: 2026-11-26 "he
TRAPPED_CORNER_M = 1.5           #  needs to stop doing roll attacks randomly at the wall" - a real trap only)
TRAPPED_MIX = {"roll": 0.5, "kick": 0.5}
# ...per opponent (user 2026-11-26, "Yes, all three"): player_7cb19a backstabbed 30% of these kicks.
# The kick share drops with their missed-kick punish rate (brain.kick_punish_rate): 0.5 at 0,
# down to TRAPPED_KICK_MIN at TRAPPED_PUNISH_ZERO (kicks ~23% of picks vs player_7cb19a, ~43% vs
# most, so the roll is never a sure thing).
TRAPPED_KICK_MIN = 0.15
TRAPPED_PUNISH_ZERO = 0.4
TRAPPED_GAP_MS = (300, 900)

# Wall/corner situations (situation(); not used for decisions yet)
NEAR_WALL_M = 1.2                # this close to a wall = on the wall
CLOSE_QUARTERS_M = 3.0
OPEN, WALL, CORNER = "open", "wall", "corner"
NEUTRAL, THEY_CORNERED, WE_CORNERED, CLOSE_QUARTERS = "neutral", "they're cornered", "we're cornered", "close quarters"


class WallMind:
    """Wall/corner tactics. A mixin: Brain inherits it, so self is the Brain."""

    def zone(self, c) -> str:
        """Where a character stands: CORNER (within CORNER_M of an arena corner), WALL (within
        NEAR_WALL_M of a wall) or OPEN. OPEN without a map."""
        walls = self._walls(c)
        if walls is None:
            return OPEN
        if min(math.hypot(c.loc_x - vx, c.loc_y - vy) for vx, vy in walls.polygon) <= CORNER_M:
            return CORNER
        return WALL if walls.wall_distance(c.loc_x, c.loc_y) <= NEAR_WALL_M else OPEN

    def situation(self, p, e) -> str:
        theirs, ours = self.zone(e), self.zone(p)
        if theirs == OPEN and ours == OPEN:
            return NEUTRAL
        if theirs != OPEN and ours != OPEN:
            return CLOSE_QUARTERS if G.distance(p, e) <= CLOSE_QUARTERS_M else NEUTRAL
        return THEY_CORNERED if theirs != OPEN else WE_CORNERED

    def _far_corner_heading(self, p, e) -> float:
        """Directly away from them, toward the arena corner furthest from them (user 2026-11-24).
        No map, or we're already in that corner: straight away / the most open floor."""
        walls = self._walls(p)
        if walls is None:
            return G.heading_to(p, e) + math.pi
        cx, cy = max(walls.polygon, key=lambda v: math.hypot(v[0] - e.loc_x, v[1] - e.loc_y))
        if math.hypot(cx - p.loc_x, cy - p.loc_y) < 1.0:
            return self._open_heading(p, e)
        return math.atan2(cx - p.loc_x, cy - p.loc_y)

    def _walls(self, p):
        """The arena map, if we're in that arena (hosts can summon us anywhere)."""
        m = self.arena
        return m if m is not None and m.here(p) else None

    def _corner_camping(self, p, e, dist: float) -> bool:
        """Standing still in an arena corner, and we have poison knives to throw."""
        it, walls = self.items, self._walls(p)
        if it is None or it.knife_at is None or walls is None or e.hp <= 1 or dist > 15.0:
            return False
        blocking = self._shield_mostly_up()
        if self.now < self._knife_next or self.waking_up() or getattr(it, "active", False) or self.poisoned:
            return False                # (from close too: the knives back off first)
        if not self._in_corner(p, e):
            return False
        if self._enemy_closing_speed(p, e) > KNIFE_APPROACH_MPS:
            return False                # coming at us: no knives (user 2026-11-26)
        if getattr(self, "items_locked", False):
            return False                # invading with Humanity selected: no item changes (user 2026-11-28)
        if self._bow_user(e):
            return False                # a bow / crossbow user (in hand within a minute): no knives (user 2026-11-28)
        cornered = self._corner_since is not None and self.now - self._corner_since >= KNIFE_CORNER_MS
        return cornered or blocking

    def _corner_dist(self, p, e):
        """Their distance to the nearest arena corner (None without a map)."""
        walls = self._walls(p)
        if walls is None:
            return None
        return min(math.hypot(e.loc_x - vx, e.loc_y - vy) for vx, vy in walls.polygon)

    def _nearest_corner(self, p, c):
        """(corner (x, y), distance) of the arena corner nearest c; None without a map."""
        walls = self._walls(p)
        if walls is None:
            return None
        v = min(walls.polygon, key=lambda q: math.hypot(c.loc_x - q[0], c.loc_y - q[1]))
        return v, math.hypot(c.loc_x - v[0], c.loc_y - v[1])

    def _trapped(self, p, e, dist: float) -> bool:
        """We're in a corner and they're close, no deeper in it than us (between us and the open)."""
        nc = self._nearest_corner(p, p)
        if nc is None or nc[1] > TRAPPED_CORNER_M or dist > TRAPPED_M:
            return False
        v, dp = nc
        return math.hypot(e.loc_x - v[0], e.loc_y - v[1]) >= dp - 0.1

    def _trapped_mix(self, p, e, dist: float):
        """Trapped in a corner: rolling attack (out past them) or kick, mixed up."""
        if not (self._trapped(p, e, dist) and e.hp > 1 and not self.waking_up() and self._dn is None
                and p.stamina >= ATTACK_STAMINA and self.now >= self._trap_next
                and e.sub >= Sub.LOCK_IN and not p.in_backstab):
            return None
        weights = dict(TRAPPED_MIX)
        r = self.kick_punish_rate()
        weights["kick"] = max(TRAPPED_KICK_MIN, TRAPPED_MIX["kick"] * (1.0 - r / TRAPPED_PUNISH_ZERO))
        side = self._roll_room_side(p, e)
        if p.stamina < ATTACK_STAMINA + ROLL_STAMINA or self.slowed or side is None:
            weights.pop("roll")                    # (no room to roll out: kick)
        r, acc = self.rng.random() * sum(weights.values()), 0.0
        for move, w in weights.items():
            acc += w
            if r <= acc:
                break
        if move == "roll":
            self._roll_side_pref = side            # the flank with room (out of the corner past them)
        self._turtle_force, self._turtle_why = move, "we're trapped in the corner"
        self._trap_next = self.now + self.rng.uniform(*TRAPPED_GAP_MS)
        return Atk.TURTLE

    def _in_corner(self, p, e) -> bool:
        """THEY're cornered: in a corner, and deeper in it than we are (see CORNER_DEPTH_M)."""
        nc = self._nearest_corner(p, e)
        if nc is None or nc[1] > CORNER_M:
            return False
        v, de = nc
        return math.hypot(p.loc_x - v[0], p.loc_y - v[1]) >= de + CORNER_DEPTH_M

    def _corner_mix(self, p, e, dist: float):
        """Corner camper within reach: wall backstab / kick / max-range jump (never a plain R1)."""
        camping = self._enemy_static_ms() >= CORNER_STILL_MS or self._shield_mostly_up()
        # User 2026-11-25: "Once the opponent is poisoned, bot king should stop throwing knives and go
        # for max range jumping attacks". Poisoned and still in the corner (5 s there, or camping /
        # blocking): only jumps, from wherever we are (after the knives that's ~13.5 m: the jump
        # routine walks in to max range), shield up or not - the one exception to "jumps only at
        # a raised shield".
        cornered = self._corner_since is not None and self.now - self._corner_since >= KNIFE_CORNER_MS
        if (self.poisoned and (cornered or camping) and self._in_corner(p, e) and dist <= KNIFE_LOCK_RANGE_M
                and e.hp > 1 and e.sub == Sub.NEUTRAL and not self.waking_up() and p.stamina >= ATTACK_STAMINA
                and self.now >= self._corner_next and self._dn is None):
            return Atk.CORNER_JUMP
        if not (camping and self._in_corner(p, e) and dist <= 6.0 and e.hp > 1 and e.sub == Sub.NEUTRAL
                and not self.waking_up() and p.stamina >= ATTACK_STAMINA and self.now >= self._corner_next
                and self._dn is None):
            return None
        it = self.items
        if (it is not None and it.knife_at is not None and not self.poisoned and self.now >= self._knife_next
                and self._shield_mostly_up()):
            return None                 # a blocker: poison knives first (user), the mix-up after
        weights = dict(CORNER_MIX_POISONED if self.poisoned else CORNER_MIX)
        if not self._jump_ok(e):
            weights.pop("jump")                              # jumps only at a raised shield (up now)
        if self._wedge_spot(p, e) is None or self.now < self._wall_next or not self._back_to_wall(p, e):
            weights.pop("wall")
        r, acc = self.rng.random() * sum(weights.values()), 0.0
        for move, w in weights.items():
            acc += w
            if r <= acc:
                break
        if move == "wall":
            return Atk.WALL_BS
        if move == "jump":
            return Atk.CORNER_JUMP
        self._turtle_force = "kick"
        return Atk.TURTLE

    def _corner_jump(self, p, e, t, pad):
        """Poisoned, still blocking in the corner: jumping attacks started from max range (the tip
        lands), backing off to that range between them, until they come out of the corner."""
        dist, c = G.distance(p, e), self._cj
        if t == 0.0:
            c.clear(); c.update(jump_t=None, next=self.now)
            self._say(f"corner camper ({dist:.1f} m, {'poisoned' if self.poisoned else 'shield up'}): max-range jumping attack")
        if (not self._in_corner(p, e) or t > CORNER_JUMP_MAX_MS or e.hp <= 1
                or (c["jump_t"] is None and not self._jump_ok(e) and not self.poisoned)):
            if not self._in_corner(p, e):
                self._say("they're out of the corner: done jumping")
            return self._finish("atk", Atk.CORNER_JUMP)
        if c["jump_t"] is not None:
            if self._aimed_flick(p, e, self.now - c["jump_t"], pad, R2):
                self._corner_next = self.now + self.rng.uniform(*CORNER_JUMP_GAP_MS)
                return self._finish("atk", Atk.CORNER_JUMP)     # one jump; the mix-up picks next
            return
        if p.locked_on and t < 40:
            pad.buttons |= R3                       # unlocked: the jump aims freely
            return
        jm = self._jump_max()
        if dist > jm:
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw))
        elif dist < jm - JUMP_BAND_M and self._jump_room(p, e):
            # back off to max range toward open floor (straight back can be into the wall)
            self._set_stick(pad, self.steer.stick_for_heading(self._open_heading(p, e), self.cam_yaw))
        elif self.now >= c["next"] and p.stamina >= ATTACK_STAMINA and p.animation_type == 0:
            c["jump_t"] = self.now                  # at max range: stick centred now, flick + R2
            self._say(f"jumping attack from {dist:.2f} m (max range {jm:.1f} m)")
            self._jump_started(e, dist)
            self._aimed_flick(p, e, 0.0, pad, R2)   # (t=0 starts the flick this tick)

    # ----- max-range jumping attacks: the range, learned
    def _jump_max(self) -> float:
        return max(JUMP_FLOOR_M, min(JUMP_CAP_M, self.hits.table.get("jumpmax", JUMP_MAX_M)))

    def _jump_room(self, p, e) -> bool:
        """Floor behind him to back off to max range (a wall there: jump from where he is)."""
        walls = self._walls(p)
        return walls is None or walls.free_run(p.loc_x, p.loc_y, self._open_heading(p, e), 1.2) >= 0.6

    def _jump_started(self, e, dist: float) -> None:
        self._jump_watch = {"t": self.now, "d0": dist, "hp": e.hp, "x": e.loc_x, "y": e.loc_y,
                            "top": dist >= self._jump_max() - JUMP_BAND_M}

    def _jump_watch_tick(self, e) -> None:
        """Did the jumping attack land? Moves the learned max range (see JUMP_MAX_M)."""
        w = getattr(self, "_jump_watch", None)
        if w is None:
            return
        landed = e.hp < w["hp"] or e.animation_type in (83, 84, 129, 130) or e.sub == Sub.POISE_BROKEN
        if not landed and self.now - w["t"] < JUMP_LAND_MS:
            return
        self._jump_watch = None
        stood = math.hypot(e.loc_x - w["x"], e.loc_y - w["y"]) < JUMP_STOOD_M
        jm, new = self._jump_max(), None
        if landed:
            self._jump_misses = 0
            if w["top"]:
                new = min(JUMP_CAP_M, jm + JUMP_STEP_M)
        elif stood and w["top"]:
            self._jump_misses = getattr(self, "_jump_misses", 0) + 1
            if self._jump_misses >= 2:
                self._jump_misses, new = 0, max(JUMP_FLOOR_M, jm - 2 * JUMP_STEP_M)
        if new is not None and new != jm:
            self.hits.table["jumpmax"] = round(new, 2)
            self.hits._dirty_since = self.hits._dirty_since or __import__("time").monotonic()
        self._say(f"jumping attack from {w['d0']:.2f} m: {'landed' if landed else 'missed' + ('' if stood else ' (they moved)')}"
                  + (f" - max range now {new:.1f} m" if new is not None and new != jm else ""))

    def _wall_gap(self, p, e) -> float:
        return self.rng.uniform(*(WALL_BS_GAP_BACK_MS if self._back_to_wall(p, e) else WALL_BS_GAP_MS))

    def _back_to_wall(self, p, e) -> bool:
        walls = self._walls(p)
        return walls is not None and not walls.behind_reachable(e, WALL_BACK_M)

    def _wall_bs_ok(self, p, e, dist: float) -> bool:
        # only with their back actually against the wall (user 2026-11-26: "never try to wallbs unless
        # the opponent's back is actually against the wall") - a wall off their side isn't enough
        return (dist <= WALL_BS_M and e.hp > 1 and self.now >= self._wall_next and not self.waking_up()
                and e.sub == Sub.NEUTRAL and p.stamina >= ROLL_STAMINA + ATTACK_STAMINA
                and self._back_to_wall(p, e) and self._wedge_spot(p, e) is not None)

    @staticmethod
    def _nearest_wall_point(walls, x: float, y: float) -> tuple[float, float]:
        best, bp = math.inf, (x, y)
        n = len(walls.polygon)
        for i in range(n):
            (x1, y1), (x2, y2) = walls.polygon[i], walls.polygon[(i + 1) % n]
            dx, dy = x2 - x1, y2 - y1
            L = dx * dx + dy * dy
            u = 0.0 if L == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L))
            qx, qy = x1 + u * dx, y1 + u * dy
            d = math.hypot(x - qx, y - qy)
            if d < best:
                best, bp = d, (qx, qy)
        return bp

    def _wedge_spot(self, p, e):
        """Shoulder to shoulder with them on the side with a wall right there: ((x, y), side),
        side +1 = at F+90, -1 = at F-90 (F = their facing). None if neither side has a wall."""
        walls = self._walls(p)
        if walls is None:
            return None
        f = G.facing_heading(e)
        best = None
        back = not walls.behind_reachable(e, WALL_BACK_M)      # their back's to the wall
        for side in (1.0, -1.0):
            h = f + side * math.pi / 2
            x, y = e.loc_x + WALL_SHOULDER_M * math.sin(h), e.loc_y + WALL_SHOULDER_M * math.cos(h)
            if not walls.contains(x, y):
                continue
            wd = walls.wall_distance(x, y)
            if wd > (WALL_BACK_M if back else WALL_SIDE_M):
                continue
            key = (round(wd, 1), math.hypot(x - p.loc_x, y - p.loc_y))
            if best is None or key < best[0]:
                best = (key, (x, y), side)
        return None if best is None else (best[1], best[2])

    def _wall_bs(self, p, e, t, pad):
        """Wedge in shoulder to shoulder on the wall side facing the way they don't (F+180),
        nudge toward their back, and the moment a shoulder's behind theirs, flick to F-+50 + R1."""
        dist, walls, w = G.distance(p, e), self._walls(p), self._wb
        # never locked on (user 2026-11-26: "He should not be attempting wall backstabs locked on" - locked
        # on he can't face away to wedge in, so he stood facing them and ate their R1s): unlock at once,
        # and again whenever the lock comes back
        if p.locked_on and (t % 400.0) < 40.0:
            pad.buttons |= R3
        if t == 0.0:
            w.clear()
            spot = self._wedge_spot(p, e) if self._back_to_wall(p, e) else None
            if spot is None:
                self._wall_next = self.now + self._wall_gap(p, e)
                return self._finish("atk", Atk.WALL_BS)
            w.update(side=spot[1], phase="go", wait_t=None, fire_t=None, fire_h=0.0)
            self._say(f"wall at their {'left' if spot[1] < 0 else 'right'} ({dist:.1f} m): "
                      "going shoulder to shoulder")
        f = G.facing_heading(e)
        h = f + w["side"] * math.pi / 2
        sx, sy = e.loc_x + WALL_SHOULDER_M * math.sin(h), e.loc_y + WALL_SHOULDER_M * math.cos(h)
        done = (walls is None or t > WALL_BS_MAX_MS or dist > WALL_BS_M + 1.0
                or (e.sub != Sub.NEUTRAL and w["fire_t"] is None))
        if done:
            self._wall_next = self.now + self._wall_gap(p, e)
            return self._finish("atk", Atk.WALL_BS)
        if w["phase"] == "go":
            to_spot = math.hypot(sx - p.loc_x, sy - p.loc_y)
            tx, ty = sx, sy
            th_p = math.atan2(p.loc_x - e.loc_x, p.loc_y - e.loc_y)
            th_s = math.atan2(sx - e.loc_x, sy - e.loc_y)
            d_th = (th_s - th_p + math.pi) % (2 * math.pi) - math.pi
            if abs(d_th) > math.radians(35):               # they're in the way: round them first
                th = th_p + math.copysign(min(abs(d_th), math.radians(40)), d_th)
                tx, ty = e.loc_x + WALL_CIRCLE_M * math.sin(th), e.loc_y + WALL_CIRCLE_M * math.cos(th)
                if not walls.contains(tx, ty):
                    tx, ty = sx, sy
            self._set_stick(pad, self.steer.stick_for_heading(math.atan2(tx - p.loc_x, ty - p.loc_y), self.cam_yaw))
            if to_spot > 1.5 and p.stamina >= ROLL_STAMINA:
                self._sprint(pad)
            if to_spot < WALL_ARRIVE_M or (walls.wall_distance(p.loc_x, p.loc_y) < WALL_BACK_M
                                           and abs(self._bearing_off(p, e) * w["side"] - 90) < 25 and dist < 1.0):
                w["phase"], w["wait_t"] = "wait", self.now
                self._say(f"shoulder to shoulder against the wall ({dist:.2f} m): facing away, waiting to slip behind")
            return
        if w["phase"] == "wait":
            off = self._bearing_off(p, e)
            slipped = off * w["side"] >= 90 + WALL_SLIP_DEG
            centred_for = (self.now - self._stick_centred_since) if self._stick_centred_prev else 0.0
            if slipped:
                # their 190 vs 180: a shoulder's behind theirs - look at their back, then kick
                # toward 3 ft in front of their face
                w["phase"], w["look_t"], w["fire_t"] = "look", self.now, self.now
                self._wall_fails = 0
                self._say(f"slipped a shoulder behind them ({abs(off):.0f} deg round): "
                          "look at their back, then kick 3 ft in front of their face")
            elif self.now - w["wait_t"] > WALL_WAIT_MAX_MS or abs(off) < 60:
                self._wall_next = self.now + self._wall_gap(p, e)
                self._wall_fails += 1
                if self._wall_fails >= WALL_FAILS_MAX and self._back_to_wall(p, e):
                    self._wall_fails = 0
                    self._wall_pull_until = self.now + WALL_PULL_MS
                    self._wall_next = self._wall_pull_until + self._wall_gap(p, e)
                    self._say(f"couldn't slip behind them {WALL_FAILS_MAX} times running: backing off to the "
                              "middle to pull them off the wall")
                else:
                    self._say("couldn't slip behind them: not this time")
                return self._finish("atk", Atk.WALL_BS)
            else:
                # tap along the wall toward their back (= F+180: the way we face), then centre
                if (self.now - w["wait_t"]) % (WALL_NUDGE_MS + WALL_NUDGE_GAP_MS) < WALL_NUDGE_MS and not slipped:
                    # (15 deg into the wall: stay wedged against it while sliding toward their back)
                    self._set_stick(pad, self.steer.stick_for_heading(
                        f + math.pi - w["side"] * math.radians(15), self.cam_yaw))
                return
        fx, fy = G.facing_vector(e)
        if w["phase"] == "look":
            # turn to face their back (unlocked: the stick turns us)
            if p.locked_on and self.now - w["look_t"] < 40:
                pad.buttons |= R3
            bx, by = e.loc_x - fx * WALL_BACK_POINT_M, e.loc_y - fy * WALL_BACK_POINT_M
            hb = math.atan2(bx - p.loc_x, by - p.loc_y)
            off_back = math.degrees(abs((G.facing_heading(p) - hb + math.pi) % (2 * math.pi) - math.pi))
            if off_back <= WALL_LOOK_TOL_DEG or self.now - w["look_t"] >= WALL_LOOK_MAX_MS:
                w["phase"], w["centre_t"] = "centre", self.now      # stick centred: next push is a flick
            else:
                self._set_stick(pad, self.steer.stick_for_heading(hb, self.cam_yaw))
                return
        if w["phase"] == "centre":
            if self.now - w["centre_t"] < KICK_NEUTRAL_MS:
                return                                  # (pad.reset left the stick centred)
            w["phase"], w["fire_t"] = "fire", self.now
            w["fire_x"], w["fire_y"] = e.loc_x + fx * WALL_FACE_AIM_M, e.loc_y + fy * WALL_FACE_AIM_M
        # fire: flick toward 3 ft in front of their face with R1 on the same tick (a kick if the
        # backstab isn't there)
        tf = self.now - w["fire_t"]
        fh = math.atan2(w["fire_x"] - p.loc_x, w["fire_y"] - p.loc_y)
        self._set_stick(pad, self.steer.stick_for_heading(fh, self.cam_yaw))
        if tf < WALL_R1_MS:
            pad.buttons |= R1
        if tf > 350:
            self._wall_next = self.now + self._wall_gap(p, e)
            self._finish("atk", Atk.WALL_BS)

    def _knives(self, p, e, t, pad):
        """Corner camper: lock on, back off, switch to the poison knives, throw (locked on) until
        they start coming at us (KNIFE_APPROACH_MPS), then switch back to the soapstone."""
        it, dist, k = self.items, G.distance(p, e), self._kn
        if t == 0.0:
            k.clear()
            k.update(phase="back", spot=(e.loc_x, e.loc_y), throws=0, next=0.0, tap_until=-1.0,
                     thrown_t=None, anim=False, empty=0, lock_t=None, lock_tries=0, appr_t=None)
            self._say(f"they're camping a corner ({dist:.1f} m): locking on, backing off for poison knives")
        n = max(1, it.n_items)
        # The switch to the knives is its own action (user 2026-11-26: "He should be able to switch items
        # at the same time he performs any other input ... he stops to scroll through his items when he
        # does throwing knives"): ask for them here and carry on - the tick's item overlay presses the
        # d-pad on top of the lock-on, the back-off and everything else (escape.drive_items).
        if k["phase"] in ("back", "select", "throw") and it.cycles % n != it.knife_at % n:
            it.want_item = it.knife_at
        if k["phase"] in ("back", "select", "throw"):
            closing = self._enemy_closing_speed(p, e)
            if closing > KNIFE_APPROACH_MPS:
                k["appr_t"] = k["appr_t"] or self.now
            else:
                k["appr_t"] = None
            coming = k["appr_t"] is not None and self.now - k["appr_t"] >= KNIFE_APPROACH_MS
            why = ("they've got a bow / crossbow out" if self._holds_bow(e)
                   else "they're poisoned" if self.poisoned
                   else f"they're coming at us ({closing:.1f} m/s, {dist:.1f} m)" if coming
                   else "too long" if t > KNIFE_MAX_MS
                   else "out of throws" if k["throws"] >= KNIFE_MAX else None)
            if why:
                self._say(f"knives: {why}: switching back to the soapstone")
                k["phase"] = "restore"
        if k["phase"] == "back":
            # lock on first, then back up facing them (user 2026-11-25: "he should lock on before
            # he backs up to throw them")
            lock = self._knife_lock(k, p, pad)
            if lock == "fail":
                k["phase"] = "restore"
                return
            if lock == "wait":
                k["back_t0"] = None
                return
            if k.get("back_t0") is None:
                k["back_t0"], k["far"] = self.now, (p.loc_x, p.loc_y, self.now)
            if math.hypot(p.loc_x - k["far"][0], p.loc_y - k["far"][1]) > KNIFE_STALL_GAIN_M:
                k["far"] = (p.loc_x, p.loc_y, self.now)   # we're still moving (not stuck on a wall)
            walls = self._walls(p)
            at_far = walls is not None and math.hypot(*[a - b for a, b in zip(
                max(walls.polygon, key=lambda v: math.hypot(v[0] - e.loc_x, v[1] - e.loc_y)),
                (p.loc_x, p.loc_y))]) < 1.0
            stalled = at_far or self.now - k["far"][2] > KNIFE_STALL_MS
            want = self._knife_range(e)
            if dist < want and not stalled and self.now - k["back_t0"] < KNIFE_BACK_MAX_MS:
                # out of their reach: away from them, toward the corner furthest from them
                self._set_stick(pad, self.steer.stick_for_heading(self._far_corner_heading(p, e), self.cam_yaw))
                return
            self._say(f"knives: {dist:.1f} m away ({'out of their reach' if dist >= want else 'as far as the walls let us'})")
            k["rb_stuck"] = dist < want                 # (at a wall already: no re-back-off before the first)
            k["phase"] = "select"
        if (k["phase"] in ("select", "throw") and dist > KNIFE_DRIFT_M
                and not self.now < k["tap_until"]):
            # drifted toward the end of the lock range: step back in before (re-)locking or
            # throwing - a lock past 15 m can't be had
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw))
            k["next"] = max(k["next"], self.now + 200)
            if k["phase"] == "throw":
                return
        if k["phase"] == "select":
            if self.now < it.wait_until or it.cycles % n != it.knife_at % n:
                return                              # (in place, locked on: the overlay's last press)
            k["phase"], k["next"] = "throw", max(k["next"], self.now + KNIFE_FIRST_MS)
            self._say("knives: poison knives selected")
        if k["phase"] == "throw":
            if not p.locked_on:
                k["tap_until"] = -1.0               # never throw unlocked (a tap in progress stops)
                if self._knife_lock(k, p, pad) == "fail":
                    k["phase"] = "restore"
                    return
                k["next"] = max(k["next"], self.now + 100)   # let the camera settle first
                return
            k["lock_t"], k["lock_tries"] = None, 0
            if self.now < k["tap_until"]:
                pad.buttons |= SQUARE
                return
            if k["thrown_t"] is not None:
                if p.animation_type != 0:
                    k["anim"] = True
                if self.now - k["thrown_t"] > 900:
                    if not k["anim"]:
                        k["empty"] += 1
                        if k["empty"] >= 2:
                            self._say("knives: no throw animation twice (out of knives?)")
                            self._knife_next = self.now + KNIFE_EMPTY_BACKOFF_MS
                            k["phase"] = "restore"
                            return
                    k["thrown_t"] = None
            want = self._knife_range(e)
            if k["thrown_t"] is None and not self.now < k["tap_until"] and not k.get("rb_stuck") and (
                    dist < KNIFE_REBACK_M or (k.get("reback") and dist < want)):
                # they came at us between throws: back off again (locked on) before the next one -
                # unless we can't (no movement for KNIFE_STALL_MS: against a wall), then throw
                if not k.get("reback"):
                    k["reback"], k["rb_far"] = True, (p.loc_x, p.loc_y, self.now)
                    self._say(f"knives: they closed to {dist:.1f} m: backing off again")
                if math.hypot(p.loc_x - k["rb_far"][0], p.loc_y - k["rb_far"][1]) > KNIFE_STALL_GAIN_M:
                    k["rb_far"] = (p.loc_x, p.loc_y, self.now)
                if self.now - k["rb_far"][2] <= KNIFE_STALL_MS:
                    self._set_stick(pad, self.steer.stick_for_heading(self._far_corner_heading(p, e), self.cam_yaw))
                    k["next"] = max(k["next"], self.now + KNIFE_FIRST_MS)
                    return
                k["rb_stuck"] = True                # can't back off: throw from here (until the next throw)
            k["reback"] = False
            if self.now >= k["next"] and p.animation_type == 0 and k["thrown_t"] is None:
                k["tap_until"], k["next"] = self.now + KNIFE_TAP_MS, self.now + KNIFE_GAP_MS
                k["throws"] += 1
                k["rb_stuck"] = False
                self._say(f"knives: throw {k['throws']} ({dist:.1f} m)")
                k["thrown_t"], k["anim"] = self.now, False
                pad.buttons |= SQUARE
            return
        if k["phase"] == "restore":
            # back to the soapstone, on its own: the routine ends here and he's free to act while the
            # item overlay does the presses
            it.want_item = 0
            self._knife_next = max(self._knife_next, self.now + KNIFE_COOLDOWN_MS)
            return self._finish("atk", Atk.KNIVES)

    def _drive_items(self, p, pad) -> None:
        """The item overlay: called at the end of every tick, on top of whatever else is pressed."""
        it = self.items
        if it is not None and p is not None and getattr(it, "want_item", None) is not None:
            it.drive_items(self.now, pad, p.animation_type == 0 and p.sub != Sub.POISE_BROKEN, KNIFE_CYCLE_GAP_MS)

    def _knife_range(self, e) -> float:
        """Throw from here: just out of their reach (user 2026-11-26: backing up further was easy to exploit)."""
        return max(KNIFE_THROW_M, KNIFE_MIN_M, self._spacing_reach(e) + KNIFE_REACH_MARGIN_M)

    def _knife_lock(self, k, p, pad) -> str:
        """Get locked on for the knives: hold R3, check the game's lock flag, press again if it
        didn't take. "locked", "wait" (pressing / settling) or "fail" (gave up)."""
        if p.locked_on:
            if k["lock_t"] is not None and self.now - k["lock_t"] < 100:
                return "wait"                       # let the camera settle on them
            k["lock_t"], k["lock_tries"] = None, 0
            return "locked"
        if k["lock_t"] is None or self.now - k["lock_t"] >= KNIFE_LOCK_RETRY_MS:
            if k["lock_tries"] >= KNIFE_LOCK_TRIES:
                self._say("knives: can't lock on to them: switching back to the soapstone")
                return "fail"
            k["lock_t"], k["lock_tries"] = self.now, k["lock_tries"] + 1
            self._say("knives: locking on")
        if self.now - k["lock_t"] < KNIFE_LOCK_HOLD_MS:
            pad.buttons |= R3                       # lock on: the knife flies at them
        return "wait"
