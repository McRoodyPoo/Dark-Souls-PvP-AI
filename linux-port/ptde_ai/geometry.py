"""Spatial helpers (port of HelperUtil.c), with the bugs fixed.

Conventions (derived from metal-crow's backstab code, which is map-independent):
  * rotation_deg = (raw_rotation + pi) in degrees, 0..360, as ReadPlayer stores it.
  * A character with raw rotation r faces the world direction (-sin r, -cos r).
  * heading(dx, dy) = atan2(dx, dy), so a character's facing heading is r + pi.

legacy_* functions reproduce the original math exactly. They exist only to build
neural-net inputs, because the training data was recorded with those formulas.
Control code uses the corrected versions.
"""
from __future__ import annotations

import math

BACKSTAB_DEGREE_RANGE = 60.0   # attacker's facing must be within +-60 deg of the target's
BACKSTAB_RANGE = 1.5           # max distance for a backstab to trigger
REAL_BEHIND_RANGE = 0.1        # how far behind the target's plane counts as "behind"
# Stricter window for actually pressing R1 to backstab. Live 2026-11-22, all plain R1s:
# 1.3 m / 40 deg; 0.5-0.7 m behind but 33-52 deg off their back axis with facing ~43 deg;
# and 1.16 m dead behind during their windup. Position angle matters, not just facing.
# From the user's 18 landed backstabs vs player_928069 (2026-11-23): distance median 0.87 m
# (max 1.18), 20 deg off their back (max 52), facing difference 22 deg (max 56). The old
# 1.0 m / 25 / 25 window passed up chances a human takes.
BS_ATTEMPT_RANGE = 1.3     # user 2026-11-24: a bit more for players bent over (was 1.15; user's landed max 1.18)
BS_ATTEMPT_DEGREES = 50.0        # our facing vs theirs (user's landed max 56)
# Just past the shoulder is enough (user 2026-11-26: "Sprint just a cunt hair past the opponent's
# shoulder, then do a kick input towards the opponent's hip. You don't have to be completely behind the
# opponent's back"). Recordings, 4629 clean kick inputs within 1.3 m by where he stood: 0-45 deg off
# their back 56-66% backstabs, 45-90 deg (their side, behind the shoulder line) 20-38%, past 90 deg 0-3%
# - and he had only ever tried inside 50. At their side, facing square at their centre 13-19%; turned
# 30-60 deg toward their back (the hip) 48-56%. So the window runs to BS_ATTEMPT_POS_DEGREES, and beyond
# BS_SIDE_POS_DEGREES the facing rule is the side's (the kick is aimed at the hip, brain._aimed_flick).
BS_ATTEMPT_POS_DEGREES = 85.0    # where we stand, measured from their back (was 50: the user's landed max 52)
BS_SIDE_POS_DEGREES = 45.0       # further round than this is "at their side"
BS_SIDE_FACING_DEGREES = 150.0   # ...where our facing vs theirs may be this far off (we face in at their hip)
# The shape (user's sketch, 2026-11-26: "look at the wall bs tech. There's a reason you have to play with
# the angles by wiggling for it in the wall, and it's a similar idea with the shoulder"): stand anywhere
# behind their shoulder line - even far out to the side - and point the kick into the small zone behind
# their back. Recordings, backstab rate by where he stood (their frame, they weren't turning): in front
# of the line 0%; 0-0.3 m behind it and 0.75-1.05 m out to the side 46-60%; straight behind (within
# 0.3 m of their spine) 70-95%; but close beside them - 0.45-0.6 m out, less than 0.45 m behind - 14-40%.
BS_ZONE_SPINE_M = 0.4            # this close to their spine line: the zone behind their back itself
BS_ZONE_WING_M = 0.7             # ...or this far out to the side (just past the shoulder)
BS_ZONE_DEEP_M = 0.45            # ...or at least this far behind their shoulder line; in between: no
BS_ZONE_AIM_BACK_M = 0.3         # (first reading of the sketch: aim this far behind their centre - not used now)
# The "dead angle" backstab itself (user 2026-11-26, with the video the sketch came from): "The bot needs
# to be looking at his opponents back while standing in the green zone, but only after he has looked
# directly past his opponent before turning to backstab." Video: about parallel with their shoulder,
# starting faced opposite to them, turn 120 deg toward them (right side; 240 = the same turn on the left)
# and press - standing or in motion; it stretches the window from a 0-120 deg cone to ~170 deg, and their
# moving at all takes the angle away. So from the side the kick needs him faced past them first
# (BS_SIDE_LOOK_PAST_DEGREES of opposite their facing) and the flick is that 120 deg turn.
# PARKED (user 2026-11-26, "Yes, drop it"): live the shoulder kick landed 1 of 28, and while he tried it
# he made one attempt from behind in 22 minutes (0.18 backstabs a minute against 1.2 before). With
# SHOULDER_KICK off the window is the old one - within BS_BEHIND_POS_DEGREES of their back, faced the way
# they face - and he gets fully behind before kicking. Everything BS_SIDE_* / BS_ZONE_* below is kept for
# when it's tried again against a standing target.
SHOULDER_KICK = False
BS_BEHIND_POS_DEGREES = 50.0
BS_SIDE_LOOK_PAST_DEGREES = 40.0
BS_SIDE_TURN_DEGREES = 120.0
# (the input is a kick: a miss just kicks them, so the window can be as wide as a human's)


def distance(a, b) -> float:
    # Original took fabsf() of each coordinate first, which is wrong whenever the
    # two characters straddle an axis at 0.
    return math.hypot(a.loc_x - b.loc_x, a.loc_y - b.loc_y)


def facing_vector(c) -> tuple[float, float]:
    r = c.rotation_raw
    return -math.sin(r), -math.cos(r)


def facing_heading(c) -> float:
    return math.atan2(*facing_vector(c))


def heading_to(a, b) -> float:
    """World heading from a toward b."""
    return math.atan2(b.loc_x - a.loc_x, b.loc_y - a.loc_y)


def angle_diff_deg(a: float, b: float) -> float:
    """Smallest absolute difference between two angles in degrees."""
    d = (a - b) % 360.0
    return min(d, 360.0 - d)


def can_backstab_now(attacker, target, dist: float | None = None) -> bool:
    """Tight check used before pressing R1 for a backstab."""
    if dist is None:
        dist = distance(attacker, target)
    fx, fy = facing_vector(target)
    relx, rely = attacker.loc_x - target.loc_x, attacker.loc_y - target.loc_y
    behind = -(relx * fx + rely * fy)
    side = relx * fy - rely * fx
    pos = math.degrees(math.atan2(abs(side), behind))
    facing = angle_diff_deg(target.rotation_deg, attacker.rotation_deg)
    if not SHOULDER_KICK:
        return (behind > REAL_BEHIND_RANGE and dist <= BS_ATTEMPT_RANGE and pos <= BS_BEHIND_POS_DEGREES
                and facing <= BS_ATTEMPT_DEGREES)
    in_shape = abs(side) <= BS_ZONE_SPINE_M or abs(side) >= BS_ZONE_WING_M or behind >= BS_ZONE_DEEP_M
    if not (behind > REAL_BEHIND_RANGE and dist <= BS_ATTEMPT_RANGE and pos <= BS_ATTEMPT_POS_DEGREES and in_shape):
        return False
    if pos <= BS_SIDE_POS_DEGREES:
        return facing <= BS_ATTEMPT_DEGREES              # behind them: faced the way they face
    return facing >= 180.0 - BS_SIDE_LOOK_PAST_DEGREES   # at their shoulder: faced past them, then the turn


def backstab_state(attacker, target, dist: float | None = None) -> int:
    """0 = not behind target, 1 = behind target, 2 = in position to backstab.

    Same rule as BackstabDetection_CounterClockwise, but measured along the target's
    true facing instead of snapping it to the nearest of four axes.
    """
    if dist is None:
        dist = distance(attacker, target)
    fx, fy = facing_vector(target)
    # Distance of the attacker in front of the target (negative = behind).
    ahead = (attacker.loc_x - target.loc_x) * fx + (attacker.loc_y - target.loc_y) * fy
    if ahead >= -REAL_BEHIND_RANGE:
        return 0
    if (angle_diff_deg(target.rotation_deg, attacker.rotation_deg) <= BACKSTAB_DEGREE_RANGE
            and dist <= BACKSTAB_RANGE):
        return 2
    return 1


# --- legacy formulas, for neural-net features only ---------------------------

def legacy_distance(a, b) -> float:
    return math.hypot(abs(abs(a.loc_x) - abs(b.loc_x)), abs(abs(a.loc_y) - abs(b.loc_y)))


def legacy_angle_delta_from_front(player, enemy) -> float:
    dx = abs(abs(player.loc_x) - abs(enemy.loc_x))
    dy = abs(abs(player.loc_y) - abs(enemy.loc_y))
    r = player.rotation_deg
    try:
        if 45 < r < 135 or 225 < r < 315:
            return math.atan(dy / dx)
        return math.atan(dx / dy)
    except ZeroDivisionError:
        return math.pi / 2


def legacy_rotation_difference(player, enemy) -> float:
    return abs(player.rotation_deg - enemy.rotation_deg)
