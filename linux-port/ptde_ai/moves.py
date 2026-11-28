"""Move ids and costs shared by brain.py and walls.py (kept apart so neither imports the other's
module half-loaded). brain.py re-exports all of these, so `from ptde_ai.brain import Atk` still works."""
from __future__ import annotations

from enum import IntEnum


class Def(IntEnum):
    NONE = 0
    STANDARD_ROLL = 1
    BACKSTEP = 2
    OMNISTEP_BACKWARDS = 3
    COUNTER_STRAFE_LEFT = 4
    COUNTER_STRAFE_RIGHT = 5
    L1_ATTACK = 6
    REVERSE_ROLL_BS = 7
    TOGGLE_ESCAPE = 8
    PERFECT_BLOCK = 9
    PARRY = 10
    HOLD_BLOCK = 11  # hold L1 through their swing (no stamina for a roll)
    TURN_TO_FACE = 12  # unlock and turn to face them (incoming pivot backstab)
    SIDESTEP = 13      # run across their line of fire (projectiles, flame streams)
    FLEE_ROLLS = 14    # fire tempest: roll-spam straight away from them, toward open floor


class Atk(IntEnum):
    NONE = 0
    MOVE_UP = 1
    GHOST_HIT = 2
    DEAD_ANGLE = 3
    BACKSTAB = 4
    TWO_HAND = 5
    SWITCH_WEAPON = 6
    HEAL = 7
    PIVOT_BS = 8
    SPACE = 9        # neutral game: hold just outside their reach, strafing unpredictably
    PUNISH = 10      # one R1 facing them, into a whiff or a stuck animation
    KICK = 11        # stick flick toward them + R1: point-blank answer (user: kicks are safe)
    RACE = 12        # neutral: run a tight circle round them to their back, like the user
    POKE = 13        # plain R1 from their front/side during a race (user: 56% connected)
    WAIT_MIDDLE = 14  # they're outside the arena walls: wait in the middle, facing them
    LINE_UP = 15      # at their back but facing wrong: unlocked turn into them, then the kick
    FOOTSIE = 16      # neutral: locked on, step in to threaten / back out to bait (user)
    RUN_BS = 17       # they move forward: locked-on sprint at them + kick (run backstab, user)
    JUMP = 18         # jumping attack: stick at them + R2 (vs turtles, user 2026-11-24)
    ROLL_GHOST = 19   # roll past their shield, rolling attack with a ghost turn (vs turtles)
    TURTLE = 20       # they're turtling: close in and mix kicks / jumping attacks / roll ghosts
    CHARGE = 21       # they camp / cast / buff at range: block+sprint straight at them (user)
    OKI = 22          # they're down (our backstab, kickstun): stand at their back for the wake-up
    KEEP_OUT = 23     # fire surge going: stay out of its range
    KNIVES = 24       # corner camper: back off, throw poison knives until they leave the corner
    WALL_BS = 25      # their back to the wall: sprint into the wall beside them, flick + R1 (user)
    CORNER_JUMP = 26  # poisoned and still blocking in a corner: max-range jumping attacks (user)
    EVADE = 27        # homing sorcery up (HCSM / Pursuers): max distance, strafing, rolls (user)
    JOG_CHASE = 28    # they jog around: sprint after the spot behind them, kick when it opens (user)
    STRAFE_BS = 29    # can't outspace their hit but poise holds: lock on, strafe round to their back (user)
    OPENER = 30       # a backstab setup copied from opponents (opp_patterns.py), picked by the learner
    BAIT = 31         # out of their reach, guard up, patient: sprint for their back when they commit (user)
    ARCHER = 32       # bow / crossbow held 5 s: chase them down, R1 when no backstab's there (user)
    BLOCKED = 33      # no way round to their back (narrow stairs): max-range jumps / ghost rolls (user)


class Priority(IntEnum):
    NEUTRAL = 0      # no override
    DELAY = 1        # enemy winding up: don't commit to an attack
    DODGE = 2        # must dodge now (defense id set)
    ATTACK = 3       # must attack now (attack id set)


                                 # kick inputs facing 53-61 deg off came out as club R1s; 2026-11-24
                                 # at 35 it passed up 9 lined-up chances facing 35-50 off)
# Stick centred this long before a kick / jump flick. The game runs at 30 fps: a flick only
# counts if a game frame saw the stick centred, then the next saw it pushed with the button.
# Live 2026-11-24: 3 of 6 jump attempts after an 8 ms centre came out as a plain R2 heavy
# (anim 115), both after >= 67 ms were real jumps (113). User: "Never press R2 unless it's a
# jump attack". Two full frames for jumps.
# Kicks need less (live test 2026-11-25, tools/kick_centring_test.py: 0 ms -> 0/2 kicks, 20 ms ->
# 1/2, 35 ms -> 4/4, 50 ms -> 4/4): one frame plus a little margin. Every ms here is a ms late
# to their back (user: "most of his misses come from kicking toward my back too late").
KICK_NEUTRAL_MS = 40

# stamina (measured 2026-11-23 on this character: roll ~30, attack ~34, max 192; blocking
# halves regen). User: "remember: stamina".
ROLL_STAMINA = 30
ATTACK_STAMINA = 34
