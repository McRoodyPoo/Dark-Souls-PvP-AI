"""The bot's decision making: port of AIDecisions.c, MindRoutines.c, AIMethods.c,
SubRoutines.c and the main loop body from Source.c.

Flow per tick (same as metal-crow's MainLogicLoop):
  1. instinct(): hard-coded reactions (dodge an incoming hit, take a backstab, ...)
  2. defense mind: backstab-prediction net + backstab-escape rules
  3. dodge(): start or continue a dodge "subroutine" (multi-tick input sequence)
  4. attack mind: approach / attack-now net
  5. attack(): start or continue an attack subroutine
  6. retire subroutines marked as exiting

Behavior changes from the C, each fixing a bug:
  * Single-threaded and deterministic (C raced two threads on AttackChoice).
  * Steering is camera-relative (no Cheat Engine camera lock).
  * Subroutine history stores (kind, id); the C stored dodge and attack ids in one
    array where e.g. StandardRoll == MoveUp == 1, so "I just rolled" fired after moving.
  * Omnistep exits after its stick window instead of before it ("kind of not working").
  * Dead angle records itself as DEAD_ANGLE, not GHOST_HIT.
  * Pivot backstab has an exit (the C version never ended).
"""
from __future__ import annotations

import json
import copy
import math
import random
import time
from pathlib import Path
from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from . import geometry as G
from . import tables as T
from .character import Character, Sub, current_attack
from .gamepad import (CIRCLE, CROSS, DDOWN, DLEFT, L1, L2, MIDDLE, R1, R2, R3, SQUARE, TRIANGLE,
                      XLEFT, XRIGHT, YBOTTOM)
from .history import History, is_weapon_shield, poise_damage_for_attack, poise_damage_known
from .threat import ThreatFeatures
from .hitmemory import HitMemory
from .steer import Steering
from . import kicktune as KT
from .moves import ATTACK_STAMINA, KICK_NEUTRAL_MS, ROLL_STAMINA, Atk, Def, Priority  # noqa: F401
from .homing import HomingMind  # noqa: E402  (HCSM / Pursuers evasion lives in homing.py)
from .outcomes import OutcomeLearner, SEED_PATH as OUTCOME_SEED_PATH
from . import opp_patterns as OP
from .walls import (WallMind,  # noqa: F401  (wall/corner tactics live in walls.py)
    WALL_BS_M, WALL_BACK_M, WALL_PULL_M, WALL_SHOULDER_M, WALL_SIDE_M, WALL_ARRIVE_M,
    WALL_CIRCLE_M, WALL_SLIP_DEG, WALL_TURN_DEG, WALL_NUDGE_MS, WALL_NUDGE_GAP_MS,
    WALL_WAIT_MAX_MS, WALL_R1_MS, WALL_BS_MAX_MS, WALL_BS_GAP_MS, CORNER_M,
    CORNER_STILL_MS, KNIFE_RANGE_M, KNIFE_LOCK_RANGE_M, KNIFE_DRIFT_M, KNIFE_LEFT_M, KNIFE_CORNER_MS, KNIFE_GAP_MS,
    POISONED_MS, JUMP_MAX_M, JUMP_BAND_M, CORNER_JUMP_GAP_MS, CORNER_JUMP_MAX_MS,
    CORNER_MIX, CORNER_MIX_POISONED, KNIFE_LOCK_HOLD_MS, KNIFE_LOCK_RETRY_MS, KNIFE_LOCK_TRIES,
    KNIFE_TAP_MS, KNIFE_MAX, KNIFE_MAX_MS, KNIFE_COOLDOWN_MS, KNIFE_EMPTY_BACKOFF_MS)


ROLL_DEFS = {Def.STANDARD_ROLL, Def.BACKSTEP, Def.OMNISTEP_BACKWARDS, Def.REVERSE_ROLL_BS}

# everything that presses R1 (blocked for a moment after getting up)
R1_ATTACK_TYPES = {Atk.JUMP, Atk.ROLL_GHOST, Atk.TURTLE,
                   Atk.PUNISH, Atk.GHOST_HIT, Atk.KICK, Atk.BACKSTAB, Atk.DEAD_ANGLE, Atk.POKE,
                   Atk.RUN_BS, Atk.WALL_BS, Atk.CORNER_JUMP}


INACTIVE, ACTIVE, EXITING = 0, 1, 2
FISTS = 900000
EQUIP_COOLDOWN_MS = 2000
TOGGLE_RACE_MS = 4000            # after a toggle escape, a race this soon stays one-handed
# User 2026-11-25: "He should be SPRINTING for a backstab every time he performs a toggle escape".
# Every toggle escape (the left-hand switch out of a stun) starts a sprint round them for the
# backstab (PIVOT_BS, sprinting from any distance) for TOGGLE_SPRINT_MS or until he's in place.
# An escaped stun isn't a wake-up: the no-R1-on-wake-up rule would block the kick for 1.5 s.
TOGGLE_SPRINT_MS = 2500
TOGGLE_SPRINT_MIN_M = 0.5        # sprint to any waypoint further than this
PIVOT_SIDE_M = 1.3        # how wide to go round the enemy
PIVOT_BEHIND_M = 0.8      # the spot behind them we aim for
PIVOT_SPRINT_MIN_M = 1.0  # while they swing, sprint round them from this far (2.2 otherwise)
# Long windups (user 2026-11-25): "For weapons and spells with long windups, bot king should race
# for a backstab during the startup. If he is to be hit, he should block and roll (pressing B
# during a sprint results in a jump unless you hold block and you never ever want to jump)".
# Before: inside their reach a winding-up swing got DELAY (back off / edge in) and a roll at 0.55 s
# out; nothing went for the back. Now: a swing or cast with LONG_WINDUP_S+ to go, from within
# LONG_WINDUP_RACE_M, gets a sprint round them for the backstab (PIVOT_BS) for the whole windup.
# The roll still comes when the hit is due - but only if we're still in their front arc
# (WINDUP_FRONT_DEG); beside / behind them, their swing misses and we keep going.
LONG_WINDUP_S = 0.8              # hit at least this far off when it starts (table median 0.75 s)
LONG_WINDUP_RACE_M = 5.0
# Rolls only when a backstab is impossible (user 2026-11-26: "Don't roll if you are close enough to
# race for a backstab. He rolls at the smallest thing. Only ever roll if a backstab is impossible.
# Always go for the backstab unless it's impossible."). Supersedes the per-opponent "tanking hasn't
# been turning into backstabs: dodging instead" and the long-windup "about to be hit: roll". An
# incoming hit within RACE_BS_M -> race round them (PIVOT_BS) for the backstab instead of rolling,
# unless _bs_impossible (see there).
RACE_BS_M = 5.0
# Outspace by default (user 2026-11-26, after a curved sword took 19.8k for 2.8k in 4.7 min - half of
# it while pivoting round their swings: "he keeps looking for a backstab angle instead of managing
# his spacing. As a general rule, he should outspace everything unless he's racing for a backstab.
# He should use his opponent's attack patterns to predict safe opportunities to run/pivot bs").
# Supersedes "only ever roll if a backstab is impossible" (racing through every swing).
#  * Incoming hit (no tank): back out of their reach if he can make it before it lands
#    (OUTSPACE_MPS backing off, OUTSPACE_REACT_S to react, room behind), else roll.
#  * Safe windows, learned per opponent: does an attack of theirs get followed by another within
#    FOLLOW_MS of ending ("follow:<name>:<anim>", kept across nights)? Pivot for the backstab in its
#    recovery only if that rate is under FOLLOW_SAFE. Does walking at us lead into an attack within
#    ADVANCE_MS ("advance:<name>")? Run backstab only if that's under FOLLOW_SAFE.
OUTSPACE_MPS = 2.2
OUTSPACE_REACT_S = 0.12
OUTSPACE_MARGIN_M = 0.4
FOLLOW_MS = 900
FOLLOW_KEEP = 0.75
FOLLOW_PRIOR = 0.5
FOLLOW_SAFE = 0.35
# Incoming-hit responses and their priors for the outcome learner: the old hand-written order, so with
# nothing learned yet he plays by this order (outspace > strafe backstab > perfect block > roll > pivot).
# ("pblock": the perfect block below - above the roll, so a hit he can't back out of or poise through
# gets blocked rather than rolled, until the learner finds it going badly against that attack.)
HIT_PRIORS = {"outspace": 0.30, "strafe": 0.20, "pblock": 0.15, "roll": 0.10, "pivot": -0.05}
# Strafe backstab (user 2026-11-26: "Outspace by default. If you can't outspace, but you have the
# poise, go for a strafe backstab (lock on and circle to their back)"). Replaces the unlocked
# sprint-round pivot for a hit we take on poise: locked on, circle at STRAFE_BS_R toward the nearer way
# round to their back; the backstab instinct kicks when it's lined up.
STRAFE_BS_R = 1.0
STRAFE_BS_MAX_MS = 2500
STRAFE_BS_QUIT_M = 4.0       # further from them than this: no strafe backstab (the routine quits)
# Counter strafe backstab (user 2026-11-26: "if someone is trying to circle/strafe backstab bot king,
# bot king should back up one step and go for his own circle/strafe backstab. It's literally the best
# defense against obvious circle/strafe backstab attempts, whereas kicks are more for defending against
# pivot bs and run bs"). Recordings to 2026-11-26: orbited within 2.5 m he was backstabbed 14% of the
# time, 27% when he answered by turning to face them (34% vs the user).
CIRCLE_M = 2.5                   # they're orbiting us this close...
CIRCLE_MIN_RADPS = 1.2           # ...this fast round us (~70 deg/s)...
CIRCLE_MAX_MPS = 4.5             # ...at a walk / strafe / jog, not a sprint (that's a pivot / run backstab)
CIRCLE_HOLD_MS = 200             # ...for this long
COUNTER_STEP_MS = 280            # one step straight back first
COUNTER_ROOM_M = 0.9             # needs this much floor behind us
COUNTER_COOLDOWN_MS = 1500
# (user 2026-11-27: "he should use strafe backstab defense as well as pivot backstab and use them both in
# situations he and his opponents have found success in. Pivot: unlocked movement. Strafe: locked-on
# movement" - counter = step back + the locked-on strafe backstab, pivot = the unlocked sprint round)
CIRCLE_PRIORS = {"counter": 0.20, "pivot": 0.15, "turn": 0.0}
COPY_WINDOW_MS = 1500            # how they moved over this long before their backstab on him...
COPY_FACING_FRAC = 0.6           # ...facing him this much of it = a strafe (locked on), else a pivot
COPY_MIN_TICKS = 20
# Neutral (they're idle, nothing else fired): footsies vs openers copied from opponents (opp_patterns.py).
NEUTRAL_PRIORS = {"run_bs": 0.16, "race": 0.12, "footsie": 0.10, **OP.priors()}
NEUTRAL_PICK_MS = 2000           # one learner pick (and one scored example) per this long in neutral
# Kick aim (user 2026-11-26: "he does not aim his kicks at all ... If his opponent is circling his left
# side when he decides to kick, he should aim the kick 90 degrees to the left"). Recordings: by the time
# a kick connected they were 15+ deg off his nose 40% of the time; backstabbed after 20% of kicks when
# they circled to his left, 15% right, 7% not circling.
KICK_AIM_S = 0.4                 # aim where their orbit puts them this far ahead...
KICK_AIM_MAX_RAD = math.pi / 2   # ...at most 90 deg round
BS_REPRESS_MS = 1000             # no second backstab press this soon (261 presses mid-kick: 0 backstabs)
ADVANCE_MS = 700
ADVANCE_MPS = 1.8
# Starting rates from the recordings (tools/seed_patterns.py; a separate file - the bot rewrites its hit
# memory as it plays): live learning starts from these instead of FOLLOW_PRIOR.
PATTERN_SEED_PATH = Path(__file__).resolve().parent.parent / "models" / "pattern_seed.json"
PATTERN_MIN_N = 5
WINDUP_FRONT_DEG = 105.0
CAST_WINDUP_S = 0.8              # casts without a projectile release time
# Rolling out of a sprint: B is already held, so let go of it for a frame (a fresh tap) with
# block held from then until the roll is out - B alone mid-sprint is a jump.
SPRINT_B_MS = 200                # B held this long = sprinting
SPRINT_AFTER_MS = 300            # ...and this soon after letting go still counts (momentum)
SPRINT_ROLL_GAP_MS = 50          # B up this long (> 1 game frame) before the roll press
SPRINT_ROLL_MAX_MS = 900         # block held until the roll / backstep is out (or this long)
# User 2026-11-25 (again): "If you try to roll while sprinting, it will cause bot king to jump. If you
# ever need to dodge while sprinting, hold block first." The dodge rolls already did; other B taps
# (fire-storm flee rolls, rolling ghost strikes, ...) didn't. So at the pad output: a fresh B press
# while sprinting, without block already held, becomes block (B up) for a frame, then the B tap with
# block held, then block a little longer.
# Stored sprint (user 2026-11-25): "Forward + Sprint always results in sprint, and if you continue to
# hold sprint after releasing the left stick, it will store the sprint" ... "Storing a sprint does
# not make it come out instantly. You still have to block when initiating the forward movement in
# sprint." So: in the moving routines a moment of centred stick keeps B held (stored) instead of
# letting go and pressing again; and every sprint start - B down with the stick pushed, or the stick
# pushed again with a stored sprint - holds block for RACE_BLOCK_MS. Never B into a kick or attack
# (STORE_ROUTINES only; nothing stored with R1/R2/X/square going out).
STORE_ROUTINES = {Atk.RACE, Atk.PIVOT_BS, Atk.EVADE, Atk.CHARGE, Atk.JOG_CHASE}
# Ready stance (user 2026-11-25: "His problem is he's missing opportunities to backstab" / "the best
# defense against backstabs is often you getting to the backstab first"). Replay of that day: 1212
# backstab windows (median 134 ms), only 287 kicks started inside one; 548 pressed too late - the
# press came 42 ms after a window opened with the stick moving (centring for the flick) and 101 ms
# locked on (unlock + centring), then ~90 ms to the kick. So when the predictor says a window is
# about to open and we're already right behind them, get ready instead of kicking early (an early
# kick wasted 151 kicks for 62 more windows): stick centred, unlocked. The kick itself still only
# goes into a window that's open now - with the stick already centred it goes out at once.
READY_ROUTINES = {Atk.RACE, Atk.PIVOT_BS, Atk.LINE_UP, Atk.FOOTSIE, Atk.JOG_CHASE}
READY_MAX_M = 1.5

STORE_MAX_MS = 1500
TAP_BLOCK_FIRST_MS = 40
TAP_PRESS_MS = 70
TAP_BLOCK_AFTER_MS = 200
BS_CANCEL_RANGE = 3.0   # 2x backstab range: close enough that a backstab is a real threat

# AIMethods.h timings (ms)
R3_TRIGGER = 50
CAMERA_ROTATE_AFTER_LOCKON = 180
GAME_REGISTER_ACTION = 170
REVERSE_ROLL_TOTAL_S = (R3_TRIGGER + CAMERA_ROTATE_AFTER_LOCKON + GAME_REGISTER_ACTION + 50) / 1000


@dataclass
class Config:
    learn_explore: float = 0.1         # outcome learner: try a random allowed response this often
    learn_seed: bool = True            # ...starting from the recordings' scores (models/outcome_seed.json)
    perfect_block: bool = True         # the perfect block is one of the answers to an incoming hit (PB_*);
                                       # off: only their kick and a hit with no stamina to roll get blocked
    player_weapon_range: float = 2.5   # original hardcoded values
    enemy_weapon_range: float = 6.0
    prefer_two_hand: bool = True       # metal-crow's build: two-hand when out of range
    # metal-crow's build kept a weapon in the second left slot. With nothing to swap to
    # (e.g. fists in both hands) this re-fires every 500 ms forever, so it's off by default.
    switch_off_fists: bool = False
    cardinal_rolls: bool = False       # original only rolled along one stick axis
    use_attack_net: bool = True
    use_defense_net: bool = True
    # Poise through hits that can't stagger us and punish with a (pivot) backstab instead
    # of rolling. The original rolled from everything.
    poise_tank: bool = True
    tank_margin: float = 5.0           # our poise must beat their poise damage by this much
    tank_min_hp_frac: float = 0.4      # below this share of max HP, roll anyway
    tank_range: float = 3.5            # pivot only when this close; farther away, just walk in
    # Tank only from where a pivot can reach their back (user 2026-11-25: "tanking claymore hits,
    # longsword hits ... standing there eating it like a doofus. If he's going to eat an attack, use
    # it to go for a backstab as long as it's not stunning him. Otherwise dodge."). Live: 84 tank
    # decisions, 0 backstabs, 70 never even an attempt - nearly all from in front of them.
    tank_min_off_front: float = 70.0   # at a shoulder or further round
    tank_max_dist: float = 2.0
    tank_max_dmg_frac: float = 0.08    # don't tank attacks known to cost more than this share of max HP (0.15 let it eat 287s)
    roll_past: bool = True             # roll past their side toward their back, not away
    default_enemy_reach: float = 3.0   # until we've been hit and learned their weapon's reach
    spacing_margin: float = 0.8        # hold this far outside their reach in neutral
    # Havel + Great Club build (user, 2026-11-23): no R1s at all - only backstabs (kick input),
    # and a ghost strike instead of an R1 out of a roll. False = the earlier pokes/punish style.
    backstab_only: bool = True
    # early kick from predicted geometry (2026-11-25): built, but off until it's checked live
    early_kick: bool = False
    # Go for backstabs by sprinting in from outside their reach, never by strafing / walking up to them
    # (user 2026-11-26: "he should be sprinting for them" ... "he should be allowed to backstab as soon
    # as one is available, but he shouldn't be casually strafing up to him"). Any backstab that's there
    # is still taken; what's off is the close-range strafe / pivot / footsie walk-in that sets one up.
    # (off again 2026-11-26, user: "yes up close too" - see relentless)
    bs_sprint_only: bool = False
    # Neutral roll openers (opp_patterns.OPENERS: roll at them / past their side while they stand there),
    # off 2026-11-27 (user: "stop rolling at nothing lmao")
    roll_openers: bool = False
    # On their back, always (user 2026-11-26: "the backstab is the most important thing in this game.
    # Everything bot king does must serve his hunger for backstabs" ... "he's literally just being slow
    # to go to the opponent's back. He should be on your ass like an ass addict"). Live before it, 13
    # rounds vs the user: 31% of the time in footsies, 3% running in, 4 backstab attempts. With it, in
    # neutral he sprints round to their back (RACE) from any distance up to RELENTLESS_M - no footsies,
    # no waiting for them to stand still, no walking up - and goes round them (PIVOT_BS) while they
    # recover or swing at air. Footsies only where there's no way to their back.
    relentless: bool = True
    # The neutral game (user 2026-11-27): "He still isn't managing his spacing very well. He should be
    # out of range, patient, with his guard up, baiting me into walking forward so that he can sprint in
    # and sink a backstab while I'm pressing R1 and moving forward ... R1 is a form of forward movement
    # because it sends you forward a bit". 20 min before it: 68% of the fight within 2 m of them, 54 of
    # his 60 hits taken there. With this on, neutral is BAIT (see BAIT_*): relentless racing only takes
    # over where there's no room to back off.
    bait: bool = True
    # ...and at a sprint (user 2026-11-26: "he needs to be SPRINTING. He may even need to pivot backstab
    # with an initial block for boost"). Live on the first relentless build: 19% of the fight in the
    # locked-on strafe, B never held - walking round a 3-swing chain, 301 a hit, "tanks turning into
    # backstabs: 10%". With this every trip round to their back is unlocked, block for RACE_BLOCK_MS as
    # he sets off (the boost) and B held: the strafe backstab's circle, the race and the pivot alike.
    sprint_round: bool = True


@dataclass
class Instinct:
    priority: Priority = Priority.NEUTRAL
    defense: Def = Def.NONE
    attack: Atk = Atk.NONE


BACKSTAB_ANIM = 225              # animation type of a backstab (ours or theirs)

# Reach per attack (user 2026-11-24: "no idea what to do against some weapons ... stands there
# and gets hit by spears, magic"). Recordings: lunging attacks started 2.5-5.3 m out (R2_2H up
# to 6.9 m), past the flat 3 m guess for an unknown weapon; Fire Surge hit 15 times from ~4 m
# and was never dodged; nothing handled projectiles at all.
LUNGE_ANIM = {41, 53, 59, 60, 88, 89, 90, 103, 113, 114, 115, 116}   # rolling/jumping/backstep/R2
LUNGE_REACH_M = 5.0
LONG_WEAPON_BONUS_M = 1.0        # spears, halberds, scythes (weapon class 1000-1249)
PROJECTILE_ANIM = {65, 66, 67, 69, 70, 143, 144, 147, 148, 157, 158, 173, 174}  # bows, sorceries,
                                 # lightning spears, fireballs: windups and casts
FLAME_ANIM = {161, 162}                                             # fire whip (surge: SURGE_ANIMS)
FLAME_REACH_M = 6.0
SPELL_REACH = {145: 4.0, 146: 4.0, 155: 5.0, 156: 5.0, 163: 5.0, 164: 5.0, 167: 2.5, 168: 2.5}
PROJECTILE_MIN_M = 4.0           # closer than this the normal roll logic handles it
PROJECTILE_MAX_M = 30.0
AIM_CONE_DEG = 35.0              # they're aiming at us
SIDESTEP_MS = 900
# Projectile timing (live 2026-11-24 vs a sorcerer: the sidestep started at the cast and ended
# just as the spell was released ~1 s later; it tracked us and hit, 37 hits / 8.7k damage).
# Hit time = cast start + release + distance / speed; roll so the i-frames cover it. The
# sorcery release is learned from hits ("proj_release:<family>" in hit memory).
PROJ_FAMILY = {157: "sorcery", 158: "sorcery", 173: "fireball", 174: "fireball",
               143: "miracle", 144: "miracle", 147: "spear", 148: "spear",
               65: "bow", 66: "bow", 67: "bow", 69: "bow", 70: "bow"}
PROJ_RELEASE_S = {"sorcery": 1.0, "fireball": 0.9, "miracle": 0.8, "spear": 0.8, "bow": 0.5}
PROJ_SPEED_MPS = {"sorcery": 9.0, "fireball": 8.0, "miracle": 15.0, "spear": 20.0, "bow": 25.0}
PROJ_CAST_PHASE = {158, 174, 144, 148, 67, 70}   # first seen in the release phase: start was earlier
PROJ_ROLL_LEAD_S = 0.2           # start the roll this long before the hit
PROJ_WINDOW_S = 0.6              # ...and give up this long after it
REACH_CAP_M = 4.5                # a learned non-lunge reach never counts for more than this
LUNGE_REACH_CAP_M = 7.0          # (+ the long-weapon bonus): one misattributed hit can't make
                                 # the bot roll from across the arena
LINE_UP_M = 1.45                 # at their back within this... (1.3 until 2026-11-24)
LINE_UP_DEG = 55.0               # ...and this far off it: turn in and take the backstab
KICK_FACING_SIDE_MAX = 135.0     # ...at their shoulder he's faced past them (see G.BS_SIDE_*): the flick turns him in
# The kick's aim from their side: into the zone behind their back (G.BS_ZONE_AIM_BACK_M behind their
# centre), per the user's sketch of the shape (2026-11-26) - the same idea as wiggling for the angle in a
# wall backstab. (In between I had it turning a fixed 100 deg from his run line, reading "aim slightly more
# than 90 degrees when he runs past my shoulders" as the kick's turn; with the sketch that's where he
# stands - just past the shoulder line - and the kick points back into the zone.)
# ...but from their side only when he'll still be there as the kick starts (user 2026-11-26: "He's
# missing a lot" - live 2 backstabs in 15 attempts, nearly all from 47-74 deg off their back while they
# turned). Recordings, kicks from 45-90 deg off their back: they weren't turning 46% backstabs, turning
# 60 deg/s or more 4-16%; where he'd be 0.15 s on (angle + its rate): inside 45 deg 33-46%, past 60 deg
# 13% and less. From behind (0-45 deg) their turning doesn't matter (55-70%). So the side kick goes only
# when that predicted angle is within SIDE_KICK_PRED_DEG, or they're not turning and he isn't losing
# ground; otherwise he keeps coming round.
SIDE_KICK_LEAD_S = 0.15
SIDE_KICK_PRED_DEG = 50.0
SIDE_KICK_STILL_DPS = 60.0
KICK_FACING_MAX = 45.0           # only kick-backstab when facing them this closely (2026-11-23:
JUMP_NEUTRAL_MS = 70
# Early kick (user 2026-11-25: "most of his misses come from kicking toward my back too late").
# Recordings: backstab windows last a median 160 ms, but the bot pressed ~80 ms after one opened
# (stick centring) and the kick starts ~90 ms after the press - so most kicks started after the
# window had closed. Now the kick also starts when the backstab geometry PREDICTED for the moment
# the kick will start is valid (both characters' motion and turning over the last ~100 ms), checked
# at half and full lead so a single noisy turn reading doesn't fire it, and only from close in.
# Offline on all Havel recordings: +8% kicks starting inside the window (564 -> 611) for 12% more
# kicks; the centring itself is the bigger lever (see KICK_NEUTRAL_MS).
KICK_START_MS = 90               # press -> the kick's first frame (measured live 2026-11-25)
PREDICT_NEAR_M = 1.6             # predict only from this close...
PREDICT_NEAR_DEG = 75.0          # ...and this far off their back at most (115 with G.SHOULDER_KICK on)
PAUSE_FORGET_MS = 500           # brain not ticked this long: forget who's down (it's stale)
MOTION_WINDOW_MS = 100           # velocities / turn rates from this much history
FLICK_GIVE_UP_MS = 1500          # still mid-animation this long: drop the jump, never a plain R2
# A backstab attempt is a kick input, never a plain R1 (user 2026-11-26: "when the fuck did I ever say
# it's okay to attempt a backstab with a regular R1? Backstab attempts need to be performed with a kick
# input"). Recordings (2026-11-26, 782 kick inputs): from a neutral stance 2 of 494 came out as a plain
# R1; out of his guard 27 of 219 did (L1 held within the last 100 ms: 15-19%, 150 ms or more: 0 of 150),
# with the stick not really centred beforehand 17 of 37, and out of a roll 6 of 21 (the other 15 did
# nothing). So the R1 of a kick only goes down when the input is clean: the stick actually centred for
# KICK_NEUTRAL_MS (as sent, not as planned - another routine's stick used to leak into the centring),
# L1 up for KICK_GUARD_DOWN_MS, and not in a guard / blockstun / roll animation. Until then he keeps
# the stick centred and the guard down; not clean within KICK_CLEAN_WAIT_MS: no R1 at all.
KICK_GUARD_DOWN_MS = 100
# No skids (user 2026-11-26: "he's turning the joystick too fast, resulting in the 'skid' animation ...
# the sudden change in direction causes him to skid which ruins the backstab"). The skid is animation
# aXX_0610: turning disabled, nothing cancels it for 667 ms. Recordings: 61 skids, 0 backstabs within a
# second of one; at a sprint a stick turn of 90 deg or more skidded 10-23% of the time, under 90 deg 2-4%,
# not sprinting ~1% - most (26) as the sprint round them snapped into the turn toward their back. So while
# he's at a sprint, and for SKID_FAST_MS after, the stick's direction as sent turns at most SKID_TURN_DPS:
# the turn-in is an arc, not a snap. The kick's flick (R1 / R2 down), a roll's direction and a standing
# start are left alone.
SKID_FAST_MS = 300
SKID_TURN_DPS = 420.0            # (the sprint round them needs ~340 deg/s)
SKID_FREE_DEG = 45.0             # a change this small goes through at once
SKID_RESET_MS = 180              # stick centred this long: he's stopped, any direction is fine
# ...and the kick's R1 waits for a sprint's B to have been down SPRINT_HOLD_MS: R1 let B go early and the
# short tap came out as a roll (17 rolls out of the sprint round them in an hour of recordings).
KICK_CLEAN_WAIT_MS = 300
KICK_CLEAR_M = 2.0               # right behind them within this: no sprint block (the kick's next)
KICK_WAIT_ANIMS = {121, 122, 123, 124, 125, 126, 83, 84, 129, 130} | set(T.DODGE_ANIM)
OKI_AFTER_BS_MS = 3000           # after our backstab ends: they're getting up
OKI_AFTER_KICK_MS = 1200         # kick connected: they're stunned
# User 2026-11-24: "if you manage to land a kick and the kick wasn't blocked, race for a
# backstab". Landed = it took HP off them while our kick animation played; not blocked = their
# shield wasn't up (a blocked kick does no HP damage). Recordings: 3 of ~150 kicks landed, ~20 HP.
KICK_ANIMS = {52, 112}
# User 2026-11-25: "Never roll from a kick unless it is to dodge an attack". Recordings: 209 of 1021
# kicks were followed by a roll within 2.5 s (median 0.97 s) - 84 with no dodge at all: the race
# after a kick pressed B (sprint) during the kick's recovery and the game turned it into a roll;
# a few more were escape rolls with nothing coming. During our own kick: no B unless a dodge from
# an attack (a swing / projectile / area cast coming) is running.
SHIELD_ANIMS = {75, 76, 77, 80, 81}
KICK_HIT_WINDOW_MS = 800
KICK_RACE_MS = 2500              # race for their back this long after a clean kick
# User 2026-11-24: "if the opponent's back is facing you, go for the backstab even if it means
# taking damage". Back to us = we're within BACK_TURNED_DEG of straight behind them, this close.
# Then: no dodging (the old check rolled from swings aimed the other way), go for their back.
# Only exception: a hit we know would kill us.
BACK_TURNED_DEG = 60.0
BACK_CHASE_M = 5.0
# Kick backstab as ONE motion (user 2026-11-24): kick (aimed at them: unlocked, kicks aim
# freely) > unlock > block + sprint together from the first instant (max speed ASAP) > let go of
# block > circle to their back > backstab. Every kick that isn't a backstab chains into it.
KICK_UNLOCK_MS = 30
# Turtles (user 2026-11-24: "did nothing in a corner while bot king wiggled around"): standing
# still with the shield up, facing us, this long: mix kicks (mostly) and jumping attacks, and
# rolling ghost strikes. Recordings: player_928069 sat 2-7 s shield up and the bot just circled.
TURTLE_MS = 1500
TURTLE_M = 4.5
TURTLE_SHIELD_FRAC = 0.5
TURTLE_MIX = (("kick", 0.65), ("jump", 0.25), ("roll", 0.10))
TURTLE_GAP_MS = (500, 1200)
TURTLE_REACH = {"kick": 1.1, "jump": 2.4, "roll": 2.8}
# Rolling attacks only with room to roll (user 2026-11-26: "he needs to stop doing roll attacks randomly
# at the wall"): the roll goes toward a flank (40 deg off them) with at least ROLL_ROOM_M of clear floor -
# the roomier one - and with neither, it's a kick instead. (The side used to be random.)
ROLL_ROOM_M = 3.5                # (was 2.5; user 2026-11-26, again: "STOP DOING ROLLING ATTACK TOWARDS THE WALL" -
                                 # the roll plus the attack's lunge ended on the wall; and the side was
                                 # picked before the routine ran, with a random side as the fallback)
ROLL_END_WALL_M = 1.0            # ...and where the roll ends must be this far off any wall
TURTLE_APPROACH_MS = 2000
# The "no-cast" loop (user 2026-11-24: "ahmine is just doing the no cast animation and bot king is
# just angling for a backstab. Ahmine is literally exploiting him"): animation type 132 (anim id
# 6399), 40% of that fight (310 of 782 s). Not an attack, so the bot raced for their back while
# they turned with it, round and round. In it within reach: hit them directly instead (the turtle
# mix: kicks mostly, jumping attacks, rolling ghost strikes), and stop racing.
NO_CAST_ANIMS = {132}
# Same fight, later: mostly they just stood (anim 0) and turned with us - races at 0.9 m that
# never gained on their back, then "they're behind us: turn", race again, for minutes. A race
# that gains nothing in RACE_NO_PROGRESS_MS: they turn with us. No races against them for
# RACE_FUTILE_MS; hit them with the turtle mix-up instead.
RACE_FUTILE_MS = 6000
# Their back to the wall (user 2026-11-24): "He needs to really try and press himself into the
# wall before clicking the stick towards his opponent's back and pressing R1 while the opponent
# has his back to the wall while sprinting." Sprint at the wall right beside their back, keep
# pushing into it until pressed flat against it, then - still sprinting - flick the stick at
# their back and R1.
# Tranquil Walk of Peace (user 2026-11-24): "never roll when affected by tranquil walk of
# peace. Instead, mix up r1 and kick if they're close enough". The special-effect list isn't
# readable on this build, so it's spotted by what it does: the opponent cast a miracle in the
# last MIRACLE_RECENT_MS and we crawl under a full stick (every fight recorded to date: full stick
# = 2+ m/s, stuck = 0; 4 of 625 long runs fell in the crawl band, none after a miracle).
MIRACLE_ANIMS = set(range(143, 157))
MIRACLE_RECENT_MS = 6000
SLOW_WARMUP_MS = 300             # getting going doesn't count
SLOW_WINDOW_MS = 600
SLOW_MIN_MPS, SLOW_MAX_MPS = 0.3, 1.3     # moving, but crawling (0 = stuck on something)
NORMAL_MPS = 2.0                 # this fast again: it's worn off
SLOWED_MS = 10000
SLOW_KICK_M = 1.3                # kick from this close, R1 within our weapon's reach
SLOW_MIX_GAP_MS = (250, 650)
SLOWED_NO_DEFS = {Def.STANDARD_ROLL, Def.BACKSTEP, Def.OMNISTEP_BACKWARDS, Def.REVERSE_ROLL_BS,
                  Def.TOGGLE_ESCAPE, Def.FLEE_ROLLS, Def.SIDESTEP}   # all press B
# Curved swords (user 2026-11-24: "He should be going for backstabs really hard against curved
# swords rather than rolling"). Scimitar 400, Falchion 401, Shotel 402, Jagged Ghost Blade 403,
# Painting Guardian Sword 405, Quelaag's Furysword 406, Gold Tracer 9010. Their swings do 10-30
# poise damage, but 403/405/406 (and some Falchion swings) aren't in the poise table, so the bot
# "didn't gamble" and rolled: 21 rolls from Furysword swings in the recordings. Unknown curved-sword
# swings count as CURVED_POISE_GUESS: tank them and pivot for the backstab. Neutral: race for it.
CURVED_SWORDS = {400, 401, 402, 403, 405, 406, 9010}
CURVED_POISE_GUESS = 25.0
# User 2026-11-24: "ahmine is just standing there ... in the corner, buff, and use pyros while bot
# king stands there and eats it". Two causes: the caster's MLGS was learned to reach 5.95 m (its
# projectile R2), so neutral spacing hovered at 6-7 m - pyromancy range; and nothing went in on a
# standing opponent at range. Spacing now assumes at most SPACING_REACH_CAP of melee reach (the
# dodge logic still uses the real reach), and a camping / casting / buffing opponent gets charged.
SPACING_REACH_CAP = 3.5
CHARGE_MIN_M, CHARGE_MAX_M = 2.0, 15.0
CHARGE_STATIC_MS = 1200
CHARGE_HANDOFF_M = 1.8           # close enough: the race / line-up / kick takes it from here
CHARGE_MAX_MS = 4000
# Big area casts (user 2026-11-24): fire tempest / fire storm (163/164) and Gravelord Sword Dance
# (the talisman into the ground, 155/156 - it hit the bot for 785 once). Close enough to
# backstab when they start one: take the backstab. Otherwise roll-spam directly away from them,
# toward the arena corner furthest from them, until clear.
FIRE_STORM_ANIMS = {163, 164, 155, 156}
CAST_ANIMS = set(range(141, 175)) - FIRE_STORM_ANIMS   # spells, pyromancies, buffs (not the AoEs)
FLEE_SAFE_M = 8.5
FLEE_ROLL_GAP_MS = 700
FLEE_TAP_MS = 90
FLEE_MAX_MS = 4000
# Fire surge (user 2026-11-24): keep out of its range; inside it, roll away.
SURGE_ANIMS = {135, 136, 137, 138, 139, 140}
SURGE_REACH_M = 5.5              # recordings: hit from up to 5.0 m (one cast started 6.15 m out)
SURGE_SAFE_M = 6.5
# Wake-up machine (user 2026-11-24: "he is here to cook you breakfast"): they're down - after our
# backstab, kickstunned or staggered - so stand at their back and kick-backstab the moment they're up.
OKI_SPOT_M = 0.75
OKI_ARRIVE_M = 0.35
OKI_MAX_MS = 4500
# "Kick their back the very frame they wake up" (user 2026-11-24): at the spot, facing them, stick
# centred and unlocked so the kick goes out with zero delay; and with a learned wake-up time
# ("wake_ms:bs" after our backstab, "wake_ms:stun" after a kickstun / stagger, in hit memory) press
# WAKE_LEAD_MS before it so the kick lands on their first vulnerable frame.
WAKE_LEAD_MS = 50
# Backstab immunity (user 2026-11-24: "He's not landing backstabs from all those kicks because
# the opponent is still waking up. Players can also decide not to press buttons or move the
# sticks, which extends their backstab immunity. He should always go for the backstab the very
# moment their backstab immunity from stun or backstab ends"). Recordings: after our backstab /
# a clean kick the opponent's animation data freezes (type, id, both timers) until they act
# again - 1.1 to 9 s after our backstab ends, depending on when they press something - and the
# bot had pressed R1 603 times into a frozen, still-immune opponent off a learned average.
# Now: down until the first change in those values (that tick: backstab), capped.
DOWN_MAX_MS = {"bs": 10000, "stun": 6000}
# Up is also when they MOVE (user 2026-11-28: "he was standing behind player_cd98d2 for seconds at a time
# while he was completely idle. He's misunderstanding something about idle"). Some players' animation
# data never updates on our side (player_cd98d2: type 0, id -1, timer 0.3 all fight, walking or lying),
# and for others it often stays frozen after they get up: he held the wake-up wait until they swung - 29
# waits past their immunity in two days (median 0.56 s, worst 5.8 s), 4 full 10 s timeouts. Recordings
# 11-26..28: in 232 wake-ups their pose changed after the immunity edge while their data hadn't; 96 then
# walked off, and 171 had turned 30+ deg - the victim animation disables turning (a00_9420 0-6067 ms),
# so they were standing. So from their immunity edge (a kickstun: DOWN_POSE_STUN_MS after it landed - never backstabbed before 1.4 s),
# turning DOWN_TURN_DEG or stepping DOWN_MOVE_M from the pose they had then counts as up too.
DOWN_POSE_STUN_MS = 1500
DOWN_TURN_DEG = 30.0
DOWN_MOVE_M = 0.4
# 2026-11-26, recordings (299 lined-up wake-up kicks, free to act): pressed within 100 ms of their data
# moving 10% were backstabs, 100-200 ms 37%, 200-300 ms 46%, later 68-74% - the first thing that moves is
# them starting to get up, or rolling out (a roll's first frames can't be backstabbed: 0 of 39 into a
# side roll). So: the kick waits WAKE_HOLD_MS after their data moves, and never goes into the start of
# a roll / backstep. (User 2026-11-26: "now do the wall fixes and wake-up kick timing".)
WAKE_HOLD_MS = 250
# Backstab immunity has two ends (user 2026-11-26: "Players sometimes delay ending their backstab
# immunity to throw off the kick bs timing"). Game files: the backstab victim (a00_9420) can roll from
# 4767 ms and gets SpEffect 39 (no throws, 0.7 s) at 4700 ms - so someone who gets up at once is still
# immune ~0.6 s after they move, and someone who stalls past it is open the moment they move.
# Recordings (807 wake-ups after our backstab, kicks from a good spot once their data had moved): 0 of
# 105 were backstabs before 5.4 s from our backstab's start, 3 of 32 at 5.4-5.6 s, 89% right after;
# when their data moved later than that, 76% within 0.2 s of it moving. 184 of the 807 got a kick while
# still immune (a fixed 250 ms after their data moved: too soon for one, too late for the other).
# So after our backstab: immune until their data moves AND until BS_IMMUNE_MS after our backstab
# started, whichever is later, and the R1 goes down on that tick. He tunes the edge himself, per
# opponent (hit memory "bsimm:<name>", "bsimm:*"): an R1 right on the edge that came out as a kick
# -> later, one that backstabbed -> a little earlier. (After a kickstun: WAKE_HOLD_MS, as before.)
BS_IMMUNE_MS = 5520
BS_IMMUNE_MIN_MS, BS_IMMUNE_MAX_MS = 5420, 5680
BS_IMMUNE_JUDGE_MS = 130         # an R1 this soon after the edge is a test of the edge
BS_IMMUNE_LATER_MS = 20
BS_IMMUNE_EARLIER_MS = 8
BS_IMMUNE_RESULT_MS = 500        # the backstab / kick animation shows within this of the R1
# Poise backstab on sight (user 2026-11-26: "he should be going for a backstab just from the sight of
# great combustion, not when he gets hurt from it. Same for anything else that he would poise bs"):
# the strafe backstab starts the moment their windup shows, not when the hit is about to land (it
# used to wait for the last 0.55 s of a combustion). Combustion wasn't in the poise table at all, so it
# was never tanked: recordings, 66 great combustions that hit him - 40 poise damage (he has 61), ~370-520 HP.
SEEN_POISE = {167: 40.0, 168: 40.0}        # their animation type -> poise damage, where the table has none
ON_SIGHT_ALWAYS = {167, 168,               # go for the back even when he could back out of it
                   46, 48, 49, 107, 108, 109, 110}   # ...and every R1, one- or two-handed (user below)
# User 2026-11-26: "He's just standing there and doing nothing while getting backstabbed. He should be
# perfect blocking every kick and poise bsing every r1". R1s his poise takes: the strafe backstab, on
# sight, every time (not the learner's pick, not backing out). Their kick: block it - L1 up just before
# it lands, down when it's over - never a roll, a pivot or a trade.
KICK_BLOCK_S = 0.50
# Perfect block (user 2026-11-26: "A perfect block is when you release the block input the very frame a
# hit packet is recieved, which allows the player to block a hit without being put into blockstun ...
# He can walk forward and press the block input while the opponent winds up, then release the block
# input the very second he receives the hit. He should waste no time going for a strafe/circle backstab
# after achieving the perfect block unless it's too far. Everything he ever blocks should be a perfect
# block" - and "You don't need to time it. If you can react to the animation start, you can react to a
# received hit packet"). Every block is this one routine: L1 down and walking at them from their windup;
# L1 up on the tick the hit shows in memory (our anim_id becomes PB_HIT_ANIM_ID / stamina drops - 17 of
# 17 blocked hits in the recordings showed both on the same tick); then the strafe backstab at once.
# Blockstun is our animation BLOCKSTUN_ANIMS starting within PB_AFTER_MS of the hit (it started 0-134 ms
# after, recordings); none by then: a clean one. Each result is logged with the running count.
PB_HIT_ANIM_ID = 20150
PB_STAMINA_DROP = 8          # stamina down this much in one tick behind the guard: a blocked hit
PB_AFTER_MS = 200
PB_STRAFE_M = 3.0            # the follow-up strafe backstab: not from further than this
PB_FOLLOW_MS = 500           # ...and started within this long of the hit
PB_SWING_OVER_S = 0.25       # no hit this long after their hurtbox began: it missed - guard down
PB_MAX_MS = 2500
PB_MIN_STAMINA = 60          # the learner's pick only with this much (2026-11-25: blocked at 31, lost 147 HP)
BLOCKSTUN_ANIMS = {83, 84, 129, 130}   # (129: the two-handed guard's - missing until 2026-11-26, see below)
# Letting go BEFORE the hit (user 2026-11-26: "he is not letting go of block early enough"). The first
# version let go on the tick the hit showed in memory and counted 109 of 118 "clean" - wrongly: the
# two-handed guard's blockstun is animation 129, not 83, and with it counted 157 of 173 blocks that
# afternoon were blockstun (16 clean). By the time the hit shows, the game has already seen L1 held.
# So L1 comes up PB_RELEASE_LEAD_S before the hit is due. When it's due is learned per opponent and
# attack - where on their swing's clock their hits have landed ("pbt:<name>:<anim>" in the hit memory,
# starting from PB_HIT_LEFT_S before the hurtbox, the afternoon's median) - and it varies by about
# +-66 ms from one swing to the next, against a window of a few frames (recordings: L1 up 59 and 67 ms
# before the hit, clean; 17 and 25 ms, blockstun; 101 ms, not blocked). No hit PB_REGUARD_MS after
# letting go: the guard goes back up and comes off when the hit lands, as before. Every block logs how
# long before the hit L1 came up, and the results are kept by that lead ("pbw:<ms>:<result>") to tune
# PB_RELEASE_LEAD_S from.
PB_RELEASE_LEAD_S = 0.055
PB_HIT_LEFT_S = 0.05
PB_HIT_LEARN = 0.3           # how fast the learned hit moment follows the latest hit
PB_MIN_HOLD_MS = 150         # the guard isn't up before this: no letting go earlier
PB_LATE_S = 0.08             # the moment to let go passed this long ago: hold on, let go on the hit
PB_REGUARD_MS = 110
# He tunes that timing himself (user 2026-11-26: "He should tune the pb timing himself. It will be
# different for every move and player because latency and every animation has its own timing"). Per
# opponent and attack ("pbo:<name>:<anim>"): a blockstun means he let go too late - next time that
# attack from that player gets PB_STEP_EARLIER_S earlier; a hit that got through after he let go means
# too early - PB_STEP_LATER_S later (the bigger step: a hit through costs far more than a blockstun); a
# clean one changes nothing. On top of where their hits land (pbt:, above). Live, first 119: let go
# 50-69 ms before the hit, clean 18 of 18; 30-39 ms, blockstun 17 of 17; 90+ ms, through 13 of 13.
PB_STEP_EARLIER_S = 0.012
PB_STEP_LATER_S = 0.025
PB_OFFSET_MIN_S, PB_OFFSET_MAX_S = -0.10, 0.15
# The block is an option select with the poise backstab (user 2026-11-26: "what I am aiming for is not a
# perfect block perfectly every single time, but I am option selecting for either a perfect block
# backstab or a poise backstab. So if the bot ends up letting go of block slightly too early, then you
# can still get the poise backstab which is a hell of a lot better than just getting hit"). Recordings
# (2208 blocked hits): the same move from the same player lands across ~200 ms of their swing and the
# clean window is ~40 ms, so the miss has to be the cheap one. When his poise holds the swing and
# there's a way to their back (PB_STRAFE_M, room behind them): he lets go PB_TANK_EARLY_S sooner, lets
# go even when the moment has passed (holding on was blockstun 101 of 120), never puts the guard back
# up, and starts round to their back the tick L1 comes up - clean block or poised hit, the backstab's
# the same. And the tuning leans early: a blockstun moves that attack PB_TANK_STEP_EARLIER_S earlier,
# a hit he poised through only PB_TANK_STEP_LATER_S later. Without the poise (or no way round): as above.
PB_TANK_EARLY_S = 0.025
PB_TANK_STEP_EARLIER_S = 0.025
PB_TANK_STEP_LATER_S = 0.006
PB_REL_BLOCK_MS = 130            # after letting go: a stamina drop this soon is the hit on the guard
PB_REL_MAX_MS = 900              # ...and nothing by then: their swing missed
PB_THROUGH_HP = 40               # an HP drop this big after letting go: their hit (not poison)
# A backstab beats a block (user 2026-11-26: "He should never attempt a perfect block if it means missing
# a backstab. Holding block does not allow you to backstab and should be released before attempting a
# backstab" and "He needs to turn those perfect blocks into backstabs"). No block starts while a backstab
# is on - he's behind them / lined up / kicking, or going round them and already within STRAFE_KEEP_DEG
# of their back and PB_BS_NEAR_M - and a block that's running ends the tick the backstab kick starts
# (recordings 16:52-17:10: 118 backstab ticks had L1 down; of 192 blocks, the strafe that followed was
# cut by the next block within 0.5 s in most of the 150 that made no backstab).
PB_BS_NEAR_M = 2.5
# Moonlight Greatsword R2 (user 2026-11-26: "He should know to reverse roll backstab the mlgs r2 bullet.
# Don't worry about the sword as much"). Its R2 (weapon 309: one-handed 89, two-handed 115) swings the
# blade and then sends a wave down their facing. Recordings, 45 of them: the blade lands 1.17-1.27 s in
# for 241; the wave lands 1.40-1.80 s in - 0.17-0.54 s after the blade's hurtbox starts - for 479-785,
# from 0.7 m out to 7.5 m, and they're stuck in the swing until 2.3-2.5 s. He hit 14 of them: every roll
# was timed for the blade (started 0.5 s before it), so its i-frames were over when the wave came, and
# the reverse roll carried him 5-6 m away - 13 reverse rolls, no backstab after any. Now: the blade
# isn't dodged at all; one roll, started as the blade's hurtbox begins (WAVE_ROLL_AT_S on the swing's
# clock, ~0.1 s before the roll's i-frames), so the i-frames sit on the wave; from WAVE_THROUGH_M or
# closer it goes through the wave past their side to their back, then the strafe backstab at once;
# further out, the roll is sideways off the wave's line. Only in the wave's path (their front
# WAVE_CONE_DEG, within WAVE_REACH_M): at their side or back there's nothing to roll from.
# Spears (user 2026-11-26: "He should be perfect blocking the spear while going for backstabs"). He goes
# for backstabs by sprinting in, and a spear pokes him on the way: this afternoon's recordings, 322 spear
# swings at him (a pike and a Moonlight Butterfly Horn) - 82 rolled (no backstab after any roll but 2),
# 40 not answered at all (hit by 45%, 125 HP a swing), and the perfect block, where he used it, cost 47.
# Every spear attack coming at his front is now perfect-blocked - guard up from the moment the windup
# shows (9 blocks this afternoon lost to a guard up only 109-151 ms), not the learner's pick, no roll,
# no backing out - and the strafe backstab follows as for any perfect block. Not below SPEAR_BLOCK_HP
# (chip was 48-91 a block) or SPEAR_BLOCK_STAMINA: then the learner picks as before.
SPEAR_CLASSES = (1000, 1100)   # r_weapon // 1000 in [1000, 1100): spears and pikes
SPEAR_CONE_DEG = 80.0          # only a thrust coming at his front
SPEAR_BLOCK_HP = 150
SPEAR_BLOCK_STAMINA = 40
# Round the spear, not into it (user 2026-11-26: "He's running straight into the spear when he really
# needs to run or strafe around it for the backstab"). Recordings 16:52-17:10: 62 spear hits got him,
# 31 of them within 10 deg of dead ahead, and 31 while the block was walking him straight at them. Against
# a spear the block circles: locked on, round toward their back at STRAFE_BS_R, guard up - a thrust is a
# line, and the strafe backstab after it carries on the same way round. And the run-in against a spear
# is the sprint round their side (PIVOT_BS), not the straight run backstab.
WAVE_R2 = {309: (89, 115)}
WAVE_ROLL_AT_S = 0.0         # start the roll when this much is left before the blade's hurtbox
WAVE_LATE_S = 0.40           # ...or up to this long after it (the wave's last hits come at +0.54)
WAVE_REACH_M = 9.0
WAVE_CONE_DEG = 75.0
WAVE_THROUGH_M = 4.5
WAVE_FOLLOW_MS = 1200        # the strafe backstab starts within this long of the roll (as the roll ends)
# The strafe backstab kept dying the instant their hit landed (recordings 2026-11-26, 32 strafes started
# on an R1: 25 cut by a roll / block after a median 0.37 s, 4 backstabs; against 10 backstabs from 18
# started on a circling opponent, where nothing cuts it): taking the hit used up the poise, so the
# "can he tank it" test turned false for the rest of that same swing and he rolled or blocked out of
# his own strafe. Now: a swing he's strafing through stays strafed through; and their follow-up swing
# doesn't stop him either once he's beside or behind them (within STRAFE_KEEP_DEG of their back).
STRAFE_KEEP_DEG = 90.0
# ...but only with the poise for it, unless he's nearly behind them already (live 2026-11-26 vs the
# user's two-handed R1 chain: "30.0 poise dmg vs our 1: tanking it" - he kept strafing in front of
# the 2nd and 3rd swings with no poise left; 60 of 78 hits in 13 rounds were those follow-ups, 24 of
# them mid-strafe, 21.9k taken for 2.7k dealt). Without the poise the follow-up is blocked or rolled.
STRAFE_BEHIND_DEG = 45.0
# Katanas and curved swords (user 2026-11-26: "He really needs a better strategy for katana and curved
# sword because he's refusing to go for backstabs (which is the best strategy). It's like he's terrified
# of being hit by the katana/cs but he's panic rolling and standing there doing nothing"). Recordings
# since 11-25, 0.35 s after one of their R1s starts: no routine 24-31%, a roll 33-34%, the strafe
# backstab 1-2%. Their hits are light: ~300 HP and 25-30 poise damage against his 61. So against these:
# every swing in range gets the locked-on strafe backstab, whether or not his poise holds (a light stun
# beats a panic roll) - only the HP floor stops it; their follow-up swings never knock him off it; and
# in neutral within FAST_BLADE_M he starts the strafe himself instead of footsies. (The earlier "race
# them hard" rule was retired the same morning for the unlocked pivot, which lost 19.8k to 2.8k; this
# is the locked-on strafe, which landed 10 of 18 when nothing cut it short.)
FAST_BLADE_CLASSES = {4, 5, 90}            # r_weapon // 100000: curved swords, katanas, curved greatswords
FAST_BLADE_POISE = 30.0                    # where the poise table has nothing for their swing
FAST_BLADE_M = 3.0                         # in neutral, this close: go for the strafe backstab
FAST_BLADE_GAP_MS = 1000                   # between neutral attempts
# Their backstab animation is playing and he isn't held in it - a backstab escape (user 2026-11-26: "Bot
# King never rolls the backstab damage in a backstab escape when he really should. And he should also
# wait for his opponent to return to idle from behind and go for a backstab"). Recordings since 11-24:
# 975 backstab animations on him; held 2.5 s+ in 604 (94% full damage - a real backstab); released early
# in 358, and in 138 of those he still took the stab, which lands ~0.87 s after their animation starts
# (0.80-0.97 s for every weapon class); he rolled in 16 of the 358. Now: free during their backstab
# animation, within reach -> roll once, at once; then to the spot behind them (the wake-up machine), and
# the kick goes out the moment their animation's over - not into it.
ESCAPE_ROLL_FROM_MS = 100                  # their backstab animation has run this long (not a one-tick blip)...
ESCAPE_ROLL_UNTIL_MS = 2400                # ...and no later than this (a two-hit backstab's second hit)
ESCAPE_ROLL_M = 3.5
# Two backstabs in one round (user 2026-11-26: "the bot should be rewarded handsomely for getting two
# backstabs in a round"): the second and every later one adds this to every choice still being scored.
SECOND_BS_BONUS = 1.5
FOOTSIE_MIN_OUT_M = 0.4         # bs_sprint_only: footsies stay at least this far outside their reach
ROLL_IFRAME_S = 0.45
# Reverse rolls (user 2026-11-24): "Stop reverse rolling perfectly like that. Angle the thumbstick
# a bit left or right. Always roll towards an open area." Straight back is the easy read.
REVERSE_ANGLE_DEG = (20.0, 35.0)
DOWN_SETTLE_MS = 150             # after a kick lands: let their data settle, then watch it
OKI_FACE_DEG = 20.0
# Kicks lead the target: aim where they'll be this long from now (user: "aiming his kicks
# perfectly at the player every time").
KICK_LEAD_S = 0.15
KICK_AHEAD_M = 0.5               # a backstab kick aims this far in front of their head (along their facing)
# Stun escape (user, 2026-11-25): medium stuns (e.g. a claymore R1) and heavy stuns (e.g. a
# Zweihander R1) can be escaped by switching the left-hand weapon in the stun's weapon-switch
# window. The windows come from the game's own animation data (chr/c0000.anibnd, TAE JumpTable 32
# "Cancel - Weapon Switch"; see tools/tae.py), in ms from the stun's first frame:
#   medium stun a00_2004-2007 / 2034-2037: frames 1-2 (33-67 ms)
#   heavy stun  a00_2010-2013 / 2018 / 2054-2057: one frame (367-400 ms)
# (recordings 2026-11-22..24: Zweihander / Great Club 2H R1s put the bot in 2010-2013.)
STUN_ESCAPE = {
    **{a: ("medium", 33, 67) for a in (2004, 2005, 2006, 2007, 2034, 2035, 2036, 2037)},
    **{a: ("heavy", 367, 400) for a in (2010, 2011, 2012, 2013, 2018, 2054, 2055, 2056, 2057)},
}
STUN_ESCAPE_LEAD_MS = 25         # press this much before the window opens (pad -> game frame)
STUN_ESCAPE_HOLD_MS = 70         # hold >= 2 game frames (30 fps) so the press registers
POST_ROLL_MS = 1200              # this soon after a roll an attack would be a roll-R1
PUNISH_RUN_M = 1.5               # whiff punish: run in this far past our reach, then R1
RACE_EXTRA_M = 0.5               # race from spacing range (hold + this) inward
RACE_RADIUS_M = 1.1              # circle this close (0.85 until 2026-11-27, user: "pivot bs with a
                                 # slightly wider berth" - his strafe backstab was catching it)
RACE_STEP_DEG = 70.0             # aim this far round them each tick
RACE_MAX_MS = 2200
# More aggressive neutral (user, 2026-11-25: "He just seems to be... passive?" during fights;
# half its fight time was footsies or nothing): race sooner, run-backstab sooner, footsie tighter.
RACE_IF_STATIC_MS = 600          # race round them once they've stood still this long (was 1200)
FOOTSIE_IN_M = 0.0               # threaten: step to their reach + this (was 0.2)
FOOTSIE_OUT_M = 1.0              # bait: back out to their reach + this (was 1.4)
WHIFF_RACE_M = 3.0               # they whiffed this close: race for their back in their recovery
FOOTSIE_PHASE_MS = (450, 1000)
# Joggers (user 2026-11-26: "he follows me around without backstabbing me if I just jog around the
# arena"). Recordings: with them jogging (3-4 m/s) within 3 m he was right behind them ~30% of the
# time, yet FOOTSIE ran 38% ("race only when they sit still", 2026-11-23), LINE_UP walked (fell
# behind), and RACE gave up once already behind them (no progress) and went to the turtle mix.
# Now: jogging, we're not in front of them, within JOG_CHASE_M -> sprint (block first, the usual
# sprint start) unlocked after the spot JOG_BEHIND_M behind them, JOG_LEAD_S ahead along their path;
# the backstab instinct (with the early-kick prediction) kicks the moment the window opens.
JOG_MPS = 2.3                    # their speed that counts as jogging
JOG_CHASE_M = 5.0
JOG_MAX_OFF_BACK = 100.0         # we're within this of straight behind them (not in front)
JOG_BEHIND_M = 0.7
JOG_LEAD_S = 0.25
JOG_WALK_IN_M = 1.3              # this close to the spot: stop sprinting, run onto it (kick-ready)
JOG_STOPPED_MS = 400             # they stopped jogging this long: done
JOG_MAX_MS = 5000
RUN_BS_MIN_M = 1.5               # run backstab when they come forward from this...
RUN_BS_MAX_M = 5.0               # ...to this far away
RUN_BS_CLOSING_MPS = 1.8         # their speed toward us that counts as "coming forward" (was 2.3)
RUN_BS_KICK_M = 0.8              # kick at contact (2026-11-23: kicks at 1.3 m all hit air in their face)
RUN_BS_CONTACT_S = 0.12          # ...or when we'd be there within this, at the current closing speed
RUN_BS_BAIL_M = 2.0              # they stop coming while we're still this far out: back to footsies
RUN_BS_MAX_MS = 1500
SPRINT_MIN_RUN_M = 2.2           # only start a sprint with this much ground left (it can't stop short)
# Our own roll's tail (user 2026-11-25: "when botking rolls, he waits completely for idle before
# another input happens ... he should really be ready to do something when he's done rolling").
# Recordings: rolls (a00_0700-0703) play to 833 ms, the bot's state only read ready (the game's
# ready flag) at timer 0.767 s, so nothing was decided or pressed until then - first input at a
# median 798 ms. The game data opens the roll's early cancel at 700 ms (ActivateJumpTableEarly),
# and live a stick push cancelled it into walking at 667 ms. So: from 0.6 s into the roll, decide
# and steer (stick only - B there queues another roll and R1 a rolling attack: those wait for the
# ready flag).
OWN_ROLL_IDS = {700, 701, 702, 703}
ROLL_TAIL_S = 0.6
SPRINT_HOLD_MS = 400             # once B is held to sprint, hold it at least this long (a short tap rolls)
RACE_BLOCK_MS = 160              # hold block this long while setting off (reach max speed sooner)
SPRINT_MIN_MS = 450              # once sprinting, hold it at least this long (a short tap is a roll)
RACE_LOCK_DEG = 40.0             # this close to their back...
RACE_LOCK_M = 1.4                # ...and this near: lock on and take the backstab
RACE_NO_PROGRESS_MS = 800        # not gaining on their back this long: go the other way
# Lead a moving opponent (user 2026-11-27, strafing round him: "that last match was mostly just me
# strafing and him struggling to get my back when he shouldn't. He needs to tune a bit so that he can
# lead me (because latency), but he shouldn't be missing my back"). The unlocked trips round them (race,
# sprint round, the last step into their back) aim at where they'll be: their velocity times the lag
# plus the time he needs to get there.
LEAD_BASE_S = 0.12               # what he sees is this old, about (half the learned lag once it's known)
# The lag is learned from the fight itself (user 2026-11-27: "literally look at the recording. Can the
# bot learn from this?"). The recording of that match, 326 s of him strafing: his facing pointed at where
# the bot had been 400-500 ms earlier (median 3-4 deg off; 29 deg off where the bot was at that moment).
# So their back is opposite where he WAS one lag ago, and he gets it by sweeping round them faster than
# their facing follows - while his race went round at 39 deg/s, running the way they were strafing (their
# 2.5 m/s cancelled his). Per opponent: which past position of his their facing tracks (LAG_STEPS_MS,
# smoothed error; hit memory "lag:<name>"), and he goes round AGAINST their sideways motion, so their
# speed adds to his.
LAG_STEPS_MS = (100, 200, 300, 400, 500, 600, 700)
LAG_KEEP = 0.97                  # smoothing of each candidate's error
LAG_MIN_SAMPLES = 150
LAG_SAVE_MS = 5000
LAG_PRIOR_MS = 300.0
# Lag-compensated defence (user 2026-11-28: "He's doing very badly against player_cd98d2. It's like his counter bs game
# is just awful"): against an opponent whose measured lag is LAG_COMP_MIN_MS or more, the "they're behind us" /
# circling / incoming-pivot / winning-the-race checks use their position moved on by velocity x lag (at most
# LAG_COMP_MAX_MS of it, LAG_COMP_MAX_M of shift).
LAG_COMP_MIN_MS = 0.0     # (was 300 - user 2026-11-28: "always account for latency")
LAG_ONE_WAY_FRAC = 0.5    # their position on screen is about half the measured loop old
LAG_COMP_MAX_MS = 600.0
LAG_COMP_MAX_M = 1.5
# Where their back is GOING to be (user 2026-11-27: "Why is he so bad at getting to my back? In PTDE
# you DO sorta need to predict where your opponent's back is going to be"). While they're free to turn,
# their facing follows where he was one lag ago - measured live against that player: 465-492 ms, 1-6 deg
# off. So their facing a moment from now is already known: toward where he was (lag - that moment) ago.
# The unlocked trips round them steer by that facing (FACE_AHEAD_S ahead), not by the one on screen. And
# the circle has to be tight enough to beat the lag at all: he must sweep 130 deg round them within one
# lag (about 275 deg/s at 470 ms; live he was doing 59 in the race at 2 m out, 153 in the pivot at 1.5 m,
# 142 in the locked strafe) - so the radius comes from the lag and his sprint speed, between
# RACE_RADIUS_MIN_M and RACE_RADIUS_M.
FACE_AHEAD_S = 0.2               # steer by their facing this far ahead
FACE_TRACK_ERR_DEG = 25.0        # ...while the lag fit is this good (they are turning with him)
SWEEP_DEG = 130.0                # from in front of them to a backstab spot
SWEEP_RUN_MPS = 4.5              # his speed on the way round
RACE_RADIUS_MIN_M = 0.6
PASS_MIN_MPS = 1.0               # they're moving sideways at least this fast: pass against it
LEAD_RUN_MPS = 5.0               # his speed for the travel time
LEAD_MAX_S = 0.45
LEAD_MIN_MPS = 0.8               # slower than this they're as good as standing
LEAD_MAX_M = 1.2                 # never aim farther than this ahead of them
BS_MID_SWING = True              # kick their back while they're winding up / swinging too
# Back out after every exchange (user 2026-11-27, "Yes, back out"): first 3 min of the bait he was still
# within 2 m of them 61% of the time and took all 29 hits there, baiting 8% of the time - it only applied
# from outside their reach. Now, in neutral and in front of them, he backs out to the holding distance
# from inside their reach too (guard up, facing them); only from round their side (BAIT_STAY_DEG off
# their back or less) does he stay in and finish the trip to their back.
# (the "round their side" cut-off is BAIT_FINISH_DEG / BAIT_FINISH_M now)
# ...and out of a chain (2026-11-27, same request): against R1 spam he's hardly ever in neutral, so the
# back-out above changed little (still 63% of the fight within 2 m, 27 of 30 hits there). 256 locked-on
# strafe trips vs that player: started while another swing was coming within 0.6 s -> 9% backstabs, hit
# 88% of the time; no swing coming -> 45% backstabs. So with the bait on, after blocking a swing this
# opponent follows up more often than not, he does NOT strafe round in front of the next one (and the
# block isn't let go early for it): he keeps his guard and spaces back out to the bait. A swing they
# rarely follow up still gets block -> strafe -> kick.
BAIT_CHAIN_BACK_OUT = True
# Overextension, not a swing (user 2026-11-27: "No, this is a bad idea. He needs to be able to bait out
# of range and then sink a backstab when I've demonstrated overextension ... play keep away and then
# punish my forward movement by using it to get to my back"). 1,821 sprint-ins from 1.8-5.5 m in the
# 11-26/27 recordings: started while they were mid-swing and hadn't come forward -> 1-2% backstabs,
# hit 65-74%; neutral and 1.5 m+ forward in the last second -> 17% (the best row). So a swing at air
# alone no longer sends him in: they must have come BAIT_OVEREXT_M toward him over the last
# BAIT_OVEREXT_MS (walking, running, or R1 steps - each R1 carries them forward).
BAIT_OVEREXT_M = 1.2
BAIT_OVEREXT_MS = 1000
# ...and when the attempt goes wrong (same message: "If you mess up the backstab attempt, just block the
# first hit and roll away from the second"): a hit blocked within BAIT_FAIL_MS of going in - or any
# blocked hit this opponent usually follows up - is answered with a roll away, started within
# BAIT_ROLL_OUT_MS, not with the guard held for the second swing (blocks let ~45% through).
BAIT_FAIL_MS = 4000
BAIT_ROLL_OUT_MS = 900
# One plan, not several taking turns (user 2026-11-27: "He's not rolling away from the second hit on a
# failed advancement, and he's seemingly going back and forth between trying to stay away and
# overcommitting to ideas like he's on a timer. If you back him up to a wall and swing, he gets roll
# caught and is easy to shake up for a backstab"). The 136 s of fighting before that: 17 s in the bait,
# 20 s of footsies, 10 s of races, 14 s of strafes - whenever the bait didn't apply (wall behind him,
# round their side) the old neutral picks took over, and their swings got exploratory pivots / rolls.
# With the bait on:
#  - their swing: out of its reach if he can, else block it - no pivot / strafe / roll picks, unless
#    he's as good as behind them already (BAIT_FINISH_DEG off their back within BAIT_FINISH_M);
#  - any first hit, blocked or eaten, in front of them: roll away from the second (not only after a block);
#  - that roll only toward BAIT_ROLL_ROOM_M of open floor - none (he's on a wall): block the next one too;
#  - neutral is the bait or, as good as behind them, the locked-on strafe to finish. No footsies, races
#    or openers; the turtle kicks only at someone who's stood still BAIT_TURTLE_MS;
#  - a wall within BAIT_WALL_M behind him: he doesn't back onto it - he slides round them toward the
#    open floor, guard up, before they can pin him there.
# The bait's block is held through the hit (user 2026-11-27: "He's getting hit way more than he should
# allow"). 67 s of fighting on the one-plan build: 14 hits of 250+ HP, and in 10 of them he was facing
# them with L1 already let go - the timed release ahead of the hit (PB_RELEASE_LEAD_S), which against
# this player's connection missed 8 of 17 times ("L1 up 101 ms before it - too early"). With the bait
# on, L1 stays down until the hit is on the guard (blockstun and ~37 chip instead of 301), he backs
# away behind it instead of walking at them, and the early let-go into the strafe (the option select)
# is only for an opponent tanking pays against.
BAIT_HOLD_BLOCK = True
# The opponent who vanishes (user 2026-11-27: "Why did the bot break right there?"). Three times that
# afternoon (228718, 228850, 229097) the player he was fighting dropped out of the game's character
# table for 5.04 s - the game counted them as having left the world - while their hits kept landing:
# he took the nearest other player (standing outside the walls) for his opponent, "waited in the
# middle", and lost the round standing still (193 -> 1 HP the third time). Now, when the opponent he was
# fighting within GHOST_NEAR_M disappears from the table mid-round, he doesn't stand: for GHOST_MS, or
# until they're back, he sprints (unlocked) for the open floor away from where they last were.
GHOST_MS = 6000
GHOST_NEAR_M = 10.0
BAIT_FINISH_DEG = 70.0
BAIT_FINISH_M = 2.0
BAIT_ROLL_ROOM_M = 2.5
BAIT_TURTLE_MS = 2500
# Standing still is an opening too (user 2026-11-27: "He doesn't seem to realize that you can backstab
# someone who's standing still"). The bait only went in on their forward movement, so an opponent who
# just stood there - no swing, shield down - got baited forever (the turtle mix needs a shield or the
# no-cast loop). Now, once they've stood BAIT_STILL_MS in neutral, he sprints round to their back (RACE);
# the race quits the moment they swing, and the bait's block / roll-out takes it from there.
# Live 2026-11-28 (user again: "He's still not realizing you can backstab someone standing still"): of
# 83 stand-stills within 4.5 m overnight only ~9 got an attempt; the bait sat out 23 of them (median
# 0.7-1.0 s, under the 900 ms it waited for, twitches restarting the clock) backing off. Now 450 ms,
# with the stillness clock riding out blips (STATIC_GRACE_MS).
BAIT_STILL_MS = 450
STATIC_GRACE_MS = 250            # movement shorter than this doesn't restart "they've stood still"
BAIT_WALL_M = 3.0
BAIT_MARGIN_M = 0.6              # he holds this far outside their reach (their R1 carries them forward)
BAIT_MIN_M = 2.6                 # ...and never closer than this
BAIT_SAFE_M = 0.15               # their swing started with him at least this far outside their reach: go
BAIT_PUNISH_M = 5.0              # ...and no farther than this
BAIT_GUARD_STAMINA = 40          # guard up while he waits, above this stamina
BAIT_ROOM_M = 1.2                # floor behind him needed to keep backing off
BAIT_FLIP_MS = (900, 2200)       # he drifts sideways as he waits, changing direction this often
# Archers: all bets are off (user 2026-11-28: "If the opponent has and has had a bow or crossbow equipped
# for the past 5 seconds, all bets are off, and don't worry about the corner rules either: just chase them
# around and press R1 if a backstab isn't available"). A bow (weapon class 1200-1205) or crossbow
# (1250-1253) in either hand for ARCHER_HOLD_MS straight: no bait, no corner / wall / turtle rules - he
# sprints at them, and in ARCHER_R1_M with no backstab on, a plain R1 (needs only ATTACK_STAMINA, no roll
# kept back). The backstab instinct still goes first, and no R1 while they're down or he's getting up.
ARCHER = True
ARCHER_HOLD_MS = 5000
ARCHER_R1_M = 2.2
BOW_CLASSES = set(range(1200, 1206)) | set(range(1250, 1254))
# The R1 is a ghost hit as well (user, same day: "His normal R1s should also be ghost attacks"): GHOST_HIT -
# R1 with the stick centred (pushed with it, unlocked, it'd be a kick), the stick away from them for the
# windup, back into them for its last part.
# ...mixed with rolling attacks (user 2026-11-28: "he should mix up his R1s with rolling attacks. Every
# rolling attack should start up faced away from his opponent and then turned to land and hit his
# opponent. This results in a ghost attack because hit packets tend to arrive earlier than
# movement/animation packets"): each attack on an archer is picked ahead, a rolling attack
# ARCHER_ROLL_FRAC of the time - ROLL_GHOST: roll toward their flank, R1 with the stick away from them
# (the attack winds up faced away), then turned back into them. It goes from ARCHER_ROLL_M with
# clear floor on a flank (no room: the R1 instead).
# No poison knives at a bow / crossbow user (user 2026-11-28), counted from the last time one was in their
# hands: live the same day player_6c42f0 swapped Avelyn / Longbow for a sword and shield for a few
# seconds and got a knife thrown at him in the gap.
KNIFE_BOW_MEMORY_MS = 60000
# No way round to their back (user 2026-11-28: "he should be trying to max range jump attack me and roll
# ghost attack me on these stairs if no viable path to a backstab exists because I'm blocking the path to a
# backstab on these narrow ass stairs"): set each tick from outside (run_bot, ledges.back_blocked: behind
# them and both their sides aren't safe ground). Then BLOCKED: max-range jumping attacks (the one place
# a jump goes in at no raised shield) and ghost rolling attacks, BLOCKED_ROLL_FRAC of them rolls, one
# attack per pick; a backstab that opens still goes first.
BLOCKED_ROLL_FRAC = 0.5
# Darkroot: kicking them is the primary goal (user 2026-11-28: "He should also be making it his primary
# goal to kick me. He should know that kicks go through walls, too"). Set from outside each tick
# (run_bot: in the forest). Within KICK_FIRST_M he walks into kick reach and kicks (the turtle routine's
# kick, which then races for their back), a tree / rock between or not - one every KICK_FIRST_GAP_MS.
# Their back (a backstab that's open), a down opponent and the race after a kick still go first.
KICK_FIRST_M = 4.0
KICK_FIRST_GAP_MS = (400, 900)
# Up on a rock with them (user 2026-11-28: "he must kick me without falling off"): off the navmesh's
# floor there's no telling where the edge is, and live the walk into kick reach and the block + sprint
# round their back after every kick ran him off the little path each time. On a rock (set from outside:
# run_bot, forest) the chase walks him along the path to ROCK_KICK_M; the brain only kicks from where he
# stands - no approach, no race after it, no rolls, no other moves.
ROCK_KICK_M = 1.5
ROCK_KICK_GAP_MS = (500, 900)
BLOCKED_ROLL_M = 2.6
BLOCKED_GAP_MS = (300, 700)
BLOCKED_MAX_MS = 5000
# The ghost turn, frame by frame (user 2026-11-28: "In the animation, there's an event called No Turning.
# There's one at the beginning of the animation and one just before the hitbox comes out for the attack.
# I need you to point the attack away from the opponent for most of the space in between those two
# events, and then flick it back towards the opponent exactly one frame before the second No Turning
# event happens"). Before that he swung the stick back 0.22 s in (GHOST_HIT_TIME, another weapon's
# value) - inside the first No Turning, so it did nothing, and he faced them for the whole window.
# Great Club TAE (tools/tae.py): two-handed R1 a35_4000 Disable Turning 0-533 / 733-end, hit 833-1000;
# rolling attack a35_4900 0-300 / 500-end, hit 533-667. GHOST_TURN_WINDOWS holds (first ends, second
# starts). The game runs at 30 fps (GHOST_FRAME_S) and his animation timer is the last frame it ran, so
# the stick changes one frame ahead of the frame meant to read it: away from the frame at the first
# event's end, into them on the frame GHOST_FLICK_FRAMES before the second.
GHOST_TURN_WINDOWS = {354000: (0.533, 0.733), 354001: (0.533, 0.733), 354900: (0.300, 0.500)}
GHOST_FRAME_S = 1.0 / 30.0
GHOST_FLICK_FRAMES = 1
ARCHER_ROLL_FRAC = 0.5
ARCHER_ROLL_M = 2.8
STRAFE_SPRINT_FROM_M = 2.5       # a strafe backstab started from farther than this is the sprint round
RELENTLESS_M = 9.0               # relentless: the race for their back starts from this far
# Brake at their back (live 2026-11-26, first 3 min of the sprint build: behind them 29 times for a median
# 0.19 s, not facing them 63% of that - he came round at a sprint and went straight through; 15 of 38
# trips got within 45 deg, 2 kicks). A sprint can't be let go before SPRINT_MIN_MS (a short B is a roll)
# and covers ~150 deg of the circle in that time, so it only starts with SPRINT_ROUND_MIN_DEG still to
# go, and from SPRINT_BRAKE_DEG on he's off the sprint and turning into their back for the kick.
SPRINT_ROUND_MIN_DEG = 100.0     # sprint_round: start the sprint with at least this much of the way round left
SPRINT_BRAKE_BEHIND_DEG = 65.0   # with the shoulder kick parked (G.SHOULDER_KICK off): brake here, turn into their
                                 # back - the build that landed 15 of 16 (20:48-21:04, 2026-11-26)
SPRINT_BRAKE_DEG = 88.0          # ...and past their shoulder line (within RACE_LOCK_M): brake, turn in - the
                                 # kick goes from there, at their hip (was 65: he doesn't need their back)
RACE_PROGRESS_M = 2.8            # ...and "not gaining on their back" only counts within this of them
# User 2026-11-23: backstab attempts use the kick input ("kick confirm": the kick inputs give
# a backstab when it's on, a kick when it isn't - an option select); no kicks in neutral from
# the front; poke with plain R1s from the front/side instead.
POKE_M = 2.0                     # user's pokes: within 2 m, from their front/side
POKE_MIN_OFF_BACK = 60.0         # (closer to their back than this is kick territory)
POKE_EVERY_MS = (1200, 2500)
# Incoming pivot (unlocked) backstab, from every recording to 2026-11-23: in the 0.5 s before
# a host backstab they moved sideways across our line of sight at a median 2.1 m/s (other
# close neutral: 0.3). Locked on we turn at lock-on speed and they run round us; unlocked,
# the stick turns us faster (user).
PIVOT_DETECT_M = 1.3
PIVOT_LATERAL_MPS = 2.0
TURN_COOLDOWN_MS = 800
TURN_MAX_MS = 450
TANK_KEEP_FRAC = 0.20            # backstab-only build: trade only if this much HP is left after
TANK_UNKNOWN_FRAC = 0.25         # (damage not learned yet: assume this share of max HP)
# Per-opponent tank learning (user 2026-11-25: "He's getting worse at avoiding damage and/or turning
# received damage into a backstab"). Against player_783173 that night: 241 tank-and-pivot decisions, 14
# backstabs, ~55k HP taken within 3 s of them - half of everything player_783173 did. Every tank is scored
# (our backstab animation within TANK_EVAL_MS = it worked) into a running rate per opponent (hit
# memory "tank_bs:<name>", kept across nights); under TANK_MIN_RATE he dodges their hits instead,
# still tanking TANK_EXPLORE of their swings to notice if it starts working.
TANK_EVAL_MS = 3000
POISON_TICKS = 3                 # poison: this many small HP drops on them...
POISON_TICK_MAX = 12             # ...of at most this much (ticks are ~4)...
POISON_TICK_GAP_MS = 700         # ...at least this far apart (lag jitter bounces HP +-4)...
POISON_WINDOW_MS = 4000          # ...within this long
POISON_OVER_MS = 2500            # no tick this long: not poisoned any more
TANK_PRIOR = 0.5
TANK_RATE_KEEP = 0.85
TANK_MIN_RATE = 0.25
TANK_EXPLORE = 0.15
# Kick punish rate (user 2026-11-26, "Yes, all three", after player_7cb19a won 135-19: 155 backstabs
# on him in 71 min, 118 of them within 2 s of his own kick). A kick animation coming out = the
# backstab didn't (a landed one goes straight to the backstab), so every one is a missed kick; it's
# scored punished if we're backstabbed within KICK_PUNISH_MS (hit memory "kick_punish:<name>", kept
# across nights). Recordings 11-23..26: player_6c42f0 3%, player_783173 11%, player_7cb19a 31%, player_928069
# 21%. Against a punisher (rate >= PUNISHER_RATE) the backstab kick waits for the kick tuner's
# chance to reach PUNISHER_MIN_P - its "held long enough: take it" press is what got punished (vs
# player_7cb19a kicks under 20%: 8% landed, 39% punished; 20%+: 42-100% landed).
KICK_PUNISH_MS = 2000
KICK_PUNISH_KEEP = 0.93
KICK_PUNISH_PRIOR = 0.1
SEED_KICK_PUNISH = {"player_7cb19a": 0.31, "player_928069": 0.21}
PUNISHER_RATE = 0.2
PUNISHER_MIN_P = 0.2
OUTSIDE_M = 0.7                  # target this far outside the walkable area = beyond the walls
CENTER_PULL_M = 2.0              # spacing within this of a wall drifts toward the middle
WHIFF_MARGIN_S = 0.25            # punish only this long after their attack's hit time
PROBE_EVERY_MS = (2000, 3500)    # neutral: step into their reach edge to bait a swing
PROBE_MS = 400
NO_STRAFE_AFTER_ROLL_MS = 800
STRAFE_MIN_M = 1.6               # no counter-strafing closer than this
THREAT_ON = 0.3                   # threat net: warned before 80% of held-out backstabs, false
                                  # alarm 2.4% of the time (the old net: 98% but on 29% of the time)
WAKEUP_NO_R1_MS = 1500           # after getting up: no R1 of any kind (user: "never R1 on wake up")
FOLLOW_M = 1.6                   # host neutral this close...
FOLLOW_MS = 400                  # ...this long while we back off = they're following: roll out
ESCAPE_ROLL_COOLDOWN_MS = 1500
JAB_M = 0.9                      # pinned closer than this (or against a wall): R1 them
VICTIM_ESCAPE_EVERY_MS = 600
POKE_STAMINA = ATTACK_STAMINA + ROLL_STAMINA     # an attack that still leaves a roll
WAIT_OUT_M = 2.0                 # knocked down with them this close...
WAIT_OUT_CHANCE = 0.4            # ...sometimes don't wake up early (mixes up their timing)
# Dials the per-opponent styles (adapt.py) may move; these are the hand-tuned defaults.
DEFAULT_STYLE = {"race_static_ms": RACE_IF_STATIC_MS, "run_bs_closing": RUN_BS_CLOSING_MPS,
                 "footsie_in_m": FOOTSIE_IN_M, "footsie_out_m": FOOTSIE_OUT_M,
                 "wait_out_chance": WAIT_OUT_CHANCE}
CLOSE_M = 1.2                    # host this close in neutral = backstab setup: get out
DISENGAGE_COOLDOWN_MS = 1500


class Brain(WallMind, HomingMind):
    def __init__(self, steering: Steering, defense_net=None, attack_net=None,
                 config: Config | None = None, rng: random.Random | None = None,
                 hits: HitMemory | None = None):
        self.steer = steering
        self.hits = hits if hits is not None else HitMemory(path=None)
        if not self.hits.table.get("oc:reset:bsreward2"):
            # every score from when the reward was damage (2026-11-26: it's backstabs landed and eaten
            # now, outcomes.DAMAGE_WEIGHT) is on another scale: forget them once, the priors stand.
            # (That also covers the block's scores from before it became an option select. "2": the
            # first wipes used `del`, which the save merged straight back from disk.)
            self.hits.forget([k for k in self.hits.table if k.startswith("oc:") and not k.startswith("oc:reset:")])
            self.hits.table["oc:reset:bsreward2"] = 1
        if not self.hits.table.get("oc:reset:hpreward1"):
            # ...and from when it was backstabs only (2026-11-27: HP dealt - taken again, plus the bonus)
            self.hits.forget([k for k in self.hits.table if k.startswith(("oc:n:", "oc:m:"))])
            self.hits.table["oc:reset:hpreward1"] = 1
            self.hits._dirty_since = self.hits._dirty_since or time.monotonic()
        self._last_hp = None
        self.defense_net = defense_net
        self.attack_net = attack_net
        # Backstab threat net trained on the bot's own fights (tools/train_threat.py); when
        # loaded it replaces metal-crow's defense net (held-out AUC 0.86 vs 0.59, 2026-11-24).
        self.threat_net = None
        self.threat = ThreatFeatures()
        self.style = dict(DEFAULT_STYLE)     # set per exchange by adapt.Adapter
        self._e_anim_last = 0
        self._atk_start_d = None
        self._proj = None                    # a projectile cast at us: {"t0", "fam", "rolled"}
        self._kick_anim = False
        self._kick_watch = None              # (time our kick started, their hp then, shield up)
        self._kick_race_until = -1e9
        self._back_turned = False
        self._back_chase_until = -1e9
        self._chain_until = -1e9             # kick chain: block + sprint at once while racing
        self._shield_hist: deque = deque()   # (t, shield up) of the opponent, for turtle checks
        self._turtle_next = -1e9
        self._race_futile_until = -1e9
        self._wall_next = -1e9
        self._wall_fails = 0
        self._wall_pull_until = -1e9
        self._poisoned_until = -1e9
        self._turtle_force = None
        self._turtle_why = None          # who picked the turtle move (for the log)
        self._trap_next = -1e9           # next trapped-in-a-corner move not before
        self._roll_side_pref = None      # rolling ghost: roll toward this side (+1/-1), else random
        self._wall_fired = False
        self._corner_next = -1e9
        self._corner_since = None            # when they got into an arena corner (knives at 5 s)
        self._prev_rp = None
        self._cj = {}
        self._miracle_t = -1e9
        self._slowed_until = -1e9
        self._slow_run = None                 # (start ms, [(t, x, y)]) while full stick, free to move
        self._slow_mix_next = -1e9
        self._prev_circle = False
        self._wb = {}
        self._turtle_move = None
        self._turtle_go_t = None
        self._kick_unlock = False
        self._e_prev = None                  # (t, x, y) last tick, for their velocity
        self.items = None                    # escape.DugoutEscape: quick-item position (knives)
        self._knife_next = -1e9
        self._kn = {}
        self._edown = None                   # (kind, start ms) while they're down
        self._dn = None                      # backstab-immune: {kind, t0, sig} until their data moves
        self._rev_heading = 0.0
        self._up_t = -1e9
        self._immune_until = -1e9            # no backstab R1 before this (see BS_IMMUNE_MS)
        self._imm_edge = None                # that edge, when it came from our backstab's clock (else None)
        self._imm_try = None                 # (R1 time, keys) of a press testing the edge
        self._bs_t0 = -1e9                   # when our last backstab animation started
        self._r1_prev = False
        self._stick_centred_prev = False     # unknown at start: wait the full centring
        self._stick_centred_since = -1e9
        self._l1_out_t = -1e9                # when L1 last went out on the pad (kick inputs wait for it)
        self._skid_h = None                  # (stick heading as last sent, when) - see SKID_*
        self._skid_b_t = -1e9                # when B last went out with the stick pushed
        self._prev_out_skid = 0
        self._flick_go = None                # when this kick's flick started (None: still waiting)
        self._flick_lead = KICK_NEUTRAL_MS
        self._flee_set, self._flee_safe = FIRE_STORM_ANIMS, FLEE_SAFE_M
        self._aoe_seen, self._aoe_bs = False, False
        self._e_vel = (0.0, 0.0)
        self._side = 1.0
        self.cfg = config or Config()
        self.rng = rng or random.Random()
        self.history = History()
        self.dodge_state, self.dodge_type, self.t_def = INACTIVE, Def.NONE, 0.0
        self.attack_state, self.attack_type, self.t_atk = INACTIVE, Atk.NONE, 0.0
        self._pivot_angle = None
        self._pivot_behind_t = None
        self.arena = None            # ArenaMap: walls of the arena (arena_map.py), or None
        self._roll_heading = None    # world heading for a disengage roll, else None
        self._pending_heading = None
        self._disengage_t = -1e9
        self._jab_now = False
        self._race_side = 0.0
        self._footsie_in = True
        self._footsie_flip_at = None
        self._neutral_t, self._neutral_resp, self._neutral_allowed = -1e9, "footsie", set()
        self._opener_race_until = -1e9
        self._neutral_rng = random.Random()   # (its own stream: see OutcomeLearner.choose)
        self._opener_name, self._opener_plan, self._opener_side = None, [], 1.0
        self._sprint_since = None        # B held for a sprint since (no roll on early release)
        self._b_held_since = None        # B down on the pad since (sprint detection)
        self._sprint_end_t = -1e9        # when a sprint's B was let go
        self._roll_from_sprint = False   # this dodge started mid-sprint: block + fresh B tap
        self._sprint_l1 = False          # ...block held until the roll's out
        self._dodge_for_attack = False   # the running dodge answers an attack (instinct)
        self._tank_pending = None        # (start ms, opponent) of a tank being scored
        self._kick_pending = None        # (start ms, opponent) of a missed kick being scored
        self._kick_prev_type = 0         # our animation type last tick (kick onsets)
        self._got_hit = False            # our HP dropped this tick
        self._p_hp = None                # their HP last tick (poison ticks)
        self._p_ticks = []               # times of their recent small HP drops
        self._homing_init()
        self._tank_gate = (None, True)   # (swing, tank allowed) - decided once per swing
        self._pays_gate = (None, True)    # (swing, tank it?) for _tank_pays
        self._said_race = None           # the swing we last said "racing instead of rolling" for
        self._outspace_swing = None      # the swing we're backing out of
        self._hit_choice = None          # (swing, learned response)
        self._pb_last = None             # (stamina, hp) on the last tick of a perfect block
        self._pb_up_t = None             # when L1 came up ahead of the hit (None: still held)
        self._pb_reguard = False         # ...and went back down because the hit was late
        self._pb_dir = None              # which way round a spear the block is circling
        self._pb_old_stun = False        # the block started inside the last hit's blockstun
        self._pb_hit = None              # the hit just blocked, until it's known: blockstun or clean
        self._pb_swing = None            # the swing that hit the guard (it has landed: no second answer)
        self._hit_swing = None           # the swing that hit us (same: rolling after it lands is at nothing)
        self._pb_rel = None              # L1 came up early on a swing he can poise through: what follows
        self._pb_follow_until = 0.0      # strafe backstab to start by then
        self._wave_swing = None          # the wave swing already rolled for
        self._wave_heading = None        # where that roll goes (None: the roll picks)
        self._pb_count = {"clean": 0, "blockstun": 0, "through": 0}
        self.learner = OutcomeLearner(self.hits, self.rng,
                                      seed_path=OUTCOME_SEED_PATH if self.cfg.learn_seed else None)
        self._fu_cur = None              # (anim id) of their attack running now
        self._fu_pending = None          # (anim id, ended ms): did another attack follow?
        self._adv_pending = None         # (started ms, foe): they started walking at us
        self._adv_prev = False
        self._tap_guard_t = None         # a B tap mid-sprint being turned into block + tap (start)
        self._prev_out = 0               # last tick's buttons as sent
        self._prev_pushed = False        # last tick's stick was pushed
        self._store_since = None         # holding a stored sprint (stick centred) since
        self._ready_unlock_t = -1e9      # ready stance: last unlock press
        self._sprint_block_until = -1e9  # block while a sprint gets going
        self._lw = None                  # the long windup we're racing round (its signature)
        self._sprint_req = False
        self._static_since = None
        self._moving_since = None        # when they last started moving (STATIC_GRACE_MS)
        self._bow_since = None           # since when they've held a bow / crossbow (ARCHER)
        self._archer_said = -1e9
        self._archer_next = None         # the next attack on an archer: 'r1' / 'roll'
        self._ghost_said = -1e9
        self._stick_snap = False         # this tick's stick goes out unsmoothed (_no_skid)
        self._ghost_started = False      # this attack's own animation seen (its timer reset)
        self.back_blocked = False        # no way round to their back (set from outside, see BLOCKED_*)
        self.kick_first = False          # Darkroot: kicks are the plan (set from outside, see KICK_FIRST_*)
        self.on_rock = False             # Darkroot, off the navmesh floor: kick from here only (ROCK_KICK_*)
        self._kick_first_next = -1e9
        self.roll_ok_fn = None           # (p, heading) -> a roll that way is safe (Darkroot ledges)
        self._blk = {}
        self._blocked_next_t = -1e9
        self._bow_seen_t = -1e9          # last time they had a bow / crossbow in hand (KNIFE_BOW_MEMORY_MS)
        self._archer_pick_t = None
        self._run_kick_t = None
        self._race_sprint_t = None
        self._race_locking = False
        self._next_poke_at = -1e9
        self._last_roll_t = -1e9
        self._toggle_escape_t = -1e9
        self._toggle_race_until = -1e9   # sprinting for the backstab after a toggle escape until
        self._e_track = []               # recent (t, x, y) of the enemy, for their lateral speed
        self._e_long = []                # ...and BAIT_OVEREXT_MS of it, for how far they've come forward
        self._bait_go_t = -1e9           # when he last went in on an overextension
        self._bait_still_said = -1e9     # last "they've stood still" line
        self._roll_out_until = 0.0       # blocked the first hit: roll away from the second by then
        self._ghost_until, self._ghost_xy, self._ghost_h, self._ghost_h_t = -1e9, None, None, -1e9
        self._bait_wall_until, self._bait_wall_said = 0.0, -1e9
        self.kick = None                 # kicktune.KickTuner, set by run_bot (None: no holding, as before)
        self.foe = None                  # opponent's name (run_bot), for the per-opponent kick model
        self._kick_memo = (None, True)
        self._turn_t = -1e9
        self._turn_relock = False
        self._counter_t = -1e9           # when the counter strafe backstab was last called for
        self._said_aim = -1e9
        self._kick_locked = False
        self._circled_since = None
        self._sb_step = False
        self._sb_far = False
        self._bait_dir, self._bait_flip_at, self._bait_log_t, self._bait_said = 1.0, 0.0, None, None
        self._sb_pivot = self._sb_want_pivot = False
        self._their_track = []           # (t, they faced us) before a backstab on us
        self._my_track, self._lag_err, self._lag_n, self._lag_save_t, self._lag_said = [], {}, 0, 0.0, None
        self._was_victim = False
        self._sb_sprint_t = None             # sprint_round: when the sprint round them began
        self._sb_go_t = None                 # ...and when he set off (the block boost runs from here)
        self._strafe_bs_t = -1e9         # last tick the strafe backstab ran (its kick stays locked on)
        self._fast_blade_next = -1e9
        self._e_bs_t = None              # when their backstab animation started (None: not running)
        self._esc_rolled = False
        self._round_bs = 0               # our backstabs this round
        self._sb_dir = 1.0
        self._race_best = None           # (smallest angle off their back so far, when)
        self._was_down = False
        self._followed_since = None
        self._wait_out = None            # this knockdown: stay down (True) or wake early
        self._escape_roll_t = -1e9
        self._woke_t = -1e9
        self._roll_from = None
        self._last_damage_t = -1e9
        self._punish_r1_t = None
        self._victim_escape_t = -1e9
        self._next_probe_at = None    # first probe a couple of seconds into spacing
        self._probe_until = -1e9
        self._said_wall = 0.0
        self._last_equip_change = -1e9
        self._strafe_locked: bool | None = None
        self._cs_prev = None         # (enemy bearing, time) for the counter-strafe
        self._cs_side = 0            # counter-strafe side: +1 / -1, 0 = not chosen yet
        self._dodged_swing = None    # (anim id, anim type) of the attack we already dodged
        self._toggle_t = None         # last lock-on toggle during a pivot
        self._bs_attempt_t = -1e9      # when we last pressed R1 for a backstab
        self._bs_method = "kick"
        self._oki_until = -1e9         # they're getting up / stunned: stance-cancel is safe
        self._kick_t = -1e9            # when our last kick went out
        self._stun = None              # (stun anim id, first frame seen) while we're stunned
        self._motion = deque()         # (t, px, py, prot, ex, ey, erot): for the early kick
        self._pred_cache = (None, False)
        self._was_backstabbing = False
        self._strafe_dir = 1.0
        self._strafe_flip_at = 0.0
        self._said_swing = None
        self._max_hp = 0
        self.now = 0.0
        self.last_instinct = Instinct()
        self.log: list[str] = []

    # ------------------------------------------------------------------ helpers
    def _say(self, msg: str) -> None:
        self.log.append(msg)

    def _last_self(self):
        return self.history.last_subroutines_self[0]

    def _finish(self, kind: str, sub_id) -> None:
        if kind == "def":
            self.dodge_state = EXITING
        else:
            self.attack_state = EXITING
        self.history.push_subroutine_self((kind, int(sub_id)))

    def _toward(self, p, e, offset_deg: float = 0.0):
        """Stick toward the enemy, rotated by offset_deg (same sign as the C's `angle - offset`)."""
        h = G.heading_to(p, e) - math.radians(offset_deg)
        return self.steer.stick_for_heading(h, self.cam_yaw)

    def _windup_left(self, e) -> float | None:
        """Seconds until their swing / cast lands, while it's winding up (None otherwise)."""
        at = e.animation_type
        if at in FIRE_STORM_ANIMS or at in SURGE_ANIMS:
            return None                            # their own rules
        if at in CAST_ANIMS:
            if self._proj is not None:
                fam = self._proj["fam"]
                release = PROJ_RELEASE_S[fam]
                if fam == "sorcery":
                    release = self.hits.value("proj_release:sorcery", release)
                return self._proj["t0"] / 1000 + release - self.now / 1000
            return CAST_WINDUP_S - e.raw.get("anim_timer", 0.0)
        if T.ATTACK_ANIM.get(at, 0) in (2, 4, 5) and e.sub in (Sub.WINDUP, Sub.WINDUP_CLOSING):
            return e.dodge_time_remaining
        return None

    def _ready_stance(self, p, e, pad) -> bool:
        """A backstab window is about to open and we're right behind them: centre the stick and
        unlock now, so the kick goes out the moment it's open (see READY_ROUTINES)."""
        dist = G.distance(p, e)
        if not (self.cfg.backstab_only and self.in_attack() and self.attack_type in READY_ROUTINES
                and not self.in_dodge() and dist <= READY_MAX_M and G.backstab_state(p, e, dist) >= 1
                and self._dn is None and not e.in_backstab and not p.in_backstab and e.hp > 1
                and self._backstabbable(e) and p.stamina >= ATTACK_STAMINA
                and not self._bs_ready(p, e, dist) and self._bs_predicted(p, e, dist)
                and self._kick_facing_ok(p, e)):
            return False
        pad.lx = pad.ly = MIDDLE
        if p.locked_on and self.now - self._ready_unlock_t > 400:
            self._ready_unlock_t = self.now
        if self.now - self._ready_unlock_t < KICK_UNLOCK_MS + 10:
            pad.buttons |= R3
        return True

    def _sprinting(self) -> bool:
        held = self._b_held_since is not None and self.now - self._b_held_since >= SPRINT_B_MS
        return held or self.now - self._sprint_end_t < SPRINT_AFTER_MS

    @staticmethod
    def _they_face_us(p, e, cone_deg: float = 70.0) -> bool:
        """We're in their front cone (they can circle us; we can't backstab them)."""
        fx, fy = G.facing_vector(e)
        rx, ry = p.loc_x - e.loc_x, p.loc_y - e.loc_y
        n = math.hypot(rx, ry) or 1e-6
        return (rx * fx + ry * fy) / n > math.cos(math.radians(cone_deg))

    def _open_heading(self, p, e) -> float:
        """Away from them, bent toward whichever side has the most open floor."""
        away = G.heading_to(p, e) + math.pi
        walls = self._walls(p)
        if walls is None:
            return away
        best, best_score = away, -1e9
        for off in (0, 30, -30, 60, -60, 90, -90):
            h = away + math.radians(off)
            score = min(walls.free_run(p.loc_x, p.loc_y, h, 3.0), 3.0) - 0.004 * abs(off)
            if score > best_score:
                best, best_score = h, score
        return best


    def _set_stick(self, pad, xy) -> None:
        pad.lx, pad.ly = xy

    def in_dodge(self) -> bool:
        return self.dodge_state != INACTIVE

    def in_attack(self) -> bool:
        return self.attack_state != INACTIVE

    def in_any(self) -> bool:
        return self.in_dodge() or self.in_attack()

    def _override_low_priority(self) -> None:
        if self.dodge_type in (Def.COUNTER_STRAFE_LEFT, Def.COUNTER_STRAFE_RIGHT):
            self.dodge_state, self.dodge_type = INACTIVE, Def.NONE
            self._strafe_locked = None
        if self.attack_type in (Atk.MOVE_UP, Atk.SWITCH_WEAPON, Atk.PIVOT_BS, Atk.SPACE, Atk.BAIT, Atk.RACE,
                                Atk.WAIT_MIDDLE, Atk.FOOTSIE, Atk.WALL_BS, Atk.EVADE, Atk.JOG_CHASE,
                                Atk.STRAFE_BS, Atk.OPENER, Atk.ARCHER):
            # PIVOT_BS too: live 2026-11-22 the bot tanked one hit, started pivoting, and the
            # pivot blocked the roll from the follow-up swing (poise 9.5 left) -> staggered.
            if self.attack_type == Atk.WALL_BS and self.now >= self._wall_next:
                # cancelled on the way in: the gap between attempts still applies (2026-11-26: 690
                # starts, 375 of them cancelled and started again on the next tick)
                self._wall_next = self.now + self.rng.uniform(1200, 2500)
            self.attack_state, self.attack_type = INACTIVE, Atk.NONE
            self._pivot_angle = self._pivot_behind_t = None

    def _poke_ok(self, p, e, atk_choice) -> bool:
        """Plain R1 from their front/side while racing (the user: 55 pokes, 56% connected,
        backstabbed after only 7 - it breaks up their circling)."""
        if self.cfg.backstab_only:
            return False                   # no R1s on this build
        racing = self.in_attack() and self.attack_type == Atk.RACE and self.now - self.t_atk >= 250
        if not racing or e.sub != Sub.NEUTRAL or self.now < self._next_poke_at:
            return False
        dist = G.distance(p, e)
        if dist > min(POKE_M, p.weapon_range) or p.stamina < POKE_STAMINA or self.waking_up():
            return False
        fx, fy = G.facing_vector(e)
        rx, ry = p.loc_x - e.loc_x, p.loc_y - e.loc_y
        off_back = math.degrees(math.atan2(abs(rx * fy - ry * fx), -(rx * fx + ry * fy)))
        if off_back < POKE_MIN_OFF_BACK:
            return False                   # near their back: that's the backstab's job
        self._next_poke_at = self.now + self.rng.uniform(*POKE_EVERY_MS)
        self._say(f"poke ({dist:.1f} m, {off_back:.0f} deg off their back)")
        return True

    def _enemy_reach(self, e) -> float:
        """How far their CURRENT attack can reach us from (neutral: their weapon's reach)."""
        base = self.hits.reach(e.r_weapon)
        r = (base + 0.3) if base else self.cfg.default_enemy_reach
        at = e.animation_type
        if at in SPELL_REACH:
            return SPELL_REACH[at]
        if at in FLAME_ANIM:
            return FLAME_REACH_M
        if at in SURGE_ANIMS:
            return SURGE_REACH_M
        long = 1000 <= e.r_weapon // 1000 < 1250
        if long and not base:
            r += LONG_WEAPON_BONUS_M
        if at in LUNGE_ANIM:
            r = max(r, LUNGE_REACH_M + (LONG_WEAPON_BONUS_M if long else 0.0))
        start = self.hits.reach_start(e.r_weapon, at, e.anim_id) if at else None
        if start:
            cap = (LUNGE_REACH_CAP_M if at in LUNGE_ANIM else REACH_CAP_M) + (LONG_WEAPON_BONUS_M if long else 0.0)
            r = max(r, min(start, cap) + 0.3)
        return r

    def _proj_hit_in(self, dist: float) -> float | None:
        """Seconds until the projectile cast at us should land (negative: it should have)."""
        if self._proj is None:
            return None
        fam = self._proj["fam"]
        release = PROJ_RELEASE_S[fam]
        if fam == "sorcery":
            release = self.hits.value("proj_release:sorcery", release)
        hit_at = self._proj["t0"] / 1000 + release + dist / PROJ_SPEED_MPS[fam]
        return hit_at - self.now / 1000

    def _ranged_dodge(self, p, e, dist: float) -> bool:
        """A projectile aimed at us (until it's time to roll), or a flame stream we're in."""
        at = e.animation_type
        if self.is_down(p) or p.in_backstab or e.in_backstab:
            return False
        if at in PROJECTILE_ANIM:
            left = self._proj_hit_in(dist)
            # get out of line while they wind up, but stop in time for the roll
            return (PROJECTILE_MIN_M < dist < PROJECTILE_MAX_M and self._they_face_us(p, e, AIM_CONE_DEG)
                    and (left is None or left > PROJ_ROLL_LEAD_S + 0.15))
        if at in FLAME_ANIM:
            return dist < FLAME_REACH_M and self._they_face_us(p, e, 45.0)
        return False

    def _back_to_us(self, p, e, dist: float) -> bool:
        """Their back is turned to us (we're behind them, close enough to go for it)."""
        if (dist > BACK_CHASE_M or e.in_backstab or self._dn is not None or p.in_backstab or self.is_down(p) or e.hp <= 1
                or p.animation_type == BACKSTAB_ANIM or e.animation_type == BACKSTAB_ANIM
                or e.animation_type in FIRE_STORM_ANIMS or e.animation_type in SURGE_ANIMS):
            return False                       # (not during a backstab, ours or theirs)
        if self.in_attack() and self.attack_type == Atk.WALL_BS:
            return False                       # wedged in for the wall backstab: see it through
        fx, fy = G.facing_vector(e)
        rx, ry = p.loc_x - e.loc_x, p.loc_y - e.loc_y
        behind = -(rx * fx + ry * fy)
        return behind > 0 and math.degrees(math.atan2(abs(rx * fy - ry * fx), behind)) <= BACK_TURNED_DEG

    def _would_kill(self, p, e) -> bool:
        """Their current attack is known to hit harder than the HP we have left."""
        hurt = self.hits.get(e.r_weapon, e.animation_type) if e.animation_type else None
        return bool(hurt) and hurt >= p.hp - 1

    def _st(self, key: str):
        return self.style.get(key, DEFAULT_STYLE[key])

    def is_down(self, p) -> bool:
        """Getting up from their backstab / a knockdown / a stagger."""
        return (p.in_backstab and not self._we_backstabbed()) or p.sub == Sub.POISE_BROKEN

    def waking_up(self) -> bool:
        return self.now - self._woke_t < WAKEUP_NO_R1_MS or self._was_down

    def _only_low_priority(self) -> bool:
        """Nothing running that _override_low_priority wouldn't cancel."""
        dodge_ok = not self.in_dodge() or self.dodge_type in (Def.COUNTER_STRAFE_LEFT,
                                                               Def.COUNTER_STRAFE_RIGHT)
        atk_ok = not self.in_attack() or self.attack_type in (Atk.MOVE_UP, Atk.SWITCH_WEAPON,
                                                              Atk.PIVOT_BS, Atk.SPACE, Atk.BAIT, Atk.RACE,
                                                              Atk.WAIT_MIDDLE, Atk.FOOTSIE, Atk.WALL_BS,
                                                              Atk.EVADE, Atk.JOG_CHASE, Atk.STRAFE_BS, Atk.OPENER,
                                                              Atk.ARCHER)
        return dodge_ok and atk_ok

    def _safely_exit(self) -> None:
        if self.dodge_state == EXITING:
            self.dodge_state, self.dodge_type = INACTIVE, Def.NONE
            self._strafe_locked = None
        if self.attack_state == EXITING:
            self.attack_state, self.attack_type = INACTIVE, Atk.NONE

    # --------------------------------------------------------------- main tick
    def observe(self, p: Character, e: Character, now_ms: float) -> None:
        """Keep rolling memories current while the human is playing."""
        self.history.push_distance(G.legacy_distance(p, e), now_ms)

    def ghost(self, xy, now_ms: float) -> str:
        """The opponent we were fighting has vanished from the character table (see GHOST_*)."""
        self._ghost_until, self._ghost_xy, self._ghost_h_t = now_ms + GHOST_MS, xy, -1e9
        return (f"our opponent vanished mid-round: not standing still for it - running for open floor, away "
                f"from where they were, for up to {GHOST_MS / 1000:.0f} s")

    def ghost_off(self) -> None:
        self._ghost_until = -1e9

    def ghost_on(self) -> bool:
        return self.now < self._ghost_until and self._ghost_xy is not None

    def _ghost_run(self, p, pad) -> None:
        gx, gy = self._ghost_xy
        if self.now - self._ghost_h_t > 400 or self._ghost_h is None:
            self._ghost_h_t = self.now
            away = math.atan2(p.loc_x - gx, p.loc_y - gy)
            walls = self._walls(p)
            best, score = away, -1e9
            if walls is not None:
                for k in range(16):
                    h = away + k * math.pi / 8
                    room = walls.free_run(p.loc_x, p.loc_y, h, limit=10.0)
                    sc = room + 3.0 * math.cos(h - away) + (1.0 if self._ghost_h is not None
                                                             and abs(math.remainder(h - self._ghost_h, math.tau)) < 0.5 else 0.0)
                    if room >= 1.5 and sc > score:
                        best, score = h, sc
            self._ghost_h = best
        if p.locked_on and (self.now % 400.0) < 40.0:
            pad.buttons |= R3                      # unlocked: run free
        self._set_stick(pad, self.steer.stick_for_heading(self._ghost_h, self.cam_yaw, magnitude=1.0))
        self._sprint(pad)

    def reset_routines(self) -> None:
        """Drop any half-finished input sequence (e.g. when control changes hands)."""
        self.dodge_state, self.dodge_type = INACTIVE, Def.NONE
        self.attack_state, self.attack_type = INACTIVE, Atk.NONE
        self._pivot_angle = self._pivot_behind_t = None

    def tick(self, p: Character, e: Character, cam_yaw: float, now_ms: float, pad) -> None:
        self._tick(p, e, cam_yaw, now_ms, pad)
        self.now = now_ms
        self._bs_immune_tune(p, pad)               # wake-up kicks on the edge of their immunity
        self._drive_items(p, pad)                  # item switching: independent of everything above

    def _tick(self, p: Character, e: Character, cam_yaw: float, now_ms: float, pad) -> None:
        if now_ms - getattr(self, "_last_tick_ms", now_ms) > PAUSE_FORGET_MS:
            # we weren't ticking (round-end ritual, heal, dugout trip...): the backstab / knockdown
            # we remember is stale. Live 2026-11-25: after the bow it "landed" the previous round's
            # backstab, thought they were down, and glued to a jogging ornshtein's back for 7 s.
            self._was_backstabbing, self._dn, self._edown = False, None, None
            self._immune_until, self._imm_edge, self._imm_try = -1e9, None, None
        self._last_tick_ms = now_ms
        self.now, self.cam_yaw = now_ms, cam_yaw
        self.threat.push(now_ms, p.loc_x, p.loc_y, p.rotation_raw, e.loc_x, e.loc_y, e.rotation_raw)
        # their reach: learned per weapon and per attack from where their hits landed (the C
        # used a flat 6 m, so the bot rolled from swings that could never reach it)
        p.weapon_range = self.cfg.player_weapon_range
        e.weapon_range = self._enemy_reach(e)
        if e.animation_type != self._e_anim_last:
            if e.animation_type in T.ATTACK_ANIM or e.animation_type in LUNGE_ANIM:
                self._atk_start_d = G.distance(p, e)      # where this attack started
            fam = PROJ_FAMILY.get(e.animation_type)
            if fam and PROJ_FAMILY.get(self._e_anim_last) != fam and self._they_face_us(p, e, AIM_CONE_DEG):
                # a new cast aimed at us: when will it land?
                late = 0.5 if e.animation_type in PROJ_CAST_PHASE else 0.0
                self._proj = {"t0": now_ms - late * 1000, "fam": fam, "rolled": False}
            self._e_anim_last = e.animation_type
        self.history.push_distance(G.legacy_distance(p, e), now_ms)
        self._max_hp = max(self._max_hp, p.hp)
        if self._last_hp is not None and 0 < p.hp < self._last_hp and e.animation_type in T.ATTACK_ANIM:
            self.hits.record(e.r_weapon, e.animation_type, self._last_hp - p.hp)
            if self._proj is not None and self._proj["fam"] == "sorcery":
                # learn when sorceries really land (release = time to hit - travel)
                obs = (now_ms - self._proj["t0"]) / 1000 - G.distance(p, e) / PROJ_SPEED_MPS["sorcery"]
                if 0.4 < obs < 2.0:
                    self.hits.record_value("proj_release:sorcery", obs)
                self._proj = None
            if self._atk_start_d is not None and e.animation_type not in PROJECTILE_ANIM:
                self.hits.record_reach_start(e.r_weapon, e.animation_type, self._atk_start_d,
                                             e.anim_id)
            self._last_damage_t = now_ms
            if (self._bait_on() and not p.in_backstab and not e.in_backstab and e.hp > 1
                    and BACKSTAB_ANIM not in (p.animation_type, e.animation_type)
                    and self._last_hp - p.hp >= PB_THROUGH_HP and now_ms >= self._pb_follow_until
                    and self._off_their_back(p, e) > STRAFE_BEHIND_DEG):
                self._roll_out_until = now_ms + BAIT_ROLL_OUT_MS     # that was the first hit: away from the second
            aid, key = current_attack(e.raw)
            if key and e.raw.get(key, 0.0) >= 0.15:
                self._hit_swing = (e.anim_id, e.animation_type)   # it landed: no dodging it after the fact
            if key and aid not in T.DODGE_TIMINGS:
                self.hits.record_hit_time(aid, e.raw.get(key, 0.0))
            if G.distance(p, e) < 6:
                self.hits.record_reach(e.r_weapon, G.distance(p, e))
            self._say(f"took {self._last_hp - p.hp} from anim {e.animation_type} "
                      f"(remembered: {self.hits.get(e.r_weapon, e.animation_type):.0f})")
        self._got_hit = self._last_hp is not None and 0 < p.hp < self._last_hp
        self._last_hp = p.hp
        self.hits.maybe_save()
        self._e_track = [x for x in self._e_track if now_ms - x[0] <= 150] + [(now_ms, e.loc_x, e.loc_y)]
        self._e_long = [x for x in self._e_long if now_ms - x[0] <= BAIT_OVEREXT_MS + 60] + [(now_ms, e.loc_x, e.loc_y)]
        self._copy_their_backstab(p, e, now_ms)
        self._lag_learn(p, e, now_ms)
        if self.kick is not None:
            res = self.kick.update(now_ms, p.animation_type)
            if res is not None:
                self._say(f"kick tuner: that kick {'landed' if res else 'missed'}")
        self._motion.append((now_ms, p.loc_x, p.loc_y, p.rotation_raw, e.loc_x, e.loc_y, e.rotation_raw))
        while self._motion and now_ms - self._motion[0][0] > MOTION_WINDOW_MS + 40:
            self._motion.popleft()
        vx, vy = self._enemy_velocity()
        # A shuffle or a turn on the spot isn't "moving again" (STATIC_GRACE_MS): live 2026-11-28 most
        # stand-stills within 4.5 m were 0.5-1.0 s between twitches, and the timer restarted every time.
        if self._holds_bow(e):
            self._bow_since = self._bow_since if self._bow_since is not None else now_ms
            self._bow_seen_t = now_ms
        else:
            self._bow_since = None
        if e.sub != Sub.NEUTRAL:
            self._static_since = self._moving_since = None
        elif math.hypot(vx, vy) < 0.8:
            self._static_since = self._static_since or now_ms
            self._moving_since = None
        else:
            self._moving_since = self._moving_since or now_ms
            if now_ms - self._moving_since >= STATIC_GRACE_MS:
                self._static_since = None
        corner_d = self._corner_dist(p, e)
        if corner_d is not None and corner_d <= CORNER_M:
            self._corner_since = self._corner_since or now_ms
        elif corner_d is None or corner_d > CORNER_M + KNIFE_LEFT_M:
            self._corner_since = None
        self._sprint_req = False
        if self._e_prev is not None and 0 < now_ms - self._e_prev[0] < 200:
            dt = (now_ms - self._e_prev[0]) / 1000.0
            vx, vy = (e.loc_x - self._e_prev[1]) / dt, (e.loc_y - self._e_prev[2]) / dt
            if math.hypot(vx, vy) < 12.0:                 # not a teleport / target switch
                self._e_vel = (0.6 * self._e_vel[0] + 0.4 * vx, 0.6 * self._e_vel[1] + 0.4 * vy)
        self._e_prev = (now_ms, e.loc_x, e.loc_y)
        # how long they stay down, to kick on the frame they're up
        e_down = (e.in_backstab or e.sub == Sub.POISE_BROKEN) and e.hp > 1
        if e_down and self._edown is None:
            kind = "bs" if (p.animation_type == BACKSTAB_ANIM or self._was_backstabbing) else "stun"
            self._edown = (kind, now_ms)
        elif not e_down and self._edown is not None:
            kind, t0 = self._edown
            if 200 < now_ms - t0 < 6000:
                self.hits.record_value(f"wake_ms:{kind}", now_ms - t0, keep=0.7)
            self._edown = None
        self._shield_hist.append((now_ms, e.animation_type in SHIELD_ANIMS))
        while self._shield_hist and now_ms - self._shield_hist[0][0] > TURTLE_MS:
            self._shield_hist.popleft()
        # oki: our backstab just ended (they're on the floor), or our kick connected
        if self._tank_pending is not None:
            t0, foe = self._tank_pending
            worked = p.animation_type == BACKSTAB_ANIM
            if worked or now_ms - t0 > TANK_EVAL_MS:
                key = f"tank_bs:{foe}"
                self.hits.record_value(key, 1.0 if worked else 0.0, keep=TANK_RATE_KEEP)
                self._tank_pending = None
                self._say(f"tank vs {foe}: {'backstab' if worked else 'no backstab'} "
                          f"(tanks turning into backstabs: {self.hits.value(key, TANK_PRIOR):.0%})")
        self._score_kick_punish(p, now_ms)
        if p.hp <= 1 or e.hp <= 1:
            self._round_bs = 0                         # round over
        if p.animation_type == BACKSTAB_ANIM and not self._was_backstabbing:
            self._bs_hp0 = e.hp
            self._bs_t0 = now_ms
        if p.animation_type == BACKSTAB_ANIM:
            self._was_backstabbing = True
        elif self._was_backstabbing and getattr(self, "_bs_hp0", 0) - e.hp >= 200:
            # a real one (it took HP off them - not a double backstab or a whiff)
            self._round_bs += 1
            if self._round_bs >= 2:
                n = self.learner.bonus(SECOND_BS_BONUS)
                self._say(f"backstab number {self._round_bs} this round: +{SECOND_BS_BONUS} to {n} choice(s) being scored")
        if p.animation_type == BACKSTAB_ANIM:
            pass
        elif self._was_backstabbing:
            self._was_backstabbing = False
            self._oki_until = now_ms + OKI_AFTER_BS_MS
            self._dn = {"kind": "bs", "t0": now_ms, "sig": self._sig(e), "settle": now_ms,
                        "edge": self._bs_t0 + self._bs_immune_ms()}
            self._say("backstab landed: oki (next attempt is a stance cancel)")
        # getting up from their backstab / a knockdown / a stagger: R1 there gets punished
        # (recordings to 2026-11-23: R1 within 1.5 s of 15 of 38 wake-ups, hit after 9 of them)
        down = self.is_down(p)
        if self._was_down and not down and now_ms - self._toggle_escape_t > 600:
            self._woke_t = now_ms              # (a toggle-escaped stun isn't a wake-up: kick away)
        self._was_down = down
        if down and self.in_attack() and self.attack_type in R1_ATTACK_TYPES:
            self.attack_state, self.attack_type = INACTIVE, Atk.NONE   # no queued R1 for the way up
        # a clean kick (took HP, their shield wasn't up): race for their back
        kicking = p.animation_type in KICK_ANIMS
        if kicking and not self._kick_anim:
            self._kick_watch = (now_ms, e.hp, e.animation_type in SHIELD_ANIMS)
            if self.on_rock:
                self._say("kicked on the rock: holding the spot (no race round them up here)")
            else:
                # kick > unlock > block+sprint > circle > backstab: one motion (user, 2026-11-24)
                self._kick_race_until = now_ms + KICK_RACE_MS
                self._chain_until = now_ms + KICK_RACE_MS
                self._override_low_priority()
                self._say("kicked: unlock, block + sprint, round to their back")
        self._kick_anim = kicking
        if self._kick_watch is not None:
            t_k, hp_k, shield = self._kick_watch
            shield = shield or e.animation_type in SHIELD_ANIMS
            self._kick_watch = (t_k, hp_k, shield)
            if 0 < hp_k - e.hp < 300 and e.hp > 1:
                self._kick_watch = None
                if shield:
                    self._say("kick landed on their shield: no race")
                elif self.on_rock:
                    self._say(f"kick landed clean ({hp_k - e.hp} dmg) on the rock: holding the spot")
                else:
                    self._kick_race_until = now_ms + KICK_RACE_MS
                    self._override_low_priority()
                    self._dn = {"kind": "stun", "t0": now_ms, "sig": None, "settle": now_ms + DOWN_SETTLE_MS}
                    self._say(f"kick landed clean ({hp_k - e.hp} dmg): racing for their back")
            elif now_ms - t_k > KICK_HIT_WINDOW_MS:
                self._kick_watch = None
        if (now_ms - self._kick_t < 1000 and e.sub == Sub.POISE_BROKEN
                and self._oki_until < now_ms):
            self._kick_t = -1e9
            if self.cfg.backstab_only:
                # missed the backstab but the kick landed: straight back in for another one,
                # kick input again (user, 2026-11-23); the instinct pivots / backstabs from here
                self._say("kick landed (no backstab): going for the back again")
            else:
                self._oki_until = now_ms + OKI_AFTER_KICK_MS
                self._say("kick connected: oki")
        self._watch_down(e)
        self._watch_poison(e)
        self._watch_homing(p, e, now_ms, self._got_hit)
        self._watch_patterns(p, e, now_ms)
        self._pb_rel_watch(p, e)
        self._pb_watch(p)
        self._jump_watch_tick(e)
        self.learner.update(now_ms, p.hp, e.hp, p.animation_type == BACKSTAB_ANIM,
                            e.animation_type == BACKSTAB_ANIM, stunned=self.is_down(p))
        for line in self.learner.log:
            self._say(line)
        self.learner.log.clear()
        pad.reset()
        # forget the swing we dodged once it's over (or a different one started)
        if self._dodged_swing and (e.sub >= Sub.ACTIVE_HURTBOX_OVER
                                   or (e.anim_id, e.animation_type) != self._dodged_swing):
            self._dodged_swing = None
        # ...and the response chosen for it (the next swing of the same attack is a new decision)
        if self._hit_choice and (e.sub >= Sub.ACTIVE_HURTBOX_OVER
                                 or (e.anim_id, e.animation_type) != self._hit_choice[0]):
            self._hit_choice = None
            self._outspace_swing = None
        if self._pb_swing and (e.sub >= Sub.RECOVER or (e.anim_id, e.animation_type) != self._pb_swing):
            self._pb_swing = None
        if self._hit_swing and (e.sub >= Sub.RECOVER or (e.anim_id, e.animation_type) != self._hit_swing):
            self._hit_swing = None

        if e.hp <= 0:
            # dead: nothing to fight (live, the round end takes over first; replay 2026-11-26 fed the
            # brain a dead opponent and the backstab instinct and the kick race took turns, RACE
            # restarting every tick for 6 s)
            self.reset_routines()
            return
        evading = (self.attack_type, self.attack_state, self.t_atk) if self.attack_type == Atk.EVADE else None
        self._evade_was = evading
        inst = self.instinct(p, e)
        if self.homing_active() and inst.priority == Priority.ATTACK:
            inst = Instinct()                  # homing sorcery up: no chasing backstabs, get away
            if evading is not None and self.attack_type != Atk.EVADE:
                # the instinct cancelled the evade for the attack we just dropped: put it back
                # (replay: EVADE restarted every tick, 938 restart bursts)
                self.attack_type, self.attack_state, self.t_atk = evading
        self.last_instinct = inst
        atk_choice = self.attack_mind(p, e)    # attack mind first; defense mind may override
        def_choice, bs_cancel = self.defense_mind(p, e)
        if self._back_turned:
            def_choice, bs_cancel = Def.NONE, False     # their back's to us: no backing off
        if bs_cancel and not self.waking_up():
            atk_choice = Atk.GHOST_HIT
        if self._jab_now:
            self._jab_now = False
            atk_choice = Atk.PUNISH
        if self._poke_ok(p, e, atk_choice):
            atk_choice = Atk.POKE
        archer = self._archer(e)
        low_for = lambda a: p.stamina < (ATTACK_STAMINA if a == Atk.BACKSTAB or (archer and a == Atk.GHOST_HIT)
                                         else POKE_STAMINA)
        if inst.priority == Priority.ATTACK and inst.attack in R1_ATTACK_TYPES and low_for(inst.attack):
            inst = Instinct()              # not enough stamina to swing and still roll
        if atk_choice in R1_ATTACK_TYPES and low_for(atk_choice):
            atk_choice = Atk.SPACE
        if self.waking_up():
            # never R1 on wake-up (user, 2026-11-23): drop every R1 choice before attack()
            # sees it (converting it there would restart SPACE every tick)
            # ...except the backstab kick into a window that's open right now (user 2026-11-25:
            # 124 windows that day went unpressed for the wake-up rule alone)
            if (inst.priority == Priority.ATTACK and inst.attack in R1_ATTACK_TYPES
                    and not (inst.attack == Atk.BACKSTAB and self._bs_ready(p, e, G.distance(p, e)))):
                inst = Instinct()
            if atk_choice in R1_ATTACK_TYPES:
                atk_choice = Atk.SPACE
        elif self.now - self._disengage_t < 50 and atk_choice == Atk.NONE:
            atk_choice = Atk.SPACE
        if self._dn is not None:
            # they're down / backstab-immune: no R1 of any kind (603 went in like that); wait at
            # their back for the moment they're up
            if inst.priority == Priority.ATTACK and inst.attack in R1_ATTACK_TYPES:
                inst = Instinct()
            if atk_choice in R1_ATTACK_TYPES:
                # (OKI only when OKI would run: otherwise it quit at once and restarted every tick)
                atk_choice = Atk.OKI if self._they_are_down(p, e) else Atk.NONE
        roll_tail = self._roll_tail(p)
        if roll_tail:
            # end of our roll: decide now and steer, but an R1 here is a rolling attack - those
            # wait the few frames for the game's ready flag
            if inst.priority == Priority.ATTACK and inst.attack in R1_ATTACK_TYPES:
                inst = Instinct()
            if atk_choice in R1_ATTACK_TYPES:
                atk_choice = Atk.NONE
        if self.slowed:
            inst, atk_choice, def_choice = self._no_rolls_slowed(p, e, inst, atk_choice, def_choice)
        if self.on_rock:
            # up on a rock: no rolls / strafes / back-offs (they ran him off it) - guard and kick only
            def_choice = Def.NONE
            if inst.priority == Priority.DODGE or (inst.priority == Priority.ATTACK
                                                   and inst.attack not in (Atk.BACKSTAB, Atk.KICK)):
                inst = Instinct()
            if atk_choice not in (Atk.KICK, Atk.BACKSTAB, Atk.NONE):
                atk_choice = Atk.NONE
        if inst.priority == Priority.ATTACK and def_choice in (Def.COUNTER_STRAFE_LEFT,
                                                               Def.COUNTER_STRAFE_RIGHT):
            def_choice = Def.NONE   # we're the one in backstab position: don't strafe away

        if inst.priority == Priority.DODGE or self.in_dodge() or def_choice != Def.NONE:
            self.dodge(p, e, inst, def_choice, pad)
        # The C only entered attack() when a *mind* picked an attack, so instinct
        # decisions (take this backstab, two-hand) silently did nothing unless the
        # net happened to fire too. Instinct attacks count here.
        wants_attack = atk_choice != Atk.NONE or inst.priority == Priority.ATTACK
        if self.in_attack() or (wants_attack and def_choice == Def.NONE):
            self.attack(p, e, inst, atk_choice, pad)
        if self._ready_stance(p, e, pad):
            self._sprint_req = False           # (stick centred for the kick: no sprint push)
        if roll_tail and not self.in_dodge():
            self._sprint_req = False           # no sprint B until the roll lets go
        # sprint guard: 2026-11-23 ~3.5 rolls/min came from sprints cut short (B released early
        # = a roll). Once sprinting, keep B held SPRINT_HOLD_MS unless a roll is wanted anyway.
        if self._sprint_req:
            self._sprint_since = self._sprint_since or now_ms
        elif self._sprint_since is not None:
            if now_ms - self._sprint_since < SPRINT_HOLD_MS and not pad.buttons & R1:
                pad.buttons |= CIRCLE
            else:
                self._sprint_since = None
        pushed = abs(pad.lx - MIDDLE) > 3000 or abs(pad.ly - MIDDLE) > 3000
        if (not pushed and not pad.buttons & (CIRCLE | R1 | R2 | SQUARE | CROSS) and self._sprinting()
                and self.in_attack() and self.attack_type in STORE_ROUTINES and not self.in_dodge()
                and self._prev_out & CIRCLE and not self.slowed):
            self._store_since = self._store_since or now_ms
            if now_ms - self._store_since < STORE_MAX_MS:
                pad.buttons |= CIRCLE              # stick centred: keep the sprint stored
        else:
            self._store_since = None
        if roll_tail and not self.in_dodge():
            # stick (and lock toggle) only until the roll lets go: B there queues another roll,
            # R1 a rolling attack (replay: the old code pressed B/R1 on 456 roll-tail ticks)
            pad.buttons &= R3
            self._sprint_since = None
        if p.animation_type in KICK_ANIMS and not (self.in_dodge() and self._dodge_for_attack):
            pad.buttons &= ~CIRCLE             # our kick: B here is a roll (user: never, unless dodging)
            self._sprint_since, self._sprint_req = None, False
        if self.in_dodge() and self._roll_from_sprint and now_ms - self.t_def < SPRINT_ROLL_GAP_MS:
            pad.buttons &= ~CIRCLE             # the sprint's B up for a frame: the roll is a fresh tap
            self._sprint_since = None
        # block whenever a sprint gets going: B down with the stick pushed, or the stick pushed
        # again with the sprint stored (user: "You still have to block when initiating the forward
        # movement in sprint")
        pushed = abs(pad.lx - MIDDLE) > 3000 or abs(pad.ly - MIDDLE) > 3000
        if (pad.buttons & CIRCLE and pushed and not pad.buttons & (R1 | R2)
                and (not self._prev_out & CIRCLE or not self._prev_pushed)):
            self._sprint_block_until = now_ms + RACE_BLOCK_MS
        # (not right behind them: the kick needs the guard down - a sprint's block there turned the
        # kick into a plain R1 or nothing; see KICK_GUARD_DOWN_MS)
        d_now = G.distance(p, e)
        at_back = self.cfg.backstab_only and d_now <= KICK_CLEAR_M and G.backstab_state(p, e, d_now) >= 1
        if (now_ms < self._sprint_block_until and pad.buttons & CIRCLE and not pad.buttons & (R1 | R2)
                and not at_back):
            pad.buttons |= L1
        self._prev_pushed = pushed
        # never a jump: a fresh B press mid-sprint goes out with block held first (see TAP_*)
        if (self._tap_guard_t is None and pad.buttons & CIRCLE and not self._prev_out & CIRCLE
                and not self._prev_out & L1 and self._sprinting()):
            self._tap_guard_t = now_ms
        if self._tap_guard_t is not None:
            tg = now_ms - self._tap_guard_t
            if tg < TAP_BLOCK_FIRST_MS:
                pad.buttons = (pad.buttons | L1) & ~CIRCLE
            elif tg < TAP_BLOCK_FIRST_MS + TAP_PRESS_MS:
                pad.buttons |= L1 | CIRCLE
            elif tg < TAP_BLOCK_FIRST_MS + TAP_PRESS_MS + TAP_BLOCK_AFTER_MS:
                pad.buttons |= L1
            else:
                self._tap_guard_t = None
        self._prev_out = pad.buttons
        if pad.buttons & CIRCLE:               # sprint detection (rolls out of a sprint hold block)
            self._b_held_since = self._b_held_since or now_ms
        else:
            if self._b_held_since is not None and now_ms - self._b_held_since >= SPRINT_B_MS:
                self._sprint_end_t = now_ms
            self._b_held_since = None
        it = self.items
        # Back to the soapstone - but only at home, where it's needed for the sign. Summoned, stay on
        # the trinket: live 2026-11-25 the three d-pad presses back to the soapstone after every trip
        # into the arena lost one press each time, and the next trip out used the soapstone ("he's
        # flubbing the traversal trinket in between rounds").
        if (it is not None and it.n_items > 0 and it.cycles % it.n_items != 0 and not it.active
                and not getattr(it, "summoned_now", False) and not getattr(self, "items_locked", False)
                and not (self.in_attack() and self.attack_type == Atk.KNIVES)):
            it.restore_soapstone(now_ms, pad, p.animation_type == 0 and p.sub in (Sub.NEUTRAL, Sub.RECOVER))   # cut-short knives: soapstone
        if self._was_down:
            # down (their backstab, kickstun, stagger): hold block, we come up facing them
            # faster (user, 2026-11-23)
            pad.buttons |= L1
        else:
            self._wait_out = None
        self._watch_slowed(p, e, pad)
        if self.slowed and pad.buttons & CIRCLE and not self._prev_circle:
            pad.buttons &= ~CIRCLE              # no new B press while slowed (a roll / backstep)
        self._prev_circle = bool(pad.buttons & CIRCLE)
        self._no_skid(pad)
        centred = abs(pad.lx - MIDDLE) < 2000 and abs(pad.ly - MIDDLE) < 2000
        if centred and not self._stick_centred_prev:
            self._stick_centred_since = self.now
        self._stick_centred_prev = centred
        if pad.buttons & L1:
            self._l1_out_t = self.now
        self._stun_escape(p, pad)
        self._safely_exit()

    def _no_skid(self, pad) -> None:
        """At a sprint the stick's direction turns at SKID_TURN_DPS at most (see SKID_*): no skid.
        A reference heading follows what the routines ask for at that rate; what's sent stays within
        SKID_FREE_DEG of it."""
        dx, dy = pad.lx - MIDDLE, pad.ly - MIDDLE
        mag = math.hypot(dx, dy)
        prev_out, self._prev_out_skid = self._prev_out_skid, pad.buttons
        if mag < 3000:
            self._stick_snap = False
            if self._skid_h is not None and self.now - self._skid_h[1] > SKID_RESET_MS:
                self._skid_h = None
            return
        h = math.atan2(dx, dy)
        if pad.buttons & CIRCLE:
            self._skid_b_t = self.now
        prev = self._skid_h
        snap, self._stick_snap = self._stick_snap, False
        # (snap: the ghost turn inside his own attack - no skid there, and its flick is one frame)
        free = (snap or prev is None or self.now - self._skid_b_t > SKID_FAST_MS or pad.buttons & (R1 | R2)
                or self.in_dodge() or (pad.buttons & CIRCLE and not prev_out & CIRCLE))
        if free:
            self._skid_h = (h, self.now)
            return
        wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
        step = math.radians(SKID_TURN_DPS) * max(0.0, self.now - prev[1]) / 1000.0
        d = wrap(h - prev[0])
        ref = prev[0] + math.copysign(min(abs(d), step), d)
        self._skid_h = (ref, self.now)
        lim = math.radians(SKID_FREE_DEG)
        off = wrap(h - ref)
        if abs(off) > lim:
            h = ref + math.copysign(lim, off)
            pad.lx = int(round(MIDDLE + math.sin(h) * mag))
            pad.ly = int(round(MIDDLE + math.cos(h) * mag))

    def _stun_escape(self, p, pad) -> None:
        """Medium / heavy stun: tap d-pad left (switch left-hand weapon) inside the stun's
        weapon-switch window to get out of it (user, 2026-11-25). Last word on the d-pad."""
        w = STUN_ESCAPE.get(p.anim_id)
        if w is None:
            if self._stun is not None:
                kind = STUN_ESCAPE[self._stun[0]][0]
                self._say(f"out of the {kind} stun after {self.now - self._stun[1]:.0f} ms")
                self._stun = None
            return
        if self._stun is None or self._stun[0] != p.anim_id:
            self._stun = (p.anim_id, self.now)
            self._say(f"{w[0]} stun (a00_{p.anim_id}): left-hand switch at {w[1]}-{w[2]} ms to escape")
        t = self.now - self._stun[1]
        start = max(0.0, w[1] - STUN_ESCAPE_LEAD_MS)
        if start <= t < start + STUN_ESCAPE_HOLD_MS:
            pad.hat = DLEFT
            if self.now - self._toggle_escape_t > STUN_ESCAPE_HOLD_MS + 50:
                self._toggled_out()
            self._toggle_escape_t = self.now      # stance rule: stay 1H if we race from here

    def _toggled_out(self) -> None:
        """A toggle escape: sprint for the backstab (user 2026-11-25)."""
        self._toggle_race_until = self.now + TOGGLE_SPRINT_MS
        self._override_low_priority()
        self._say("toggle escape: sprinting for the backstab")

    # -------------------------------------------------------------- instinct
    def instinct(self, p: Character, e: Character) -> Instinct:
        d = Instinct()
        dist = G.distance(p, e)
        atk_kind = T.ATTACK_ANIM.get(e.animation_type, 0)
        self._back_turned = self._back_to_us(p, e, dist) and not self._would_kill(p, e)
        if self._back_turned:
            self._back_chase_until = self.now + 300

        # Lowest priority first; later rules overwrite earlier ones.
        # Equipment toggles get a cooldown: if the game didn't register the press (or the
        # build can't do it), the C re-pressed every 40-500 ms, toggling it on and off.
        cooled = self.now - self._last_equip_change > EQUIP_COOLDOWN_MS
        # Two-handed by default (user, 2026-11-23), whenever out of their reach - except after a
        # toggle escape while racing for the back: the toggle got us to max speed faster (like
        # block does), so stay one-handed for that race.
        toggled_racing = (self.now - self._toggle_escape_t < TOGGLE_RACE_MS
                          and self.in_attack() and self.attack_type in (Atk.RACE, Atk.PIVOT_BS))
        if (cooled and self.cfg.prefer_two_hand and not p.two_handing and not toggled_racing
                and dist > e.weapon_range + 0.5 and e.sub not in (Sub.WINDUP, Sub.WINDUP_CLOSING,
                                                                 Sub.ACTIVE_DURING_HURTBOX)):
            d = Instinct(Priority.ATTACK, attack=Atk.TWO_HAND)
        if cooled and self.cfg.switch_off_fists and p.l_weapon == FISTS and dist > e.weapon_range * 1.75:
            d = Instinct(Priority.ATTACK, attack=Atk.SWITCH_WEAPON)

        # Long windup: race round them for the backstab during the startup (see LONG_WINDUP_S).
        left = self._windup_left(e)
        sig = "cast" if e.animation_type in CAST_ANIMS else (e.anim_id, e.animation_type)
        if left is None or (self._lw is not None and self._lw != sig):
            self._lw = None
        if (self._lw is None and left is not None and left >= LONG_WINDUP_S and dist <= LONG_WINDUP_RACE_M
                and self.cfg.backstab_only and not (self.cfg.bs_sprint_only and dist < self._spacing_reach(e)) and not self._back_turned and not self.is_down(p)
                and not p.in_backstab and not e.in_backstab and not self.waking_up()
                and p.stamina >= ROLL_STAMINA and not self.homing_active()
                and (self._walls(p) is None or self._walls(p).behind_reachable(e))):
            self._lw = sig
            self._say(f"long windup ({left:.2f}s to the hit, {dist:.1f} m): racing for their back")
        lw_racing = self._lw is not None
        if (lw_racing and self._hit_choice is not None and self._hit_choice[1] == "strafe"
                and self._hit_choice[0] == (e.anim_id, e.animation_type)):
            lw_racing = False                      # this swing's getting the locked-on strafe backstab
        in_front = self._they_face_us(p, e, WINDUP_FRONT_DEG)

        if dist <= e.weapon_range and not p.in_backstab and not e.in_backstab and not self._back_turned:
            about_to_hit = (
                (atk_kind == 3 and e.sub <= Sub.ACTIVE_DURING_HURTBOX) or
                (atk_kind in (2, 4) and Sub.WINDUP_CLOSING <= e.sub <= Sub.ACTIVE_DURING_HURTBOX)
            )
            if about_to_hit and lw_racing and not in_front:
                about_to_hit = False               # racing round a long windup: beside / behind, it misses
            swing = (e.anim_id, e.animation_type)
            if about_to_hit and swing == self._pb_swing:
                about_to_hit = False               # it has landed on the guard: nothing more to answer
            if about_to_hit and swing == self._hit_swing:
                about_to_hit = False               # it has landed on us: a roll now dodges nothing (user
                                                   # 2026-11-27: "stop rolling at nothing")
            if about_to_hit and self._wave_r2(e):
                about_to_hit = False               # a wave swing: the roll is for the wave (below)
            if (about_to_hit and self.cfg.perfect_block and self.cfg.backstab_only
                    and not self._would_kill(p, e) and self._bs_before_block(p, e, dist)):
                # a backstab's on: no block - and no roll either (live 2026-11-26: with the block ruled
                # out for the backstab he rolled instead, 49 times in 13 rounds, and lost the back anyway)
                about_to_hit = False
            if (atk_kind in (2, 4, 5) and e.sub <= Sub.ACTIVE_DURING_HURTBOX and swing != self._pb_swing
                    and e.animation_type not in KICK_ANIMS and self._spear_block(p, e)
                    and self._they_face_us(p, e, SPEAR_CONE_DEG)
                    and not self._bs_before_block(p, e, dist)
                    # (one dodge per swing: already dodged, the block can't start - see their kick below)
                    and (swing != self._dodged_swing
                         or (self.in_dodge() and self.dodge_type == Def.PERFECT_BLOCK))
                    # (a swing already being answered another way - a strafe kept going from nearly
                    # behind them - stays that way: taking it over cancelled and restarted the strafe
                    # every tick, replay 2026-11-26)
                    and (self._hit_choice is None or self._hit_choice[0] != swing
                         or self._hit_choice[1] == "pblock")):
                # their spear: the perfect block, from the windup on - then their back (SPEAR_* above)
                about_to_hit = False
                if not (self.in_dodge() and self.dodge_type == Def.PERFECT_BLOCK):
                    self._override_low_priority()
                d = Instinct(Priority.DODGE, defense=Def.PERFECT_BLOCK)
                if self._hit_choice is None or self._hit_choice[0] != swing:
                    self._hit_choice = (swing, "pblock")
                    foe_, atype_ = self.foe, e.animation_type
                    band_ = "near" if dist <= 1.5 else "mid" if dist <= 2.5 else "far"
                    self._say(f"their spear ({atype_}, {dist:.1f} m): perfect block, then their back")
                    self.learner.begin(self.now, ([f"hit:{foe_}:{atype_}:{band_}", f"hit:{foe_}:{atype_}"] if foe_ else [])
                                       + [f"hit:*:{atype_}:{band_}", "hit:*"], "pblock", p.hp, e.hp,
                                       f"their {atype_} ({band_}, spear)")
            # Tank only when we can do something with it (pivot / punish range). Live
            # 2026-11-23 it "tanked" a 287-damage hit from 4.1 m four times: stood there and
            # took it, with nothing to follow up with.
            # once backing out of this swing, stick with it (live: decided to back out, then rolled a tick
            # later as the time left shrank, and got hit anyway)
            walls = self._walls(p)
            back_to_wall = walls is not None and not walls.behind_reachable(e)
            # The response is learned per opponent and attack (outcomes.py, user 2026-11-26: "he's just
            # falling for the same old tricks over and over"): pick one of the allowed responses, once
            # per swing; the priors are the old order (outspace > strafe backstab > roll).
            if (atk_kind in (2, 4, 5) and e.sub <= Sub.WINDUP_CLOSING
                    and self._strafe_on_sight(p, e, dist, swing, back_to_wall)):
                about_to_hit = True                # their windup's showing: the poise backstab starts now
            if (about_to_hit and e.animation_type in KICK_ANIMS and p.sub != Sub.POISE_BROKEN
                    and (p.two_handing or is_weapon_shield(p.l_weapon))
                    and not self._bs_before_block(p, e, dist)):
                about_to_hit = False               # their kick: perfect block, nothing else
                # (one dodge per swing: with this kick already dodged the block can't start, and asking
                # for it anyway dropped the run for their back every tick - replay 2026-11-26)
                if (e.dodge_time_remaining is not None and e.dodge_time_remaining <= KICK_BLOCK_S
                        and swing != self._pb_swing
                        and (swing != self._dodged_swing
                             or (self.in_dodge() and self.dodge_type == Def.PERFECT_BLOCK))):
                    if not (self.in_dodge() and self.dodge_type == Def.PERFECT_BLOCK):
                        self._override_low_priority()
                    d = Instinct(Priority.DODGE, defense=Def.PERFECT_BLOCK)
                    if self._said_swing != swing:
                        self._said_swing = swing
                        self._say(f"their kick ({dist:.1f} m, {e.dodge_time_remaining:.2f}s): blocking it")
            strafing = self.in_attack() and self.attack_type == Atk.STRAFE_BS
            if (about_to_hit and strafing and not (self._hit_choice is not None and self._hit_choice[0] == swing)
                    and (self._off_their_back(p, e) <= STRAFE_KEEP_DEG or self._fast_blade(e))
                    and (self._off_their_back(p, e) <= STRAFE_BEHIND_DEG or self._tank_pays(p, e))
                    and not self._would_kill(p, e)
                    and e.hp > 1 and not back_to_wall):
                # their follow-up swing, and he's already round their side: keep going for the back
                self._hit_choice = (swing, "strafe")
                self._say(f"their follow-up {e.animation_type}: already {self._off_their_back(p, e):.0f} deg off "
                          "their back - keeping the strafe backstab going")
            resp = self._hit_response(p, e, dist, swing, back_to_wall) if about_to_hit else None
            can_out = resp == "outspace"
            tank = self._can_tank(p, e, gates=False) if resp == "strafe" else 0.0
            if resp == "strafe" and strafing and not tank:
                tank = 0.1                         # (the hit's landed and used the poise: same swing, carry on)
            if tank and back_to_wall and self.cfg.backstab_only:
                # their back's against the wall now and this build doesn't trade R1s: the trade was asked
                # for and dropped every tick (replay 2026-11-26) - dodge it instead
                tank = 0.0
            if tank and dist > STRAFE_BS_QUIT_M and not back_to_wall:
                # they've moved out past where the strafe quits: asking for it again started and dropped
                # it every tick (replay 2026-11-26, 23 bursts in one recording) - dodge this one instead
                tank = 0.0
            if resp == "pivot":
                if self.attack_type != Atk.PIVOT_BS:
                    self._override_low_priority()
                d = Instinct(Priority.ATTACK, attack=Atk.PIVOT_BS)
                about_to_hit = False
            elif resp == "pblock":
                if not (self.in_dodge() and self.dodge_type == Def.PERFECT_BLOCK):
                    self._override_low_priority()
                d = Instinct(Priority.DODGE, defense=Def.PERFECT_BLOCK)
                about_to_hit = False
            if about_to_hit and swing != self._said_swing:
                self._said_swing = swing
                if tank:
                    self._say(f"incoming hit: anim type {e.animation_type}, can't outspace it, {tank:.1f} poise dmg "
                              f"vs our {p.poise:.0f}: tanking it, strafing round to their back (locked on)")
                else:
                    self._say(f"incoming hit: anim type {e.animation_type}, sub {e.sub.name}, "
                              f"{e.dodge_time_remaining:.2f}s left")
            if tank:
                if self._tank_pending is None and self.foe:
                    self._tank_pending = (self.now, self.foe)
                target = Atk.PUNISH if back_to_wall else Atk.STRAFE_BS
                # (an R1 trade that the tick will drop - our roll's tail, getting up, they're down, no
                # stamina - mustn't cancel what's running: it restarted SPACE every tick, replay 2026-11-26)
                r1_dropped = target in R1_ATTACK_TYPES and (
                    self.waking_up() or self._dn is not None or self._roll_tail(p) or p.stamina < POKE_STAMINA)
                if not r1_dropped:
                    if self.attack_type != target:     # don't cancel the strafe / trade we're tanking for
                        self._override_low_priority()
                    # (their back against the wall: no getting behind them - a non-backstab build trades)
                    d = Instinct(Priority.ATTACK, attack=target)
                about_to_hit = False
            if about_to_hit and can_out:
                # outspace it (user 2026-11-26: "he should outspace everything unless he's racing for
                # a backstab"): back out of their reach instead of rolling or racing through it
                if self._said_race != swing:
                    self._said_race = swing
                    self._say(f"incoming hit ({dist:.1f} m, {e.dodge_time_remaining:.2f}s): backing out of their reach")
                if self.attack_type != Atk.SPACE:
                    self._override_low_priority()
                self._probe_until = 0.0            # (no stepping into their range now)
                self._next_probe_at = self.now + 1500.0
                self._outspace_swing = swing
                d = Instinct(Priority.ATTACK, attack=Atk.SPACE)
                about_to_hit = False
            if about_to_hit and swing == self._dodged_swing and not self.in_dodge():
                # already dodged this swing: don't cancel what we're doing every tick for a
                # dodge that won't start (it restarted the kick-chain race every tick)
                about_to_hit = False
            if about_to_hit:
                self._override_low_priority()
                d = Instinct(Priority.DODGE)
                # (metal-crow's toggle escape - d-pad left whenever poise-broken with their next
                # hit 0.2-0.3 s out - is gone: it fired in light stuns, which have no window, and
                # in kickstuns at random times (65 times in the recordings, none in a window; user
                # 2026-11-25). Stuns that can be escaped are handled by _stun_escape.)
                if p.sub != Sub.POISE_BROKEN:
                    last = self._last_self()
                    if (dist <= 3 and REVERSE_ROLL_TOTAL_S < e.dodge_time_remaining and
                            (last != ("def", Def.REVERSE_ROLL_BS) or
                             REVERSE_ROLL_TOTAL_S + 0.3 > e.dodge_time_remaining)):
                        d.defense = Def.REVERSE_ROLL_BS
                        walls = self._walls(p)
                        if walls is not None and walls.free_run(
                                p.loc_x, p.loc_y, G.heading_to(p, e) + math.pi) < 1.5:
                            d.defense = Def.STANDARD_ROLL      # wall behind: roll sideways
                    elif (0 < e.dodge_time_remaining < 0.15 and
                          (p.two_handing or is_weapon_shield(p.l_weapon)) and p.sub == Sub.NEUTRAL):
                        d.defense = Def.PERFECT_BLOCK
                    else:
                        d.defense = Def.STANDARD_ROLL
                if self._last_self() == ("def", Def.TOGGLE_ESCAPE):
                    d.defense = Def.STANDARD_ROLL   # they're comboing: get out
            elif (atk_kind == 1 or (atk_kind in (2, 4) and e.sub == Sub.WINDUP)) and d.priority < Priority.DODGE:
                d = Instinct(Priority.DELAY)       # (not over a poise backstab started on sight)
        wave_swing = (e.anim_id, e.animation_type)
        if self._wave_swing is not None and self._wave_swing != wave_swing:
            self._wave_swing = None
        left = e.dodge_time_remaining
        if (self._wave_r2(e) and self._wave_swing != wave_swing and left is not None
                and -WAVE_LATE_S <= left <= WAVE_ROLL_AT_S and dist <= WAVE_REACH_M
                and self._they_face_us(p, e, WAVE_CONE_DEG) and not self.is_down(p)
                and not p.in_backstab and not e.in_backstab and p.sub != Sub.POISE_BROKEN
                and p.sub >= Sub.LOCK_IN and p.stamina >= ROLL_STAMINA and not self.in_dodge()):
            self._override_low_priority()
            if not self.in_any():                  # (a swing of ours we're committed to: nothing to do)
                self._wave_swing = wave_swing
                self._wave_heading = None
                through = dist <= WAVE_THROUGH_M
                if through:
                    fx, fy = G.facing_vector(e)
                    rx, ry = fy, -fx
                    side = 1.0 if (p.loc_x - e.loc_x) * rx + (p.loc_y - e.loc_y) * ry >= 0 else -1.0
                    walls = self._walls(p)
                    for sd in (side, -side):
                        tx, ty = e.loc_x + rx * sd * 0.9 - fx * 1.0, e.loc_y + ry * sd * 0.9 - fy * 1.0
                        if walls is None or walls.contains(tx, ty):
                            self._wave_heading = math.atan2(tx - p.loc_x, ty - p.loc_y)
                            break
                    self._pb_follow_until = self.now + WAVE_FOLLOW_MS
                self._say(f"their wave R2 ({e.animation_type}, {dist:.1f} m, blade {left:+.2f}s): rolling "
                          + ("through the wave to their back" if self._wave_heading is not None
                             else "off its line"))
                d = Instinct(Priority.DODGE, defense=Def.STANDARD_ROLL)
        if (self.now < self._pb_follow_until and d.priority < Priority.DODGE
                and not (self.in_attack() and self.attack_type in (Atk.STRAFE_BS, Atk.BACKSTAB))):
            # the hit's on the guard and L1 is up: straight round to their back (user 2026-11-26: "He
            # should waste no time going for a strafe/circle backstab after achieving the perfect block
            # unless it's too far")
            walls = self._walls(p)
            failed = self.cfg.bait and self.cfg.backstab_only and self.now - self._bait_go_t < BAIT_FAIL_MS
            if (self._chain_coming(e) or failed) and self._off_their_back(p, e) > STRAFE_BEHIND_DEG:
                self._pb_follow_until = 0.0
                self._roll_out_until = self.now + BAIT_ROLL_OUT_MS
                self._bait_go_t = -1e9
                self._say(f"blocked their {e.animation_type}"
                          + (" after going in" if failed else f", and they usually follow it up "
                             f"({self.follow_rate(e.anim_id):.0%})")
                          + ": that's the first hit - rolling away from the second, back out to the bait")
            elif (dist <= PB_STRAFE_M and e.hp > 1 and not self.is_down(p) and not p.in_backstab
                    and not e.in_backstab and not self.homing_active() and not self.in_dodge()
                    and (walls is None or walls.behind_reachable(e))):
                self._override_low_priority()
                d = Instinct(Priority.ATTACK, attack=Atk.STRAFE_BS)
        if self.now < self._roll_out_until:
            if (self.in_dodge() and self.dodge_type in ROLL_DEFS) or p.in_backstab or e.in_backstab or e.hp <= 1:
                self._roll_out_until = 0.0         # (it's going / no need)
            elif (d.priority < Priority.DODGE or d.defense == Def.PERFECT_BLOCK) and p.stamina >= ROLL_STAMINA:
                out = self._roll_out_heading(p, e)
                if out is None:
                    self._roll_out_until = 0.0     # (on a wall: no roll to get caught in - the block stays)
                    self._say("no floor to roll away over (wall): blocking the next one instead")
                else:
                    self._dodged_swing = None      # (the swing he blocked isn't the one this roll is for)
                    self._override_low_priority()
                    self._wave_heading = out
                    d = Instinct(Priority.DODGE, defense=Def.STANDARD_ROLL)
        toggle_race = (self.now < self._toggle_race_until and not self._back_turned
                       and not self.cfg.bs_sprint_only
                       and not p.in_backstab and not e.in_backstab and self._dn is None)
        pursuing = self.in_attack() and self.attack_type in (Atk.JOG_CHASE, Atk.LINE_UP, Atk.BACKSTAB,
                                                             Atk.STRAFE_BS)
        if (lw_racing or toggle_race) and d.priority in (Priority.NEUTRAL, Priority.DELAY) and not pursuing:
            # (already going for their back another way: leave it - replay 2026-11-26, this and the
            # jogger chase took turns cancelling each other every tick)
            if not (self.in_attack() and self.attack_type == Atk.PIVOT_BS):
                self._override_low_priority()
            d = Instinct(Priority.ATTACK, attack=Atk.PIVOT_BS)

        # Big area cast starting (tempest / fire storm / sword dance): decided once, as it starts -
        # close enough to backstab: take it; otherwise roll away (below).
        aoe = e.animation_type in FIRE_STORM_ANIMS
        if aoe and not self._aoe_seen:
            self._aoe_seen = True
            self._aoe_bs = self._at_their_back(p, e, dist) and not self.is_down(p) and not p.in_backstab
            self._say(f"area cast at {dist:.1f} m: " + ("at their back: backstab" if self._aoe_bs
                                                       else "rolling away"))
        elif not aoe:
            self._aoe_seen = self._aoe_bs = False
        if aoe and self._aoe_bs and not self._at_their_back(p, e, dist):
            self._aoe_bs = False                    # not at their back any more: roll away instead
            self._say("area cast: lost their back: rolling away")
        if aoe and self._aoe_bs and not self.is_down(p) and not p.in_backstab and not e.in_backstab:
            geo = G.can_backstab_now(p, e, dist) and self._kick_facing_ok(p, e)
            want = Atk.BACKSTAB if geo and p.stamina >= ATTACK_STAMINA else Atk.LINE_UP
            # (JOG_CHASE: a jogging caster gets the chase instead of the line-up, and cancelling it here
            # restarted it every tick - replay 2026-11-26)
            if not (self.in_attack() and self.attack_type in (want, Atk.BACKSTAB, Atk.JOG_CHASE)):
                self._override_low_priority()
            return Instinct(Priority.ATTACK, attack=want)

        # Fire tempest etc.: get out, rolling, straight away toward the far corner (user).
        # Fire surge inside its range (aimed at us): same, until out of its range.
        flee = None
        if e.animation_type in FIRE_STORM_ANIMS and dist < FLEE_SAFE_M:
            flee = (FIRE_STORM_ANIMS, FLEE_SAFE_M)
        elif (e.animation_type in SURGE_ANIMS and dist < SURGE_REACH_M
              and self._they_face_us(p, e, 60.0)):
            flee = (SURGE_ANIMS, SURGE_SAFE_M)
        if flee and not self.is_down(p) and not p.in_backstab:
            self._flee_set, self._flee_safe = flee
            if not (self.in_dodge() and self.dodge_type == Def.FLEE_ROLLS):
                self._override_low_priority()
                if self.in_dodge():
                    self.dodge_state, self.dodge_type = INACTIVE, Def.NONE
                self._dodged_swing = None
            return Instinct(Priority.DODGE, defense=Def.FLEE_ROLLS)

        # Projectile on its way: roll so the i-frames cover the moment it lands.
        left = self._proj_hit_in(dist)
        if left is not None and left < -PROJ_WINDOW_S:
            self._proj = None                      # it missed (or hit someone else)
        elif (left is not None and left <= PROJ_ROLL_LEAD_S and not self._proj["rolled"]
              and d.priority < Priority.DODGE and dist < PROJECTILE_MAX_M
              and not (lw_racing and not in_front)
              and not (self.is_down(p) or p.in_backstab or e.in_backstab)):
            if self.in_dodge() and self.dodge_type == Def.SIDESTEP:
                self.dodge_state, self.dodge_type = INACTIVE, Def.NONE   # stop running: roll
            self._proj["rolled"] = True
            self._dodged_swing = None              # the sidestep for this cast doesn't count
            self._override_low_priority()
            self._say(f"{self._proj['fam']} due in {max(left, 0):.2f}s from {dist:.1f} m: rolling")
            d = Instinct(Priority.DODGE, defense=Def.STANDARD_ROLL)

        # Spells, arrows and flame streams: run across their line of fire (projectiles miss a
        # target moving sideways; a flame stream only covers a narrow cone in front of them).
        # (not against an archer - see ARCHER: live 2026-11-28 vs player_6c42f0 the sidestep restarted
        # every 0.9 s for 15 s at 13 m and the chase never got a tick; he lost the round at range)
        if (d.priority < Priority.DODGE and not lw_racing and not self._archer(e)
                and self._ranged_dodge(p, e, dist)):
            if not (self.in_dodge() and self.dodge_type == Def.SIDESTEP):
                self._override_low_priority()
            d = Instinct(Priority.DODGE, defense=Def.SIDESTEP)

        # Live 2026-11-23 the backstab landed, then the bot "attempted" 21 more during its own
        # backstab animation (it reads as neutral and perfectly lined up) and buffered an R1.
        bs = G.backstab_state(p, e, dist) if p.animation_type != BACKSTAB_ANIM else 0
        if (not bs and p.animation_type != BACKSTAB_ANIM and self.cfg.backstab_only and self.cfg.early_kick
                and self._bs_predicted(p, e, dist)):
            bs = 2                     # not there yet, but will be when the kick starts
        if bs:
            # In the tight window: plain backstab (R1 facing them). The port used GHOST_HIT
            # here, which turns away right after R1: live, that threw away a backstab.
            # Behind but not in position: pivot into it (was MOVE_UP, straight at them).
            committed = e.sub in (Sub.LOCK_IN, Sub.ACTIVE_HURTBOX_OVER, Sub.POISE_BROKEN)
            if self._bs_ready(p, e, dist):
                want = Atk.BACKSTAB        # input is a kick ("kick confirm" option select)
            elif e.in_backstab or self._dn is not None or e.animation_type == BACKSTAB_ANIM:
                # they're lying down: the wake-up routine holds us still at their back, stick
                # centred, so the kick goes out the frame they're up (line-up walked into them)
                want = None
            elif self.in_attack() and self.attack_type in (Atk.WALL_BS, Atk.STRAFE_BS):
                want = None        # wedging in / strafing round for the backstab: don't shuffle it
            elif self._at_their_back(p, e, dist) and self._backstabbable(e):
                # 2026-11-23: 180 of 223 backstab chances went unused, nearly all with us at
                # their back facing the wrong way. Turn into them (unlocked: the camera can't
                # spoil a lock-on we don't need), then the kick fires.
                want = Atk.LINE_UP
                if self._jogging(p, e, dist):
                    want = Atk.JOG_CHASE   # a jogger outruns a walking line-up (user 2026-11-26)
            elif committed and dist <= 2.0 and self._safe_recovery(e) and not self.cfg.bs_sprint_only and not (
                    self._walls(p) is not None and not self._walls(p).behind_reachable(e)):
                # only chase their back while they're stuck in an animation; in neutral a
                # human just turns or backs into a wall and punishes the chase (user, live)
                want = Atk.PIVOT_BS
            else:
                want = None
            if want in R1_ATTACK_TYPES and want != Atk.BACKSTAB and self.waking_up():
                want = None        # never R1 on wake-up (the backstab kick into an open window is ok)
            if want == Atk.BACKSTAB and p.stamina < ATTACK_STAMINA:
                want = None
            if want is not None:
                if not (self.in_attack() and self.attack_type == want):
                    self._override_low_priority()
                d = Instinct(Priority.ATTACK, attack=want)
        # their back is turned to us: go for it, whatever they're doing (user, 2026-11-24)
        # (also while we're getting up: "never R1 on wake-up" holds the kick itself back, but getting
        # into position isn't an R1 - user 2026-11-25: "not going for backstabs that are right in
        # front of his face"; 538 ticks of open backs in 8 min were skipped for the wake-up alone)
        if self._back_turned and d.priority < Priority.ATTACK:
            want = Atk.LINE_UP if self._at_their_back(p, e, dist) else Atk.RACE
            if self._jogging(p, e, dist):
                want = Atk.JOG_CHASE               # a jogger outruns a walking line-up (user 2026-11-26)
            if self._bs_ready(p, e, dist) and p.stamina >= ATTACK_STAMINA:
                want = Atk.BACKSTAB                # (on wake-up too: it's into an open window)
            if (self.attack_state == ACTIVE and self.attack_type == Atk.STRAFE_BS and want != Atk.BACKSTAB
                    and e.hp > 1):
                want = Atk.STRAFE_BS               # (locked-on strafe to their back: keep it till the kick)
            if not (self.in_attack() and self.attack_type in (want, Atk.BACKSTAB, Atk.LINE_UP, Atk.PIVOT_BS,
                                                              Atk.JOG_CHASE, Atk.STRAFE_BS)):
                self._override_low_priority()
            d = Instinct(Priority.ATTACK, attack=want)
        return d

    def _lag_view(self, e):
        """Where a laggy opponent really is now (see LAG_COMP_*): their position on screen moved on by their
        velocity over their measured lag. Below LAG_COMP_MIN_MS (or lag not measured yet): e itself."""
        lag = self.lag_ms()                        # (measured per opponent; the prior until then)
        if lag < LAG_COMP_MIN_MS:
            return e
        vx, vy = self._enemy_velocity()
        k = min(lag * LAG_ONE_WAY_FRAC, LAG_COMP_MAX_MS) / 1000.0
        sx, sy = vx * k, vy * k
        n = math.hypot(sx, sy)
        if n > LAG_COMP_MAX_M:
            sx, sy = sx * LAG_COMP_MAX_M / n, sy * LAG_COMP_MAX_M / n
        v = copy.copy(e)
        v.loc_x, v.loc_y = e.loc_x + sx, e.loc_y + sy
        return v

    def _seen_by_them(self, p):
        """Him as their screen shows him - his position and facing a measured lag ago (backstabs are decided on the
        attacker's screen: theirs on him by where they see him, not where he is)."""
        tr = self._my_track
        lag = self.lag_ms()
        if not tr or lag < LAG_COMP_MIN_MS:
            return p
        old = min(tr, key=lambda x: abs((self.now - x[0]) - lag))
        if len(old) < 4:
            return p
        v = copy.copy(p)
        v.loc_x, v.loc_y, v.rotation_raw = old[1], old[2], old[3]
        v.rotation_deg = math.degrees(old[3] + math.pi)
        return v

    def _winning_race_lag(self, p, e, ed, ps) -> bool:
        """Each side's backstab is judged on its own screen: his progress to their back on his (p vs e on screen),
        theirs to his back on theirs (where they are now vs where they see him)."""
        def off_back(a, b):
            fx, fy = G.facing_vector(b)
            rx, ry = a.loc_x - b.loc_x, a.loc_y - b.loc_y
            return math.degrees(math.atan2(abs(rx * fy - ry * fx), -(rx * fx + ry * fy)))
        return off_back(p, e) <= off_back(ed, ps)

    def _winning_race(self, p, e) -> bool:
        """Closer to their back than they are to ours: commit, don't turn away.
        (2026-11-23: race <-> pivot-turn was the bot's most common back-and-forth up close -
        "gets in their face and wiggles when he should commit", user.)"""
        def off_back(a, b):
            fx, fy = G.facing_vector(b)
            rx, ry = a.loc_x - b.loc_x, a.loc_y - b.loc_y
            return math.degrees(math.atan2(abs(rx * fy - ry * fx), -(rx * fx + ry * fy)))
        return off_back(p, e) <= off_back(e, p)

    def _enemy_velocity(self):
        tr = self._e_track
        if len(tr) < 2 or tr[-1][0] - tr[0][0] < 60:
            return 0.0, 0.0
        dt = (tr[-1][0] - tr[0][0]) / 1000.0
        return (tr[-1][1] - tr[0][1]) / dt, (tr[-1][2] - tr[0][2]) / dt

    def _enemy_closing_speed(self, p, e) -> float:
        """Their speed toward us (m/s, + = coming at us)."""
        vx, vy = self._enemy_velocity()
        ux, uy = p.loc_x - e.loc_x, p.loc_y - e.loc_y
        n = math.hypot(ux, uy) or 1e-6
        return (vx * ux + vy * uy) / n

    def _chain_coming(self, e) -> bool:
        """With the bait on: this opponent usually follows this swing with another (see BAIT_CHAIN_BACK_OUT)."""
        return bool(BAIT_CHAIN_BACK_OUT and self.cfg.bait and self.cfg.backstab_only and self.foe
                    and self.follow_rate(e.anim_id) > FOLLOW_PRIOR)

    def _bait_on(self) -> bool:
        return bool(self.cfg.bait and self.cfg.backstab_only)

    def _bait_hold_block(self) -> bool:
        return bool(BAIT_HOLD_BLOCK and self._bait_on())

    def _bait_finish(self, p, e, dist: float) -> bool:
        """As good as behind them already: finish the trip, don't back out."""
        return dist <= BAIT_FINISH_M and self._off_their_back(p, e) <= BAIT_FINISH_DEG

    def _their_advance(self, p, e) -> float:
        """How far they've come toward him over the last BAIT_OVEREXT_MS (m; 0 until that much is tracked)."""
        tr = self._e_long
        if len(tr) < 2 or tr[-1][0] - tr[0][0] < 0.8 * BAIT_OVEREXT_MS:
            return 0.0
        ux, uy = p.loc_x - e.loc_x, p.loc_y - e.loc_y
        n = math.hypot(ux, uy) or 1e-6
        return ((e.loc_x - tr[0][1]) * ux + (e.loc_y - tr[0][2]) * uy) / n

    def _overextended(self, p, e) -> bool:
        return self._their_advance(p, e) >= BAIT_OVEREXT_M

    def _roll_out_heading(self, p, e):
        """Away from them, or the nearest heading to that with BAIT_ROLL_ROOM_M of floor to roll over;
        None when there's none (on a wall: a roll there gets caught)."""
        away = G.heading_to(e, p)
        walls = self._walls(p)
        if walls is None:
            return away
        for off in (0.0, 45.0, -45.0, 90.0, -90.0):
            h = away + math.radians(off)
            if walls.free_run(p.loc_x, p.loc_y, h, limit=BAIT_ROLL_ROOM_M + 0.5) >= BAIT_ROLL_ROOM_M:
                return h
        return None

    def _bait_hold(self, e) -> float:
        return max(BAIT_MIN_M, self._spacing_reach(e) + BAIT_MARGIN_M)

    def _bait_ok(self, p, e, dist: float, back_wall: bool) -> bool:
        """Neutral is the bait (Config.bait): in front of them at any distance (round their side up
        close he finishes the trip to their back instead), not while waking up, and with floor
        behind him to back off over."""
        if not (self.cfg.bait and self.cfg.backstab_only) or e.hp <= 1 or self.waking_up() or self._dn is not None:
            return False
        if self.homing_active() or p.in_backstab or e.in_backstab:
            return False
        if self._bait_finish(p, e, dist):
            return False                           # (as good as behind them already: finish it)
        return True                                # (a wall behind him: the bait slides off it, see BAIT_WALL_M)

    def _bait_taken(self, p, e, dist: float) -> bool:
        """They've overextended (come BAIT_OVEREXT_M at him) and are swinging at air from out of reach:
        sprint in past them, round to their back (the kick goes mid-swing). A swing alone isn't it."""
        if not (self.cfg.bait and self.cfg.backstab_only) or not self._attacking(e) or e.sub >= Sub.LOCK_IN:
            return False
        if e.hp <= 1 or self.waking_up() or self.homing_active() or p.stamina < ROLL_STAMINA:
            return False
        if not (self._spacing_reach(e) + BAIT_SAFE_M <= dist <= BAIT_PUNISH_M) or self._back_to_wall(p, e):
            return False
        if not self._overextended(p, e):
            return False                           # (a swing at air from where they stood: stay out)
        self._bait_go_t = self.now
        if self._bait_said != (e.anim_id, e.animation_type):
            self._bait_said = (e.anim_id, e.animation_type)
            self._say(f"bait taken: they came {self._their_advance(p, e):.1f} m at him and swung "
                      f"({e.animation_type}) from {dist:.1f} m (reach {self._spacing_reach(e):.1f}) - "
                      "sprinting in past them for their back")
        return True

    def _relentless_ok(self, p, e, dist: float, back_wall: bool) -> bool:
        """Relentless (see Config.relentless): there's a way to their back to sprint for."""
        if not (self.cfg.relentless and self.cfg.backstab_only) or back_wall or dist > RELENTLESS_M:
            return False
        if e.hp <= 1 or self.homing_active() or self._dn is not None or e.in_backstab or p.in_backstab:
            return False
        if BACKSTAB_ANIM in (p.animation_type, e.animation_type):
            return False                           # (a backstab's playing: the race quit at once, every tick)
        walls = self._walls(p)
        return walls is None or walls.behind_reachable(e)

    def _enemy_static_ms(self) -> float:
        return self.now - self._static_since if self._static_since is not None else 0.0

    @staticmethod
    def _roll_tail(p) -> bool:
        """In the last part of our own roll, before the game's ready flag: steer, don't press."""
        return (p.sub == Sub.LOCK_IN and p.anim_id in OWN_ROLL_IDS
                and p.raw.get("anim_timer", 0.0) >= ROLL_TAIL_S)

    def _sprint(self, pad) -> None:
        """Hold B to sprint; the tick keeps it held SPRINT_HOLD_MS so it can't come out as a roll."""
        self._sprint_req = True
        pad.buttons |= CIRCLE

    def _enemy_lateral_speed(self, p, e) -> float:
        """Their speed across our line of sight (m/s), from the last ~0.1 s."""
        tr = self._e_track
        if len(tr) < 2 or tr[-1][0] - tr[0][0] < 60:
            return 0.0
        dt = (tr[-1][0] - tr[0][0]) / 1000.0
        vx, vy = (tr[-1][1] - tr[0][1]) / dt, (tr[-1][2] - tr[0][2]) / dt
        ux, uy = e.loc_x - p.loc_x, e.loc_y - p.loc_y
        n = math.hypot(ux, uy) or 1e-6
        return abs(vx * uy - vy * ux) / n

    # ---------------------------------------------------------- attack patterns
    @staticmethod
    def _attacking(e) -> bool:
        return T.ATTACK_ANIM.get(e.animation_type, 0) > 0 or e.animation_type in CAST_ANIMS

    def _watch_patterns(self, p, e, now_ms: float) -> None:
        """Learn, per opponent, which attacks lead into another one and whether walking at us leads
        into an attack (user 2026-11-26: predict safe opportunities from their attack patterns)."""
        foe = self.foe
        atk = self._attacking(e)
        aid = e.anim_id if atk else None
        if aid is not None and aid != self._fu_cur:              # an attack starts
            prev = self._fu_cur
            if prev is not None and foe:                        # straight from another one: a chain
                self._record_follow(foe, prev, 1.0)
            elif self._fu_pending is not None and foe and now_ms - self._fu_pending[1] <= FOLLOW_MS:
                self._record_follow(foe, self._fu_pending[0], 1.0)
            self._fu_pending, self._fu_cur = None, aid
            if self._adv_pending is not None and now_ms - self._adv_pending[0] <= ADVANCE_MS:
                self._learn(f"advance:{self._adv_pending[1]}", 1.0, FOLLOW_KEEP)
                self._adv_pending = None
        elif aid is None and self._fu_cur is not None:          # it's over
            self._fu_pending, self._fu_cur = (self._fu_cur, now_ms), None
        if self._fu_pending is not None and now_ms - self._fu_pending[1] > FOLLOW_MS:
            if foe:
                self._record_follow(foe, self._fu_pending[0], 0.0)
            self._fu_pending = None
        # walking at us (from neutral)
        adv = (e.sub == Sub.NEUTRAL and not atk and G.distance(p, e) <= RUN_BS_MAX_M + 1.0
               and self._enemy_closing_speed(p, e) > ADVANCE_MPS)
        if adv and not self._adv_prev and self._adv_pending is None and foe:
            self._adv_pending = (now_ms, foe)
        self._adv_prev = adv
        if self._adv_pending is not None and now_ms - self._adv_pending[0] > ADVANCE_MS:
            self._learn(f"advance:{self._adv_pending[1]}", 0.0, FOLLOW_KEEP)
            self._adv_pending = None

    def _learn(self, key: str, v: float, keep: float) -> None:
        if key not in self.hits.table:
            self.hits.record_value(key, self._pattern(key, FOLLOW_PRIOR))    # start from the seed / prior
        self.hits.record_value(key, v, keep=keep)

    def _record_follow(self, foe: str, anim, v: float) -> None:
        self._learn(f"follow:{foe}", v, 0.9)          # (first: the per-attack one starts from it)
        if f"follow:{foe}:{anim}" not in self.hits.table and f"follow:{foe}:{anim}" not in (getattr(self, "_pattern_seed", None) or {}):
            self.hits.record_value(f"follow:{foe}:{anim}", self.follow_rate(anim))
        self._learn(f"follow:{foe}:{anim}", v, FOLLOW_KEEP)

    def _pattern(self, key: str, default: float) -> float:
        """Live-learned value, else the recordings' seed, else default."""
        seed = getattr(self, "_pattern_seed", None)
        if seed is None:
            try:
                seed = json.loads(PATTERN_SEED_PATH.read_text())
            except (OSError, ValueError):
                seed = {}
            self._pattern_seed = seed
        return self.hits.value(key, seed.get(key, default))

    def follow_rate(self, anim) -> float:
        """How often their attack `anim` leads into another (this opponent; their overall rate, or
        FOLLOW_PRIOR, until it's been seen)."""
        if not self.foe:
            return FOLLOW_PRIOR
        base = self._pattern(f"follow:{self.foe}", FOLLOW_PRIOR)
        return self._pattern(f"follow:{self.foe}:{anim}", base)

    def advance_rate(self) -> float:
        return self._pattern(f"advance:{self.foe}", FOLLOW_PRIOR) if self.foe else FOLLOW_PRIOR

    def _safe_recovery(self, e) -> bool:
        """Their attack's recovery is a safe time to go for the back: it rarely leads into another."""
        return self.follow_rate(e.anim_id) < FOLLOW_SAFE

    def _strafe_on_sight(self, p, e, dist: float, swing, back_to_wall: bool) -> bool:
        """Their windup just showed and it's a hit we'd take on poise for a strafe backstab: decide it
        now (user 2026-11-26). Not when he can simply back out of it - except a combustion."""
        if self._hit_choice is not None and self._hit_choice[0] == swing:
            return self._hit_choice[1] == "strafe"
        if (not self.cfg.backstab_only or self.cfg.bs_sprint_only or back_to_wall or dist > self.cfg.tank_range
                or e.hp <= 1 or e.animation_type in KICK_ANIMS or self._would_kill(p, e) or self.homing_active() or self.waking_up() or self.is_down(p)
                or self._dn is not None or self.in_dodge()
                or p.stamina < max(POKE_STAMINA, ATTACK_STAMINA) or not self._can_tank(p, e, gates=False)
                or not self._tank_pays(p, e)):     # (really holds: live "30.0 poise dmg vs our 1: tanking it")
            return False
        if (e.animation_type not in ON_SIGHT_ALWAYS and not self._fast_blade(e)
                and self._can_outspace(p, e, dist)):
            return False
        foe, atype = self.foe, e.animation_type
        band = "near" if dist <= 1.5 else "mid" if dist <= 2.5 else "far"
        ctxs = ([f"hit:{foe}:{atype}:{band}", f"hit:{foe}:{atype}"] if foe else []) + [f"hit:*:{atype}:{band}", "hit:*"]
        self._hit_choice = (swing, "strafe")
        self._say(f"their {atype} is winding up ({dist:.1f} m): poise holds - strafe backstab on sight")
        self.learner.begin(self.now, ctxs, "strafe", p.hp, e.hp, f"their {atype} ({band}, on sight)")
        return True

    def _hit_response(self, p, e, dist: float, swing, back_to_wall: bool) -> str:
        """The learned response to this incoming hit (decided once per swing)."""
        if self._hit_choice is not None and self._hit_choice[0] == swing:
            if self._hit_choice[1] in ("strafe", "pivot") and e.hp <= 1:
                return "roll"                      # (they dropped to 1 HP meanwhile: those routines quit)
            return self._hit_choice[1]
        allowed = {}
        if self._outspace_swing == swing or self._can_outspace(p, e, dist):
            allowed["outspace"] = HIT_PRIORS["outspace"]
        lethal = (self._would_kill(p, e) or e.hp <= 1      # (at 1 HP the round's over: no strafe / pivot -
                  or self.homing_active())                 # their routines quit at once; and homing sorcery
                                                           # up drops any chase - replay 2026-11-26)
        # (their back to the wall: no strafing round them - except a non-backstab build in reach, which
        # trades with them instead, as before)
        back_ok = not back_to_wall or (dist <= p.weapon_range and not self.waking_up() and not self.cfg.backstab_only)
        # (and the stamina for its follow-up: without it the trade / kick is dropped and the response
        # restarted every tick - replay 2026-11-26)
        if (not lethal and back_ok and dist <= self.cfg.tank_range
                and p.stamina >= max(POKE_STAMINA, ATTACK_STAMINA) and self._can_tank(p, e, gates=False)
                and self._tank_pays(p, e)
                and not self.cfg.bs_sprint_only):
            allowed["strafe"] = HIT_PRIORS["strafe"]
        if (not lethal and not back_to_wall and self.cfg.backstab_only and not self.slowed
                and not self.cfg.bs_sprint_only
                and p.stamina >= ATTACK_STAMINA + ROLL_STAMINA and p.sub != Sub.POISE_BROKEN):
            allowed["pivot"] = HIT_PRIORS["pivot"]
        if (self.cfg.perfect_block and (p.two_handing or is_weapon_shield(p.l_weapon))
                and p.stamina >= PB_MIN_STAMINA and p.sub != Sub.POISE_BROKEN
                and not self._bs_before_block(p, e, dist)):
            allowed["pblock"] = HIT_PRIORS["pblock"]
        allowed["roll"] = HIT_PRIORS["roll"]
        foe = self.foe
        atype = e.animation_type
        band = "near" if dist <= 1.5 else "mid" if dist <= 2.5 else "far"
        ctxs = ([f"hit:{foe}:{atype}:{band}", f"hit:{foe}:{atype}"] if foe else []) + [f"hit:*:{atype}:{band}", "hit:*"]
        if "pblock" in allowed and self._pb_poise_bs(p, e):
            # the block as an option select (his poise holds it, their back's reachable): that's the
            # answer, not one of several - live 2026-11-26 he rolled 103 of 130 of the user's swings on
            # block scores from before the option select, and the rolls got caught by the next swing
            resp, why = "pblock", "pblock - poise holds it: block into the backstab (option select)"
        elif self._bait_on() and not self._bait_finish(p, e, dist):
            resp = "outspace" if "outspace" in allowed else "pblock" if "pblock" in allowed else "roll"
            why = (f"{resp} - the bait: out of its reach if he can, else block the first hit "
                   "(and roll away from the second)")
        else:
            resp, why = self.learner.choose(ctxs, allowed, self.cfg.learn_explore)
        self._hit_choice = (swing, resp)
        self._say(f"incoming {atype} ({dist:.1f} m, {e.dodge_time_remaining:.2f}s): {why}")
        self.learner.begin(self.now, ctxs, resp, p.hp, e.hp, f"their {atype} ({band})")
        return resp

    def _can_outspace(self, p, e, dist: float) -> bool:
        """Can we back out of their reach before their hit lands?"""
        need = self._spacing_reach(e) + OUTSPACE_MARGIN_M - dist
        if need <= 0:
            return True
        left = e.dodge_time_remaining if e.dodge_time_remaining is not None else 0.0
        walls = self._walls(p)
        room = walls.free_run(p.loc_x, p.loc_y, G.heading_to(e, p), limit=need + 0.5) if walls is not None else 9.0
        return room >= need and OUTSPACE_REACT_S + need / OUTSPACE_MPS <= left

    def _bs_impossible(self, p, e, dist: float) -> str | None:
        """Why a backstab can't be had right now (so a roll is allowed), or None: go for it."""
        walls = self._walls(p)
        if not self.cfg.backstab_only:
            return "not a backstab build"
        if dist > RACE_BS_M:
            return "too far to race"
        if walls is not None and not walls.behind_reachable(e):
            return "no room behind them"
        if self.is_down(p) or p.in_backstab or p.sub == Sub.POISE_BROKEN:
            return "we can't move"
        if self.slowed:
            return "we're slowed"
        if p.stamina < ATTACK_STAMINA:
            return "no stamina for the kick"
        if e.in_backstab or self.homing_active():
            return "they can't be backstabbed now"
        if self._would_kill(p, e):
            return "their hit would kill us"        # (user 2026-11-24: still dodge a hit that kills)
        return None

    def _jog_speed(self) -> float:
        vx, vy = self._enemy_velocity()
        return math.hypot(vx, vy)

    def _off_their_back(self, p, e) -> float:
        """Degrees off straight behind them (0 = right behind, 180 = in front)."""
        fx, fy = G.facing_vector(e)
        rx, ry = p.loc_x - e.loc_x, p.loc_y - e.loc_y
        return math.degrees(math.atan2(abs(rx * fy - ry * fx), -(rx * fx + ry * fy)))

    def _jogging(self, p, e, dist: float) -> bool:
        """They're jogging around (not attacking, rolling or down), we're not in front of them, close."""
        return (e.sub == Sub.NEUTRAL and e.animation_type not in T.DODGE_ANIM and e.hp > 1
                and not e.in_backstab and self._dn is None and dist <= JOG_CHASE_M
                and self._jog_speed() >= JOG_MPS and self._off_their_back(p, e) <= JOG_MAX_OFF_BACK)

    def _jog_chase(self, p, e, t, pad):
        """Sprint (unlocked) after the spot just behind a jogging opponent, leading along their path;
        close to it, run onto it with the stick so the kick can go the moment the window opens
        (the backstab instinct fires it)."""
        dist = G.distance(p, e)
        if t == 0.0:
            self._jog = {"stopped": None}
            self._say(f"they're jogging ({self._jog_speed():.1f} m/s, {dist:.1f} m): sprinting after their back")
        jog = self._jogging(p, e, dist)
        if jog:
            self._jog["stopped"] = None
        elif self._jog["stopped"] is None:
            self._jog["stopped"] = self.now
        if (t > JOG_MAX_MS or dist > JOG_CHASE_M + 1.5 or e.sub != Sub.NEUTRAL or e.hp <= 1
                or (self._jog["stopped"] is not None and self.now - self._jog["stopped"] > JOG_STOPPED_MS)):
            return self._finish("atk", Atk.JOG_CHASE)
        if p.locked_on and t < 40:
            pad.buttons |= R3                      # unlocked: run free, turn fast
            return
        vx, vy = self._enemy_velocity()
        fx, fy = G.facing_vector(e)
        tx = e.loc_x + vx * JOG_LEAD_S - fx * JOG_BEHIND_M
        ty = e.loc_y + vy * JOG_LEAD_S - fy * JOG_BEHIND_M
        to_spot = math.hypot(tx - p.loc_x, ty - p.loc_y)
        self._set_stick(pad, self.steer.stick_for_heading(math.atan2(tx - p.loc_x, ty - p.loc_y), self.cam_yaw))
        if to_spot > JOG_WALK_IN_M and p.stamina >= ATTACK_STAMINA + 10:
            self._sprint(pad)

    def _strafe_bs(self, p, e, t, pad):
        """Locked on, circle round them to their back (the nearer way round), at about STRAFE_BS_R;
        the backstab instinct kicks once it's lined up."""
        dist = G.distance(p, e)
        h = G.heading_to(p, e)
        if t == 0.0:
            self._pb_follow_until = 0.0            # (a follow-up asked for it: it's going, once)
            # called for against their circling: one step straight back first (user 2026-11-26)
            self._sb_step = self.now - self._counter_t < 600
            self._sb_dir = None
            self._sb_sprint_t = self._sb_go_t = None
            self._sb_far = dist > STRAFE_SPRINT_FROM_M
            self._sb_pivot, self._sb_want_pivot = self._sb_want_pivot, False
        # Up close it's the real strafe backstab - locked on, start to finish - not the unlocked sprint
        # round (user 2026-11-27, 21 rounds lost running: "He's not strafing, he's trying to pivot
        # backstab me while I strafe backstab him"). Recordings vs the same player: before the sprint
        # build 17 of 19 backstabs in 10 min were block -> locked-on strafe -> kick; with every strafe
        # turned into the sprint round, 6 in 13 min. The sprint round is for covering ground.
        fast = self.cfg.backstab_only and ((self.cfg.sprint_round and not self._sb_step and self._sb_far)
                                            or self._sb_pivot)
        if not fast:
            self._strafe_bs_t = self.now           # (the locked-on strafe: its kick stays locked)
        if (t > STRAFE_BS_MAX_MS + (COUNTER_STEP_MS if self._sb_step else 0) or dist > STRAFE_BS_QUIT_M or e.hp <= 1
                or self.is_down(p) or p.in_backstab or e.in_backstab):
            return self._finish("atk", Atk.STRAFE_BS)
        if fast:
            if self._sb_step and t < COUNTER_STEP_MS:
                self._set_stick(pad, self.steer.stick_for_heading(h + math.pi, self.cam_yaw))
                return
            return self._sprint_round(p, e, t, pad, dist)
        if not p.locked_on and (t % 400.0) < 40.0:
            pad.buttons |= R3                      # lock on (check again every 400 ms)
        if self._sb_step and t < COUNTER_STEP_MS:
            self._set_stick(pad, self.steer.stick_for_heading(h + math.pi, self.cam_yaw))
            return
        if self._sb_dir is None:
            self._sb_dir = self._round_side(p, e)
            self._say(f"strafe backstab ({dist:.1f} m, {self._off_their_back(p, e):.0f} deg off their back): "
                      "locked on, circling to their back")
        self._circle_stick(p, e, self._sb_dir, pad)

    def _sprint_round(self, p, e, t, pad, dist: float) -> None:
        """Round to their back at a sprint (see Config.sprint_round): unlocked, block for RACE_BLOCK_MS
        as he sets off (the boost) with B held from the first instant, round the side he's on at
        RACE_RADIUS_M; at their back the sprint comes off and he turns into them - the backstab
        instinct kicks from there."""
        fx, fy = self._facing_soon(e)
        rx, ry = fy, -fx                           # their right
        ex, ey = self._lead_xy(p, e)
        relx, rely = p.loc_x - ex, p.loc_y - ey
        theta = math.atan2(relx * rx + rely * ry, relx * fx + rely * fy)   # 0 front, +-pi back
        off_back = 180.0 - abs(math.degrees(theta))
        if self._sb_dir is None or self._sb_go_t is None:
            self._sb_dir = self._pass_side(e, theta)
            self._sb_go_t = self.now
            self._say(f"pivot backstab ({dist:.1f} m, {off_back:.0f} deg off their back): block for the "
                      "boost, sprinting round to their back")
        sprint_held = self._sb_sprint_t is not None and self.now - self._sb_sprint_t < SPRINT_MIN_MS
        if off_back < (SPRINT_BRAKE_DEG if G.SHOULDER_KICK else SPRINT_BRAKE_BEHIND_DEG) and dist < RACE_LOCK_M and not sprint_held:
            self._sb_sprint_t = None               # coming up on their back: sprint off, turn into them
            self._set_stick(pad, self._past_their_shoulder(p, e, off_back))
            return
        if p.locked_on and (t % 400.0) < 40.0:
            pad.buttons |= R3                      # unlocked: he runs where the stick points
        step = math.radians(min(RACE_STEP_DEG, max(0.0, off_back)))
        walls = self._walls(p)
        for _ in range(2):
            tgt = theta + self._sb_dir * step
            tx = ex + self._round_radius() * (math.cos(tgt) * fx + math.sin(tgt) * rx)
            ty = ey + self._round_radius() * (math.cos(tgt) * fy + math.sin(tgt) * ry)
            if walls is None or walls.contains(tx, ty):
                break
            self._sb_dir = -self._sb_dir           # wall that way: round the other side
        self._set_stick(pad, self.steer.stick_for_heading(math.atan2(tx - p.loc_x, ty - p.loc_y), self.cam_yaw))
        if self.now - self._sb_go_t < RACE_BLOCK_MS:
            pad.buttons |= L1                      # block as he sets off: max speed sooner
        if p.stamina >= ROLL_STAMINA and (self._sb_sprint_t is not None or off_back > SPRINT_ROUND_MIN_DEG):
            if self._sb_sprint_t is None:
                self._sb_sprint_t = self.now
            self._sprint(pad)

    @staticmethod
    def _round_side(p, e) -> float:
        """Which way round (+1 / -1: the tangent h +- 90) takes us further toward their back?"""
        h = G.heading_to(p, e)

        def back_off(heading):
            x, y = p.loc_x + math.sin(heading) * 0.3, p.loc_y + math.cos(heading) * 0.3
            fx, fy = G.facing_vector(e)
            rx, ry = x - e.loc_x, y - e.loc_y
            return math.degrees(math.atan2(abs(rx * fy - ry * fx), -(rx * fx + ry * fy)))
        return min((1.0, -1.0), key=lambda sd: back_off(h + sd * math.pi / 2))

    def _circle_stick(self, p, e, side: float, pad) -> None:
        """Round them that way, holding about STRAFE_BS_R (for locked-on movement)."""
        h, dist = G.heading_to(p, e), G.distance(p, e)
        k = max(-1.0, min(1.0, (dist - STRAFE_BS_R) / 1.0))     # + = closer, - = out
        tx, ty = math.sin(h + side * math.pi / 2), math.cos(h + side * math.pi / 2)
        vx, vy = tx + math.sin(h) * k * 0.8, ty + math.cos(h) * k * 0.8
        self._set_stick(pad, self.steer.stick_for_heading(math.atan2(vx, vy), self.cam_yaw))

    def _orbit_rate(self, p, e, dist: float) -> float:
        """How fast they're going round us (rad/s): + = their bearing from us is increasing."""
        h = G.heading_to(p, e)
        return (self._e_vel[0] * math.cos(h) - self._e_vel[1] * math.sin(h)) / max(dist, 0.5)

    def _counter_strafe(self, p, e, dist: float, why: str) -> bool:
        """They're circling us for a backstab: back up a step and strafe-backstab them instead
        (user 2026-11-26). True if it's on its way (the caller then doesn't turn to face)."""
        if not self.cfg.backstab_only or self.cfg.bs_sprint_only:
            return False
        if self.in_attack() and self.attack_type in (Atk.STRAFE_BS, Atk.BACKSTAB, Atk.LINE_UP):
            return self.attack_type == Atk.STRAFE_BS
        if (self.now - self._counter_t < COUNTER_COOLDOWN_MS or self._dn is not None or e.hp <= 1
                or self.homing_active() or self.waking_up() or p.stamina < ATTACK_STAMINA
                or not self._only_low_priority() or self._back_to_wall(p, e)):
            return False
        walls = self._walls(p)
        if walls is not None and walls.free_run(p.loc_x, p.loc_y, G.heading_to(e, p), limit=1.5) < COUNTER_ROOM_M:
            return False                           # no floor behind us for the step back
        side = "L" if self._orbit_rate(p, e, dist) > 0 else "R"
        ctxs = ([f"circ:{self.foe}:{side}", f"circ:{self.foe}"] if self.foe else []) + ["circ:*"]
        resp, how = self.learner.choose(ctxs, dict(CIRCLE_PRIORS), self.cfg.learn_explore)
        self.learner.begin(self.now, ctxs, resp, p.hp, e.hp, f"circled ({side})")
        self._counter_t = self.now                 # (also the cooldown when the learner says turn)
        if resp not in ("counter", "pivot"):
            self._say(f"{why} ({dist:.1f} m): {how}")
            self._counter_t = self.now - 600       # (not a counter strafe: no step back if one starts later)
            return False
        self._override_low_priority()
        if self.in_any():
            return False
        # start it here and now (the attack mind only picks again every ~300 ms)
        self.attack_type, self.attack_state, self.t_atk = Atk.STRAFE_BS, ACTIVE, self.now
        self._sb_want_pivot = resp == "pivot"
        if resp == "pivot":
            self._counter_t = self.now - 600       # (no step back: the pivot sets off at once)
            self._say(f"{why} ({dist:.1f} m): our own pivot backstab (unlocked) - {how}")
        else:
            self._say(f"{why} ({dist:.1f} m): step back, then our own strafe backstab - {how}")
        return True

    def _copy_their_backstab(self, p, e, now_ms: float) -> None:
        """What his opponents land on him is worth using (user 2026-11-27): when a backstab lands on
        him, how they got there - facing him the whole way (a locked-on strafe) or not (an unlocked
        pivot) - is credited to his own answer of that kind, for this opponent's circling and overall."""
        self._their_track = [x for x in self._their_track if now_ms - x[0] <= COPY_WINDOW_MS]
        victim = e.animation_type == BACKSTAB_ANIM and p.animation_type != BACKSTAB_ANIM   # (theirs, on us)
        hit = victim and not self._was_victim
        self._was_victim = victim
        if not hit:
            if not p.in_backstab and not e.in_backstab and G.distance(p, e) <= 4.0:
                # facing him as THEY saw him (a lag ago): locked on, they face where their screen shows him -
                # against where he is now a strafe round a moving target can read as a pivot (attacker-sided,
                # user 2026-11-28)
                self._their_track.append((now_ms, self._they_face_us(self._seen_by_them(p), e, 45.0)))
            return
        tr, self._their_track = self._their_track, []
        if len(tr) < COPY_MIN_TICKS:
            return
        how = "counter" if sum(1 for x in tr if x[1]) / len(tr) >= COPY_FACING_FRAC else "pivot"
        for ctx in ([f"circ:{self.foe}"] if self.foe else []) + ["circ:*"]:
            self.learner.record(ctx, how, 1.0)
        self._say(f"their backstab came off a {'strafe (locked on)' if how == 'counter' else 'pivot (unlocked)'}: "
                  f"noted for our own {'strafe' if how == 'counter' else 'pivot'} backstab")

    def _past_their_shoulder(self, p, e, off_back: float):
        """Arriving at a sprint: still at their side -> keep going straight past their shoulder, faced the
        opposite way to them (the dead-angle backstab starts from there, G.BS_SIDE_*); already behind
        them -> the usual turn into their back."""
        if not G.SHOULDER_KICK or off_back <= G.BS_SIDE_POS_DEGREES:
            return self._into_their_back(p, e)
        fx, fy = G.facing_vector(e)
        return self.steer.stick_for_heading(math.atan2(-fx, -fy), self.cam_yaw, magnitude=0.6)

    def _lag_learn(self, p, e, now_ms: float) -> None:
        """Which of his past positions their facing points at: that delay is the lag (see LAG_*)."""
        self._my_track = ([x for x in self._my_track if now_ms - x[0] <= LAG_STEPS_MS[-1] + 60]
                          + [(now_ms, p.loc_x, p.loc_y, p.rotation_raw)])
        if (e.sub != Sub.NEUTRAL or e.in_backstab or p.in_backstab or G.distance(p, e) > 4.0
                or now_ms - self._my_track[0][0] < LAG_STEPS_MS[-1]):
            return
        moved = math.hypot(p.loc_x - self._my_track[0][1], p.loc_y - self._my_track[0][2])
        if moved < 1.0:
            return                                 # (he hasn't moved: every delay fits)
        fx, fy = G.facing_vector(e)
        for tau in LAG_STEPS_MS:
            old = min(self._my_track, key=lambda x: abs((now_ms - x[0]) - tau))
            dx, dy = old[1] - e.loc_x, old[2] - e.loc_y
            err = abs(math.degrees(math.atan2(dx * fy - dy * fx, dx * fx + dy * fy)))
            prev = self._lag_err.get(tau)
            self._lag_err[tau] = err if prev is None else LAG_KEEP * prev + (1 - LAG_KEEP) * err
        self._lag_n += 1
        if self._lag_n >= LAG_MIN_SAMPLES and now_ms - self._lag_save_t >= LAG_SAVE_MS and self.foe:
            self._lag_save_t = now_ms
            best = min(self._lag_err, key=self._lag_err.get)
            self.hits.record_value(f"lag:{self.foe}", float(best), keep=0.7)
            if self._lag_said != best:
                self._lag_said = best
                self._say(f"{self.foe}'s facing follows where we were ~{best} ms ago "
                          f"({self._lag_err[best]:.0f} deg off; {self._lag_err[LAG_STEPS_MS[0]]:.0f} at {LAG_STEPS_MS[0]} ms): "
                          f"lag {self.lag_ms():.0f} ms")

    def lag_ms(self) -> float:
        return self.hits.value(f"lag:{self.foe}", LAG_PRIOR_MS) if self.foe else LAG_PRIOR_MS

    def _facing_soon(self, e):
        """Their facing vector FACE_AHEAD_S from now (see FACE_*): toward where he was (lag - ahead)
        ago while they're free and turning with him; else the facing on screen."""
        fx, fy = G.facing_vector(e)
        if (not self.foe or e.sub != Sub.NEUTRAL or self._attacking(e) or e.in_backstab
                or self._lag_n < LAG_MIN_SAMPLES or not self._lag_err or len(self._my_track) < 5):
            return fx, fy
        best = min(self._lag_err, key=self._lag_err.get)
        if self._lag_err[best] > FACE_TRACK_ERR_DEG:
            return fx, fy
        back = max(0.0, self.lag_ms() - FACE_AHEAD_S * 1000.0)
        old = min(self._my_track, key=lambda x: abs((self.now - x[0]) - back))
        dx, dy = old[1] - e.loc_x, old[2] - e.loc_y
        n = math.hypot(dx, dy)
        if n < 0.2:
            return fx, fy
        return dx / n, dy / n

    def _round_radius(self) -> float:
        """How far out he circles them: tight enough to sweep SWEEP_DEG within their lag at his speed
        (a longer lag allows a wider berth), never wider than RACE_RADIUS_M."""
        if not self.foe:
            return RACE_RADIUS_M
        r = SWEEP_RUN_MPS * (self.lag_ms() / 1000.0) / math.radians(SWEEP_DEG)
        return max(RACE_RADIUS_MIN_M, min(RACE_RADIUS_M, r))

    def _pass_side(self, e, theta: float) -> float:
        """Which way round them (+1 = by their right): against their sideways motion when they're
        strafing - their speed adds to his and he sweeps round faster than their facing follows -
        otherwise the side he's already on."""
        vx, vy = self._enemy_velocity()
        fx, fy = G.facing_vector(e)
        vr = vx * fy - vy * fx                     # their speed toward their right
        if abs(vr) >= PASS_MIN_MPS and abs(theta) < math.radians(100):
            return -1.0 if vr > 0 else 1.0
        return 1.0 if theta >= 0 else -1.0

    def _lead_xy(self, p, e):
        """Where they'll be when he gets there (see LEAD_*): their position, moved along their velocity."""
        vx, vy = self._enemy_velocity()
        v = math.hypot(vx, vy)
        if v < LEAD_MIN_MPS or e.in_backstab:
            return e.loc_x, e.loc_y
        base = min(0.3, max(0.05, self.lag_ms() / 2000.0)) if self.foe else LEAD_BASE_S
        t = min(LEAD_MAX_S, base + G.distance(p, e) / LEAD_RUN_MPS)
        k = min(t, LEAD_MAX_M / v)
        return e.loc_x + vx * k, e.loc_y + vy * k

    def _into_their_back(self, p, e):
        """Stick for the last step of a backstab setup, unlocked: wide of their back line ->
        go to the spot on it (~0.75 m behind them); on the line -> turn into them."""
        fx, fy = self._facing_soon(e)
        ex, ey = self._lead_xy(p, e)
        rx, ry = p.loc_x - ex, p.loc_y - ey
        behind = -(rx * fx + ry * fy)
        pos = math.degrees(math.atan2(abs(rx * fy - ry * fx), max(behind, 1e-6)))
        bx, by = ex - fx * 0.75, ey - fy * 0.75
        if pos > 40.0 and math.hypot(bx - p.loc_x, by - p.loc_y) > 0.2:
            return self.steer.stick_for_heading(math.atan2(bx - p.loc_x, by - p.loc_y), self.cam_yaw,
                                                magnitude=0.6)
        mag = 0.3 if G.distance(p, e) < 0.8 else 0.5
        return self.steer.stick_for_heading(math.atan2(ex - p.loc_x, ey - p.loc_y), self.cam_yaw, magnitude=mag)

    @staticmethod
    def _at_their_back(p, e, dist: float) -> bool:
        if dist > LINE_UP_M:
            return False
        fx, fy = G.facing_vector(e)
        rx, ry = p.loc_x - e.loc_x, p.loc_y - e.loc_y
        behind = -(rx * fx + ry * fy)
        return behind > 0 and math.degrees(math.atan2(abs(rx * fy - ry * fx), behind)) <= LINE_UP_DEG

    def _kick_lead_ms(self, p) -> float:
        """ms from deciding to kick until the kick's first frame: centring still needed + start."""
        centred_for = (self.now - self._stick_centred_since) if self._stick_centred_prev else 0.0
        unlock = (KICK_UNLOCK_MS + 30) if p.locked_on else 0.0
        guard = max(0.0, KICK_GUARD_DOWN_MS - (self.now - self._l1_out_t))    # (the guard has to be down)
        return KICK_START_MS + max(guard, unlock + max(0.0, KICK_NEUTRAL_MS - centred_for))

    def _bs_predicted(self, p, e, dist: float) -> bool:
        """Backstab geometry valid where both of us will be when a kick decided now starts."""
        if self._pred_cache[0] == self.now:
            return self._pred_cache[1]
        ok = False
        if dist <= PREDICT_NEAR_M and self._motion and self.now - self._motion[0][0] >= MOTION_WINDOW_MS * 0.6:
            fx, fy = G.facing_vector(e)
            rx, ry = p.loc_x - e.loc_x, p.loc_y - e.loc_y
            off_back = math.degrees(math.atan2(abs(rx * fy - ry * fx), -(rx * fx + ry * fy)))
            if off_back <= PREDICT_NEAR_DEG:
                t0, px, py, pr, ex, ey, er = self._motion[0]
                dt = (self.now - t0) / 1000.0
                wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
                ev = ((e.loc_x - ex) / dt, (e.loc_y - ey) / dt)
                pw, ew = wrap(p.rotation_raw - pr) / dt, wrap(e.rotation_raw - er) / dt
                # our motion relative to them, in polar form (distance, bearing): racing round their
                # back is a circle, which a straight-line guess flings outward (out of range)
                r0, th0 = math.hypot(px - ex, py - ey), math.atan2(px - ex, py - ey)
                r1, th1 = math.hypot(rx, ry), math.atan2(rx, ry)
                dr, dth = (r1 - r0) / dt, wrap(th1 - th0) / dt
                if math.hypot(*ev) < 12.0 and abs(dr) < 12.0:             # not a teleport / retarget
                    lead = self._kick_lead_ms(p) / 1000.0
                    ok = all(self._geo_at(e, ev, r1, th1, dr, dth, p.rotation_raw, pw, ew, lead * k)
                             for k in (0.5, 1.0))
        self._pred_cache = (self.now, ok)
        return ok

    @staticmethod
    def _geo_at(e, ev, r, th, dr, dth, prot, pw, ew, s: float) -> bool:
        """Backstab geometry s seconds ahead: they move in a straight line and keep turning; we
        keep our distance/bearing rates around them and our turn rate."""
        class _At:
            def __init__(self, x, y, rot):
                self.loc_x, self.loc_y, self.rotation_raw = x, y, rot
                self.rotation_deg = math.degrees(rot + math.pi)
        ex, ey = e.loc_x + ev[0] * s, e.loc_y + ev[1] * s
        r2, th2 = max(0.0, r + dr * s), th + dth * s
        a = _At(ex + r2 * math.sin(th2), ey + r2 * math.cos(th2), prot + pw * s)
        b = _At(ex, ey, e.rotation_raw + ew * s)
        return G.can_backstab_now(a, b, G.distance(a, b))

    def _bs_ready(self, p, e, dist: float) -> bool:
        """Press the backstab now? (Shared by the instinct and the routines that hand over to it,
        or they restart every tick waiting for each other.)"""
        # valid now, or (kick input) valid where we'll both be when the kick starts
        placed = G.can_backstab_now(p, e, dist) or (self.cfg.backstab_only and self.cfg.early_kick
                                                     and self._bs_predicted(p, e, dist))
        geo = (placed and self._kick_facing_ok(p, e) and self._side_kick_ok(p, e)
               and (p.sub in (Sub.NEUTRAL, Sub.RECOVER) or not self.cfg.backstab_only))
        ok = (geo and self._backstabbable(e) and not e.in_backstab and self._dn is None
              and p.animation_type != BACKSTAB_ANIM        # (our backstab's already going)
              # not out of our own kick, and not straight after the last press (2026-11-26: 261 presses
              # mid-kick and 205 within 0.4-1 s of the last one made 2 backstabs between them)
              and p.animation_type not in KICK_ANIMS
              and e.animation_type != BACKSTAB_ANIM          # their own backstab animation: wait for idle
              # still immune after their wake-up (the R1 itself goes down on the edge, not before)
              and self.now + self._r1_lead_ms(p) >= self._immune_until
              and not (e.animation_type in T.DODGE_ANIM       # rolling: not during its first frames
                       and e.raw.get("anim_timer", 9.0) < ROLL_IFRAME_S)
              and (self.now - self._bs_attempt_t >= BS_REPRESS_MS
                   or (p.animation_type == 0 and self.now - self._bs_attempt_t >= 400)))
        return ok and self._kick_worth_it(p, e, dist)

    def _kick_features(self, p, e, dist: float) -> list[float]:
        fx, fy = G.facing_vector(e)
        rx, ry = p.loc_x - e.loc_x, p.loc_y - e.loc_y
        ang = math.degrees(math.atan2(abs(rx * fy - ry * fx), -(rx * fx + ry * fy)))
        old = next((m for m in self._motion if self.now - m[0] >= 100), None)
        turn = spd = 0.0
        if old is not None:
            dt = max(1e-3, (self.now - old[0]) / 1000.0)
            turn = ((math.degrees(e.rotation_raw - old[6]) + 180) % 360 - 180) / dt
            spd = math.hypot(e.loc_x - old[4], e.loc_y - old[5]) / dt
        return KT.features(dist, ang, G.angle_diff_deg(e.rotation_deg, p.rotation_deg), turn, spd, int(e.sub))

    def kick_punish_rate(self, foe: str | None = None) -> float:
        foe = foe or self.foe
        if not foe:
            return KICK_PUNISH_PRIOR
        return self.hits.value(f"kick_punish:{foe}", SEED_KICK_PUNISH.get(foe, KICK_PUNISH_PRIOR))

    def punisher(self) -> bool:
        return self.kick_punish_rate() >= PUNISHER_RATE

    def _score_kick_punish(self, p, now_ms: float) -> None:
        """Every missed kick (a kick animation started): did a backstab on us follow?"""
        onset = p.animation_type in KICK_ANIMS and self._kick_prev_type not in KICK_ANIMS
        self._kick_prev_type = p.animation_type
        if self._kick_pending is not None:
            t0, foe = self._kick_pending
            hit = p.in_backstab
            if hit or now_ms - t0 > KICK_PUNISH_MS:
                key = f"kick_punish:{foe}"
                if key not in self.hits.table:
                    self.hits.record_value(key, self.kick_punish_rate(foe))     # start from the seed / prior
                self.hits.record_value(key, 1.0 if hit else 0.0, keep=KICK_PUNISH_KEEP)
                self._kick_pending = None
                if hit:
                    self._say(f"missed kick punished by {foe}: backstabbed (missed kicks getting punished: "
                              f"{self.kick_punish_rate(foe):.0%})")
        if onset and self._kick_pending is None and self.foe and not p.in_backstab:
            self._kick_pending = (now_ms, self.foe)

    def _kick_worth_it(self, p, e, dist: float) -> bool:
        """Kick tuner (user 2026-11-25): hold a kick that's unlikely to land for a moment while the
        spot is still improving (capped at kicktune.HOLD_MAX_MS); a volunteered back goes at once.
        Once per tick: _bs_ready is asked from several places."""
        if self.kick is None:
            return True
        if self._kick_memo[0] != self.now:
            x = self._kick_features(p, e, dist)
            ok = self.kick.should_press(x, self.foe, self.now)
            if ok and self.punisher():
                # they punish missed kicks: no "held long enough, take it" press on a bad chance
                pr = self.kick.prob(x, self.foe)
                ok = pr is None or pr >= PUNISHER_MIN_P
            self._kick_memo = (self.now, ok)
        return self._kick_memo[1]

    @staticmethod
    def _sig(e) -> tuple:
        """Their animation data; it stays frozen while they're down / backstab-immune."""
        raw = e.raw
        return (e.animation_type, raw.get("anim_id"), round(raw.get("anim_timer", 0.0), 3),
                round(raw.get("anim_timer2", 0.0), 3))

    def _watch_down(self, e) -> None:
        d = self._dn
        if d is None:
            return
        if e.hp <= 1:
            self._dn = None
            return
        if d.get("pose") is None:
            if self.now >= (d["edge"] if d.get("edge") is not None else d["t0"] + DOWN_POSE_STUN_MS):
                d["pose"] = (e.loc_x, e.loc_y, e.rotation_raw)
        if d["sig"] is None:
            if self.now >= d["settle"]:
                d["sig"] = self._sig(e)
            return
        moved = False
        if d.get("pose") is not None:
            px, py, pr = d["pose"]
            turn = abs(math.degrees((e.rotation_raw - pr + math.pi) % (2 * math.pi) - math.pi))
            moved = turn >= DOWN_TURN_DEG or math.hypot(e.loc_x - px, e.loc_y - py) >= DOWN_MOVE_M
        if self._sig(e) != d["sig"] or moved:
            if moved and self._sig(e) == d["sig"]:
                self._say("they're moving (turned / stepped) though their animation data hasn't changed: "
                          "they're up")
            took = self.now - d["t0"]
            self._dn, self._up_t = None, self.now
            self.hits.record_value(f"wake_ms:{d['kind']}", took, keep=0.7)
            edge = d.get("edge")
            if edge is None:                       # kickstun: a moment after they move
                self._immune_until, self._imm_edge = self.now + WAKE_HOLD_MS, None
                self._say(f"they're up ({took:.0f} ms after the kick): backstab in {WAKE_HOLD_MS} ms")
            elif edge > self.now:                  # straight up: still covered by the wake-up immunity
                self._immune_until, self._imm_edge = edge, edge
                self._say(f"they're up ({took:.0f} ms after the backstab): still immune for "
                          f"{edge - self.now:.0f} ms, backstab then")
            else:                                  # they stalled past it: open the moment they move
                self._immune_until, self._imm_edge = self.now, None
                self._say(f"they're up ({took:.0f} ms after the backstab, {self.now - edge:.0f} ms past "
                          f"their immunity): backstab now")
        elif self.now - d["t0"] > DOWN_MAX_MS[d["kind"]]:
            self._dn = None
            self._immune_until, self._imm_edge = self.now, None
            self._say("they've been down too long to tell: treating them as up")

    def _bs_immune_ms(self) -> float:
        """ms from our backstab's start until they can be backstabbed again: his own tuned value for
        this opponent, else for anyone, else BS_IMMUNE_MS."""
        for k in (f"bsimm:{self.foe}", "bsimm:*") if self.foe else ("bsimm:*",):
            if k in self.hits.table:
                return max(BS_IMMUNE_MIN_MS, min(BS_IMMUNE_MAX_MS, self.hits.table[k]))
        return BS_IMMUNE_MS

    def _bs_immune_tune(self, p, pad) -> None:
        """An R1 that went down right on the edge of their immunity tests the edge: a kick came out
        -> they were still immune, later next time; a backstab -> a little earlier."""
        r1 = bool(pad.buttons & R1)
        if (r1 and not self._r1_prev and self._imm_edge is not None and self.attack_type == Atk.BACKSTAB
                and 0 <= self.now - self._imm_edge <= BS_IMMUNE_JUDGE_MS):
            self._imm_try = (self.now, ([f"bsimm:{self.foe}"] if self.foe else []) + ["bsimm:*"])
            self._imm_edge = None
        self._r1_prev = r1
        if self._imm_try is None:
            return
        t0, keys = self._imm_try
        step = None
        if p.animation_type == BACKSTAB_ANIM:
            step = -BS_IMMUNE_EARLIER_MS
        elif p.animation_type in KICK_ANIMS and self.now > t0:
            step = BS_IMMUNE_LATER_MS
        elif self.now - t0 > BS_IMMUNE_RESULT_MS:
            self._imm_try = None
        if step is None:
            return
        self._imm_try = None
        base = self._bs_immune_ms()
        for k in keys:
            self.hits.table[k] = round(max(BS_IMMUNE_MIN_MS, min(BS_IMMUNE_MAX_MS, self.hits.table.get(k, base) + step)), 1)
        self.hits._dirty_since = self.hits._dirty_since or time.monotonic()
        self._say(f"wake-up kick on the edge of {self.foe or 'their'} immunity: "
                  f"{'backstab' if step < 0 else 'a kick came out (still immune)'} - "
                  f"{abs(step):.0f} ms {'earlier' if step < 0 else 'later'} next time "
                  f"({self.hits.table[keys[0]]:.0f} ms after the backstab starts)")

    def _r1_lead_ms(self, p) -> float:
        """ms from deciding to backstab until R1 goes down (unlock + stick centring)."""
        return self._kick_lead_ms(p) - KICK_START_MS

    def _wake_in(self) -> float | None:
        """ms until they should be up again (learned per kind), or None if we don't know."""
        if self._edown is None:
            return None
        kind, t0 = self._edown
        learned = self.hits.table.get(f"wake_ms:{kind}")
        return None if learned is None else t0 + learned - self.now

    def _wake_due(self) -> bool:
        """Lying down after our backstab, about to get up: press now so the kick lands on the
        first frame they're backstabbable."""
        left = self._wake_in()
        return left is not None and -300 < left <= WAKE_LEAD_MS

    def _side_kick_ok(self, p, e) -> bool:
        """From their side (past BS_SIDE_POS_DEGREES): will he still be in the window when the kick
        starts? (see SIDE_KICK_*). Behind them: always."""
        pos = self._off_their_back(p, e)
        if not G.SHOULDER_KICK or pos <= G.BS_SIDE_POS_DEGREES or not self._motion:
            return True
        t0, px, py, _pr, ex, ey, er = self._motion[0]
        dt = (self.now - t0) / 1000.0
        if dt < 0.04:
            return False                           # (no history yet: wait a moment)
        fx, fy = -math.sin(er), -math.cos(er)
        rx, ry = px - ex, py - ey
        pos0 = math.degrees(math.atan2(abs(rx * fy - ry * fx), -(rx * fx + ry * fy)))
        rate = (pos - pos0) / dt                   # + = he's losing their back
        turn = abs(math.degrees((e.rotation_raw - er + math.pi) % (2 * math.pi) - math.pi)) / dt
        return pos + rate * SIDE_KICK_LEAD_S <= SIDE_KICK_PRED_DEG or (turn < SIDE_KICK_STILL_DPS and rate <= 0.0)

    def _kick_facing_ok(self, p, e) -> bool:
        """Facing them closely enough for the kick-backstab: behind them KICK_FACING_MAX; at their side
        (just past the shoulder) the flick turns him in at their hip, so KICK_FACING_SIDE_MAX."""
        side = G.SHOULDER_KICK and self._off_their_back(p, e) > G.BS_SIDE_POS_DEGREES
        return self._facing_off_deg(p, e) <= (KICK_FACING_SIDE_MAX if side else KICK_FACING_MAX)

    @staticmethod
    def _facing_off_deg(p, e) -> float:
        """How far our facing is from the direction to them."""
        h = G.heading_to(p, e)
        return math.degrees(abs((G.facing_heading(p) - h + math.pi) % (2 * math.pi) - math.pi))

    def _we_backstabbed(self) -> bool:
        return self.now - self._bs_attempt_t < 3500

    @staticmethod
    def _backstabbable(e) -> bool:
        """Their swing doesn't stop a backstab (2026-11-27). Until then he waited for their recovery
        ("live 2026-11-22: R1 from dead behind during their windup gave plain R1s" - two presses), and
        against an R1 spammer that's most of the fight: user, "I'm spamming R1 and he just can't sink
        a backstab ... HE NEEDS TO ACTUALLY BACKSTAB ME". Recordings 11-24..27: backstabs landed ON
        him while he was winding up 288 times; he stood in a valid spot behind a swinging opponent,
        free to press, for 260 s without pressing; of 135 strafe trips that got within 50 deg of the
        user's back, 82 never pressed (9% backstabs) and the 53 that pressed landed 72%."""
        return BS_MID_SWING or e.sub not in (Sub.WINDUP, Sub.WINDUP_CLOSING, Sub.WINDUP_GHOST_HIT,
                                             Sub.ACTIVE_DURING_HURTBOX)

    def _poise_holds(self, p, e) -> bool:
        """His poise right now is above this swing's poise damage - no exceptions (a fast blade's
        swing counts FAST_BLADE_POISE where the table has nothing)."""
        if "poise" not in p.raw or p.sub == Sub.POISE_BROKEN:
            return False
        dmg, margin = self._swing_poise(e)         # (a fast blade's guess keeps the tank margin)
        # (a known value needs no margin: live 2026-11-26 his 61 went 61 -> 31 -> 1 under a 30-a-hit
        # chain and only the third hit staggered him)
        return dmg is not None and p.poise > dmg + margin

    def _swing_poise(self, e):
        """(poise damage of their swing, margin to keep), or (None, 0) when it isn't known."""
        dmg, margin = poise_damage_known(e.r_weapon, e.animation_type), 0.5
        if dmg is None:
            dmg = SEEN_POISE.get(e.animation_type)
        if dmg is None and self._fast_blade(e) and T.ATTACK_ANIM.get(e.animation_type, 0) in (2, 4, 5):
            dmg, margin = FAST_BLADE_POISE, self.cfg.tank_margin
        return dmg, margin

    def _chain_holds(self, p, e) -> bool:
        """His poise holds this swing, and - when their swing usually leads into another - the next
        one too. Live 2026-11-27 vs a 30-a-hit blade: "30.0 poise dmg vs our 31: tanking it" left him
        on 1 poise in the middle of an R1 chain, and the rest of the chain staggered him (5 hits, 1240
        HP, no backstab)."""
        if not self._poise_holds(p, e):
            return False
        # (a chain = a swing this opponent has shown he follows up more often than not; until that's
        # been seen a single hit is still traded for the backstab - user 2026-11-23)
        if self.follow_rate(e.anim_id) <= FOLLOW_PRIOR:
            return True
        dmg, margin = self._swing_poise(e)
        return dmg is not None and p.poise - dmg > dmg + margin

    def _tank_pays(self, p, e) -> bool:
        """Taking this hit on poise to go round them is worth it: the poise is there for the chain
        (_chain_holds) and tanking has been turning into backstabs against this opponent (the
        TANK_MIN_RATE gate, with TANK_EXPLORE to notice if it starts working). Recordings 2026-11-26/27
        vs a fast blade, every build: half of all HP lost was hits taken while strafing round them,
        about 5 hits (1650 HP) per backstab (1365), "tanks turning into backstabs: 15%"."""
        if not self._chain_holds(p, e):
            return False
        if not self.foe:
            return True
        swing = (e.anim_id, e.animation_type)
        if self._pays_gate[0] != swing:
            rate = self.hits.value(f"tank_bs:{self.foe}", TANK_PRIOR)
            ok = rate >= TANK_MIN_RATE or self.rng.random() < TANK_EXPLORE
            self._pays_gate = (swing, ok)
            if not ok:
                self._say(f"taking hits hasn't been turning into backstabs vs {self.foe} "
                          f"({rate:.0%}): not tanking this one")
        return self._pays_gate[1]

    def _can_tank(self, p, e, gates: bool = True) -> float:
        """Poise damage of the incoming attack if we can take it without staggering, else 0."""
        if not self.cfg.poise_tank or p.sub == Sub.POISE_BROKEN or p.in_backstab:
            return 0.0
        if "poise" not in p.raw or self._max_hp <= 0:
            return 0.0
        dmg = poise_damage_known(e.r_weapon, e.animation_type)
        if dmg is None:
            dmg = SEEN_POISE.get(e.animation_type)
        fast = self._fast_blade(e) and self.cfg.backstab_only
        if dmg is None and fast and T.ATTACK_ANIM.get(e.animation_type, 0) in (2, 4, 5):
            dmg = FAST_BLADE_POISE
        # (curved swords used to get CURVED_POISE_GUESS here - tank and race them hard, 2026-11-24 -
        # until a Falchion took 19.8k for 2.8k in 4.7 min, 2026-11-26: they're outspaced like the rest)
        if dmg is None:                     # attack not in the table: don't gamble
            return 0.0
        hurt = self.hits.get(e.r_weapon, e.animation_type)
        if self.cfg.backstab_only:
            # Havel/club (user, 2026-11-23): "rolls when he has enough poise to trade with a
            # backstab - this should not be". A ~490 Zweihander hit for a 1150-1450 backstab is a
            # good trade; just don't trade into a hit we might not survive.
            need = (hurt if hurt is not None else TANK_UNKNOWN_FRAC * self._max_hp)
            if p.hp - need < TANK_KEEP_FRAC * self._max_hp:
                return 0.0
        else:
            if p.hp < self.cfg.tank_min_hp_frac * self._max_hp:
                return 0.0
            if hurt is not None and hurt > self.cfg.tank_max_dmg_frac * self._max_hp:
                return 0.0                  # it doesn't stagger us, but it hurts too much
        if p.poise <= dmg + self.cfg.tank_margin and not (fast and not gates):
            return 0.0                      # (a katana / curved sword: strafe through it anyway - user)
        if not gates:                       # (the strafe backstab: poise alone decides - user 2026-11-26)
            return max(dmg, 0.1)
        if self.foe and not self._safe_recovery(e):
            # tanking to pivot only works if they don't follow it up (user 2026-11-26: a curved
            # sword's chain hit him again and again while he pivoted round it - 10.5k of 19.8k)
            return 0.0
        if self.foe:
            swing = (e.anim_id, e.animation_type)
            if self._tank_gate[0] != swing:
                rate = self.hits.value(f"tank_bs:{self.foe}", TANK_PRIOR)
                ok = rate >= TANK_MIN_RATE or self.rng.random() < TANK_EXPLORE
                self._tank_gate = (swing, ok)
                if not ok:
                    self._say(f"tanking hasn't been turning into backstabs vs {self.foe} "
                              f"({rate:.0%}): dodging instead")
            if not self._tank_gate[1]:
                return 0.0
        return max(dmg, 0.1)

    # --------------------------------------------------------------- minds
    def defense_features(self, p, e) -> np.ndarray:
        h = self.history.distances
        return np.array([G.legacy_distance(p, e), h[0], h[1], h[2], h[3],
                         G.legacy_angle_delta_from_front(p, e), e.velocity,
                         G.legacy_rotation_difference(p, e)])

    def backstab_threat(self, p, e) -> float:
        """-1..1: how likely a backstab on us is in the next second."""
        if self.threat_net is not None:
            x = self.threat.features(p.animation_type != 0, e.animation_type != 0)
            return self.threat_net(x) if x is not None else -1.0
        return self.defense_net(self.defense_features(p, e))

    def defense_mind(self, p, e) -> tuple[Def, bool]:
        choice = Def.NONE
        dist = G.distance(p, e)
        if self.cfg.use_defense_net and (self.threat_net is not None or self.defense_net is not None):
            out = self.backstab_threat(p, e)
            # not at point blank: every recording to 2026-11-23, host neutral and facing us
            # within 1.3 m -> counter-strafe got backstabbed 24% of the time (19 times),
            # backing off 8%.
            if (out > (THREAT_ON if self.threat_net is not None else 0.5) and STRAFE_MIN_M <= dist < 5 and e.sub == Sub.NEUTRAL
                    and self.now - self._disengage_t > NO_STRAFE_AFTER_ROLL_MS):
                walls = self._walls(p)
                if walls is not None and walls.back_covered(p):
                    # wall right behind us: nowhere for them to stand for a backstab
                    if self.now - self._said_wall > 5000:
                        self._said_wall = self.now
                        self._say("back to the wall: no need to counter-strafe")
                else:
                    choice = Def.COUNTER_STRAFE_LEFT
                    self._last_bs_pred = float(out)
        # Live 2026-11-23: the host hugged the bot (0.3-0.6 m) against the wall; it held its
        # ground strafing, turned to follow them along the wall, and showed them its back.
        # A human that close in neutral is setting up a backstab: roll out to open floor.
        pivoting = self.in_attack() and self.attack_type == Atk.PIVOT_BS
        facing_us = (self._they_face_us(p, e, 35.0) and self.now - self.t_atk > 600) if pivoting \
            else self._they_face_us(p, e)          # mid-pivot: only if they turned back to us
        if (False and dist < CLOSE_M and e.sub == Sub.NEUTRAL and facing_us
                and p.stamina >= ROLL_STAMINA and p.sub >= Sub.LOCK_IN and self._only_low_priority()
                and self.now - self._disengage_t > DISENGAGE_COOLDOWN_MS):
            # Recordings to 2026-11-23: at point blank a roll got backstabbed 33%, a kick 1 of
            # 2, a counter-strafe 24%, backing off (SPACE, locked on) 8%. So back off; if we
            # can't (they're right on us, or a wall's behind us), jab them with an R1.
            walls = self._walls(p)
            stuck = walls is not None and walls.free_run(
                p.loc_x, p.loc_y, G.heading_to(p, e) + math.pi) < 1.0
            self._disengage_t = self.now
            if (dist < JAB_M or stuck) and not self.waking_up():
                self._override_low_priority()
                self._jab_now = True
                self._say(f"pinned ({dist:.1f} m{', wall behind' if stuck else ''}): jabbing")
            elif not (self.in_attack() and self.attack_type == Atk.SPACE):
                self._override_low_priority()      # drop strafing / pivoting: back off
                self._say(f"too close ({dist:.1f} m) in neutral: backing off")
        their_bs = e.animation_type == BACKSTAB_ANIM and p.animation_type != BACKSTAB_ANIM
        if not their_bs:
            self._e_bs_t = None
        elif self._e_bs_t is None:
            self._e_bs_t, self._esc_rolled = self.now, False
        if (their_bs and not p.in_backstab and not self._esc_rolled and dist <= ESCAPE_ROLL_M
                and ESCAPE_ROLL_FROM_MS <= self.now - self._e_bs_t <= ESCAPE_ROLL_UNTIL_MS
                and p.sub in (Sub.NEUTRAL, Sub.RECOVER) and p.stamina >= ROLL_STAMINA
                and not self.in_dodge() and not self.slowed):
            # their backstab is playing and we're not held in it: roll the damage
            self._override_low_priority()
            self._esc_rolled = True
            choice = Def.STANDARD_ROLL
            self._say(f"backstab escape ({dist:.1f} m, {self.now - self._e_bs_t:.0f} ms into their backstab "
                      "animation, not held): rolling the damage")
            return choice, False                   # (nothing below - turn to face, counter strafe - overrides it)
        if p.in_backstab and not self._we_backstabbed():
            # waking up from THEIR backstab: avoid the chain. (in_backstab is also set while
            # we do the backstabbing; live the bot mashed escapes through its own backstab
            # and rolled away from a knocked-down enemy.)
            # User 2026-11-23: a quick wake-up every time lets them prepare (parry / backstab
            # the get-up). With them close enough to try, sometimes stay down instead.
            if self._wait_out is None:
                self._wait_out = dist <= WAIT_OUT_M and self.rng.random() < self._st("wait_out_chance")
                if self._wait_out:
                    self._say(f"down with them {dist:.1f} m away: waiting it out (mix-up)")
            if (not self._wait_out
                    and self.now - self._victim_escape_t > VICTIM_ESCAPE_EVERY_MS):
                self._victim_escape_t = self.now   # (was every 0.13-0.4 s: 20 presses per backstab)
                choice = self.rng.choice([Def.OMNISTEP_BACKWARDS, Def.REVERSE_ROLL_BS])
        # Enemy close behind us: hit them to cancel their backstab. The C had no
        # distance check, so it swung at the air whenever they were anywhere behind.
        # Recordings to 2026-11-23, host neutral and on us: ghost hit (back turned in the
        # windup) -> backstabbed 4 of 7, walking backward 6 of 15 (they follow, and with lag
        # the backstab lands from 1.2-1.9 m on our screen), reverse roll 0 of 12.
        pivoting = self.in_attack() and self.attack_type in (Atk.PIVOT_BS, Atk.STRAFE_BS)  # going round them
        # against a laggy opponent these checks judge where they are NOW (see LAG_COMP_*): their position on
        # screen is lag-old, and he "won" back races he'd lost (player_cd98d2 2026-11-28, ~560 ms: 219 backstabs
        # on him, 205 with no dodge or turn at all). His own backstab still aims at the screen (the game judges
        # it there).
        # (user 2026-11-28: "always account for latency, but know that backstabs are attacker sided" - their
        # backstab on him is judged on their screen: where they really are now (ed) against where they see him (ps))
        ed = self._lag_view(e)
        ps = self._seen_by_them(p)
        dd = G.distance(ps, ed)
        winning = self._winning_race_lag(p, e, ed, ps)
        lat = self._enemy_lateral_speed(ps, ed)
        circled = (dd <= CIRCLE_M and e.sub == Sub.NEUTRAL and not self._attacking(e)
                   and CIRCLE_MIN_RADPS * max(dd, 0.5) <= lat <= CIRCLE_MAX_MPS
                   and self._they_face_us(ps, ed) and not pivoting and not winning
                   and not p.in_backstab and not e.in_backstab and p.sub >= Sub.LOCK_IN)
        if not circled:
            self._circled_since = None
        elif self._circled_since is None:
            self._circled_since = self.now
        if (choice == Def.NONE and circled and self.now - self._circled_since >= CIRCLE_HOLD_MS
                and not self.in_dodge()):
            self._counter_strafe(p, e, dist, f"they're circling us ({lat:.1f} m/s across)")
        countering = self.now - self._counter_t < 400
        behind_us = (dd <= BS_CANCEL_RANGE and bool(G.backstab_state(ed, ps, dd))
                     and e.sub == Sub.NEUTRAL and self._they_face_us(ps, ed) and not pivoting
                     and not p.in_backstab and not e.in_backstab)
        followed = (dist < FOLLOW_M and e.sub == Sub.NEUTRAL and e.animation_type != BACKSTAB_ANIM
                    and self._they_face_us(p, e)            # them on us, not us behind them
                    and not pivoting and not p.in_backstab and not self.in_dodge())
        if not followed:
            self._followed_since = None
        elif self._followed_since is None:
            self._followed_since = self.now
        # retired 2026-11-23 for racing (user): being close is the plan now
        stuck_on_us = False and followed and self.now - self._followed_since >= FOLLOW_MS
        if countering:
            pass                                   # stepping back into our own strafe backstab
        elif ((behind_us or stuck_on_us) and p.stamina >= ROLL_STAMINA and p.sub >= Sub.LOCK_IN
                and self._only_low_priority()
                and self.now - self._escape_roll_t > ESCAPE_ROLL_COOLDOWN_MS
                and not (behind_us and lat <= CIRCLE_MAX_MPS
                         and self._counter_strafe(p, e, dist, "they're behind us"))):
            self._override_low_priority()
            self._escape_roll_t = self.now
            self._followed_since = None
            # user 2026-11-23: roll less - turn to face them instead of rolling out
            choice = Def.TURN_TO_FACE if behind_us else Def.REVERSE_ROLL_BS
            self._say("they're behind us: turn to face them" if behind_us
                      else f"they keep following ({dist:.1f} m): reverse roll out")
        elif (choice == Def.NONE and dd < PIVOT_DETECT_M and e.sub == Sub.NEUTRAL and not pivoting
              and not winning
              and not p.in_backstab and p.sub >= Sub.LOCK_IN and self._only_low_priority()
              and self.now - self._turn_t > TURN_COOLDOWN_MS
              and self._enemy_lateral_speed(ps, ed) > PIVOT_LATERAL_MPS):
            self._override_low_priority()
            self._turn_t = self.now
            choice = Def.TURN_TO_FACE
            self._say(f"incoming pivot ({dist:.1f} m, {self._enemy_lateral_speed(p, e):.1f} m/s across): "
                      "unlock and turn")
        return choice, False

    def attack_features(self, p, e) -> np.ndarray:
        h = self.history
        return np.array(
            list(h.distances) +
            [h.enemy_stamina_estimate(e), e.poise, poise_damage_for_attack(p.r_weapon, 46),
             p.poise, poise_damage_for_attack(e.r_weapon, 46)] +
            list(h.ai_hp) + [p.stamina] + list(h.last_anim_types_enemy) + [p.bleed_status],
            dtype=np.float64)

    def attack_mind(self, p, e) -> Atk:
        choice = Atk.NONE
        dist = G.distance(p, e)
        hold = self._spacing_reach(e) + self.cfg.spacing_margin
        walls = self._walls(p)
        if walls is not None and walls.wall_distance(e.loc_x, e.loc_y) < -OUTSIDE_M:
            # Live 2026-11-23 the host waited outside the walls (16.8 m away) and the bot pushed
            # into the wall toward them for 23 s. Wait in the middle instead.
            return Atk.WAIT_MIDDLE
        if self.on_rock:
            # up on a rock with them: kick from where he stands, nothing that moves him (see ROCK_KICK_*)
            if (e.hp > 1 and dist <= ROCK_KICK_M and self.now >= self._kick_first_next
                    and not self._they_are_down(p, e) and not p.in_backstab and not e.in_backstab
                    and BACKSTAB_ANIM not in (p.animation_type, e.animation_type)
                    and not self.waking_up() and p.stamina >= ATTACK_STAMINA):
                self._kick_first_next = self.now + self.rng.uniform(*ROCK_KICK_GAP_MS)
                self._say(f"on the rock with them ({dist:.1f} m): kick from here")
                return Atk.KICK
            return Atk.NONE
        if self.homing_active() and not self.is_down(p) and e.hp > 1:
            return Atk.EVADE                    # homing sorcery up: get away (user)
        if (self._archer(e) and not self._they_are_down(p, e) and not p.in_backstab and not e.in_backstab
                and BACKSTAB_ANIM not in (p.animation_type, e.animation_type)):
            # an archer: chase them down, R1s and ghost rolling attacks when there's no backstab (see ARCHER)
            if self._archer_next is None or (self.in_attack() and self.attack_type in (Atk.GHOST_HIT, Atk.ROLL_GHOST)
                                             and self.t_atk != self._archer_pick_t):
                self._archer_pick_t = self.t_atk if self.in_attack() else None
                self._archer_next = "roll" if self.rng.random() < ARCHER_ROLL_FRAC else "r1"
            free = not G.can_backstab_now(p, e, dist) and not self.waking_up()
            if (self._archer_next == "roll" and free and dist <= ARCHER_ROLL_M
                    and p.stamina >= ROLL_STAMINA + ATTACK_STAMINA):
                if self._roll_room_side(p, e) is not None:
                    return Atk.ROLL_GHOST
                self._archer_next = "r1"           # (no floor on either flank: the R1 this time)
                self._say(f"rolling attack due, but no flank with {ROLL_ROOM_M:.1f} m of clear floor "
                          f"({dist:.1f} m from them): ghost R1 instead")
            if (self._archer_next == "r1" and free and dist <= min(ARCHER_R1_M, p.weapon_range)
                    and p.stamina >= ATTACK_STAMINA):
                return Atk.GHOST_HIT               # the R1 is a ghost too: wound up faced away, turned in
            return Atk.ARCHER
        if (self.kick_first and e.hp > 1 and dist <= KICK_FIRST_M and self.now >= self._kick_first_next
                and self.now >= self._kick_race_until and not self._they_are_down(p, e)
                and not p.in_backstab and not e.in_backstab
                and BACKSTAB_ANIM not in (p.animation_type, e.animation_type)
                and not self.waking_up() and p.stamina >= ATTACK_STAMINA):
            self._kick_first_next = self.now + self.rng.uniform(*KICK_FIRST_GAP_MS) + TURTLE_APPROACH_MS
            self._turtle_force, self._turtle_why = "kick", "Darkroot: kick first"
            return Atk.TURTLE                   # walk into kick reach and kick (through a rock / tree)
        if (self.back_blocked and e.hp > 1 and not self._they_are_down(p, e) and not p.in_backstab
                and not e.in_backstab and BACKSTAB_ANIM not in (p.animation_type, e.animation_type)
                and not self.waking_up() and self.now >= self._blocked_next_t):
            return Atk.BLOCKED                  # no way round to their back: jumps / ghost rolls
        if (self.now - self._counter_t < 400 and e.hp > 1 and not self.cfg.bs_sprint_only
                # (not once their backstab has us: the strafe quit at once and restarted every tick -
                # replay 2026-11-26)
                and not p.in_backstab and not e.in_backstab and e.animation_type != BACKSTAB_ANIM
                and not self.is_down(p) and dist <= STRAFE_BS_QUIT_M):     # (...or they'd run out of its range)
            return Atk.STRAFE_BS                # they're circling us: step back, our own strafe backstab
        if e.animation_type in SURGE_ANIMS and dist >= SURGE_REACH_M - 0.5:
            choice = Atk.KEEP_OUT               # fire surge: stay out of its range (user)
        elif self._they_are_down(p, e) and dist <= 8.0:
            choice = Atk.OKI                    # they're down: be at their back for the wake-up
        elif (trapped := self._trapped_mix(p, e, dist)) is not None:
            choice = trapped                    # we're trapped in a corner: rolling attacks / kicks
        elif self._corner_camping(p, e, dist):
            choice = Atk.KNIVES                 # corner camper: poison knives till they come out
        elif (corner := self._corner_mix(p, e, dist)) is not None:
            choice = corner                     # corner camper: wall backstab / kick / max-range jump
        elif ((back_wall := self._back_to_wall(p, e)) and self.now < self._wall_pull_until
              and dist <= WALL_PULL_M and e.hp > 1):
            choice = Atk.WAIT_MIDDLE            # the wall backstab isn't getting in: pull them off the wall
        elif back_wall and self._wall_bs_ok(p, e, dist):
            # their back's to the wall (user 2026-11-26: "player_6c42f0 is abusing the wall"): the
            # wall backstab, ahead of a race for a back there's no room behind
            choice = Atk.WALL_BS
        elif ((self.now < self._kick_race_until or self.now < self._opener_race_until)
              and dist <= hold + RACE_EXTRA_M + 2.0 and not back_wall):
            choice = Atk.RACE                   # after a kick: get round to their back now
        elif self._wall_bs_ok(p, e, dist):
            choice = Atk.WALL_BS                # wall at their side: wedge in beside them (unlocked), flick + R1
        elif self._camping(e, dist, hold) and not self.waking_up():
            choice = Atk.CHARGE                 # they sit / cast / buff at range: go get them
        elif dist > hold + 1.5 and not (e.sub == Sub.NEUTRAL and not self.cfg.bait
                                        and self._relentless_ok(p, e, dist, back_wall)):
            choice = Atk.MOVE_UP                # far: close in to spacing range
        elif ((self._turtling(p, e, dist) or self._no_cast(e, dist))
              and not (self._bait_on() and self._enemy_static_ms() < BAIT_TURTLE_MS)
              and self.now >= self._turtle_next and not self.waking_up() and p.stamina >= ATTACK_STAMINA
              # a poisoned corner camper gets max-range jumps only (user 2026-11-25), not the turtle
              # mix's point-blank jump between them (2026-11-26, once the knives ended sooner)
              and not (self.poisoned and self._corner_since is not None)):   # (them by a corner, however deep we are)
            choice = Atk.TURTLE                 # turtling / no-cast loop: kicks / jumping attacks / roll ghosts
        elif e.sub == Sub.NEUTRAL:
            # User 2026-11-23 (6-3 with this character vs the host the bot went 3-26 against):
            # don't back off in neutral, race round them for the back.
            # User 2026-11-23: pivots shouldn't be the only plan. From neutral, threaten with
            # forward movement and bait theirs (footsies); punish their forward movement with a
            # run backstab; race round for the back only when they sit still.
            closing = self._enemy_closing_speed(p, e)
            if self._jogging(p, e, dist) and p.stamina >= ATTACK_STAMINA + 10:
                choice = Atk.JOG_CHASE          # they jog around: sprint after their back (user 2026-11-26)
            elif self._bait_ok(p, e, dist, back_wall):
                if (RUN_BS_MIN_M <= dist <= RUN_BS_MAX_M and closing > self._st("run_bs_closing")
                        and self._overextended(p, e)       # (a step in isn't it: they've come BAIT_OVEREXT_M)
                        and p.stamina >= ROLL_STAMINA + ATTACK_STAMINA and not self.waking_up()):
                    # they've walked in on him: sprint in for the backstab (round a spear, not down its line)
                    self._bait_go_t = self.now
                    choice = Atk.PIVOT_BS if self._is_spear(e) else Atk.RUN_BS
                elif (self._enemy_static_ms() >= BAIT_STILL_MS and not back_wall
                      and dist <= RELENTLESS_M and not self._shield_mostly_up() and not self._no_cast(e, dist)
                      and p.stamina >= ROLL_STAMINA + ATTACK_STAMINA and not self.waking_up()
                      and (self._walls(p) is None or self._walls(p).behind_reachable(e))):
                    # they're just standing there: that's a back to take, not something to wait out
                    if self.now - self._bait_still_said > 4000:
                        self._bait_still_said = self.now
                        self._say(f"they've stood still {self._enemy_static_ms():.0f} ms at {dist:.1f} m: "
                                  "sprinting round for their back")
                    self._bait_go_t = self.now
                    choice = Atk.RACE
                else:
                    choice = Atk.BAIT           # out of reach, guard up, patient
            elif (self._bait_on() and self._bait_finish(p, e, dist) and e.hp > 1 and not back_wall
                  and not self.waking_up() and self._dn is None and not self.homing_active()
                  and not p.in_backstab and not e.in_backstab and p.stamina >= ATTACK_STAMINA + 10):
                choice = Atk.STRAFE_BS          # as good as behind them: locked on, finish the trip
            elif (self._fast_blade(e) and self.cfg.backstab_only and not self.cfg.bs_sprint_only
                  and dist <= FAST_BLADE_M and not back_wall
                  and p.stamina >= ATTACK_STAMINA + 10 and not self.waking_up() and self._dn is None
                  and e.hp > 1 and not self.homing_active() and self.now >= self._fast_blade_next
                  and p.hp >= (TANK_KEEP_FRAC + 0.15) * max(self._max_hp, 1)):
                # katana / curved sword: don't dance in front of it - lock on and strafe to their back
                self._fast_blade_next = self.now + STRAFE_BS_MAX_MS + FAST_BLADE_GAP_MS
                choice = Atk.STRAFE_BS
            else:
                # The rest of neutral is the outcome learner's pick (user 2026-11-26: "Let's do both"):
                # run backstab, race, footsies, openers copied from opponents - each under the same
                # gate as before; priors in the old order (run backstab > race > footsies > openers).
                options = {}
                if (RUN_BS_MIN_M <= dist <= RUN_BS_MAX_M and closing > self._st("run_bs_closing")
                        and self.advance_rate() < FOLLOW_SAFE      # (their walk-ins usually turn into attacks: space)
                        and p.stamina >= ROLL_STAMINA + ATTACK_STAMINA and not self.waking_up()):
                    # (a spear: not straight down its line - the sprint round their side instead)
                    options["run_bs"] = Atk.PIVOT_BS if self._is_spear(e) and not back_wall else Atk.RUN_BS
                if ((relentless := self._relentless_ok(p, e, dist, back_wall))
                        and not self._shield_mostly_up() and not self._no_cast(e, dist)):
                    options["race"] = Atk.RACE      # on their back, always (see Config.relentless)
                elif (not relentless and dist <= hold + RACE_EXTRA_M and not back_wall      # (no room behind them to race to)
                      and not (self.cfg.bs_sprint_only and dist < self._spacing_reach(e))   # (from out of reach)
                      and self._enemy_static_ms() > self._st("race_static_ms")   # (curved swords no longer special: 2026-11-26)
                      and not self._shield_mostly_up()     # a still shield gets the turtle mix-up
                      and not self._no_cast(e, dist)):     # so does the no-cast loop
                    options["race"] = Atk.RACE
                if "race" in options and self._enemy_static_ms() > self._st("race_static_ms"):
                    # they're standing still: that's the back to take - not a learner pick that can land on
                    # footsies / an opener (live 2026-11-28: footsies ran out 7 stand-stills, no attempt)
                    choice = Atk.RACE
                else:
                    choice = self._neutral_pick(p, e, dist, options, relentless=bool(relentless) and "race" in options)
        bleed_ok = "bleed_status" not in p.raw or p.bleed_status > 40
        whiffed = Sub.LOCK_IN <= e.sub < Sub.NEUTRAL      # their attack is over, they're recovering
        if e.animation_type in T.DODGE_ANIM:
            whiffed = False         # a roll isn't a whiff: punishing rolls hit 30% (15/50) and
                                    # they roll behind us; attacks' recoveries 51% (41/80)
        if self.now - self._last_damage_t < 700:
            whiffed = False         # it hit us: not a whiff, and they're probably chaining
        if e.sub == Sub.ACTIVE_HURTBOX_OVER and e.dodge_time_remaining > -WHIFF_MARGIN_S:
            whiffed = False         # only just "over" by the table: lunges hit late (live 2026-11-23)
        # Attack only into a whiff / stuck animation. Live 2026-11-22 the attack net fired a
        # GHOST_HIT + DEAD_ANGLE at a neutral host 2.4 m away: ~1.2 s committed, and the ghost
        # hit turns our back to them during the windup -> they walked round and backstabbed.
        if choice == Atk.NONE and not whiffed:
            # they're mid-attack but it isn't about to hit us (instinct handles that): keep
            # moving. Live 2026-11-23 the bot stood still out of every roll ("like a dingus")
            # until their whole string was over.
            choice = Atk.SPACE
            # (their swing's past its hit - LOCK_IN on - not while it's still coming at us: the dodge for
            # that cancelled the pivot every tick and it restarted, replay 2026-11-26)
            if (Sub.LOCK_IN <= e.sub < Sub.NEUTRAL and dist <= WHIFF_RACE_M and not self.waking_up()
                    and self._relentless_ok(p, e, dist, self._back_to_wall(p, e))):
                choice = Atk.PIVOT_BS          # relentless: they're busy - round to their back
            elif self._bait_taken(p, e, dist):
                choice = Atk.PIVOT_BS          # they swung at air from out of reach: in, round to their back
        if dist <= p.weapon_range + PUNISH_RUN_M and p.stamina >= POKE_STAMINA and bleed_ok and whiffed:
            if not self.cfg.backstab_only:
                choice = Atk.PUNISH
            elif self.now - self._last_roll_t < POST_ROLL_MS and dist <= p.weapon_range:
                choice = Atk.GHOST_HIT     # "if you're going to roll R1, do a ghost strike" (user)
        if (self.cfg.backstab_only and whiffed and dist <= WHIFF_RACE_M and choice != Atk.GHOST_HIT
                and not self.cfg.bs_sprint_only
                and choice not in (Atk.OKI, Atk.KEEP_OUT) and not self.waking_up()
                and (self._safe_recovery(e) or self.cfg.relentless)):   # (an attack they usually follow up: keep spacing)
            choice = Atk.PIVOT_BS          # their swing's over: get round to their back while they recover
                                           # (RACE quits on a non-neutral target: it restarted every tick)
        return choice

    # ---------------------------------------------------------------- dodge
    def dodge(self, p, e, inst: Instinct, net_choice: Def, pad) -> None:
        # One dodge per swing. The roll routine ends as soon as the roll locks in, and the
        # same incoming hit then started another one every tick (live 2026-11-22: ~30
        # starts per swing), mashing circle and queueing extra rolls.
        swing = (e.anim_id, e.animation_type)
        repeat = inst.priority == Priority.DODGE and swing == self._dodged_swing
        choice = inst.defense if inst.priority == Priority.DODGE else net_choice
        for_attack = inst.priority == Priority.DODGE and choice != Def.TURN_TO_FACE
        if (p.animation_type in KICK_ANIMS and not for_attack and not self.in_dodge()
                and choice in ROLL_DEFS | {Def.FLEE_ROLLS}):
            choice = Def.NONE                  # never roll out of our kick unless it's from an attack
        if choice in ROLL_DEFS and p.stamina < ROLL_STAMINA:
            # can't afford the roll: block it (escape rolls just don't happen)
            choice = (Def.PERFECT_BLOCK if inst.priority == Priority.DODGE
                      and not self._bs_before_block(p, e, G.distance(p, e)) else Def.NONE)
        if not self.in_any() and p.sub >= Sub.LOCK_IN and not repeat and choice != Def.NONE:
            self.dodge_type = choice
            self.dodge_state = ACTIVE
            self.t_def = self.now
            self._roll_heading = (self._pending_heading if choice == Def.STANDARD_ROLL
                                  and inst.priority != Priority.DODGE else None)
            if choice == Def.STANDARD_ROLL and self._wave_heading is not None:
                self._roll_heading, self._wave_heading = self._wave_heading, None
            self._dodge_for_attack = for_attack
            self._roll_from_sprint = choice in ROLL_DEFS | {Def.FLEE_ROLLS} and self._sprinting()
            self._sprint_l1 = self._roll_from_sprint
            if self._roll_from_sprint:
                self._sprint_since, self._sprint_req = None, False   # the sprint's B lets go
            if choice in ROLL_DEFS:
                self._last_roll_t = self.now
            if choice == Def.TOGGLE_ESCAPE:
                self._toggle_escape_t = self.now
            if inst.priority == Priority.DODGE:
                self._dodged_swing = swing
            why = ""
            if self.dodge_type in (Def.COUNTER_STRAFE_LEFT, Def.COUNTER_STRAFE_RIGHT):
                why = f" (backstab predicted {getattr(self, '_last_bs_pred', 0.0):.2f})"
            if self._roll_from_sprint:
                why += " (mid-sprint: block held, fresh B tap - no jump)"
            self._say(f"start dodge {self.dodge_type.name}{why}")
        self._pending_heading = None
        if not self.in_dodge():
            return
        t = self.now - self.t_def
        if self._sprint_l1:
            # mid-sprint: block held until the roll is out (B alone here is a jump - user: "you
            # never ever want to jump"), and B up for a frame first so the roll's B is a fresh tap
            if p.anim_id in OWN_ROLL_IDS or p.anim_id == 680 or t > SPRINT_ROLL_MAX_MS:
                self._sprint_l1 = False
            else:
                pad.buttons |= L1
        if self._roll_from_sprint:
            if t < SPRINT_ROLL_GAP_MS:
                return
            self._roll_from_sprint = False         # gap done: the roll routine starts now
            self.t_def, t = self.now, 0.0
        fn = {
            Def.STANDARD_ROLL: self._roll, Def.BACKSTEP: self._backstep,
            Def.OMNISTEP_BACKWARDS: self._omnistep, Def.COUNTER_STRAFE_LEFT: self._strafe_left,
            Def.COUNTER_STRAFE_RIGHT: self._strafe_right, Def.L1_ATTACK: self._l1,
            Def.REVERSE_ROLL_BS: self._reverse_roll, Def.TOGGLE_ESCAPE: self._toggle_escape,
            Def.PERFECT_BLOCK: self._perfect_block, Def.PARRY: self._parry,
            Def.HOLD_BLOCK: self._perfect_block, Def.TURN_TO_FACE: self._turn_to_face,
            Def.SIDESTEP: self._sidestep, Def.FLEE_ROLLS: self._flee_rolls,
        }.get(self.dodge_type)
        if fn is None:   # e.g. staggered: detected the hit but nothing to do
            self.dodge_state = INACTIVE
            return
        fn(p, e, t, pad)

    def _roll(self, p, e, t, pad):
        # Done once THIS roll has started. Live 2026-11-23 a second roll (their follow-up
        # came while we were still in the first) quit on the spot because we were "locked
        # in" and never pressed circle: the game buffers it near the end, so press anyway.
        if t == 0.0:
            self._roll_from = p.anim_id if p.sub == Sub.LOCK_IN else None
        new_roll = p.sub == Sub.LOCK_IN and p.anim_id != self._roll_from
        if (t >= 60 and new_roll) or p.sub == Sub.POISE_BROKEN or t > 900:
            return self._finish("def", Def.STANDARD_ROLL)
        # One press. The C hammered circle 4 times (the old driver could drop inputs); on a reliable
        # pad each extra press queued another roll.
        if t < 60:
            pad.buttons |= CIRCLE
        if 0 <= t < 300 and self._roll_heading is not None:
            self._set_stick(pad, self.steer.stick_for_heading(self._roll_heading, self.cam_yaw))
            return
        if 0 <= t < 300:
            offset = 90.0
            last = self._last_self()
            if G.backstab_state(p, e) == 1:
                offset = 0.0                       # roll toward their back
            elif last in (("def", Def.STANDARD_ROLL), ("def", Def.TOGGLE_ESCAPE)):
                offset = 120.0                     # second roll: get away from r1 spam
            elif self.cfg.roll_past and G.distance(p, e) <= 3.0:
                # roll past their side to a point beside and behind them: the i-frames carry
                # us through the swing and we come out at their back for the backstab
                fx, fy = G.facing_vector(e)
                rx, ry = fy, -fx
                side = 1.0 if (p.loc_x - e.loc_x) * rx + (p.loc_y - e.loc_y) * ry >= 0 else -1.0
                walls = self._walls(p)
                for sd in (side, -side):
                    tx, ty = e.loc_x + rx * sd * 0.9 - fx * 1.0, e.loc_y + ry * sd * 0.9 - fy * 1.0
                    if walls is None or walls.contains(tx, ty):
                        self._set_stick(pad, self.steer.stick_for_heading(
                            math.atan2(tx - p.loc_x, ty - p.loc_y), self.cam_yaw))
                        return
                # their back is to the wall on both sides: plain roll below
            walls = self._walls(p)
            if walls is not None and offset:
                # roll whichever way has more room (the C always rolled the same side)
                h = G.heading_to(p, e)
                room = lambda off: walls.free_run(p.loc_x, p.loc_y, h - math.radians(off))
                if room(offset) < 2.0 and room(-offset) > room(offset):
                    offset = -offset
            lx, ly = self._toward(p, e, offset)
            if self.cfg.cardinal_rolls:
                if abs(lx - MIDDLE) > abs(ly - MIDDLE):
                    pad.lx = lx
                else:
                    pad.ly = ly
            else:
                pad.lx, pad.ly = lx, ly

    def _backstep(self, p, e, t, pad):
        if t < 40:
            pad.buttons |= CIRCLE
        else:
            self._finish("def", Def.BACKSTEP)

    def _omnistep(self, p, e, t, pad):
        if t < 40:
            pad.buttons |= CIRCLE
        elif 80 < t < 120:
            self._set_stick(pad, self._toward(p, e))
        elif t >= 120:
            self._finish("def", Def.OMNISTEP_BACKWARDS)

    def _strafe(self, p, e, t, pad, left: bool):
        sub_id = Def.COUNTER_STRAFE_LEFT if left else Def.COUNTER_STRAFE_RIGHT
        dist = G.distance(p, e)
        # The C pressed R3 unconditionally, which UNLOCKS when already locked on, then
        # bailed out after 60 ms because it wasn't locked: the bot just flickered lock-on.
        if t < 30:
            if t == 0.0 or self._strafe_locked is None:
                self._strafe_locked = not p.locked_on   # True: we lock now, unlock after
                self._cs_side, self._cs_prev = 0, None
            if self._strafe_locked:
                pad.buttons |= R3
        elif t < 60:
            pass
        elif t < 800 or G.backstab_state(p, e, dist) == 1 or dist < 1.3:
            # Live 2026-11-23: 15 of the 24 backstabs on the bot landed during this strafe,
            # which (ported from the C) always went LEFT, so players just circled the other
            # way. Now: strafe toward the side they're circling to (where they'll be in
            # 0.3 s), which keeps them in front, and back off a little while close, since
            # circling at range is much harder. Re-decided every tick, with hysteresis.
            self._set_stick(pad, self._toward(p, e, self._strafe_offset(p, e, dist, left)))
        elif t < 830:
            if self._strafe_locked:
                pad.buttons |= R3                  # unlock only if we locked
        elif t < 860:
            pass
        else:
            self._strafe_locked = None
            return self._finish("def", sub_id)

    def _strafe_offset(self, p, e, dist: float, left: bool) -> float:
        bearing = G.heading_to(p, e)
        now = self.now
        rate = 0.0
        if self._cs_prev is not None and 0 < now - self._cs_prev[1] < 250:
            d = (bearing - self._cs_prev[0] + math.pi) % (2 * math.pi) - math.pi
            rate = d / ((now - self._cs_prev[1]) / 1000.0)        # rad/s, around us
        self._cs_prev = (bearing, now)
        rel = (bearing - G.facing_heading(p) + math.pi) % (2 * math.pi) - math.pi
        future = rel + rate * 0.3
        if self._cs_side == 0:
            self._cs_side = (1 if future > 0 else -1) if abs(future) > 0.05 else (1 if left else -1)
        elif self._cs_side * future < -math.radians(10):             # clearly the other side now
            self._cs_side = -self._cs_side
        mag = 110.0 if dist < 2.5 else 90.0                          # >90: sideways and away
        walls = self._walls(p)
        if walls is not None and walls.free_run(
                p.loc_x, p.loc_y, bearing + math.radians(self._cs_side * mag)) < 0.8:
            mag = 75.0                                               # wall that way: slide along it
        # _toward moves along heading_to - offset; moving that way swings their bearing
        # the other way, so to pull a target on our + side back in front, offset is -.
        return -self._cs_side * mag

    def _strafe_left(self, p, e, t, pad):
        self._strafe(p, e, t, pad, True)

    def _strafe_right(self, p, e, t, pad):
        self._strafe(p, e, t, pad, False)

    def _l1(self, p, e, t, pad):
        if t < 30:
            self._set_stick(pad, self._toward(p, e))
            pad.buttons |= L1
        else:
            self._finish("def", Def.L1_ATTACK)

    def _reverse_angle_heading(self, p, e) -> float:
        """Away from them, angled 20-35 deg off straight back, to the side with more open floor."""
        away = G.heading_to(p, e) + math.pi
        ang = math.radians(self.rng.uniform(*REVERSE_ANGLE_DEG))
        walls = self._walls(p)
        if walls is None:
            return away + ang * self.rng.choice([-1.0, 1.0])
        room = {sd: min(walls.free_run(p.loc_x, p.loc_y, away + sd * ang, 4.0), 4.0) for sd in (-1.0, 1.0)}
        if abs(room[1.0] - room[-1.0]) < 0.2:
            sd = self.rng.choice([-1.0, 1.0])
        else:
            sd = max(room, key=room.get)
        return away + sd * ang

    def _reverse_roll(self, p, e, t, pad):
        start = R3_TRIGGER + CAMERA_ROTATE_AFTER_LOCKON
        if t == 0.0:
            self._rev_heading = self._reverse_angle_heading(p, e)
        if t < R3_TRIGGER and not p.locked_on:
            pad.buttons |= R3
        if start < t < start + GAME_REGISTER_ACTION:
            if self.cam_yaw is not None:
                # back and a bit to one side (toward open floor), not dead straight back
                self._set_stick(pad, self.steer.stick_for_heading(self._rev_heading, self.cam_yaw))
            else:
                off = self._rev_heading - (G.heading_to(p, e) + math.pi)
                pad.ly = YBOTTOM                   # back, relative to the lock-on camera...
                pad.lx = int(MIDDLE + math.sin(off) * MIDDLE)   # ...angled
            pad.buttons |= R3 | CIRCLE
        if t > start + GAME_REGISTER_ACTION:
            self._finish("def", Def.REVERSE_ROLL_BS)

    def _toggle_escape(self, p, e, t, pad):
        if t == 0.0:
            self._toggled_out()
        if t < 30:
            pad.hat = DLEFT
        if t > 60:
            self._finish("def", Def.TOGGLE_ESCAPE)

    def _perfect_block(self, p, e, t, pad):
        """Guard up, walking at them, from their windup; L1 up just before their hit is due (see PB_*)."""
        if t == 0.0 or self._pb_last is None:
            self._pb_last = (p.stamina, p.hp)
            self._pb_up_t, self._pb_reguard, self._pb_dir = None, False, None
            # still in the last hit's blockstun as this block starts: that animation isn't a new hit
            # (live 2026-11-26: counted as a blockstun "0 ms" into the block, and tuned the timing on it)
            self._pb_old_stun = p.animation_type in BLOCKSTUN_ANIMS
        if self._pb_old_stun and p.animation_type not in BLOCKSTUN_ANIMS:
            self._pb_old_stun = False
        stunned_now = p.animation_type in BLOCKSTUN_ANIMS and not self._pb_old_stun
        if (self.in_attack() and self.attack_type == Atk.BACKSTAB) or p.animation_type == BACKSTAB_ANIM:
            self._pb_last = None                   # the backstab's going: no guard
            return self._finish("def", self.dodge_type)
        stam0, hp0 = self._pb_last
        self._pb_last = (p.stamina, p.hp)
        left = e.dodge_time_remaining
        blocked = p.anim_id == PB_HIT_ANIM_ID or stam0 - p.stamina >= PB_STAMINA_DROP
        if self._pb_old_stun and p.anim_id == PB_HIT_ANIM_ID and stam0 - p.stamina < PB_STAMINA_DROP:
            blocked = False                        # (the old hit's animation id, still showing)
        if blocked or p.hp < hp0 or stunned_now:
            # the hit packet's in: L1 stays up from this tick on
            lead = None if self._pb_up_t is None or self._pb_reguard else self.now - self._pb_up_t
            self._pb_last = None
            self._pb_swing = (e.anim_id, e.animation_type)
            self._pb_learn_hit(e, left)
            if blocked or stunned_now:
                self._pb_hit = {"t": self.now, "atype": e.animation_type, "held": t, "lead": lead,
                                "left": left, "lost": hp0 - p.hp, "keys": self._pb_keys(e, "pbo"),
                                "tank": self._pb_poise_bs(p, e)}
                self._pb_follow_until = self.now + PB_FOLLOW_MS
            else:
                self._pb_count["through"] += 1
                self._pb_tune(lead, "through")
                if self._pb_up_t is not None:      # he'd let go (or had to put it back up): too early
                    self._pb_adjust(self._pb_keys(e, "pbo"), -PB_STEP_LATER_S, e.animation_type)
                how = (f"L1 up {lead:.0f} ms before it - too early" if lead is not None
                       else f"guard up {t:.0f} ms - not in time")
                self._say(f"block: their {e.animation_type} got through, {hp0 - p.hp} HP ({how}); {self._pb_tally()}")
            return self._finish("def", self.dodge_type)
        missed = e.sub >= Sub.RECOVER or (e.sub == Sub.ACTIVE_HURTBOX_OVER
                                          and (left is None or left <= -PB_SWING_OVER_S))
        if (t > 150 and missed) or t > PB_MAX_MS:
            self._pb_last = None
            return self._finish("def", self.dodge_type)
        if self._is_spear(e):
            # a spear: round it, not down its line - locked on (the guard faces them), toward their back
            if not p.locked_on and (t % 400.0) < 40.0:
                pad.buttons |= R3
            if self._pb_dir is None:
                self._pb_dir = self._round_side(p, e)
            self._circle_stick(p, e, self._pb_dir, pad)
        elif self._bait_hold_block() and not self._pb_poise_bs(p, e):
            # the bait's block: locked on (the guard faces them), giving ground while there's floor
            if not p.locked_on and (t % 400.0) < 40.0:
                pad.buttons |= R3
            walls = self._walls(p)
            back = G.heading_to(e, p)
            if walls is None or walls.free_run(p.loc_x, p.loc_y, back, limit=1.5) >= 1.0:
                self._set_stick(pad, self.steer.stick_for_heading(back, self.cam_yaw))
            pad.buttons |= L1                      # held until the hit's on the guard: no timed let-go
            return
        else:
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw))
        if self._pb_up_t is not None and not self._pb_reguard:
            if self.now - self._pb_up_t < PB_REGUARD_MS:
                return                             # L1 is up: the hit's due
            self._pb_reguard = True                # it's late: guard back up, off when it lands
        elif self._pb_up_t is None and left is not None and t >= PB_MIN_HOLD_MS:
            due = self._pb_expect(e) + PB_RELEASE_LEAD_S + self._pb_offset(e)
            if left <= due + PB_TANK_EARLY_S and self._pb_poise_bs(p, e):
                # his poise holds this one and their back's reachable: L1 up now and round to their back,
                # whichever way it lands - clean block or poised hit (the option select, PB_TANK_*)
                self._pb_rel = {"t": self.now, "swing": (e.anim_id, e.animation_type), "atype": e.animation_type,
                                "held": t, "keys": self._pb_keys(e, "pbo"), "last": (p.stamina, p.hp),
                                "anim0": p.anim_id, "old_stun": self._pb_old_stun}
                self._pb_swing = (e.anim_id, e.animation_type)
                self._pb_follow_until = self.now + PB_FOLLOW_MS
                self._pb_last = None
                self._say(f"block: L1 up {left:+.2f} s on their {e.animation_type}, poise holds it - round to "
                          "their back whether it's blocked or lands")
                return self._finish("def", self.dodge_type)
            if due - PB_LATE_S <= left <= due:
                self._pb_up_t = self.now           # let go now, ahead of the hit
                return
        pad.buttons |= L1

    def _pb_poise_bs(self, p, e) -> bool:
        """The block as an option select: his poise holds this swing and there's a way to their back,
        so letting go early costs a poised hit at worst (see PB_TANK_*)."""
        if not self.cfg.poise_tank or self._would_kill(p, e) or e.hp <= 1 or self.homing_active():
            return False
        if self._chain_coming(e):
            return False                           # (a chain: hold the real block, then back out)
        if self._bait_hold_block() and not self._tank_pays(p, e):
            return False                           # (the bait: tanking doesn't pay against them - hold it)
        if (G.distance(p, e) > PB_STRAFE_M or not self._can_tank(p, e, gates=False)
                or not self._chain_holds(p, e)):       # (really holds: no fast-blade exception here)
            return False
        walls = self._walls(p)
        return walls is None or walls.behind_reachable(e)

    def _pb_rel_watch(self, p, e) -> None:
        """After letting go early (the option select): did the hit land on the guard, get through, or miss?"""
        r = self._pb_rel
        if r is None:
            return
        stam0, hp0 = r["last"]
        r["last"] = (p.stamina, p.hp)
        age = self.now - r["t"]
        if age <= 0:
            return
        if r["old_stun"] and p.animation_type not in BLOCKSTUN_ANIMS:
            r["old_stun"] = False
        if p.anim_id != PB_HIT_ANIM_ID:
            r["anim0"] = None
        same = (e.anim_id, e.animation_type) == r["swing"]
        left = e.dodge_time_remaining if same else None
        stun = p.animation_type in BLOCKSTUN_ANIMS and not r["old_stun"]
        on_guard = stun or (age <= PB_REL_BLOCK_MS and p.animation_type not in KICK_ANIMS
                            and ((p.anim_id == PB_HIT_ANIM_ID and r["anim0"] != PB_HIT_ANIM_ID)
                                 or stam0 - p.stamina >= PB_STAMINA_DROP))
        if on_guard:
            self._pb_rel = None
            self._pb_learn_hit(e, left)
            self._pb_hit = {"t": self.now, "atype": r["atype"], "held": r["held"], "lead": age, "left": left,
                            "lost": hp0 - p.hp, "keys": r["keys"], "tank": True}
            self._pb_follow_until = self.now + PB_FOLLOW_MS
        elif PB_THROUGH_HP <= hp0 - p.hp < 1500:
            self._pb_rel = None
            self._pb_learn_hit(e, left)
            self._pb_count["through"] += 1
            self._pb_tune(age, "through")
            poised = p.sub != Sub.POISE_BROKEN and not p.in_backstab
            self._pb_adjust(r["keys"], -PB_TANK_STEP_LATER_S, r["atype"])
            self._say(f"block: their {r['atype']} landed {age:.0f} ms after L1 came up, {hp0 - p.hp} HP - "
                      f"{'poised through it, still going for their back' if poised else 'and it staggered him'}; "
                      f"{self._pb_tally()}")
        elif age > PB_REL_MAX_MS or (age > 250 and (not same or e.sub >= Sub.RECOVER)):
            self._pb_rel = None                    # their swing's over: it missed

    def _pb_keys(self, e, kind: str = "pbt"):
        return ([f"{kind}:{self.foe}:{e.animation_type}"] if self.foe else []) + [f"{kind}:*:{e.animation_type}"]

    def _pb_offset(self, e) -> float:
        """His own correction to when he lets go, for this opponent's attack (s; + = earlier)."""
        for k in self._pb_keys(e, "pbo"):
            if k in self.hits.table:
                return self.hits.table[k]
        return 0.0

    def _pb_adjust(self, keys, step: float, atype) -> None:
        for k in keys:
            self.hits.table[k] = round(max(PB_OFFSET_MIN_S, min(PB_OFFSET_MAX_S, self.hits.table.get(k, 0.0) + step)), 4)
        self.hits._dirty_since = self.hits._dirty_since or time.monotonic()
        now = self.hits.table[keys[0]]
        self._say(f"block timing vs {self.foe or 'them'}'s {atype}: letting go {abs(step) * 1000:.0f} ms "
                  f"{'earlier' if step > 0 else 'later'} from now on (his correction: {now * 1000:+.0f} ms)")

    def _pb_expect(self, e) -> float:
        """Where on their swing's clock (s before the hurtbox starts) this attack's hit is due."""
        for k in self._pb_keys(e):
            if k in self.hits.table:
                return self.hits.table[k]
        return PB_HIT_LEFT_S

    def _pb_learn_hit(self, e, left) -> None:
        if left is None or not -0.4 < left < 0.5:
            return
        for k in self._pb_keys(e):
            old = self.hits.table.get(k)
            self.hits.table[k] = round(left if old is None else old + PB_HIT_LEARN * (left - old), 4)
        self.hits._dirty_since = self.hits._dirty_since or time.monotonic()

    def _pb_tune(self, lead, result: str) -> None:
        """Results by how long before the hit L1 came up (10 ms steps; "held" = on the hit)."""
        k = f"pbw:{'held' if lead is None else int(lead // 10 * 10)}:{result}"
        self.hits.table[k] = self.hits.table.get(k, 0) + 1
        self.hits._dirty_since = self.hits._dirty_since or time.monotonic()

    def _pb_tally(self) -> str:
        c = self._pb_count
        return f"{c['clean']} clean, {c['blockstun']} blockstun, {c['through']} through so far"

    def _pb_watch(self, p) -> None:
        """A hit just landed on the guard: blockstun, or a clean perfect block?"""
        h = self._pb_hit
        if h is None:
            return
        stun = p.animation_type in BLOCKSTUN_ANIMS
        if not stun and self.now - h["t"] < PB_AFTER_MS:
            return
        self._pb_hit = None
        self._pb_count["blockstun" if stun else "clean"] += 1
        self._pb_tune(h["lead"], "blockstun" if stun else "clean")
        if stun:                                   # let go too late (or not yet): earlier next time
            self._pb_adjust(h["keys"], PB_TANK_STEP_EARLIER_S if h.get("tank") else PB_STEP_EARLIER_S, h["atype"])
        left = f"{h['left']:+.2f} s on their swing" if h["left"] is not None else "their swing"
        up = f"L1 up {h['lead']:.0f} ms before the hit" if h["lead"] is not None else "L1 up on the hit"
        self._say(f"{'block: blockstun' if stun else 'perfect block'} on their {h['atype']} "
                  f"({up}, hit came {left}, guard up {h['held']:.0f} ms, chip {h['lost']}); {self._pb_tally()}")

    def _bs_before_block(self, p, e, dist: float) -> bool:
        """A backstab is on, or nearly: no block (see PB_BS_NEAR_M)."""
        if p.animation_type == BACKSTAB_ANIM or (self.in_attack() and self.attack_type in (Atk.BACKSTAB, Atk.LINE_UP)):
            return True
        if G.backstab_state(p, e, dist) or self._at_their_back(p, e, dist):
            return True
        going_round = self.in_attack() and self.attack_type in (Atk.STRAFE_BS, Atk.PIVOT_BS, Atk.JOG_CHASE,
                                                               Atk.RACE, Atk.WALL_BS)
        # (at their side the swing still reaches him: only with the poise for it - or nearly behind them)
        off = self._off_their_back(p, e)
        return (going_round and dist <= PB_BS_NEAR_M and off <= STRAFE_KEEP_DEG
                and (off <= STRAFE_BEHIND_DEG or self._chain_holds(p, e)))

    @staticmethod
    def _holds_bow(e) -> bool:
        return ((e.r_weapon or 0) // 1000 in BOW_CLASSES) or ((e.l_weapon or 0) // 1000 in BOW_CLASSES)

    def _bow_user(self, e) -> bool:
        """They've had a bow / crossbow in hand within KNIFE_BOW_MEMORY_MS (no knives at them)."""
        return self._holds_bow(e) or self.now - self._bow_seen_t < KNIFE_BOW_MEMORY_MS

    def _archer(self, e) -> bool:
        """A bow / crossbow in their hands for ARCHER_HOLD_MS straight (see ARCHER)."""
        return bool(ARCHER and self._bow_since is not None and self.now - self._bow_since >= ARCHER_HOLD_MS
                    and e.hp > 1)

    @staticmethod
    def _is_spear(e) -> bool:
        return SPEAR_CLASSES[0] <= e.r_weapon // 1000 < SPEAR_CLASSES[1]

    def _spear_block(self, p, e) -> bool:
        """Their weapon's a spear and he can block it now (see SPEAR_*)."""
        return (self.cfg.perfect_block and self._is_spear(e)
                and bool(p.two_handing or is_weapon_shield(p.l_weapon))
                and p.hp > SPEAR_BLOCK_HP and p.stamina >= SPEAR_BLOCK_STAMINA
                and p.sub != Sub.POISE_BROKEN and not self.is_down(p) and not p.in_backstab
                and not e.in_backstab and e.hp > 1)

    @staticmethod
    def _wave_r2(e) -> bool:
        """Their current swing sends a wave down their facing (Moonlight Greatsword R2)."""
        return e.animation_type in WAVE_R2.get(e.r_weapon // 1000, ())

    def _turn_to_face(self, p, e, t, pad):
        """Unlock, swing round to face them with the stick, lock back on."""
        if t == 0.0:
            self._turn_relock = bool(p.locked_on)
        if t < 30:
            if p.locked_on:
                pad.buttons |= R3                  # unlock: free turning is faster
            return
        facing_ok = self._facing_off_deg(p, e) < 20.0
        if (facing_ok and t > 120) or t > TURN_MAX_MS:
            if self._turn_relock and not p.locked_on and t < TURN_MAX_MS + 60:
                pad.buttons |= R3                  # back on
                return
            return self._finish("def", Def.TURN_TO_FACE)
        self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw, magnitude=0.5))

    def _sidestep(self, p, e, t, pad):
        """Sprint at right angles to their line of fire, to the side with more open floor."""
        h = G.heading_to(p, e)
        if t == 0.0:
            walls = self._walls(p)
            room = (lambda off: walls.free_run(p.loc_x, p.loc_y, h + off, 3.0)) if walls else (lambda off: 3.0)
            self._side = 1.0 if room(math.pi / 2) >= room(-math.pi / 2) else -1.0
            self._say(f"{T.Anim(e.animation_type).name if e.animation_type in T.Anim._value2member_map_ else e.animation_type}"
                      f" aimed at us from {G.distance(p, e):.1f} m: sidestepping")
        if t >= SIDESTEP_MS:
            return self._finish("def", Def.SIDESTEP)
        self._set_stick(pad, self.steer.stick_for_heading(h + self._side * math.pi / 2, self.cam_yaw))
        if t > 60:
            self._sprint(pad)                     # the sprint guard keeps it a sprint, not a roll

    def _flee_rolls(self, p, e, t, pad):
        """Roll after roll straight away from them, bent toward the most open floor, until we're
        clear of the fire tempest (or it's over); run when out of stamina."""
        dist = G.distance(p, e)
        if t == 0.0:
            self._flee_next = 0.0
            self._say(f"{'fire surge' if self._flee_set is SURGE_ANIMS else 'area cast'} at {dist:.1f} m: rolling away")
        storm = e.animation_type in self._flee_set
        if t > FLEE_MAX_MS or (dist >= self._flee_safe and t > FLEE_ROLL_GAP_MS) or (not storm and t > 1500):
            return self._finish("def", Def.FLEE_ROLLS)
        h = self._open_heading(p, e) if self._flee_set is SURGE_ANIMS else self._far_corner_heading(p, e)
        self._set_stick(pad, self.steer.stick_for_heading(h, self.cam_yaw))
        if t >= self._flee_next and p.stamina >= ROLL_STAMINA:
            self._flee_tap_until = t + FLEE_TAP_MS
            self._flee_next = t + FLEE_ROLL_GAP_MS
            self._last_roll_t = self.now
        if t < getattr(self, "_flee_tap_until", -1.0):
            pad.buttons |= CIRCLE                  # short tap = roll

    def _parry(self, p, e, t, pad):
        if t < 30:
            pad.buttons |= L2
        if t > 60:
            self._finish("def", Def.PARRY)

    # --------------------------------------------------------------- attack
    def attack(self, p, e, inst: Instinct, net_choice: Atk, pad) -> None:
        start_bs = inst.attack == Atk.BACKSTAB and self.attack_type != Atk.BACKSTAB
        # a whiff punish (or the point-blank kick) cuts into spacing/strafing right away
        urgent = (inst.priority not in (Priority.ATTACK, Priority.DODGE)
                  and net_choice in (Atk.PUNISH, Atk.KICK, Atk.POKE, Atk.GHOST_HIT, Atk.RUN_BS, Atk.ARCHER,
                                     Atk.ROLL_GHOST)
                  and self.attack_type != net_choice
                  and self.in_any() and self._only_low_priority())
        if urgent:
            self._override_low_priority()
        if (start_bs or (self.in_attack() and self.attack_type == Atk.BACKSTAB)) and self.in_dodge() \
                and self.dodge_type in (Def.PERFECT_BLOCK, Def.HOLD_BLOCK):
            # block held = no backstab: the guard comes down as the kick goes (user 2026-11-26)
            self.dodge_state, self.dodge_type, self._pb_last = INACTIVE, Def.NONE, None
            pad.buttons &= ~L1
        if (not self.in_any() or start_bs) and (p.sub >= Sub.RECOVER or self._roll_tail(p)):
            if inst.priority == Priority.ATTACK:
                self.attack_type = inst.attack
            elif inst.priority == Priority.DELAY:
                # waiting for the dodge timing: keep moving (it stood still, live 2026-11-23)
                self.attack_type = Atk.MOVE_UP if net_choice == Atk.MOVE_UP else Atk.SPACE
            elif inst.priority == Priority.DODGE and net_choice in (Atk.SPACE, Atk.MOVE_UP):
                # a hit is coming: dodging is the job. (Live 2026-11-23 the dodge path cancelled
                # SPACE every tick and this restarted it every tick: ~60 restarts per swing.)
                self.attack_type = Atk.NONE
            else:
                self.attack_type = net_choice
            if self.attack_type == Atk.EVADE and getattr(self, "_evade_was", None) is not None:
                # cancelled this tick (a dodge instinct that didn't start a dodge) and picked again:
                # carry on where it was (replay 2026-11-26: 40 restart bursts vs Pursuers)
                self.attack_state, self.t_atk = ACTIVE, self._evade_was[2]
            elif self.attack_type != Atk.NONE:
                self.attack_state = ACTIVE
                self.t_atk = self.now
                if self.attack_type in (Atk.TWO_HAND, Atk.SWITCH_WEAPON):
                    self._last_equip_change = self.now
                self._say(f"start attack {self.attack_type.name}")
        if not self.in_attack():
            return
        fn = {
            Atk.MOVE_UP: self._move_up, Atk.GHOST_HIT: self._ghost_hit,
            Atk.DEAD_ANGLE: self._dead_angle, Atk.BACKSTAB: self._backstab,
            Atk.TWO_HAND: self._two_hand, Atk.SWITCH_WEAPON: self._switch_weapon,
            Atk.HEAL: self._heal, Atk.PIVOT_BS: self._pivot_bs, Atk.SPACE: self._space, Atk.BAIT: self._bait,
            Atk.PUNISH: self._punish, Atk.KICK: self._kick, Atk.RACE: self._race, Atk.POKE: self._poke,
            Atk.WAIT_MIDDLE: self._wait_middle, Atk.LINE_UP: self._line_up,
            Atk.FOOTSIE: self._footsie, Atk.RUN_BS: self._run_bs,
            Atk.JUMP: self._jump, Atk.ROLL_GHOST: self._roll_ghost, Atk.TURTLE: self._turtle,
            Atk.CHARGE: self._charge, Atk.OKI: self._oki,
            Atk.KEEP_OUT: self._keep_out, Atk.KNIVES: self._knives, Atk.WALL_BS: self._wall_bs,
            Atk.EVADE: self._evade, Atk.JOG_CHASE: self._jog_chase, Atk.STRAFE_BS: self._strafe_bs,
            Atk.CORNER_JUMP: self._corner_jump, Atk.OPENER: self._opener, Atk.ARCHER: self._archer_chase, Atk.BLOCKED: self._blocked,
        }.get(self.attack_type)
        if fn is None:
            self.attack_state = INACTIVE
            return
        fn(p, e, self.now - self.t_atk, pad)

    def _ghost_phase(self, p):
        """Where his attack is in its ghost turn (GHOST_TURN_WINDOWS): None (no known window), "locked"
        (first No Turning), "away", "into" (the flick frame on), "past" (second No Turning has started)."""
        w = GHOST_TURN_WINDOWS.get(p.raw.get("anim_id"))
        if w is None:
            return None
        tm = p.raw.get("anim_timer", 0.0) + GHOST_FRAME_S + 0.004   # the next frame the game runs
        flick = w[1] - GHOST_FLICK_FRAMES * GHOST_FRAME_S
        if not self._ghost_started:
            # (the id flips to the new attack a tick before its timer resets: live the first frame read
            # "R1 at 1.9 s", taken for past the window - the routine quit and the turn never came)
            if tm - GHOST_FRAME_S - 0.004 > w[0]:
                return "locked"
            self._ghost_started = True
        if tm < w[0]:
            return "locked"
        if tm < flick:
            return "away"
        if tm < w[1] + GHOST_FRAME_S:
            return "into"
        return "past"

    def _ghost_steer(self, p, e, pad):
        """Stick for his attack's ghost turn; returns the phase (see _ghost_phase)."""
        ph = self._ghost_phase(p)
        if ph in ("locked", "away", "into"):
            self._stick_snap = True                # sent as is (see _no_skid)
        if ph in ("locked", "away"):
            # held away from them from the start of the swing right up to the flick (user 2026-11-28:
            # "It's okay to hold the stick away from the opponent before the first no turning event ends
            # as long as the stick is still held away from the opponent until he's ready to flick it")
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e) + math.pi, self.cam_yaw))
        elif ph == "into":
            self._ghost_into(p, e, pad)
        return ph

    def _ghost_into(self, p, e, pad) -> None:
        """Stick at where they'll be at the hit."""
        ex, ey = self._lead_xy(p, e)
        self._set_stick(pad, self.steer.stick_for_heading(math.atan2(ex - p.loc_x, ey - p.loc_y), self.cam_yaw))

    def _ghost_hit(self, p, e, t, pad):
        """Ghost R1: swing; pointed away from them between the two No Turning events, flicked back into
        them one frame before the second (GHOST_TURN_WINDOWS)."""
        if t == 0.0:
            self._ghost_started = False
        if p.locked_on and t < 50:
            pad.buttons |= R3                      # unlocked: free to turn
        if 10 < t < 50:
            pad.buttons |= R1                      # start the swing (stick centred: not a kick)
            return
        if t < 50 + GHOST_FRAME_S * 1000 + 5:
            return                                 # a game frame of stick centred after R1: no kick
        ph = self._ghost_steer(p, e, pad)
        if ph == "into" and self.now - self._ghost_said > 3000:
            self._ghost_said = self.now
            self._say(f"ghost R1: flicked into them at {p.raw.get('anim_timer', 0.0) * 1000:.0f} ms "
                      f"({G.distance(p, e):.1f} m)")
        if ph is None and t > 50:
            # an attack without a known window: the old timing
            if p.sub == Sub.WINDUP_GHOST_HIT:
                self._set_stick(pad, self._toward(p, e))
            else:
                self._set_stick(pad, self._toward(p, e, 180.0))
        if ph == "past" or (ph is None and t > 500 and p.sub > Sub.WINDUP_GHOST_HIT) or t > 1600:
            self._finish("atk", Atk.GHOST_HIT)

    def _dead_angle(self, p, e, t, pad):
        if p.locked_on and t < 50:
            pad.buttons |= R3
        if p.animation_type in T.DODGE_ANIM:
            self._set_stick(pad, self._toward(p, e))  # leave the roll first so we don't kick
            self.t_atk = self.now
        elif t < 50:
            pad.buttons |= R1
        else:
            self._set_stick(pad, self._toward(p, e, 60.0))
        if t > 500:
            self._finish("atk", Atk.DEAD_ANGLE)

    def _backstab(self, p, e, t, pad):
        """Backstab input, as one of two option selects (user, 2026-11-23):
          * KICK (stick flicked toward them + R1): a kick counts as a backstab input. Miss the
            angle and it still kicks them (kickstun / knockdown -> R1 or another attempt);
            blocked, it's back to neutral. Much safer than a whiffed R1. Used in neutral.
          * STANCE CANCEL (Y, then R1 - in that order): backstabs if the angle is right,
            otherwise just swaps 1H/2H stance. Safe only when they can't race us to the
            backstab, so used on oki (they're getting up / stunned).
        The stick goes neutral first so the kick's forward is a fresh input: walking forward
        into R1 gave plain R1s (live 2026-11-22)."""
        if t == 0.0:
            # Havel build: always the kick input (user). 2026-11-23: 30 stance cancels on oki
            # missed and swapped the club's grip - a slow animation that got backstabbed.
            self._bs_method = ("stance" if self.now < self._oki_until and not self.cfg.backstab_only
                               else "kick")
            self._bs_attempt_t = self.now
            if self._bs_method == "kick":
                self._kick_t = self.now
                if self.kick is not None:
                    self.kick.pressed(self._kick_features(p, e, G.distance(p, e)), self.foe, self.now)
            fx, fy = G.facing_vector(e)
            relx, rely = p.loc_x - e.loc_x, p.loc_y - e.loc_y
            behind, side = -(relx * fx + rely * fy), relx * fy - rely * fx
            self._say(f"backstab attempt ({'stance cancel, oki' if self._bs_method == 'stance' else 'kick'}): "
                      f"{G.distance(p, e):.2f} m, "
                      f"{math.degrees(math.atan2(abs(side), behind)):.0f} deg off their back, "
                      f"facing {G.angle_diff_deg(e.rotation_deg, p.rotation_deg):.0f} deg, "
                      f"their state {e.sub.name} (anim {e.animation_type})")
        if self._bs_method == "stance":
            if t < 80:
                pad.buttons |= TRIANGLE            # Y first...
            if 30 <= t < 110:
                pad.buttons |= R1                  # ...then R1 (R1 first would be an R1)
        else:
            # kick input aimed straight at them, unlocked (user 2026-11-24: kicks aim freely;
            # 2026-11-23's club R1s came from flicking toward them while locked on)
            if self._aimed_flick(p, e, t, pad, R1):
                self._finish("atk", Atk.BACKSTAB)
                return
        if self._bs_method == "stance" and t > 220:
            self._finish("atk", Atk.BACKSTAB)

    def _aimed_flick(self, p, e, t, pad, button) -> bool:
        """Unlock (kicks aim freely unlocked), stick centred, then flicked straight AT them
        with the button: R1 = kick, R2 = jumping attack (user, 2026-11-24). True when done."""
        if t == 0.0:
            # a strafe backstab is locked-on movement start to finish (user 2026-11-26: "Strafe
            # backstab: locked on movement. Pivot backstab: unlocked movement"): its kick stays locked
            self._kick_locked = button == R1 and self.now - self._strafe_bs_t < 200
            self._kick_unlock = bool(p.locked_on) and not self._kick_locked
            # stick already centred long enough (ready stance): the flick can go out sooner
            centred_for = (self.now - self._stick_centred_since) if self._stick_centred_prev else 0.0
            neutral = JUMP_NEUTRAL_MS if button == R2 else KICK_NEUTRAL_MS
            self._flick_lead = (neutral + KICK_UNLOCK_MS + 30 if self._kick_unlock
                                else max(0.0, neutral - centred_for))
            self._flick_go = None
        if self._kick_unlock and t < KICK_UNLOCK_MS:
            pad.buttons |= R3
        if button == R1:
            pad.buttons &= ~L1                     # the guard's down for the whole kick input
            if self._flick_go is None:
                # the R1 goes down only on a clean kick input (see KICK_GUARD_DOWN_MS): never a plain R1
                centred = self._stick_centred_prev and self.now - self._stick_centred_since >= KICK_NEUTRAL_MS - 0.5
                young = self._b_held_since is not None and self.now - self._b_held_since < SPRINT_HOLD_MS
                clean = (centred and self.now - self._l1_out_t >= KICK_GUARD_DOWN_MS
                         and p.animation_type not in KICK_WAIT_ANIMS and not young)
                if t >= self._flick_lead and clean:
                    self._flick_go = t
                elif t > self._flick_lead + KICK_CLEAN_WAIT_MS:
                    self._say("kick input not clean in time ("
                              + ("stick not centred" if not centred else
                                 "guard only just down" if self.now - self._l1_out_t < KICK_GUARD_DOWN_MS
                                 else f"still in animation {p.animation_type}") + "): no R1")
                    return True
                else:
                    self._set_stick(pad, (MIDDLE, MIDDLE))
                    return False
        if button == R2 and self._flick_lead <= t < self._flick_lead + 8 and p.animation_type != 0:
            # still in an animation: an R2 now would buffer into a plain heavy. Keep the stick
            # centred and wait (or give up), never press R2 without the flick.
            if t > FLICK_GIVE_UP_MS:
                return True
            self._flick_lead = t + JUMP_NEUTRAL_MS
            return False
        lead = self._flick_go if button == R1 else self._flick_lead
        if lead <= t < lead + 100:
            # aim where they'll be when the kick connects, not where they were
            tx, ty = e.loc_x + self._e_vel[0] * KICK_LEAD_S, e.loc_y + self._e_vel[1] * KICK_LEAD_S
            if button == R1 and self.attack_type == Atk.BACKSTAB:
                # aimed a little in front of their head, not at them (user 2026-11-28: "He should aim it slightly
                # in front of his opponent's head instead of directly at the opponent"): the flick turns him to
                # face along their facing, which the backstab needs - from off their back, straight at them
                # left him facing their centre at an angle. Their facing on HIS screen (his backstab is judged
                # there).
                hfx, hfy = G.facing_vector(e)
                tx, ty = tx + hfx * KICK_AHEAD_M, ty + hfy * KICK_AHEAD_M
            if G.SHOULDER_KICK and button == R1 and G.BS_SIDE_POS_DEGREES < self._off_their_back(p, e) <= 95.0:
                # from their side the kick goes in at their hip, not their centre (user 2026-11-26;
                # recordings: square at the centre 13-19% backstabs, 30-60 deg toward their back 48-56%)
                # the dead-angle backstab (G.BS_SIDE_*): from faced-past-them, the flick turns him
                # BS_SIDE_TURN_DEGREES toward them - he ends up looking at their back from their shoulder
                hx, hy = G.facing_vector(e)
                rgt = (p.loc_x - e.loc_x) * hy - (p.loc_y - e.loc_y) * hx      # + = he's on their right
                lx, ly = (-hy, hx) if rgt >= 0 else (hy, -hx)                 # from his side in toward them
                a = math.radians(G.BS_SIDE_TURN_DEGREES)
                tx = p.loc_x + (-math.cos(a) * hx + math.sin(a) * lx)         # (-h is "past them": turned a from it)
                ty = p.loc_y + (-math.cos(a) * hy + math.sin(a) * ly)
            aim = math.atan2(tx - p.loc_x, ty - p.loc_y)
            # they're going round us: aim round to where the orbit takes them - a real circle gets the
            # full 90 deg to that side (user 2026-11-26)
            kd = G.distance(p, e)
            w = self._orbit_rate(p, e, kd)
            if kd <= CIRCLE_M and abs(w) >= 0.5 and self._they_face_us(p, e) and not self._kick_locked:
                turn = KICK_AIM_MAX_RAD if abs(w) >= CIRCLE_MIN_RADPS else abs(w) * KICK_AIM_S
                aim = G.heading_to(p, e) + math.copysign(min(turn, KICK_AIM_MAX_RAD), w)
                if self.now - self._said_aim > 500:
                    self._said_aim = self.now
                    self._say(f"kick aimed {math.degrees(turn):.0f} deg round to their side "
                              f"(they're circling at {math.degrees(abs(w)):.0f} deg/s)")
            self._set_stick(pad, self.steer.stick_for_heading(aim, self.cam_yaw))
            if t < lead + 60:
                pad.buttons |= button
        return t > lead + 180

    def _kick(self, p, e, t, pad):
        """Kick, aimed at them."""
        if t == 0.0:
            self._kick_t = self.now
        if self._aimed_flick(p, e, t, pad, R1):
            self._finish("atk", Atk.KICK)

    def _jump(self, p, e, t, pad):
        """Jumping attack, aimed at them."""
        if self._aimed_flick(p, e, t, pad, R2):
            self._finish("atk", Atk.JUMP)

    def _roll_ghost_inputs(self, p, e, t, pad) -> bool:
        """Roll past the side of their shield, rolling attack out of it, ghost-turned into them."""
        if t == 0.0:
            self._kick_unlock = bool(p.locked_on)
            self._ghost_started = False
            if self.attack_type == Atk.ROLL_GHOST:
                self._say(f"ghost rolling attack from {G.distance(p, e):.1f} m: roll to their flank, wind up "
                          "faced away, turn into them")
            # the side is checked here, as the roll starts (not when it was picked), and with no clear
            # flank there's no rolling attack at all - never a random side
            self._side = self._roll_room_side(p, e, prefer=self._roll_side_pref)
            self._roll_side_pref = None
            if self._side is None:
                self._side = 1.0
                self._say("rolling attack: no flank with clear floor (wall) - not doing it")
                return True
        if self._kick_unlock and t < KICK_UNLOCK_MS:
            pad.buttons |= R3
        side = self._toward(p, e, 40.0 * self._side)
        if 50 <= t < 140:
            self._set_stick(pad, side)
            pad.buttons |= CIRCLE                  # tap: roll toward (past) their flank
        elif 140 <= t < 560:
            self._set_stick(pad, side)
        elif 560 <= t < 620:
            pad.buttons |= R1                      # rolling attack, starting the way the roll faces (away)
            self._set_stick(pad, self._toward(p, e, 180.0))
        elif p.raw.get("anim_id") not in GHOST_TURN_WINDOWS and t < 1300:
            self._set_stick(pad, self._toward(p, e, 180.0))   # still away until the rolling attack shows
        else:
            ph = self._ghost_steer(p, e, pad)     # away, then flicked into them (GHOST_TURN_WINDOWS)
            if ph == "past":
                return True
            if ph is None and 800 <= t < 1100:
                self._set_stick(pad, self._toward(p, e))      # (a weapon without a known window: old timing)
        return t > 2200 or (t > 1300 and p.raw.get("anim_id") not in GHOST_TURN_WINDOWS
                            and p.animation_type not in T.DODGE_ANIM)

    def _roll_room_side(self, p, e, prefer=None):
        """The flank (+1/-1, 40 deg off them) a rolling attack has room for - the roomier one - or None."""
        walls = self._walls(p)
        if walls is None and self.roll_ok_fn is not None:
            # Darkroot: a flank with safe ground to roll over (ledges), else straight in at them
            h = G.heading_to(p, e)
            for sd in ([prefer] if prefer else []) + [1.0, -1.0]:
                if self.roll_ok_fn(p, h + sd * math.radians(40)):
                    return sd
            return 0.0 if self.roll_ok_fn(p, h) else None
        if walls is None:
            return prefer or self.rng.choice([-1.0, 1.0])
        h = G.heading_to(p, e)
        room = {}
        for sd in (-1.0, 1.0):
            a = h + sd * math.radians(40)
            run = walls.free_run(p.loc_x, p.loc_y, a, limit=4.0)
            ex, ey = p.loc_x + math.sin(a) * ROLL_ROOM_M, p.loc_y + math.cos(a) * ROLL_ROOM_M
            if run >= ROLL_ROOM_M and walls.contains(ex, ey) and walls.wall_distance(ex, ey) >= ROLL_END_WALL_M:
                room[sd] = run
        if not room:
            return None
        if prefer in room:
            return prefer
        return max(room, key=room.get)

    def _roll_ghost(self, p, e, t, pad):
        if self._roll_ghost_inputs(p, e, t, pad):
            self._finish("atk", Atk.ROLL_GHOST)

    @staticmethod
    def _spacing_reach(e) -> float:
        """Their reach for spacing purposes: learned reach, capped at a melee R1's (a long-range
        R2 or projectile hit once made the bot hover at 6-7 m from a pyromancer)."""
        return min(e.weapon_range, SPACING_REACH_CAP)

    def _camping(self, e, dist: float, hold: float) -> bool:
        """Standing still (not behind a shield), or casting / buffing, out at range."""
        if not (max(CHARGE_MIN_M, hold + 0.3) <= dist <= CHARGE_MAX_M) or e.hp <= 1:
            return False
        casting = e.animation_type in CAST_ANIMS
        still = (e.sub == Sub.NEUTRAL and self._enemy_static_ms() >= CHARGE_STATIC_MS
                 and not self._shield_mostly_up()
                 and not (self.cfg.bait and self.cfg.backstab_only))    # (the bait is patient: no charging a still one)
        return casting or still

    def _they_are_down(self, p, e) -> bool:
        """On the floor or stunned: our backstab just ended, they're in the backstab / kickstun,
        or staggered. (Not while WE are down or mid-backstab.)"""
        if self.is_down(p) or p.animation_type == BACKSTAB_ANIM or e.hp <= 1:
            return False
        return (e.in_backstab or e.sub == Sub.POISE_BROKEN or self._dn is not None
                or (e.animation_type == BACKSTAB_ANIM and not p.in_backstab))   # (their backstab missed us)

    def _charge(self, p, e, t, pad):
        """Unlocked, block + sprint together from the first instant, straight at them; close
        enough and the race / line-up / kick takes over."""
        dist = G.distance(p, e)
        if t == 0.0:
            self._say(f"they're camping at {dist:.1f} m ({'casting' if e.animation_type in CAST_ANIMS else 'standing still'}): charging")
        if dist <= CHARGE_HANDOFF_M or t > CHARGE_MAX_MS or e.hp <= 1:
            return self._finish("atk", Atk.CHARGE)
        if p.locked_on and t < 40:
            pad.buttons |= R3
        self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw))
        if t < RACE_BLOCK_MS:
            pad.buttons |= L1
        if p.stamina >= ROLL_STAMINA:
            self._sprint(pad)

    def _oki(self, p, e, t, pad):
        """Wake-up pressure: get to the spot just behind them and wait, facing them; the instinct
        kick-backstabs the moment they're backstabbable again."""
        if t == 0.0:
            self._say("they're down: getting behind them for the wake-up")
        if not self._they_are_down(p, e) or t > OKI_MAX_MS:
            return self._finish("atk", Atk.OKI)
        if p.locked_on and t < 40:
            pad.buttons |= R3                       # unlocked: free movement to the spot
        fx, fy = G.facing_vector(e)
        bx, by = e.loc_x - fx * OKI_SPOT_M, e.loc_y - fy * OKI_SPOT_M
        to_spot = math.hypot(bx - p.loc_x, by - p.loc_y)
        if to_spot > OKI_ARRIVE_M:
            self._set_stick(pad, self.steer.stick_for_heading(math.atan2(bx - p.loc_x, by - p.loc_y),
                                                              self.cam_yaw))
            if to_spot > 2.5 and p.stamina >= ROLL_STAMINA:
                self._sprint(pad)
        elif self._facing_off_deg(p, e) > OKI_FACE_DEG:
            # there: turn to face them without walking into them
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw, magnitude=0.2))
        # else: in position and facing them - stick centred, unlocked: the kick goes out instantly


    @staticmethod
    def _fast_blade(e) -> bool:
        return (e.r_weapon or 0) // 100000 in FAST_BLADE_CLASSES

    @staticmethod
    def _curved(e) -> bool:
        return (e.r_weapon or 0) // 1000 in CURVED_SWORDS

    @property
    def slowed(self) -> bool:
        return self.now < self._slowed_until

    def _watch_slowed(self, p, e, pad) -> None:
        """Spot Tranquil Walk of Peace: a miracle from them lately, and we crawl under a full stick."""
        dist = G.distance(p, e)
        if e.animation_type in MIRACLE_ANIMS and dist <= 15.0:
            self._miracle_t = self.now
        full = math.hypot(pad.lx - MIDDLE, pad.ly - MIDDLE) >= 0.8 * MIDDLE
        walls = self._walls(p)
        free = (full and not p.locked_on and not pad.buttons & L1 and p.animation_type == 0
                and not p.in_backstab and dist > 1.2
                and (walls is None or walls.wall_distance(p.loc_x, p.loc_y) > 0.5))
        if not free:
            self._slow_run = None
            return
        if self._slow_run is None:
            self._slow_run = (self.now, [])
        t0, pts = self._slow_run
        pts.append((self.now, p.loc_x, p.loc_y))
        if self.now - t0 < SLOW_WARMUP_MS + SLOW_WINDOW_MS:
            return
        win = [q for q in pts if q[0] >= self.now - SLOW_WINDOW_MS]
        del pts[:len(pts) - len(win)]
        dt = (win[-1][0] - win[0][0]) / 1000.0
        if dt < 0.4:
            return
        speed = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(win, win[1:])) / dt
        if (SLOW_MIN_MPS <= speed <= SLOW_MAX_MPS and self.now - self._miracle_t <= MIRACLE_RECENT_MS):
            if not self.slowed:
                self._say(f"slowed ({speed:.1f} m/s under a full stick, after their miracle): "
                          "tranquil walk - no rolling, R1 / kick up close")
            self._slowed_until = self.now + SLOWED_MS
        elif speed >= NORMAL_MPS and self.slowed:
            self._slowed_until = -1e9
            self._say(f"moving at {speed:.1f} m/s again: tranquil walk's worn off")

    def _no_rolls_slowed(self, p, e, inst, atk_choice, def_choice):
        """Tranquil walk: never roll. Close enough: mix R1 and kick instead; otherwise block."""
        dist = G.distance(p, e)
        busy = self.in_attack() and self.attack_type in (Atk.KICK, Atk.POKE)
        mix = None
        if not busy and self.now >= self._slow_mix_next and p.stamina >= ATTACK_STAMINA and not self.waking_up():
            if dist <= SLOW_KICK_M and self.rng.random() < 0.5:
                mix = Atk.KICK
            elif dist <= p.weapon_range:
                mix = Atk.POKE
        if inst.priority == Priority.DODGE and inst.defense == Def.FLEE_ROLLS:
            return inst, atk_choice, def_choice   # area cast: walk away (the B press gets stripped)
        rolling = (inst.priority == Priority.DODGE and inst.defense in SLOWED_NO_DEFS)
        if rolling:
            inst = Instinct(Priority.ATTACK, attack=mix) if mix else Instinct(Priority.DODGE, defense=Def.PERFECT_BLOCK)
            if self.in_dodge() and self.dodge_type in SLOWED_NO_DEFS - {Def.FLEE_ROLLS}:
                self.dodge_state, self.dodge_type = INACTIVE, Def.NONE
        if def_choice in SLOWED_NO_DEFS:
            def_choice = Def.NONE if mix else Def.PERFECT_BLOCK
        if atk_choice in (Atk.ROLL_GHOST, Atk.RUN_BS, Atk.CHARGE):
            atk_choice = Atk.SPACE
        if mix and (rolling or atk_choice not in (Atk.BACKSTAB, Atk.LINE_UP)):
            if inst.priority < Priority.ATTACK or inst.attack == mix:
                atk_choice = mix
            self._slow_mix_next = self.now + self.rng.uniform(*SLOW_MIX_GAP_MS)
        return inst, atk_choice, def_choice

    def _watch_poison(self, e) -> None:
        # Poison ticks (user 2026-11-25: "I don't think you're understanding what it means to be
        # poisoned. Bot king poisoned player_783173 tons of times"). The resist meter (ChrIns +0x300) never
        # moves on another player's character - player_783173 read 96/96 throughout while their HP ticked
        # 4/s from 1800 to 1657 - so the bot never knew, and kept throwing (156 knives). Poison =
        # POISON_TICKS small HP drops (1-POISON_TICK_MAX) at least POISON_TICK_GAP_MS apart within
        # POISON_WINDOW_MS (the gap skips lag jitter: their HP bounces +-4); over once the ticks stop
        # for POISON_OVER_MS or their HP jumps up (cured / healed). Recordings: 27 detections vs
        # player_783173 (20 within 15 s of a knife throw), 14 vs player_6c42f0 (13).
        hp, prev_hp = e.hp, self._p_hp
        self._p_hp = hp
        if prev_hp is not None and hp > 1:
            d = prev_hp - hp
            if 1 <= d <= POISON_TICK_MAX and (not self._p_ticks or self.now - self._p_ticks[-1] >= POISON_TICK_GAP_MS):
                self._p_ticks = [x for x in self._p_ticks if self.now - x <= POISON_WINDOW_MS] + [self.now]
                if len(self._p_ticks) >= POISON_TICKS:
                    if not self.poisoned:
                        self._say("they're poisoned (HP ticking down)")
                    self._poisoned_until = self.now + POISON_OVER_MS
            elif d < -POISON_TICK_MAX * 3:
                self._p_ticks = []                 # healed / cured
                if self.poisoned:
                    self._say("they're not poisoned any more (healed / cured)")
                self._poisoned_until = -1e9
        rp, mx = e.raw.get("poison_rp"), e.raw.get("poison_rp_max")
        if rp is None or not mx or mx > 100000:
            return
        prev, self._prev_rp = self._prev_rp, rp
        triggered = rp <= 0 or (prev is not None and prev < 0.6 * mx and rp >= 0.95 * mx)
        if triggered:
            if not self.poisoned:
                self._say("they're poisoned")
            self._poisoned_until = self.now + POISONED_MS

    @property
    def poisoned(self) -> bool:
        return self.now < self._poisoned_until


    @staticmethod
    def _bearing_off(p, e) -> float:
        """Where we stand round them, from their facing: 0 = in front, +-90 = at a shoulder,
        +-180 = behind (signed like the wedge side)."""
        b = math.atan2(p.loc_x - e.loc_x, p.loc_y - e.loc_y)
        return math.degrees((b - G.facing_heading(e) + math.pi) % (2 * math.pi) - math.pi)


    def _keep_out(self, p, e, t, pad):
        """Fire surge: stay just out of its range, facing them; back off if we're inside it."""
        dist = G.distance(p, e)
        if e.animation_type not in SURGE_ANIMS or t > 6000:
            return self._finish("atk", Atk.KEEP_OUT)
        if dist < SURGE_SAFE_M:
            self._set_stick(pad, self.steer.stick_for_heading(self._open_heading(p, e), self.cam_yaw))
        else:
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw, magnitude=0.15))


    def _no_cast(self, e, dist) -> bool:
        """They're in the no-cast pose, or just beat a race by turning with us, within mix-up
        range: don't circle them, hit them."""
        return dist <= TURTLE_M and (e.animation_type in NO_CAST_ANIMS or self.now < self._race_futile_until)

    def _jump_ok(self, e) -> bool:
        """A jumping attack only breaks a raised shield (user 2026-11-24 "never does a jumping attack
        in neutral ever again"; 2026-11-26 "He jump attacked in neutral. Never do that again."): their
        shield up RIGHT NOW as well as most of the last TURTLE_MS. Live 07:42 a turtle mix-up started
        from "they turn with us" jumped at an opponent whose shield had been up a moment before."""
        return e.animation_type in SHIELD_ANIMS and self._shield_mostly_up()

    def _shield_mostly_up(self) -> bool:
        up = sum(1 for _, sh in self._shield_hist if sh)
        return bool(self._shield_hist) and up >= TURTLE_SHIELD_FRAC * len(self._shield_hist)

    def _turtling(self, p, e, dist: float) -> bool:
        """Standing still, shield up, facing us, close (user, 2026-11-24)."""
        if dist > TURTLE_M or e.sub != Sub.NEUTRAL or self._enemy_static_ms() < TURTLE_MS:
            return False
        return self._they_face_us(p, e, 60.0) and self._shield_mostly_up()

    def _turtle(self, p, e, t, pad):
        """Break a turtle: pick kick (mostly) / jumping attack / rolling ghost strike, close to
        its reach, do it. A kick then chains into the block+sprint race to their back."""
        dist = G.distance(p, e)
        if t == 0.0:
            r, acc = self.rng.random(), 0.0
            for move, w in TURTLE_MIX:
                acc += w
                if r <= acc:
                    break
            if move == "roll" and (not 1.5 <= dist <= 3.5 or self.slowed):
                move = "kick"
            if move == "roll":
                side = self._roll_room_side(p, e)
                if side is None:
                    move = "kick"                  # walls both ways: no rolling attack into them
                elif self._roll_side_pref is None:
                    self._roll_side_pref = side
            if move == "jump" and not self._jump_ok(e):
                # user 2026-11-24: "he did a jump attack in neutral. Make sure he never does a
                # jumping attack in neutral ever again" - jumps only break a raised shield
                move = "kick"
            if self._turtle_force:
                move, self._turtle_force = self._turtle_force, None    # the corner mix-up picked it
            self._turtle_move, self._turtle_go_t = move, None
            why = (self._turtle_why if self._turtle_why
                   else "no-cast loop" if e.animation_type in NO_CAST_ANIMS
                   else "they turn with us" if self.now < self._race_futile_until else "shield up")
            self._turtle_why = None
            self._say(f"they're turtling ({dist:.1f} m, {why}): {move}")
        move = self._turtle_move
        if self._turtle_go_t is None:
            if move == "jump" and t < TURTLE_APPROACH_MS:
                # every jumping attack goes from max range (user 2026-11-26): in to it, or back off to
                # it locked on (facing them), unless a wall's behind him
                jm = self._jump_max()
                if dist > jm:
                    self._set_stick(pad, self._toward(p, e))
                    return
                if dist < jm - JUMP_BAND_M and self._jump_room(p, e):
                    if not p.locked_on and (t % 400.0) < 40.0:
                        pad.buttons |= R3
                    self._set_stick(pad, self.steer.stick_for_heading(self._open_heading(p, e), self.cam_yaw))
                    return
            elif move != "jump" and dist > TURTLE_REACH[move] + 0.15 and t < TURTLE_APPROACH_MS:
                self._set_stick(pad, self._toward(p, e))      # walk into reach
                return
            self._turtle_go_t = self.now
        t2 = self.now - self._turtle_go_t
        if move == "kick":
            if t2 == 0.0:
                self._kick_t = self.now
            done = self._aimed_flick(p, e, t2, pad, R1)
        elif move == "jump":
            if t2 == 0.0 and not self._jump_ok(e):
                if dist > TURTLE_REACH["kick"] + 0.3:
                    # shield dropped while he got to range, and a kick from out here hits nothing
                    self._turtle_next = self.now + self.rng.uniform(*TURTLE_GAP_MS)
                    return self._finish("atk", Atk.TURTLE)
                self._turtle_move = move = "kick"            # shield dropped meanwhile: kick instead
                self._kick_t = self.now
                done = self._aimed_flick(p, e, t2, pad, R1)
            else:
                if t2 == 0.0:
                    self._say(f"jumping attack from {dist:.2f} m (max range {self._jump_max():.1f} m)")
                    self._jump_started(e, dist)
                done = self._aimed_flick(p, e, t2, pad, R2)
        else:
            done = self._roll_ghost_inputs(p, e, t2, pad)
        if done:
            self._turtle_next = self.now + self.rng.uniform(*TURTLE_GAP_MS)
            self._corner_next = self.now + self.rng.uniform(*CORNER_JUMP_GAP_MS)
            self._finish("atk", Atk.TURTLE)

    def _punish(self, p, e, t, pad):
        """Run in if they're just out of reach, then a plain R1 facing them (no ghost-hit
        turn: that shows them our back). Gives up if they recover before we get there."""
        dist = G.distance(p, e)
        if t == 0.0:
            self._punish_r1_t = None
        if self._punish_r1_t is None:
            if dist <= p.weapon_range:
                self._punish_r1_t = self.now
            elif t > 700 or e.sub in (Sub.NEUTRAL, Sub.WINDUP, Sub.WINDUP_CLOSING):
                return self._finish("atk", Atk.PUNISH)        # too late: they've recovered
            else:
                self._set_stick(pad, self._toward(p, e))      # close in at a run
                return
        r1_t = self.now - self._punish_r1_t
        if r1_t >= 120:                    # stick centred around the press: R1, not a kick
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw, magnitude=0.5))
        if r1_t < 60:
            pad.buttons |= R1
        if r1_t > 450 and p.sub > Sub.WINDUP_GHOST_HIT:
            self._finish("atk", Atk.PUNISH)
        elif r1_t > 1200:
            self._finish("atk", Atk.PUNISH)

    def _neutral_pick(self, p, e, dist: float, options: dict | None = None, relentless: bool = False):
        """Neutral (they're idle, nothing above fired): the outcome learner picks among run backstab /
        race (options: whichever passed their gates), footsies and openers copied from opponents
        (opp_patterns.py). One scored pick per NEUTRAL_PICK_MS; in between the pick is kept while it's
        still allowed, and a newly allowed option (a run backstab opening up) is picked again at once."""
        options = dict(options or {})
        # Relentless (user 2026-11-26: "Everything bot king does must serve his hunger for backstabs",
        # "on your ass like an ass addict"): only ways to their back at a sprint - no footsies, which
        # a learner would drift to against a strong player (every option scores negative there).
        acts = dict(options) if relentless else {"footsie": Atk.FOOTSIE, **options}
        allowed = {k: NEUTRAL_PRIORS[k] for k in acts}
        if (p.stamina >= ROLL_STAMINA + ATTACK_STAMINA + 10 and not self.waking_up() and e.hp > 1
                and not self.homing_active() and not self.poisoned and self._corner_since is None
                and not self._shield_mostly_up()          # (corner / turtle plans own those)
                and self.cfg.roll_openers):
            for name in OP.OPENERS:
                if OP.band_ok(name, dist) and (name != "opener_roll_side" or self._walls(p) is None or self._roll_room_side(p, e) is not None):
                    allowed[name] = NEUTRAL_PRIORS[name]
                    acts[name] = Atk.OPENER
        keep = self._neutral_resp
        fresh = set(allowed) - self._neutral_allowed
        if self.now - self._neutral_t < NEUTRAL_PICK_MS and not fresh:
            if keep in options:
                return options[keep]
            # (an opener picked in this window has run; a race / run backstab no longer allowed):
            # the old order, unscored
            return options.get("run_bs") or options.get("race") or Atk.FOOTSIE
        self._neutral_allowed = set(allowed)
        if len(allowed) == 1:
            (only,) = allowed
            self._neutral_resp = only
            return acts[only]                   # (nothing to choose: no pick, nothing to score)
        foe = self.foe
        band = "near" if dist <= 2.0 else "mid" if dist <= 4.5 else "far"
        ctxs = ([f"neutral:{foe}:{band}", f"neutral:{foe}"] if foe else []) + [f"neutral:*:{band}", "neutral:*"]
        resp, why = self.learner.choose(ctxs, allowed, self.cfg.learn_explore, self._neutral_rng)
        self._neutral_t, self._neutral_resp = self.now, resp
        self.learner.begin(self.now, ctxs, resp, p.hp, e.hp, f"neutral ({band})")
        if resp != keep:
            self._say(f"neutral: {why}")
        if acts[resp] != Atk.OPENER:
            return acts[resp]
        self._opener_name = resp
        self._opener_plan = []
        acc = 0.0
        for phase, lo, hi in OP.OPENERS[resp]:
            dur = self._neutral_rng.uniform(lo, hi) if hi > 0 else 0.0
            self._opener_plan.append((acc, phase))
            acc += dur if phase != "roll_side" and phase != "roll_in" else 700.0
        self._opener_plan.append((acc, "done"))
        self._opener_side = (self._roll_room_side(p, e) if self._walls(p) is not None else None) or self._neutral_rng.choice([-1.0, 1.0])
        return Atk.OPENER

    def _opener(self, p, e, t, pad):
        """Play the picked opener (opp_patterns.OPENERS), then race for their back."""
        if t > OP.OPENER_MAX_MS or not self._opener_plan:
            return self._finish("atk", Atk.OPENER)
        phase, start = "done", 0.0
        for at, ph in self._opener_plan:
            if t >= at:
                phase, start = ph, at
        if phase == "done":
            self._opener_race_until = self.now + KICK_RACE_MS    # now the race for the back
            return self._finish("atk", Atk.OPENER)
        if not p.locked_on and t < 30:
            pad.buttons |= R3
        if phase in ("roll_in", "roll_side"):
            k = t - start
            h = G.heading_to(p, e)
            if phase == "roll_side":
                h += self._opener_side * math.radians(55)
            if k < 60:
                pad.buttons |= CIRCLE
            if k < 300:
                self._set_stick(pad, self.steer.stick_for_heading(h, self.cam_yaw))
        # "still": locked on, stick neutral (nothing pressed)

    def _footsie(self, p, e, t, pad):
        """Neutral (user, 2026-11-23): locked on, step into their reach to threaten, back out
        to bait their forward movement; random phase lengths so it can't be read. Re-decided
        every 300 ms like SPACE (low priority: dodges, punishes, run backstabs cut in)."""
        if t >= 300:
            return self._finish("atk", Atk.FOOTSIE)
        if not p.locked_on and t < 30:
            pad.buttons |= R3
        if self._footsie_flip_at is None or self.now >= self._footsie_flip_at:
            self._footsie_in = not self._footsie_in if self._footsie_flip_at is not None else True
            self._footsie_flip_at = self.now + self.rng.uniform(*FOOTSIE_PHASE_MS)
            self._strafe_dir = self.rng.choice([-1.0, 1.0])
        dist = G.distance(p, e)
        want = self._spacing_reach(e) + (self._st("footsie_in_m") if self._footsie_in else self._st("footsie_out_m"))
        if self.cfg.bs_sprint_only:
            want = max(want, self._spacing_reach(e) + FOOTSIE_MIN_OUT_M)   # threaten from outside, never walk in
        radial = max(-1.0, min(1.0, (dist - want) / 0.8))           # + = in, - = out
        h = G.heading_to(p, e)
        walls = self._walls(p)
        if walls is not None and radial < 0 and walls.free_run(p.loc_x, p.loc_y, h + math.pi) < 1.0:
            radial = 0.0                                           # wall behind: don't back into it
        ang = math.atan2(self._strafe_dir * 0.35 * (1.0 - abs(radial)) + 0.15 * self._strafe_dir, radial)
        heading = h + ang
        if walls is not None:
            wd = walls.wall_distance(p.loc_x, p.loc_y)
            if wd < CENTER_PULL_M:                 # stay off the walls (as SPACE does)
                cx, cy = walls.center
                w = (CENTER_PULL_M - wd) / CENTER_PULL_M
                c = math.atan2(cx - p.loc_x, cy - p.loc_y)
                heading = math.atan2(math.sin(heading) + 1.5 * w * math.sin(c),
                                     math.cos(heading) + 1.5 * w * math.cos(c))
        self._set_stick(pad, self.steer.stick_for_heading(heading, self.cam_yaw,
                                                          magnitude=0.9 if abs(radial) > 0.3 else 0.5))

    def _run_bs(self, p, e, t, pad):
        """Run backstab (user, 2026-11-23): they come forward - sprint straight at them locked
        on and throw the kick-backstab on contact. Latency decides it: on their screen we're
        further through them than here, so the kick goes early."""
        dist = G.distance(p, e)
        if t == 0.0:
            self._run_kick_t = None
            self._say(f"run backstab ({dist:.1f} m, they're coming in at "
                      f"{self._enemy_closing_speed(p, e):.1f} m/s)")
        if t > RUN_BS_MAX_MS or (self._run_kick_t is None and (dist > RUN_BS_MAX_M + 1.0 or e.sub != Sub.NEUTRAL)):
            return self._finish("atk", Atk.RUN_BS)
        if not p.locked_on and t < 30:
            pad.buttons |= R3                      # locked on: we run straight at them
        if self._run_kick_t is None and t > 300 and dist > RUN_BS_BAIL_M and self._enemy_closing_speed(p, e) < 0.8:
            self._say("run backstab: they stopped coming, back to footsies")
            return self._finish("atk", Atk.RUN_BS)
        vx, vy = self._enemy_velocity()
        closing = max(0.1, self._enemy_closing_speed(p, e) + 5.0)    # them + our sprint (~5 m/s)
        contact_soon = dist / closing < RUN_BS_CONTACT_S
        if self._run_kick_t is None and (dist <= RUN_BS_KICK_M or contact_soon) and t > 60:
            if not self._bs_ready(p, e, dist):
                # User 2026-11-26 ("Yes, all three"): only kick once actually behind them. The kick on
                # contact came from their side or front (recordings 11-23..26: 819 run-backstab kicks
                # landed 0-4%, and 5-25% got us backstabbed). Not behind at contact: line up from here.
                self._say(f"run backstab: not behind them at {dist:.1f} m - no kick, lining up instead")
                return self._finish("atk", Atk.RUN_BS)
            self._run_kick_t = self.now
            self._bs_attempt_t = self.now
            self._kick_t = self.now
            self._say(f"run backstab: kick at {dist:.1f} m")
        if self._run_kick_t is None:
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw))
            if t > 40:
                self._sprint(pad)
            return
        k = self.now - self._run_kick_t
        if self._sprint_since is not None and self.now - self._sprint_since < SPRINT_HOLD_MS:
            pad.buttons |= CIRCLE                  # let the sprint finish first (a tap is a roll)
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw))
            self._run_kick_t = self.now
            return
        if k < KICK_NEUTRAL_MS:
            return                                 # stick centred: the flick is a fresh input
        if k < KICK_NEUTRAL_MS + 100:
            self._set_stick(pad, self.steer.stick_for_heading(G.facing_heading(p), self.cam_yaw))
            if k < KICK_NEUTRAL_MS + 60:
                pad.buttons |= R1
            return
        if k > 400:
            self._finish("atk", Atk.RUN_BS)

    def _line_up(self, p, e, t, pad):
        """Unlocked, turn into them (moving toward them turns us to face them) until the kick
        is lined up; the instinct then takes the backstab."""
        dist = G.distance(p, e)
        ready = self._bs_ready(p, e, dist)
        if t > 500 or not self._at_their_back(p, e, dist) or (ready and p.stamina >= ATTACK_STAMINA):
            return self._finish("atk", Atk.LINE_UP)
        if ready:
            return       # lined up but short of stamina / still getting up (no R1 yet): hold here
        if p.locked_on and t < 30:
            pad.buttons |= R3
            return
        self._set_stick(pad, self._into_their_back(p, e))

    def _wait_middle(self, p, e, t, pad):
        """Walk to the middle of the arena and stand there, locked on if we can."""
        walls = self._walls(p)
        if walls is None or t > 300:
            return self._finish("atk", Atk.WAIT_MIDDLE)
        if self.ghost_on() and p.hp > 1:
            return self._ghost_run(p, pad)         # (the one we were fighting vanished: keep moving)
        cx, cy = walls.center
        if self.now < self._wall_pull_until:
            # backing off from someone on the wall: locked on, so he faces them all the way
            if not p.locked_on and (self.now % 400.0) < 40.0:
                pad.buttons |= R3
        if math.hypot(cx - p.loc_x, cy - p.loc_y) > 1.0:
            self._set_stick(pad, self.steer.stick_for_heading(
                math.atan2(cx - p.loc_x, cy - p.loc_y), self.cam_yaw, magnitude=0.8))
        elif self.now - self._said_wall > 5000:
            self._said_wall = self.now
            self._say("they're outside the walls: waiting in the middle")

    def _blocked(self, p, e, t, pad):
        """No way round to their back (see BLOCKED_*): get to range, then ONE max-range jumping attack or
        ghost rolling attack, then pick again."""
        b, dist = self._blk, G.distance(p, e)
        if t == 0.0:
            b.clear()
            b.update(move="roll" if self.rng.random() < BLOCKED_ROLL_FRAC else "jump", go_t=None)
            self._say(f"no way round to their back ({dist:.1f} m, narrow ground): {b['move']} "
                      f"({'max-range jumping attack' if b['move'] == 'jump' else 'ghost rolling attack'})")
        if e.hp <= 1 or (b["go_t"] is None and (t > BLOCKED_MAX_MS or not self.back_blocked)):
            return self._finish("atk", Atk.BLOCKED)
        if b["go_t"] is not None:
            tt = self.now - b["go_t"]
            done = (self._aimed_flick(p, e, tt, pad, R2) if b["move"] == "jump"
                    else self._roll_ghost_inputs(p, e, tt, pad))
            if done:
                self._blocked_next_t = self.now + self.rng.uniform(*BLOCKED_GAP_MS)
                self._finish("atk", Atk.BLOCKED)
            return
        if p.locked_on and t < 40:
            pad.buttons |= R3                      # unlocked: the jump / roll aims freely
            return
        want = self._jump_max() if b["move"] == "jump" else BLOCKED_ROLL_M
        band = JUMP_BAND_M if b["move"] == "jump" else 0.4
        if dist > want:
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(p, e), self.cam_yaw))
        elif dist < want - band - 0.4:
            self._set_stick(pad, self.steer.stick_for_heading(G.heading_to(e, p), self.cam_yaw))
        elif p.stamina >= (ATTACK_STAMINA + (ROLL_STAMINA if b["move"] == "roll" else 0)) and p.animation_type == 0:
            b["go_t"] = self.now                   # in range: stick centred now, then the attack
            if b["move"] == "jump":
                self._say(f"jumping attack from {dist:.2f} m (max range {self._jump_max():.1f} m)")
                self._jump_started(e, dist)
                self._aimed_flick(p, e, 0.0, pad, R2)
            else:
                self._roll_ghost_inputs(p, e, 0.0, pad)

    def _archer_chase(self, p, e, t, pad):
        """An archer (see ARCHER): unlocked, block + sprint at where they're going; in reach the
        attack mind swaps this for an R1 (or the instinct for the backstab). Re-decided every 300 ms."""
        if t >= 300:
            return self._finish("atk", Atk.ARCHER)
        if t == 0.0 and self.now - self._archer_said > 6000:
            self._archer_said = self.now
            self._say(f"they've held a bow / crossbow {(self.now - self._bow_since) / 1000:.0f} s: all bets off - "
                      f"chasing them down, R1 if there's no backstab ({G.distance(p, e):.1f} m)")
        if p.locked_on and t < 40:
            pad.buttons |= R3
        ex, ey = self._lead_xy(p, e)
        self._set_stick(pad, self.steer.stick_for_heading(math.atan2(ex - p.loc_x, ey - p.loc_y), self.cam_yaw))
        if G.distance(p, e) > (ARCHER_ROLL_M if self._archer_next == "roll" else ARCHER_R1_M) + 1.0 \
                and p.stamina >= ROLL_STAMINA:
            if t < RACE_BLOCK_MS:
                pad.buttons |= L1
            self._sprint(pad)

    def _poke(self, p, e, t, pad):
        """One plain R1 (stick centred, so it's not a kick), locked on so it goes at them."""
        if t < 60:
            pad.buttons |= R1
        if (t > 450 and p.sub > Sub.WINDUP_GHOST_HIT) or t > 1200:
            self._finish("atk", Atk.POKE)

    def _race(self, p, e, t, pad):
        """Race for their back (user, 2026-11-23): UNLOCKED from the start, block for a moment to
        get to max speed faster, then sprint round the side we're on to the spot behind them.
        Close to their back: lock on (snaps us to face them) for the kick-backstab, which the
        instinct fires once we're lined up. Locked-on strafing is for defence (SPACE)."""
        dist = G.distance(p, e)
        hold = self._spacing_reach(e) + self.cfg.spacing_margin
        # (an opener's race counts too: without it the race it asked for quit at once on "they turn
        # with us" and restarted every tick - replay 2026-11-26)
        kick_race = (self.now < self._kick_race_until or self.now < self._back_chase_until
                     or self.now < self._opener_race_until)
        far_m = RELENTLESS_M + 1.0 if self.cfg.relentless else hold + RACE_EXTRA_M + (3.0 if kick_race else 1.0)
        if (t > RACE_MAX_MS or dist > far_m
                or (e.sub != Sub.NEUTRAL and not kick_race)
                or (self._no_cast(e, dist) and not kick_race and not self._back_turned)):
            return self._finish("atk", Atk.RACE)          # (no-cast loop: hit them instead)
        fx, fy = self._facing_soon(e)
        rx, ry = fy, -fx                           # their right
        ex, ey = self._lead_xy(p, e)
        relx, rely = p.loc_x - ex, p.loc_y - ey
        theta = math.atan2(relx * rx + rely * ry, relx * fx + rely * fy)   # 0 front, +-pi back
        off_back = 180.0 - abs(math.degrees(theta))
        if t == 0.0 or self._race_side == 0.0:
            self._race_side = self._pass_side(e, theta)
            self._race_best = (off_back, self.now)
            self._race_sprint_t = None
            self._race_locking = False
            self._say(f"racing for their back ({dist:.1f} m, {off_back:.0f} deg off it)")
        if off_back < self._race_best[0] - 10 or (self.cfg.relentless and dist > RACE_PROGRESS_M):
            self._race_best = (off_back, self.now)     # (still closing in: nothing to gain on yet)
        elif self.now - self._race_best[1] > RACE_NO_PROGRESS_MS:
            if not kick_race and not self._back_turned:
                # they turn with us (a still opponent beats a race every time): hit them instead
                self._race_futile_until = self.now + RACE_FUTILE_MS
                self._say(f"they turn with us ({off_back:.0f} deg off their back): no racing, hitting them")
                return self._finish("atk", Atk.RACE)
            self._race_side = -self._race_side     # (stunned / back turned) other way round
            self._race_best = (off_back, self.now)
        fast = self.cfg.sprint_round and self.cfg.backstab_only
        brake = (SPRINT_BRAKE_DEG if G.SHOULDER_KICK else SPRINT_BRAKE_BEHIND_DEG) if fast else RACE_LOCK_DEG
        arriving = off_back < brake and dist < RACE_LOCK_M
        sprint_held = self._race_sprint_t is not None and self.now - self._race_sprint_t < SPRINT_MIN_MS
        if arriving and not sprint_held:
            # at their back: sprint off and turn into them, unlocked. (Locking on here failed
            # whenever the camera faced us - they were off screen, so R3 locked nothing.)
            self._race_sprint_t = None
            self._set_stick(pad, self._past_their_shoulder(p, e, off_back))
            return
        self._race_locking = False
        if p.locked_on and t < 40:
            pad.buttons |= R3                      # unlocked from the start
        step = math.radians(min(RACE_STEP_DEG, max(0.0, off_back)))
        tgt = theta + self._race_side * step
        tx = ex + self._round_radius() * (math.cos(tgt) * fx + math.sin(tgt) * rx)
        ty = ey + self._round_radius() * (math.cos(tgt) * fy + math.sin(tgt) * ry)
        walls = self._walls(p)
        if walls is not None and not walls.contains(tx, ty):
            self._race_side = -self._race_side     # wall that way: round the other side
            tgt = theta + self._race_side * step
            tx = ex + self._round_radius() * (math.cos(tgt) * fx + math.sin(tgt) * rx)
            ty = ey + self._round_radius() * (math.cos(tgt) * fy + math.sin(tgt) * ry)
        self._set_stick(pad, self.steer.stick_for_heading(math.atan2(tx - p.loc_x, ty - p.loc_y), self.cam_yaw))
        chain = self.now < self._chain_until or (self.cfg.sprint_round and self.cfg.backstab_only)
        if chain:
            # after a kick: block AND sprint together from the first instant, then let go of
            # block and keep sprinting round to their back (user, 2026-11-24)
            if t < RACE_BLOCK_MS:
                pad.buttons |= L1
            # (sprint_round: no new sprint this close to their back - it would carry him past it)
            if p.stamina >= ROLL_STAMINA and (not fast or self._race_sprint_t is not None
                                              or off_back > SPRINT_ROUND_MIN_DEG or dist > SPRINT_MIN_RUN_M):
                if self._race_sprint_t is None:
                    self._race_sprint_t = self.now
                self._sprint(pad)
        elif t < RACE_BLOCK_MS:
            pad.buttons |= L1                      # block while starting off: max speed sooner (user)
        elif p.stamina >= ROLL_STAMINA and (self._race_sprint_t is not None or dist > SPRINT_MIN_RUN_M):
            if self._race_sprint_t is None:
                self._race_sprint_t = self.now
            self._sprint(pad)                      # sprint (held, so no roll)

    def _bait(self, p, e, t, pad):
        """Out of their reach, locked on, guard up, patient (Config.bait). Holds reach + BAIT_MARGIN_M,
        drifting sideways; backs off as they come. Their walk-in (run backstab) or their swing at air
        (_bait_taken) ends it. Re-decided every 300 ms."""
        if t >= 300:
            return self._finish("atk", Atk.BAIT)
        if not p.locked_on and t < 30:
            pad.buttons |= R3                      # locked on: the guard faces them
        dist = G.distance(p, e)
        hold = self._bait_hold(e)
        if self._bait_log_t is None or self.now - self._bait_log_t > 8000:
            self._bait_log_t = self.now
            self._say(f"baiting: holding {hold:.1f} m (their reach {self._spacing_reach(e):.1f}), guard up, waiting "
                      "for them to come forward")
        if self.now >= self._bait_flip_at:
            self._bait_dir = self.rng.choice([-1.0, 1.0])
            self._bait_flip_at = self.now + self.rng.uniform(*BAIT_FLIP_MS)
        radial = max(-1.0, min(1.0, (dist - hold) / 0.6))      # + = step in, - = back off
        h = G.heading_to(p, e)
        walls = self._walls(p)
        slide = False
        if walls is not None:
            room = walls.free_run(p.loc_x, p.loc_y, h + math.pi, limit=BAIT_WALL_M + 0.5)
            if room < BAIT_WALL_M:
                # a wall's coming up behind him: not onto it - round them toward the open floor
                slide = True
                if self.now >= self._bait_wall_until:
                    rooms = {d: walls.free_run(p.loc_x, p.loc_y, h + d * math.radians(115.0), limit=8.0)
                             for d in (1.0, -1.0)}
                    self._bait_dir = max(rooms, key=rooms.get)
                    self._bait_wall_until = self.now + 1500
                    if self.now - self._bait_wall_said > 4000:
                        self._bait_wall_said = self.now
                        self._say(f"baiting: wall {room:.1f} m behind him - sliding round them to the open floor "
                                  f"({rooms[self._bait_dir]:.1f} m that way)")
                self._bait_flip_at = self.now + self.rng.uniform(*BAIT_FLIP_MS)
                if radial < 0 and room < BAIT_ROOM_M:
                    radial = 0.0                   # (on the wall: sideways only)
            elif walls.free_run(p.loc_x, p.loc_y, h + self._bait_dir * math.pi / 2, limit=1.5) < 0.8:
                self._bait_dir = -self._bait_dir
                self._bait_flip_at = self.now + self.rng.uniform(*BAIT_FLIP_MS)
        if slide:
            ang = self._bait_dir * math.radians(90.0 - 25.0 * radial)      # (sideways, giving ground while there is some)
            self._set_stick(pad, self.steer.stick_for_heading(h + ang, self.cam_yaw, magnitude=1.0))
            if p.stamina >= BAIT_GUARD_STAMINA:
                pad.buttons |= L1
            return
        side = self._bait_dir * 0.5 * (1.0 - abs(radial))
        ang = math.atan2(side, radial) if (abs(radial) > 0.05 or abs(side) > 0.05) else 0.0
        mag = min(1.0, max(abs(radial), abs(side)))
        if mag > 0.05:
            self._set_stick(pad, self.steer.stick_for_heading(h + ang, self.cam_yaw, magnitude=max(0.45, mag)))
        if p.stamina >= BAIT_GUARD_STAMINA:
            pad.buttons |= L1                      # guard up while he waits

    def _space(self, p, e, t, pad):
        """Hold just outside their reach and strafe, switching direction at random intervals
        so a human can't read it. Re-decided every 300 ms."""
        if t >= 300:
            return self._finish("atk", Atk.SPACE)
        if not p.locked_on and t < 30:
            pad.buttons |= R3                      # lock on: strafe while facing them
        if self.now >= self._strafe_flip_at:
            self._strafe_dir = self.rng.choice([-1.0, 1.0])
            self._strafe_flip_at = self.now + self.rng.uniform(700, 2200)
        dist = G.distance(p, e)
        hold = self._spacing_reach(e) + self.cfg.spacing_margin
        # Live 2026-11-23 the bot just circled outside their reach ("very passive"). Every
        # couple of seconds step into the edge of their reach and back out: a human swings at
        # it, and the dodge + whiff punish take it from there.
        if self._next_probe_at is None:
            self._next_probe_at = self.now + self.rng.uniform(*PROBE_EVERY_MS)
        if self.now >= self._next_probe_at:
            self._probe_until = self.now + PROBE_MS
            self._next_probe_at = self.now + PROBE_MS + self.rng.uniform(*PROBE_EVERY_MS)
            if abs(dist - hold) < 1.0:
                self._say("probing their range")
        if self.now < self._probe_until:
            hold = self._spacing_reach(e) - 0.4
        radial = max(-1.0, min(1.0, (dist - hold) / 1.0))     # + = move in, - = back off
        h = G.heading_to(p, e)
        walls = self._walls(p)
        if walls is not None:
            if radial < 0 and walls.free_run(p.loc_x, p.loc_y, h + math.pi) < 1.0:
                radial = 0.0           # wall behind us: hold here (it covers our back), strafe
            side_h = h + math.atan2(self._strafe_dir, 0.0)
            if walls.free_run(p.loc_x, p.loc_y, side_h) < 0.8:
                self._strafe_dir = -self._strafe_dir           # don't grind along into a corner
                self._strafe_flip_at = self.now + self.rng.uniform(700, 2200)
        # mix "toward them" and "around them" (90 deg) by how far off our distance is
        ang = math.atan2(self._strafe_dir * (1.0 - abs(radial)), radial)
        heading = h + ang
        if walls is not None:
            # Stay off the walls: 2026-11-23 vs player_928069 the bot spent 42% of neutral within
            # 1 m of a wall (backed into it, then pinned and backstabbed); the user, beating
            # the same host 6-3 with this character, 15%. Pull toward the middle near walls.
            wd = walls.wall_distance(p.loc_x, p.loc_y)
            if wd < CENTER_PULL_M:
                cx, cy = walls.center
                w = (CENTER_PULL_M - wd) / CENTER_PULL_M          # 0 at 2 m, 1 at the wall
                vx = math.sin(heading) + w * 1.5 * math.sin(math.atan2(cx - p.loc_x, cy - p.loc_y))
                vy = math.cos(heading) + w * 1.5 * math.cos(math.atan2(cx - p.loc_x, cy - p.loc_y))
                heading = math.atan2(vx, vy)
        self._set_stick(pad, self.steer.stick_for_heading(heading, self.cam_yaw, magnitude=0.8))

    def _move_up(self, p, e, t, pad):
        if t < 90:
            self._set_stick(pad, self._toward(p, e))
            # (closing the distance is a sprint too - user 2026-11-26: "he needs to be SPRINTING")
            if (self.cfg.sprint_round and self.cfg.backstab_only and p.stamina >= ROLL_STAMINA
                    and G.distance(p, e) > self._spacing_reach(e) + self.cfg.spacing_margin + SPRINT_MIN_RUN_M):
                self._sprint(pad)
        else:
            self._finish("atk", Atk.MOVE_UP)

    def _two_hand(self, p, e, t, pad):
        if t < 40:
            pad.buttons |= TRIANGLE
        else:
            self._finish("atk", Atk.TWO_HAND)

    def _switch_weapon(self, p, e, t, pad):
        if t < 30:
            pad.buttons |= R3
        elif t < 300:
            pad.ly = YBOTTOM
            pad.hat = DLEFT
        if t > 500:
            self._finish("atk", Atk.SWITCH_WEAPON)

    def _heal(self, p, e, t, pad):
        # Never chosen: metal-crow disabled healing as broken. Kept for completeness.
        if t < 30:
            pad.buttons |= SQUARE
        if p.sub != Sub.LOCK_IN and t > 100:
            self.t_atk = self.now                  # game didn't register it: retry
        if t > 1830:
            self._finish("atk", Atk.HEAL)

    def _pivot_bs(self, p, e, t, pad):
        """Get behind the enemy: round their side to a point just behind them, then turn in
        to face their back. Ends when a backstab is possible (instinct then takes it).
        The original sprinted at a heading 10 deg off the enemy, i.e. straight into them."""
        dist = G.distance(p, e)
        stalled = t > 1000 and self._pivot_behind_t is None    # not getting behind (wall, they turn)
        ready = self._bs_ready(p, e, dist)
        can_kick = p.stamina >= ATTACK_STAMINA and (p.sub >= Sub.RECOVER or self._roll_tail(p))
        if (ready and can_kick) or t > 2500 or stalled:
            self._pivot_angle = self._pivot_behind_t = None
            return self._finish("atk", Atk.PIVOT_BS)
        if ready:
            return       # lined up, but the kick can't start yet: hold here (ending restarted us every tick)
        if t == 0.0:
            self._toggle_t = None
        fx, fy = G.facing_vector(e)
        rx, ry = fy, -fx                           # their right-hand side
        relx, rely = p.loc_x - e.loc_x, p.loc_y - e.loc_y
        ahead = relx * fx + rely * fy              # >0: we're in front of them
        # Unlock so we can RUN round them - also up close, unless we're already right behind them.
        # (Live 2026-11-25: 84 tank-and-pivot decisions vs a claymore/longsword, 0 backstabs, 70 not
        # even an attempt: locked on within 1.6 m it strafed round them at walking pace.)
        if p.locked_on and t < 40 and (dist > G.BS_ATTEMPT_RANGE + 0.3 or ahead > -0.2):
            pad.buttons |= R3
        side = 1.0 if relx * rx + rely * ry >= 0 else -1.0   # go round the side we're on
        # phase: None = going round their side, set = behind them (with hysteresis, or the
        # two waypoints fight at the boundary and the bot wobbles in place)
        if self._pivot_behind_t is None and ahead < -0.2:
            self._pivot_behind_t = self.now
        elif self._pivot_behind_t is not None and ahead > 0.5:
            self._pivot_behind_t = None            # they turned to face us: go round again
        if self._pivot_behind_t is None:           # aim beside them and well back
            tx = e.loc_x + rx * side * PIVOT_SIDE_M - fx * 0.7
            ty = e.loc_y + ry * side * PIVOT_SIDE_M - fy * 0.7
        else:
            if dist <= G.BS_ATTEMPT_RANGE + 0.3:
                # Behind and close: toggle-backstab. Lock on (snaps us to face their back) and
                # nudge toward them. Live 2026-11-22 the bot spent 3.3 s behind and within
                # 1.5 m but facing 60-180 deg off, waiting to reach an exact spot first.
                if not p.locked_on and (self._toggle_t is None or self.now - self._toggle_t > 300):
                    self._toggle_t = self.now
                if self._toggle_t is not None and self.now - self._toggle_t < 40:
                    pad.buttons |= R3
                # locked on we keep facing them while we strafe onto the spot right behind
                # them; from a diagonal, facing them is still >45 deg off their facing
                bx, by = e.loc_x - fx * PIVOT_BEHIND_M, e.loc_y - fy * PIVOT_BEHIND_M
                if math.hypot(bx - p.loc_x, by - p.loc_y) > 0.3:
                    far = math.hypot(bx - p.loc_x, by - p.loc_y) > 0.6
                    h, mag = math.atan2(bx - p.loc_x, by - p.loc_y), (0.85 if far else 0.5)
                else:
                    h, mag = G.heading_to(p, e), 0.3
                self._set_stick(pad, self.steer.stick_for_heading(h, self.cam_yaw, magnitude=mag))
                return
            tx, ty = e.loc_x - fx * PIVOT_BEHIND_M, e.loc_y - fy * PIVOT_BEHIND_M
        dx, dy = tx - p.loc_x, ty - p.loc_y
        self._set_stick(pad, self.steer.stick_for_heading(math.atan2(dx, dy), self.cam_yaw))
        swinging = (e.sub in (Sub.WINDUP, Sub.WINDUP_CLOSING, Sub.WINDUP_GHOST_HIT, Sub.ACTIVE_DURING_HURTBOX,
                              Sub.LOCK_IN, Sub.ACTIVE_HURTBOX_OVER) or e.animation_type in CAST_ANIMS)
        run_from = PIVOT_SPRINT_MIN_M if swinging or self.cfg.sprint_round else SPRINT_MIN_RUN_M
        if self.cfg.sprint_round and self.cfg.backstab_only and t < RACE_BLOCK_MS and self._pivot_behind_t is None:
            pad.buttons |= L1                      # block as he sets off: the boost (user 2026-11-26)
        if self.now < self._toggle_race_until:
            run_from = TOGGLE_SPRINT_MIN_M         # toggle escape: SPRINT for the backstab (user)
        if math.hypot(dx, dy) > run_from and t > 60:
            self._sprint(pad)                      # sprint round them (their swing is our time)
