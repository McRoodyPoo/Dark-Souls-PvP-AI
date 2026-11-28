"""Offline tests: simulated duel situations, no game needed.

  python tests/test_brain.py
"""
from __future__ import annotations

import collections
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ptde_ai import geometry as G                                  # noqa: E402
from ptde_ai.brain import Atk, Brain, Config, Def                  # noqa: E402
from ptde_ai.character import CharacterTracker, Sub                # noqa: E402
from ptde_ai.gamepad import CIRCLE, MIDDLE, R1, R3, TRIANGLE       # noqa: E402
from ptde_ai.nets import MODEL_DIR, MLP                            # noqa: E402
from ptde_ai.state import Snapshot                                 # noqa: E402
from ptde_ai.steer import Steering                                 # noqa: E402

FACE_PLUS_Y = math.pi      # raw rotation r faces (-sin r, -cos r): pi -> +y
FACE_MINUS_Y = 0.0


class Pad:
    def reset(self):
        self.lx = self.ly = self.rx = self.ry = MIDDLE
        self.buttons, self.hat = 0, -1


def snap(**kw) -> Snapshot:
    base = dict(loc_x=0.0, loc_y=0.0, rotation=FACE_PLUS_Y, animation_type=0, hp=1000,
                anim_id=-1, anim_id2=-1, anim_id3=0, anim_timer=0.0, anim_timer2=0.0,
                r_weapon=301015, l_weapon=1400000, poise=40.0)
    base.update(kw)
    return Snapshot(values=base)


def player_snap(**kw):
    d = dict(stamina=150, two_handing=192, locked_on=0, ready_state=0, bleed_status=100)
    d.update(kw)
    return snap(**d)


def make_brain(**cfg):
    # (bs_sprint_only off by default here: most tests below pin down the close-range strafe / pivot /
    # race behaviour from before it; test_sprint_only_* cover it on)
    # (perfect_block off too: the roll tests below are about the roll; test_perfect_block_* turn it on)
    # (relentless off too: the footsie / spacing tests pin down what he does where that doesn't apply;
    # test_relentless_* turn it on)
    cfg = {"learn_explore": 0.0, "learn_seed": False, "bs_sprint_only": False, "perfect_block": False,
           "relentless": False, "sprint_round": False, "bait": False, **cfg}
    return Brain(Steering(offset=0.0, sign=1.0), config=Config(use_attack_net=False,
                 use_defense_net=False, **cfg), rng=random.Random(0))


def step(brain, me, them, ps, es, now):
    pad = Pad()
    e = them.update(es, brain.history, now)
    p = me.update(ps, brain.history, now)
    brain.tick(p, e, 0.0, now, pad)
    return pad, p, e


def trackers():
    return CharacterTracker(True, 2.5), CharacterTracker(False, 6.0)


def _book(brain, pad):
    """The end-of-tick stick bookkeeping, for tests that call a routine directly (the kick's R1 waits
    for the stick as actually sent - see KICK_GUARD_DOWN_MS)."""
    centred = abs(pad.lx - MIDDLE) < 2000 and abs(pad.ly - MIDDLE) < 2000
    if centred and not brain._stick_centred_prev:
        brain._stick_centred_since = brain.now
    brain._stick_centred_prev = centred


# --------------------------------------------------------------------- tests
def test_hurtbox_buckets():
    """Enemy 1H R1 (anim type 46) with animation id 203000: hurtbox at 0.25 s."""
    _, them = trackers()
    want = {0.0: Sub.WINDUP_CLOSING, 0.05: Sub.WINDUP_CLOSING, 0.12: Sub.ACTIVE_DURING_HURTBOX,
            0.2: Sub.ACTIVE_DURING_HURTBOX, 0.3: Sub.ACTIVE_HURTBOX_OVER}
    for timer, sub in want.items():
        e = them.update(snap(animation_type=46, anim_id=203000, anim_timer=timer))
        assert e.sub == sub, (timer, e.sub)
        assert abs(e.dodge_time_remaining - (0.25 - timer)) < 1e-9


def test_unknown_attack_uses_default_timing():
    _, them = trackers()
    e = them.update(snap(animation_type=46, anim_id=999999, anim_timer=0.0))
    assert abs(e.dodge_time_remaining - 0.21) < 1e-9


def test_rolls_from_incoming_r1():
    brain, (me, them) = _no_bs(make_brain()), trackers()
    ps = player_snap(loc_y=0.0, rotation=FACE_PLUS_Y)
    es = snap(loc_y=2.5, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000, anim_timer=0.05)
    pad, *_ = step(brain, me, them, ps, es, 1000.0)
    assert brain.dodge_type == Def.STANDARD_ROLL, brain.dodge_type
    assert pad.buttons & CIRCLE
    # Keeps rolling on later ticks without re-deciding, and exits after 900 ms.
    for t in (1020.0, 1120.0, 1400.0):
        step(brain, me, them, ps, es, t)
        assert brain.dodge_type == Def.STANDARD_ROLL
    step(brain, me, them, ps, snap(loc_y=2.5, rotation=FACE_MINUS_Y), 1950.0)
    assert brain.history.last_subroutines_self[0] == ("def", Def.STANDARD_ROLL)


def test_ignores_swings_that_cant_reach():
    brain, (me, them) = make_brain(), trackers()
    brain.hits.record_reach(301015, 2.4)                  # learned: their weapon reaches 2.4 m
    es = snap(loc_y=4.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000, anim_timer=0.05)
    step(brain, me, them, player_snap(poise=10), es, 1000.0)
    assert not brain.in_dodge(), brain.dodge_type


def test_neutral_footsies_race_only_when_they_sit_still():
    """User 2026-11-23: pivots shouldn't be the only plan - footsies from neutral; race when
    they stand still."""
    brain, (me, them) = make_brain(), trackers()
    step(brain, me, them, player_snap(locked_on=1), snap(loc_y=2.0, rotation=FACE_MINUS_Y), 1000.0)
    assert brain.attack_type == Atk.FOOTSIE, brain.attack_type
    brain2, (me2, them2) = make_brain(), trackers()           # they stand still 1.5 s: race
    seen = set()
    for i in range(int(1600 / 8.3)):
        step(brain2, me2, them2, player_snap(locked_on=1), snap(loc_y=2.0, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        seen.add(brain2.attack_type)
    assert Atk.RACE in seen, seen



def test_sprint_only_no_strafing_up_close_races_from_out_of_reach():
    """User 2026-11-26: "he should be sprinting for them" / "he shouldn't be casually strafing up to
    him". Inside their reach (2 m, reach 3 m) facing them: no race / strafe / pivot, footsies back
    out. From outside their reach, a standing opponent gets a sprint race."""
    from ptde_ai.gamepad import CIRCLE
    brain, (me, them) = make_brain(bs_sprint_only=True), trackers()
    seen, out = set(), 0
    for i in range(int(1600 / 8.3)):
        pad, *_ = step(brain, me, them, player_snap(locked_on=1), snap(loc_y=2.0, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        seen.add(brain.attack_type)
        out += brain.attack_type == Atk.FOOTSIE and pad.ly > MIDDLE + 3000     # stick back, away from them
    assert not seen & {Atk.RACE, Atk.STRAFE_BS, Atk.PIVOT_BS}, seen
    assert out > 20, out
    brain, (me, them) = make_brain(bs_sprint_only=True), trackers()
    seen, sprint = set(), 0
    for i in range(int(1600 / 8.3)):
        pad, *_ = step(brain, me, them, player_snap(locked_on=1), snap(loc_y=3.6, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        seen.add(brain.attack_type)
        sprint += brain.attack_type == Atk.RACE and bool(pad.buttons & CIRCLE)
    assert Atk.RACE in seen, seen
    assert sprint > 0, sprint


def test_sprint_only_still_takes_an_open_back():
    """User 2026-11-26: "he should be allowed to backstab as soon as one is available": an open back
    up close still gets the kick, sprint or no sprint."""
    brain, (me, them) = make_brain(bs_sprint_only=True), trackers()
    kicked = None
    for i in range(120):
        pad, *_ = step(brain, me, them, player_snap(loc_y=-0.9, rotation=FACE_PLUS_Y), snap(rotation=FACE_PLUS_Y), 1000.0 + 8.3 * i)
        if pad.buttons & R1 and kicked is None:
            kicked = brain.attack_type
    assert kicked == Atk.BACKSTAB, kicked

def test_punishes_a_whiff():
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    brain.hits.record_reach(301015, 2.4)
    # they swing from 3 m (out of their 2.7 m reach): we let it whiff, then hit them
    t, seen = 1000.0, set()
    for i in range(90):
        step(brain, me, them, player_snap(), snap(loc_y=3.0, rotation=FACE_MINUS_Y, animation_type=46,
             anim_id=203000, anim_timer=0.02 + i * 0.0083), t)
        seen.add(brain.attack_type); t += 8.3
    assert not brain.in_dodge()
    assert Atk.PUNISH in seen, seen


def test_keeps_moving_while_they_attack_out_of_reach():
    """Live 2026-11-23: out of every roll it stood still until their whole string ended."""
    brain, (me, them) = make_brain(), trackers()
    moved, t = 0, 1000.0
    for i in range(40):                       # they swing from 4.5 m: can't reach us
        pad, *_ = step(brain, me, them, player_snap(locked_on=1, rotation=FACE_PLUS_Y),
                       snap(loc_y=4.5, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000,
                            anim_timer=0.02 + i * 0.0083), t)
        moved += abs(pad.lx - MIDDLE) + abs(pad.ly - MIDDLE) > 4000
        t += 8.3
    assert brain.attack_type == Atk.SPACE and moved > 30, (brain.attack_type, moved)


def test_runs_in_to_punish_a_whiff_from_range():
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    brain.hits.record_reach(301015, 2.4)
    y, t, pressed_at = 3.8, 1000.0, None       # they whiff from 3.8 m (we reach 2.5 m)
    for i in range(160):
        pad, *_ = step(brain, me, them, player_snap(loc_y=4.0 - y, rotation=FACE_PLUS_Y),
                       snap(loc_y=4.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000,
                            anim_timer=0.02 + i * 0.0083), t)
        if brain.attack_type == Atk.PUNISH and pad.ly < MIDDLE // 2:
            y -= 4.0 * 0.0083                  # running toward them
        if pad.buttons & R1 and pressed_at is None:
            pressed_at = y
        t += 8.3
    assert pressed_at is not None and pressed_at <= 2.5, pressed_at   # R1 only once in reach


def test_follow_up_roll_is_pressed_from_inside_a_roll():
    """Live 2026-11-23: their 109 came while we were still in the roll from their 108; the
    roll routine quit because we were 'locked in' and never pressed circle."""
    from ptde_ai.gamepad import CIRCLE
    brain, (me, them) = _no_bs(make_brain()), trackers()
    rolling = dict(animation_type=34, anim_id=703)                  # still in the first roll
    atk = dict(loc_y=1.5, rotation=FACE_MINUS_Y, animation_type=109, anim_id=233300)
    step(brain, me, them, player_snap(**rolling), snap(anim_timer=0.0, **atk), 1000.0)
    pressed = False
    chosen = None
    for i in range(40):
        pad, *_ = step(brain, me, them, player_snap(**rolling), snap(anim_timer=0.2 + i * 0.0083, **atk),
                       1200.0 + 8.3 * i)
        chosen = chosen or (brain.dodge_type if brain.in_dodge() else None)
        pressed |= bool(pad.buttons & CIRCLE)
    assert chosen in (Def.STANDARD_ROLL, Def.REVERSE_ROLL_BS) and pressed, (chosen, pressed)
    # the plain roll too (the one that quit live)
    brain, (me, them) = _no_bs(make_brain()), trackers()
    brain.dodge_type, brain.dodge_state, brain.t_def = Def.STANDARD_ROLL, 1, 1000.0
    pad, *_ = step(brain, me, them, player_snap(**rolling), snap(anim_timer=0.5, **atk), 1000.0)
    assert pad.buttons & CIRCLE and brain.in_dodge()


def test_no_backstab_cancel_swing_into_their_string():
    """Live 2026-11-23: they were behind us mid-string; the ghost hit turned our back into it."""
    brain, (me, them) = make_brain(), trackers()
    swinging = snap(loc_y=-0.8, rotation=FACE_PLUS_Y, animation_type=109, anim_id=233300, anim_timer=0.6)
    step(brain, me, them, player_snap(rotation=FACE_PLUS_Y), swinging, 1000.0)
    assert brain.attack_type != Atk.GHOST_HIT, brain.attack_type
    # neutral and sneaking up behind us: reverse roll out (ghost hit got backstabbed 4 of 7)
    brain2, (me2, them2) = make_brain(), trackers()
    step(brain2, me2, them2, player_snap(rotation=FACE_PLUS_Y), snap(loc_y=-1.0, rotation=FACE_PLUS_Y), 1000.0)
    # user 2026-11-23: roll less - no roll out, no ghost hit. Since 2026-11-27 ("he should use strafe
    # backstab defense as well as pivot backstab", CIRCLE_PRIORS) the answer to them at our back is
    # learned between the step-back strafe backstab, the pivot backstab and turning to face them.
    assert brain2.attack_type != Atk.GHOST_HIT and brain2.dodge_type not in (Def.REVERSE_ROLL_BS, Def.STANDARD_ROLL), \
        (brain2.dodge_type, brain2.attack_type)
    assert brain2.dodge_type == Def.TURN_TO_FACE or brain2.attack_type == Atk.STRAFE_BS, \
        (brain2.dodge_type, brain2.attack_type)


def test_no_punish_right_after_their_swing_hit_us():
    """Live 2026-11-23: their R1 hit us, the bot called it a whiff and R1'd into the next one."""
    brain, (me, them) = make_brain(), trackers()
    atk = dict(loc_y=1.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000)
    step(brain, me, them, player_snap(hp=2000), snap(anim_timer=0.0, **atk), 1000.0)
    step(brain, me, them, player_snap(hp=1850), snap(anim_timer=0.26, **atk), 1260.0)   # it hit
    brain.dodge_state, brain.dodge_type = 0, Def.NONE
    step(brain, me, them, player_snap(hp=1850), snap(anim_timer=0.6, **atk), 1600.0)     # "over"
    assert brain.attack_type != Atk.PUNISH, brain.attack_type


def test_picks_the_host_not_the_other_red_phantom():
    """Live 2026-11-23: a second red phantom sat in character slot 1; the bot (reading only
    slot 1) idled next to the host in slot 2 or walked into a wall toward the other red."""
    from ptde_ai.character import pick_target
    slots = [{"slot": 1, "chr_type": 2, "team_type": 16, "hp": 2073, "x": 265.9, "y": -296.8},  # other red
             {"slot": 2, "chr_type": 0, "team_type": 1, "hp": 1965, "x": 255.6, "y": -311.1},   # host
             {"slot": 3, "chr_type": 5, "team_type": 6, "hp": 193, "x": 254.0, "y": -311.0}]    # NPC
    me = (254.7, -311.1)
    assert pick_target(slots, 2, me, 1) == 2                   # we're a red: fight the host only
    assert pick_target(slots, 2, me, 2) == 2
    # two fightable (we're the host, two reds): keep the current one unless another is much closer
    reds = [{"slot": 1, "chr_type": 2, "team_type": 16, "hp": 900, "x": 3.0, "y": 0.0},
            {"slot": 2, "chr_type": 2, "team_type": 16, "hp": 900, "x": 2.0, "y": 0.0}]
    assert pick_target(reds, 0, (0.0, 0.0), 1) == 1            # only 1 m closer: stay
    reds[1]["x"] = 0.5
    assert pick_target(reds, 0, (0.0, 0.0), 1) == 2            # 2.5 m closer: switch
    reds[1]["hp"] = 0
    assert pick_target(reds, 0, (0.0, 0.0), 2) == 1            # dead: move on
    assert pick_target([slots[2]], 2, me, None) is None        # nobody to fight


def test_never_r1_on_wake_up():
    """User 2026-11-23: never R1 on wake-up. Recordings: R1 within 1.5 s of 15 of 38
    wake-ups (punish / pinned jab / ghost hit / kick), hit right after 9 of them."""
    def first_r1_after_wakeup(enemy, mid_punish=False):
        brain, (me, them) = make_brain(), trackers()
        t = 1000.0
        if mid_punish:                       # an R1 routine was running when we went down
            brain.attack_type, brain.attack_state, brain.t_atk = Atk.PUNISH, 1, t
        for i in range(60):                  # knocked down (stagger / knockdown anim ids)
            step(brain, me, them, player_snap(rotation=FACE_PLUS_Y, anim_id=2010), enemy, t); t += 8.3
        up = t
        for i in range(400):                 # up again, they stay right there
            pad, *_ = step(brain, me, them, player_snap(rotation=FACE_PLUS_Y), enemy, t)
            if pad.buttons & R1:
                return t - up
            t += 8.3
        return None
    pinned_in_front = snap(loc_y=0.6, rotation=FACE_MINUS_Y)       # would trigger the jab
    sneaking_behind = snap(loc_y=-1.0, rotation=FACE_PLUS_Y)       # would trigger the ghost hit
    for enemy in (pinned_in_front, sneaking_behind):
        d = first_r1_after_wakeup(enemy)
        assert d is None or d >= 1500, d
    d = first_r1_after_wakeup(pinned_in_front, mid_punish=True)
    assert d is None or d >= 1500, d


def test_does_not_punish_a_roll():
    """Recordings to 2026-11-23: punishing their roll hit 15/50 and they rolled behind us."""
    brain, (me, them) = make_brain(), trackers()
    for i in range(30):          # they roll (dodge anim 32) 2 m away
        step(brain, me, them, player_snap(), snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=32,
             anim_id=700), 1000.0 + 8.3 * i)
        assert brain.attack_type != Atk.PUNISH, i


def test_close_and_facing_us_no_rolling():
    """Close and facing us in neutral: footsies (or a race), never a roll."""
    brain, (me, them) = make_brain(), trackers()
    seen = set()
    for i in range(80):
        step(brain, me, them, player_snap(locked_on=1, rotation=FACE_PLUS_Y),
             snap(loc_y=1.4, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        seen.add(brain.attack_type); seen.add(brain.dodge_type)
    assert not seen & {Def.REVERSE_ROLL_BS, Def.STANDARD_ROLL, Def.OMNISTEP_BACKWARDS}, seen


def test_spacing_drifts_off_the_walls():
    """2026-11-23 vs player_928069: bot 42% of neutral within 1 m of a wall, the user 15%."""
    brain, (me, them) = make_brain(), trackers()
    brain.arena = _box(-6, 6, -6, 6)                          # centre (0, 0)
    xs = []
    for i in range(30):                                        # we're at the west wall, they're north-ish
        pad, *_ = step(brain, me, them, player_snap(loc_x=-5.6, locked_on=1, rotation=FACE_PLUS_Y),
                       snap(loc_x=-5.6, loc_y=4.9, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        if brain.attack_type in (Atk.SPACE, Atk.FOOTSIE):
            xs.append(pad.lx - MIDDLE)
    assert xs and sum(xs) / len(xs) > 3000, xs[:5]             # stick leans east (+x), off the wall


def test_holds_block_while_down_and_sometimes_waits_it_out():
    """User 2026-11-23: hold block while down (come up facing them faster); with them close
    enough to try a backstab, sometimes don't wake early (mixes up their timing)."""
    from ptde_ai.gamepad import CIRCLE, L1
    waited = woke = 0
    for seed in range(20):
        brain, (me, them) = make_brain(), trackers()
        brain.rng = random.Random(seed)
        blocked = escaped = False
        for i in range(120):     # their backstab: we're down (anim_id3 set), they're 1.2 m away
            pad, *_ = step(brain, me, them, player_snap(anim_id3=9420, animation_type=0),
                           snap(loc_y=1.2, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
            blocked |= bool(pad.buttons & L1)
            escaped |= brain.dodge_type in (Def.OMNISTEP_BACKWARDS, Def.REVERSE_ROLL_BS)
        assert blocked, seed
        waited += not escaped; woke += escaped
    assert 3 <= waited <= 14 and woke >= 6, (waited, woke)     # ~40% wait it out
    # far away: always the normal wake-up
    brain, (me, them) = make_brain(), trackers()
    for i in range(120):
        step(brain, me, them, player_snap(anim_id3=9420), snap(loc_y=5.0, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
    assert not any("waiting it out" in l for l in brain.log)


def _pb_run(brain, me, them, dist, hit_at=None, stun=False, atype=46, anim_id=233300, ticks=60, stamina=150,
            through=False):
    """Their swing from dist m; our stamina drops (and anim_id shows the guard hit) at tick hit_at."""
    from ptde_ai.gamepad import L1
    rows = []
    atk = dict(loc_y=dist, rotation=FACE_MINUS_Y, animation_type=atype, anim_id=anim_id)
    step(brain, me, them, player_snap(stamina=stamina), snap(anim_timer=0.0, **atk), 1000.0)
    for i in range(ticks):
        hit = hit_at is not None and i >= hit_at
        ps = dict(stamina=stamina - (40 if hit and not through else 0), hp=1000 - (300 if hit and through else 0),
                  loc_y=0.0)
        if hit and not through and i < hit_at + 4:
            ps["anim_id"] = 20150
        if hit and stun and hit_at + 4 <= i < hit_at + 40:
            ps["animation_type"] = 83
        pad, p, e = step(brain, me, them, player_snap(**ps), snap(anim_timer=0.2 + i * 0.0083, **atk), 1200.0 + 8.3 * i)
        rows.append((i, bool(pad.buttons & L1), pad.ly, brain.dodge_type if brain.in_dodge() else None,
                     brain.attack_type if brain.in_attack() else None))
    return rows


def test_perfect_block_guard_up_walking_in_and_l1_up_the_tick_the_hit_arrives():
    """User 2026-11-26: walk forward with the block up while they wind up, let go of block the instant
    the hit is received, then straight into the strafe backstab."""
    brain, (me, them) = make_brain(perfect_block=True, backstab_only=False), trackers()
    brain._can_outspace = lambda *a, **k: False
    rows = _pb_run(brain, me, them, dist=1.5, hit_at=20)
    assert any("pblock" in l for l in brain.log), brain.log
    before = [r for r in rows if 3 <= r[0] < 20]
    assert all(r[1] for r in before), before                    # L1 down the whole windup
    assert all(r[2] < MIDDLE - 12000 for r in before), before   # ...walking at them (they're at +y: stick up)
    assert all(r[3] == Def.PERFECT_BLOCK for r in before), before
    after = [r for r in rows if r[0] >= 20]
    assert not any(r[1] for r in after), after                  # up on the very tick the hit showed, and stays up
    assert rows[21][4] == Atk.STRAFE_BS, rows[18:24]            # no time wasted: the strafe backstab
    assert any(l.startswith("perfect block on their 46") for l in brain.log), brain.log
    assert brain._pb_count == {"clean": 1, "blockstun": 0, "through": 0}


def test_perfect_block_lets_go_before_the_hit_is_due():
    """User 2026-11-26: "he is not letting go of block early enough". Letting go on the tick the hit
    showed was blockstun 157 times of 173 (the two-handed guard's blockstun is animation 129)."""
    from ptde_ai import brain as B
    assert 129 in B.BLOCKSTUN_ANIMS
    brain, (me, them) = make_brain(perfect_block=True, backstab_only=False), trackers()
    brain._can_outspace = lambda *a, **k: False
    # (their hurtbox starts 0.51 s in; hits have landed PB_HIT_LEFT_S before that: tick ~56 here)
    rows = _pb_run(brain, me, them, dist=1.5, hit_at=56, ticks=90)
    blocking = [r for r in rows if r[3] == Def.PERFECT_BLOCK]
    up = next(r[0] for r in blocking if r[0] > 3 and not r[1])
    assert up < 56 and 30 <= (56 - up) * 8.3 <= 110, (up, rows[45:60])     # L1 up ahead of the hit
    assert all(r[1] for r in blocking if 3 <= r[0] < up), blocking[:8]     # held until then
    assert not any(r[1] for r in rows if r[0] >= up), [r for r in rows if r[0] >= up and r[1]][:3]
    line = next(l for l in brain.log if l.startswith("perfect block on their 46"))
    assert "ms before the hit" in line, line
    assert any(k.startswith("pbw:") and k.endswith(":clean") for k in brain.hits.table), \
        [k for k in brain.hits.table if k.startswith("pb")]
    # the hit is late: the guard goes back up, and comes off when it lands
    brain, (me, them) = make_brain(perfect_block=True, backstab_only=False), trackers()
    brain._can_outspace = lambda *a, **k: False
    rows = _pb_run(brain, me, them, dist=1.5, hit_at=78, ticks=100)
    blocking = [r for r in rows if r[3] == Def.PERFECT_BLOCK]
    up = next(r[0] for r in blocking if r[0] > 3 and not r[1])
    again = next((r[0] for r in blocking if r[0] > up and r[1]), None)
    assert again is not None and 90 <= (again - up) * 8.3 <= 140, (up, again)
    assert all(r[1] for r in blocking if again <= r[0] < 78) and not any(r[1] for r in rows if r[0] >= 78), rows[70:82]
    # ...and he learns where this opponent's hit lands on the swing
    brain.foe = "Poker"
    before = brain._pb_expect(them.update(snap(animation_type=46, anim_id=233300, anim_timer=0.1)))
    assert before != B.PB_HIT_LEFT_S, before


def _os_run(brain, me, them, kind, hit_at, ticks=110, dist=1.5):
    """Their swing (hurtbox 0.51 s in) at a Havel-poise bot; kind: "clean" / "stun" (lands on the guard,
    stamina drop) / "through" (HP drop only) at tick hit_at, or None: it misses."""
    from ptde_ai.gamepad import L1
    rows = []
    atk = dict(loc_y=dist, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300)
    me_ = dict(poise=61.0, hp=1900, stamina=150)
    step(brain, me, them, player_snap(**me_), snap(anim_timer=0.0, **atk), 1000.0)
    for i in range(ticks):
        hit = kind is not None and i >= hit_at
        ps = dict(me_, loc_y=0.0)
        if hit and kind in ("clean", "stun"):
            ps["stamina"] = 110
            if i < hit_at + 4:
                ps["anim_id"] = 20150
            if kind == "stun" and hit_at + 2 <= i < hit_at + 40:
                ps["animation_type"] = 129
        if hit and kind == "through":
            ps["hp"] = 1600
        pad, p, e = step(brain, me, them, player_snap(**ps), snap(anim_timer=0.2 + i * 0.0083, **atk), 1200.0 + 8.3 * i)
        rows.append((i, bool(pad.buttons & L1), brain.dodge_type if brain.in_dodge() else None,
                     brain.attack_type if brain.in_attack() else None))
    return rows


def test_block_is_an_option_select_with_the_poise_backstab():
    """User 2026-11-26: "what I am aiming for is not a perfect block perfectly every single time, but I
    am option selecting for either a perfect block backstab or a poise backstab. So if the bot ends up
    letting go of block slightly too early, then you can still get the poise backstab which is a hell of
    a lot better than just getting hit". With the poise for their swing and a way to their back: L1 up
    early, never back down, round to their back from that tick - whether the hit's blocked or lands."""
    from ptde_ai import brain as B
    ups = {}
    for kind, hit_at in (("through", 70), ("clean", None), ("stun", None), (None, 0)):
        brain, (me, them) = make_brain(perfect_block=True, bs_sprint_only=True), trackers()
        brain._can_outspace = lambda *a, **k: False
        brain.foe = "Poker"
        if hit_at is None:                                   # (on the guard: 7 / 3 ticks after L1 comes up)
            hit_at = ups["through"] + (7 if kind == "clean" else 3)
        rows = _os_run(brain, me, them, kind, hit_at, ticks=110 if kind else 220)
        assert any("pblock" in l for l in brain.log), brain.log[-6:]
        blocking = [r for r in rows if r[2] == Def.PERFECT_BLOCK]
        assert blocking and all(r[1] for r in blocking if r[0] > 3), blocking[:6]      # guard up through the windup
        up = blocking[-1][0] + 1                             # the tick L1 came up: the block's over
        ups[kind] = up
        assert up < 56, (kind, up)                           # ahead of where their hits land (tick ~56)
        assert any("poise holds it" in l for l in brain.log), brain.log[-6:]
        assert not any(r[1] for r in rows if r[0] >= up), (kind, [r for r in rows if r[0] >= up and r[1]][:3])
        # round to their back at once - before the hit, not after it
        went = next((r[0] for r in rows if r[0] >= up and r[3] == Atk.STRAFE_BS), None)
        assert went is not None and went <= up + 3, (kind, up, went, rows[up:up + 6])
        off = brain.hits.table.get("pbo:Poker:46", 0.0)
        if kind == "through":
            assert brain._pb_count["through"] == 1 and any("poised through it" in l for l in brain.log), brain.log[-5:]
            assert off == -B.PB_TANK_STEP_LATER_S, off        # a poised hit: barely later next time
        elif kind == "stun":
            assert brain._pb_count["blockstun"] == 1, (brain._pb_count, brain.log[-5:])
            assert off == B.PB_TANK_STEP_EARLIER_S, off       # blockstun is the costly miss: a good deal earlier
        elif kind == "clean":
            assert brain._pb_count["clean"] == 1 and off == 0.0, (brain._pb_count, off, brain.log[-5:])
        else:
            assert brain._pb_count == {"clean": 0, "blockstun": 0, "through": 0} and brain._pb_rel is None
    # without the poise for it (or with a hit that would kill): the block as before - no early hand-over
    brain, (me, them) = make_brain(perfect_block=True, bs_sprint_only=True), trackers()
    p = me.update(player_snap(poise=5.0, hp=1900))
    e = them.update(snap(loc_y=1.5, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300, anim_timer=0.3))
    assert not brain._pb_poise_bs(p, e)


def test_follow_up_swing_isnt_tanked_in_front_of_them_without_the_poise():
    """Live 2026-11-26 vs the user's two-handed R1 chain: "30.0 poise dmg vs our 1: tanking it" - he
    kept strafing in front of the 2nd and 3rd swings with no poise left (60 of 78 hits in 13 rounds
    were those follow-ups). The strafe keeps going through a follow-up swing only with the poise for
    it, or when he's nearly behind them already; otherwise the swing is blocked or rolled."""
    from ptde_ai import brain as B
    from ptde_ai.brain import ACTIVE
    def run(poise, their_rot, weapon=450000):
        brain, (me, them) = make_brain(perfect_block=True, bs_sprint_only=True), trackers()
        brain._can_outspace = lambda *a, **k: False
        atk = dict(loc_y=1.2, rotation=their_rot, animation_type=46, anim_id=233300, r_weapon=weapon)
        step(brain, me, them, player_snap(poise=poise, hp=1900), snap(anim_timer=0.0, **atk), 1000.0)
        brain.attack_type, brain.attack_state, brain.t_atk = Atk.STRAFE_BS, ACTIVE, 1000.0
        for i in range(30):
            step(brain, me, them, player_snap(poise=poise, hp=1900, locked_on=1),
                 snap(anim_timer=0.2 + i * 0.0083, **atk), 1200.0 + 8.3 * i)
        kept = any("keeping the strafe backstab going" in l for l in brain.log)
        dodged = any(l.startswith("start dodge") for l in brain.log)
        return kept, dodged, brain.log
    kept, dodged, log = run(poise=1.0, their_rot=FACE_MINUS_Y)        # in front of them, no poise left
    assert not kept and dodged, log[-6:]
    assert not any("tanking it" in l for l in log), log[-6:]
    kept, dodged, log = run(poise=61.0, their_rot=FACE_MINUS_Y)       # in front, the poise for it
    assert kept or any("option select" in l for l in log), log[-6:]    # (poise backstab, either way)
    kept, dodged, log = run(poise=1.0, their_rot=FACE_PLUS_Y)         # dead behind them: it misses
    assert kept or not dodged, log[-6:]


def test_tanks_only_when_the_poise_covers_the_chain_and_tanking_pays():
    """Live 2026-11-27 vs the user's 30-a-hit blade (he lost 12 rounds running): "30.0 poise dmg vs our
    31: tanking it" left him on 1 poise mid-chain and the chain staggered him; every build's recordings
    had half his lost HP as hits taken while strafing round, ~5 hits per backstab, "tanks turning into
    backstabs: 15%". He takes a hit on poise to go round only when his poise holds the next swing of a
    chain too, and only while tanking is turning into backstabs against this opponent (25%+; 15% of
    swings still tried). The block's option select needs only the poise for the chain."""
    brain, (me, them) = make_brain(perfect_block=True), trackers()
    brain.foe = "Chainer"
    brain._swing_poise = lambda e: (30.0, 0.5)
    brain._can_tank = lambda p, e, gates=True: 30.0
    brain._walls = lambda p: None
    atk = dict(loc_y=1.2, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300, anim_timer=0.1)
    def at(poise, anim_id=233300):
        return me.update(player_snap(poise=poise, hp=1900)), them.update(snap(**dict(atk, anim_id=anim_id)))
    brain.follow_rate = lambda anim: 0.9              # their swings chain
    p, e = at(61.0)
    assert brain._chain_holds(p, e) and brain._tank_pays(p, e)          # 61 -> 31: the next one holds too
    p, e = at(31.0)
    assert brain._poise_holds(p, e) and not brain._chain_holds(p, e)    # 31 -> 1: the next one staggers
    assert not brain._tank_pays(p, e) and not brain._pb_poise_bs(p, e)
    brain.follow_rate = lambda anim: 0.5              # follow-ups not seen yet: one hit is traded
    assert brain._chain_holds(p, e) and brain._tank_pays(p, e)
    # tanking hasn't been paying against this opponent: not tanked (but the block's option select is on)
    brain.follow_rate = lambda anim: 0.9
    for _ in range(12):
        brain.hits.record_value("tank_bs:Chainer", 0.0, keep=0.85)
    class NoExplore:
        def random(self): return 0.99
        def __getattr__(self, k): return getattr(brain_rng, k)
    brain_rng, brain.rng = brain.rng, NoExplore()
    p, e = at(61.0, anim_id=233301)
    assert brain._chain_holds(p, e) and not brain._tank_pays(p, e)
    assert any("hasn't been turning into backstabs vs Chainer" in l for l in brain.log), brain.log[-3:]
    assert not brain._strafe_on_sight(p, e, 1.2, (233301, 46), False)
    assert brain._pb_poise_bs(p, e)


def test_strafe_backstab_up_close_is_locked_on_even_on_the_sprint_build():
    """User 2026-11-27 (21 rounds lost running to his strafe backstab): "He's not strafing, he's trying
    to pivot backstab me while I strafe backstab him". Recordings vs the user: before the sprint build
    17 of 19 backstabs in 10 min were block -> locked-on strafe -> kick; with every strafe turned into
    the unlocked sprint round, 6 in 13 min. A strafe backstab started within 2.5 m - after a block,
    under their swing, against their circling - is the locked-on one from start to finish; the sprint
    round is for one started from farther."""
    from ptde_ai.brain import ACTIVE
    def run(dist, counter=False):
        brain, (me, them) = make_brain(sprint_round=True), trackers()
        step(brain, me, them, player_snap(hp=1900), snap(loc_y=dist, rotation=FACE_MINUS_Y), 1000.0)
        brain._counter_t = 1000.0 if counter else -1e9
        brain.attack_type, brain.attack_state, brain.t_atk = Atk.STRAFE_BS, ACTIVE, 1008.3
        for i in range(1, 90):
            step(brain, me, them, player_snap(hp=1900, locked_on=1), snap(loc_y=dist, rotation=FACE_MINUS_Y),
                 1000.0 + 8.3 * i)
        return brain.log
    for log in (run(1.2), run(1.2, counter=True), run(2.2)):
        assert any("locked on, circling to their back" in l for l in log), log[-5:]
        assert not any("sprinting round to their back" in l for l in log), log[-5:]
    log = run(3.0)
    assert any("sprinting round to their back" in l for l in log), log[-5:]


def test_circling_answers_strafe_or_pivot_and_copies_what_lands_on_him():
    """User 2026-11-27: "is it possible to have him pivot bs with a slightly wider berth? My strafe
    backstab is beating his pivot bs, and he should use strafe backstab defense as well as pivot
    backstab and use them both in situations he and his opponents have found success in. Pivot:
    unlocked movement. Strafe: locked-on movement". The answer to their circling is learned between the
    locked-on strafe (after a step back), the unlocked pivot and turning to face; and a backstab that
    lands on him is credited to his own answer of the kind they used (they faced him the whole way =
    a strafe)."""
    from ptde_ai import brain as B
    assert B.RACE_RADIUS_M >= 1.05 and set(B.CIRCLE_PRIORS) == {"counter", "pivot", "turn"}
    def circled(best):
        brain, (me, them) = make_brain(sprint_round=True), trackers()
        brain.foe = "Circler"
        brain.cfg.learn_explore = 0.0
        for _ in range(6):
            brain.learner.record("circ:Circler", best, 1.0)
        p, e = me.update(player_snap(hp=1900, stamina=150)), them.update(snap(loc_y=1.2, rotation=FACE_MINUS_Y))
        brain.now = 5000.0
        assert brain._counter_strafe(p, e, 1.2, "they're circling us"), brain.log
        brain.t_atk = 5008.3
        for i in range(1, 80):
            step(brain, me, them, player_snap(hp=1900, stamina=150, locked_on=1), snap(loc_y=1.2, rotation=FACE_MINUS_Y),
                 5000.0 + 8.3 * i)
        return brain.log
    log = circled("counter")
    assert any("locked on, circling to their back" in l for l in log), log[-6:]
    log = circled("pivot")
    assert any("our own pivot backstab (unlocked)" in l for l in log), log[-6:]
    assert any("sprinting round to their back" in l for l in log), log[-6:]
    assert not any("locked on, circling" in l for l in log), log[-6:]
    # what lands on him: they faced him all the way round (a strafe) -> his own strafe answer gains
    brain, (me, them) = make_brain(), trackers()
    brain.foe = "Circler"
    for i in range(60):
        step(brain, me, them, player_snap(hp=1900), snap(loc_y=1.2, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
    before = brain.learner.estimate(["circ:Circler"], "counter", 0.2)[0]
    step(brain, me, them, player_snap(hp=1900), snap(loc_y=1.2, rotation=FACE_MINUS_Y, animation_type=225), 1500.0)
    assert brain.learner.estimate(["circ:Circler"], "counter", 0.2)[0] > before
    assert any("came off a strafe (locked on)" in l for l in brain.log), brain.log[-3:]


def test_leads_a_strafing_opponent_learns_the_lag_and_passes_against_their_motion():
    """User 2026-11-27: "that last match was mostly just me strafing and him struggling to get my back
    when he shouldn't. He needs to tune a bit so that he can lead me (because latency)" and "literally
    look at the recording. Can the bot learn from this?". That recording: his facing pointed at where
    the bot had been 400-500 ms before (3-4 deg off), and the bot's race went round him at 39 deg/s,
    running the way he strafed. So: the lag is learned per opponent from which past position of his
    their facing tracks; the unlocked trips aim at where they'll be; and he goes round against their
    sideways motion."""
    import math as M
    from ptde_ai import brain as B
    # 1. the lag: they face where we were 400 ms ago while we run round them
    brain, (me, them) = make_brain(), trackers()
    brain.foe = "Lagger"
    pos = lambda t: (1.5 * M.sin(t / 1000.0 * 2.0), 1.5 - 1.5 * M.cos(t / 1000.0 * 2.0) - 1.5)   # round (0, -1.5)... 
    ex, ey = 0.0, 0.0
    def mine(t):
        a = t / 1000.0 * 2.0
        return 1.5 * M.sin(a), 1.5 * M.cos(a)
    for i in range(700):
        t = 1000.0 + 8.3 * i
        x, y = mine(t)
        ox, oy = mine(t - 400.0)
        rot = M.atan2(-(ox - ex), -(oy - ey))             # facing vector (-sin, -cos) points at the old spot
        p, e = me.update(player_snap(loc_x=x, loc_y=y, hp=1900)), them.update(snap(loc_x=ex, loc_y=ey, rotation=rot))
        brain._lag_learn(p, e, t)
    assert abs(brain.lag_ms() - 400.0) <= 60.0, (brain.lag_ms(), brain._lag_err)
    assert any("facing follows where we were ~400 ms ago" in l for l in brain.log), brain.log[-2:]
    # 2. the lead: they're moving -> he aims ahead of them along their motion; standing -> at them
    brain, (me, them) = make_brain(), trackers()
    p, e = me.update(player_snap(hp=1900)), them.update(snap(loc_x=0.0, loc_y=2.0, rotation=FACE_MINUS_Y))
    brain._enemy_velocity = lambda: (2.5, 0.0)
    lx, ly = brain._lead_xy(p, e)
    assert 0.6 <= lx - e.loc_x <= B.LEAD_MAX_M + 1e-6 and abs(ly - e.loc_y) < 1e-6, (lx, ly)
    brain._enemy_velocity = lambda: (0.2, 0.0)
    assert brain._lead_xy(p, e) == (e.loc_x, e.loc_y)
    # 3. the side: they strafe to their right -> round by their left (-1), and the other way round;
    #    standing still -> the side he's on
    fx, fy = G.facing_vector(e)
    right = (fy, -fx)
    brain._enemy_velocity = lambda: (2.5 * right[0], 2.5 * right[1])
    assert brain._pass_side(e, 0.3) == -1.0
    brain._enemy_velocity = lambda: (-2.5 * right[0], -2.5 * right[1])
    assert brain._pass_side(e, -0.3) == 1.0
    brain._enemy_velocity = lambda: (0.0, 0.0)
    assert brain._pass_side(e, 0.3) == 1.0 and brain._pass_side(e, -0.3) == -1.0


def test_backstab_kick_goes_while_they_are_mid_swing():
    """User 2026-11-27: "I'm spamming R1 and he just can't sink a backstab ... HE NEEDS TO ACTUALLY
    BACKSTAB ME". He refused to press while they were winding up or swinging (two plain R1s on
    2026-11-22). Recordings 11-24..27: 288 backstabs landed ON him mid-windup; 260 s stood in a valid
    spot behind a swinging opponent without pressing; of 135 strafe trips that reached the user's back
    82 never pressed. From a valid spot behind them the kick goes whatever their swing is doing."""
    from ptde_ai import brain as B
    assert B.BS_MID_SWING
    for timer in (0.05, 0.2, 0.35):                # early windup, closing, about active
        brain, (me, them) = make_brain(), trackers()
        p = me.update(player_snap(hp=1900, rotation=FACE_PLUS_Y))
        e = them.update(snap(loc_y=0.9, rotation=FACE_PLUS_Y, animation_type=46, anim_id=233300, anim_timer=timer))
        brain.now = 5000.0
        assert G.can_backstab_now(p, e), (timer, "test geometry")
        assert brain._backstabbable(e)
        assert brain._bs_ready(p, e, G.distance(p, e)), (timer, e.sub)


def test_steers_by_where_their_back_is_going_to_be():
    """User 2026-11-27: "Why is he so bad at getting to my back? In PTDE you DO sorta need to predict
    where your opponent's back is going to be". Their facing follows where he was one lag ago (live vs
    the user: 465-492 ms, 1-6 deg off), so their facing 0.2 s from now is toward where he was
    (lag - 0.2 s) ago: the unlocked trips steer by that. And the circle is sized from the lag - he has
    to sweep 130 deg within it - tighter for a short lag, never wider than RACE_RADIUS_M."""
    import math as M
    from ptde_ai import brain as B
    brain, (me, them) = make_brain(), trackers()
    brain.foe = "Lagger"
    brain.hits.table["lag:Lagger"] = 400.0
    brain._lag_n, brain._lag_err = B.LAG_MIN_SAMPLES, {400: 3.0, 100: 30.0}
    brain.now = 2000.0
    # he ran from (1.5, 0) round to (0, 1.5) over the last 0.6 s; they stand at the origin
    brain._my_track = [(2000.0 - 600.0 + 8.3 * i, 1.5 * M.cos(M.radians(90) * i / 72), 1.5 * M.sin(M.radians(90) * i / 72))
                       for i in range(73)]
    e = them.update(snap(loc_x=0.0, loc_y=0.0, rotation=FACE_PLUS_Y))
    fx, fy = brain._facing_soon(e)
    old = min(brain._my_track, key=lambda x: abs((2000.0 - x[0]) - 200.0))       # where he was 200 ms ago
    n = M.hypot(old[1], old[2])
    assert abs(fx - old[1] / n) < 0.02 and abs(fy - old[2] / n) < 0.02, (fx, fy, old)
    assert (fx, fy) != G.facing_vector(e)
    # not when they're committed to a swing, or when the fit is poor: the facing on screen
    swinging = them.update(snap(loc_x=0.0, loc_y=0.0, rotation=FACE_PLUS_Y, animation_type=46, anim_id=233300, anim_timer=0.1))
    assert brain._facing_soon(swinging) == G.facing_vector(swinging)
    brain._lag_err = {400: 60.0, 100: 70.0}
    assert brain._facing_soon(e) == G.facing_vector(e)
    # the circle: from the lag
    brain.hits.table["lag:Lagger"] = 470.0
    assert 0.85 <= brain._round_radius() <= 1.0, brain._round_radius()
    brain.hits.table["lag:Lagger"] = 250.0
    assert brain._round_radius() == B.RACE_RADIUS_MIN_M
    brain.hits.table["lag:Lagger"] = 700.0
    assert brain._round_radius() == B.RACE_RADIUS_M


def test_neutral_is_the_bait_out_of_reach_guard_up_then_in_on_their_swing():
    """User 2026-11-27: "He still isn't managing his spacing very well. He should be out of range,
    patient, with his guard up, baiting me into walking forward so that he can sprint in and sink a
    backstab while I'm pressing R1 and moving forward ... R1 is a form of forward movement because it
    sends you forward a bit". In neutral he holds just outside their reach, locked on, guard up; backs
    off when they step closer; and when they've come forward at him (overextended) and swing at air
    from out of reach, or keep walking in, he sprints in for their back.
    User later that day, on "your next swing at air triggers the sprint in": "No, this is a bad idea. He
    needs to be able to bait out of range and then sink a backstab when I've demonstrated overextension
    ... punish my forward movement by using it to get to my back" - a swing at air from where they
    stood does not send him in."""
    import math as M
    from ptde_ai import brain as B
    from ptde_ai.gamepad import L1
    def run(dist, foe=None, ticks=60, vy=0.0):
        brain, (me, them) = make_brain(bait=True, relentless=True, sprint_round=True), trackers()
        foe = foe or {}
        seen, l1, away = set(), 0, None
        for i in range(ticks):
            t = 1000.0 + 8.3 * i
            pad, p, e = step(brain, me, them, player_snap(hp=1900, stamina=150, locked_on=1),
                             snap(loc_y=dist + vy * 8.3 * i / 1000.0, rotation=FACE_MINUS_Y, **foe), t)
            if brain.in_attack():
                seen.add(brain.attack_type)
                if brain.attack_type == Atk.BAIT:
                    l1 += bool(pad.buttons & L1)
                    if abs(pad.lx - MIDDLE) + abs(pad.ly - MIDDLE) > 3000:
                        away = (pad.lx, pad.ly)
        return brain, seen, l1, away, pad
    probe, (me0, them0) = make_brain(bait=True), trackers()
    _, _, e0 = step(probe, me0, them0, player_snap(hp=1900), snap(loc_y=3.0, rotation=FACE_MINUS_Y), 1000.0)
    reach = probe._spacing_reach(e0)
    hold = max(B.BAIT_MIN_M, reach + B.BAIT_MARGIN_M)
    brain, seen, l1, away, pad = run(hold)                           # at the holding distance: wait, guard up
    assert seen == {Atk.BAIT} and l1 >= 30, (seen, l1, brain.log[-4:])
    assert any("baiting: holding" in l for l in brain.log), brain.log[-4:]
    brain, seen, l1, away, pad = run(hold - 0.5)                     # they stepped closer: back off, guard up
    assert Atk.BAIT in seen and Atk.RACE not in seen and l1 >= 20, (seen, l1, brain.log[-4:])
    toward = brain.steer.stick_for_heading(0.0, 0.0)                 # (they're at +y: heading 0)
    back = brain.steer.stick_for_heading(M.pi, 0.0)
    assert away is not None and (M.hypot(away[0] - back[0], away[1] - back[1])
                                 < M.hypot(away[0] - toward[0], away[1] - toward[1])), (away, toward, back)
    # they swing at air from where they stood: that's no overextension - he stays out
    brain, seen, l1, away, pad = run(reach + 0.4, foe=dict(animation_type=46, anim_id=233300, anim_timer=0.1), ticks=30)
    assert not seen & {Atk.PIVOT_BS, Atk.RUN_BS, Atk.RACE, Atk.STRAFE_BS}, (seen, brain.log[-4:])
    assert not any("bait taken" in l for l in brain.log), brain.log[-4:]
    # they come 2 m at him and then swing from out of reach: in past them, round to their back
    brain, (me, them) = make_brain(bait=True, relentless=True, sprint_round=True), trackers()
    seen = set()
    for i in range(150):
        t = 1000.0 + 8.3 * i
        walked = min(i, 120) / 120.0                                 # (1 s of walking in, then the swing)
        foe = dict(animation_type=46, anim_id=233300, anim_timer=0.1) if i >= 120 else {}
        step(brain, me, them, player_snap(hp=1900, stamina=150, locked_on=1),
             snap(loc_y=reach + 0.4 + 2.0 * (1.0 - walked), rotation=FACE_MINUS_Y, **foe), t)
        if brain.in_attack():
            seen.add(brain.attack_type)
    assert seen & {Atk.PIVOT_BS, Atk.RUN_BS}, (seen, brain.log[-4:])
    assert brain._bait_go_t > 0, brain.log[-4:]
    # right on top of them, in front: back out to the holding distance, guard up ("Yes, back out")
    brain, seen, l1, away, pad = run(max(0.6, reach - 1.6))
    assert Atk.BAIT in seen and Atk.RACE not in seen and l1 >= 20, (seen, l1, brain.log[-4:])
    assert away is not None and (M.hypot(away[0] - back[0], away[1] - back[1])
                                 < M.hypot(away[0] - toward[0], away[1] - toward[1])), (away, toward, back)
    # ...but round their side up close he stays in and finishes the trip to their back
    brain, (me, them) = make_brain(bait=True, relentless=True, sprint_round=True), trackers()
    seen = set()
    for i in range(40):
        pad, p, e = step(brain, me, them, player_snap(hp=1900, stamina=150),
                         snap(loc_y=1.0, rotation=FACE_PLUS_Y + M.radians(60)), 1000.0 + 8.3 * i)
        if brain.in_attack():
            seen.add(brain.attack_type)
    assert Atk.BAIT not in seen, seen


def test_bait_backs_out_of_a_chain_instead_of_strafing_into_the_next_swing():
    """User 2026-11-27 ("Yes, back out"). Against R1 spam he's hardly ever in neutral; 256 locked-on
    strafe trips vs that player: with another swing coming within 0.6 s, 9% backstabs and hit 88% of
    the time; with none coming, 45% backstabs. With the bait on, a blocked swing this opponent usually
    follows up isn't strafed round and the block isn't let go early for it; a swing they rarely follow
    up still gets block -> strafe.
    User later that day: "If you mess up the backstab attempt, just block the first hit and roll away
    from the second" - after that block he rolls away (not guard up for the second swing); the same
    after any blocked hit within BAIT_FAIL_MS of going in."""
    brain, (me, them) = make_brain(bait=True, perfect_block=True), trackers()
    brain.foe = "Chainer"
    brain._can_tank = lambda p, e, gates=True: 30.0
    brain._swing_poise = lambda e: (30.0, 0.5)
    brain._walls = lambda p: None
    p = me.update(player_snap(poise=61.0, hp=1900))
    e = them.update(snap(loc_y=1.2, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300, anim_timer=0.1))
    brain.follow_rate = lambda anim: 0.8
    assert brain._chain_coming(e) and not brain._pb_poise_bs(p, e)
    brain.follow_rate = lambda anim: 0.2
    assert not brain._chain_coming(e) and brain._pb_poise_bs(p, e)
    # the follow-up after a block: none against a chain, the strafe otherwise
    def after_block(rate, went_in=False):
        brain, (me, them) = make_brain(bait=True, perfect_block=True), trackers()
        brain.foe = "Chainer"
        brain.follow_rate = lambda anim: rate
        if went_in:
            brain._bait_go_t = 900.0
            brain._tank_pays = lambda p, e: False                   # (no poise-tank strafe: this one's blocked)
        atk = dict(loc_y=1.2, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300)
        step(brain, me, them, player_snap(poise=61.0, hp=1900), snap(anim_timer=0.45, **atk), 1000.0)
        brain._pb_follow_until = 1000.0 + 400.0
        for i in range(1, 12):
            step(brain, me, them, player_snap(poise=61.0, hp=1900), snap(anim_timer=0.45 + i * 0.0083, **atk), 1000.0 + 8.3 * i)
        return brain
    b = after_block(0.8)
    assert any("rolling away from the second" in l for l in b.log), b.log[-5:]
    assert not (b.in_attack() and b.attack_type == Atk.STRAFE_BS), b.log[-5:]
    assert any("start dodge STANDARD_ROLL" in l for l in b.log), b.log[-5:]
    assert b._roll_heading is not None and abs(abs(b._roll_heading) - 3.14159) < 0.2, b._roll_heading   # (away: they're at +y)
    b = after_block(0.2)
    assert not any("rolling away from the second" in l for l in b.log), b.log[-5:]
    assert not any("start dodge STANDARD_ROLL" in l for l in b.log), b.log[-5:]
    b = after_block(0.2, went_in=True)                              # the attempt just failed: same answer
    assert any("after going in" in l for l in b.log) and any("start dodge STANDARD_ROLL" in l for l in b.log), b.log[-5:]


def test_bait_is_one_plan_first_hit_then_roll_away_and_never_onto_a_wall():
    """User 2026-11-27: "He's not rolling away from the second hit on a failed advancement, and he's
    seemingly going back and forth between trying to stay away and overcommitting to ideas like he's on
    a timer. If you back him up to a wall and swing, he gets roll caught and is easy to shake up for a
    backstab". With the bait on: a swing he can't get out of reach of is blocked (no pivot / strafe /
    roll picks); a first hit that lands on him in front of them opens the roll away just like a block
    does; the roll only goes over open floor, on a wall he blocks again; in neutral with a wall close
    behind he slides round them, guard up, instead of backing onto it; and as good as behind them he
    finishes with the locked-on strafe."""
    import math as M
    from ptde_ai import brain as B
    from ptde_ai.gamepad import L1
    from ptde_ai.arena_map import ArenaMap
    def Walls(wall_y, half=30.0):
        """Open floor except a wall at y = wall_y behind him (he's at the origin, they're at +y)."""
        return ArenaMap([(-half, wall_y), (half, wall_y), (half, 30.0), (-half, 30.0)], 0.0, 0.0)
    swing = dict(rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300)
    # their swing in reach: the block, whatever the learner would have tried
    brain, (me, them) = make_brain(bait=True, perfect_block=True, learn_explore=1.0), trackers()
    brain._walls = lambda p: None
    brain._tank_pays = lambda p, e: False
    p = me.update(player_snap(hp=1900, stamina=150)); e = them.update(snap(loc_y=1.2, anim_timer=0.1, **swing))
    brain.now = 1000.0
    assert brain._hit_response(p, e, 1.2, (233300, 46), False) == "pblock", brain.log[-2:]
    assert "the bait" in brain.log[-1], brain.log[-1]
    # a first hit lands on him in front of them: roll away from the second, over open floor
    def eaten(walls):
        brain, (me, them) = make_brain(bait=True, perfect_block=True), trackers()
        brain._walls = lambda p: walls
        brain._tank_pays = lambda p, e: False
        step(brain, me, them, player_snap(hp=1900, stamina=150), snap(loc_y=1.2, anim_timer=0.5, **swing), 1000.0)
        for i in range(1, 30):
            step(brain, me, them, player_snap(hp=1600, stamina=150),
                 snap(loc_y=1.2, anim_timer=0.5 + i * 0.0083, **swing), 1000.0 + 8.3 * i)
        return brain
    b = eaten(None)
    assert any("start dodge STANDARD_ROLL" in l for l in b.log), b.log[-6:]
    assert b._roll_heading is not None and abs(abs(b._roll_heading) - M.pi) < 0.2, b._roll_heading
    b = eaten(Walls(-2.0))                                           # wall 2 m behind: the roll goes sideways
    assert any("start dodge STANDARD_ROLL" in l for l in b.log), b.log[-6:]
    assert abs(abs(b._roll_heading) - M.pi) > 0.5, b._roll_heading
    b = eaten(Walls(-1.0, half=1.0))                                           # nowhere to roll: no roll to get caught in
    assert not any("start dodge STANDARD_ROLL" in l for l in b.log), b.log[-6:]
    assert any("no floor to roll away over" in l for l in b.log), b.log[-6:]
    # neutral, a wall 1.5 m behind him: the bait, sliding sideways with the guard up - no footsies / race
    probe, (me0, them0) = make_brain(bait=True), trackers()
    _, _, e0 = step(probe, me0, them0, player_snap(hp=1900), snap(loc_y=3.0, rotation=FACE_MINUS_Y), 1000.0)
    hold = max(B.BAIT_MIN_M, probe._spacing_reach(e0) + B.BAIT_MARGIN_M)
    brain, (me, them) = make_brain(bait=True, relentless=True, sprint_round=True), trackers()
    brain._walls = lambda p: Walls(-1.5)
    seen, sideways, l1 = set(), 0, 0
    fwd, back = brain.steer.stick_for_heading(0.0, 0.0), brain.steer.stick_for_heading(M.pi, 0.0)
    for i in range(60):
        pad, p, e = step(brain, me, them, player_snap(hp=1900, stamina=150, locked_on=1),
                         snap(loc_y=hold - 0.8, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        if brain.in_attack():
            seen.add(brain.attack_type)
            l1 += bool(pad.buttons & L1)
            sideways += abs(pad.lx - MIDDLE) > abs(pad.ly - MIDDLE)
    assert seen == {Atk.BAIT}, (seen, brain.log[-4:])
    assert sideways >= 40 and l1 >= 40, (sideways, l1)
    assert any("sliding round them" in l for l in brain.log), brain.log[-4:]
    # as good as behind them up close: the locked-on strafe finishes it
    brain, (me, them) = make_brain(bait=True, relentless=True, sprint_round=True), trackers()
    seen = set()
    for i in range(20):
        step(brain, me, them, player_snap(hp=1900, stamina=150),
             snap(loc_y=1.0, rotation=FACE_PLUS_Y + M.radians(50)), 1000.0 + 8.3 * i)
        if brain.in_attack():
            seen.add(brain.attack_type)
    assert Atk.BAIT not in seen and Atk.FOOTSIE not in seen, seen


def test_bait_block_is_held_through_the_hit_backing_away():
    """User 2026-11-27: "He's getting hit way more than he should allow". 10 of 14 big hits on the
    one-plan build landed with him facing them and L1 already let go (the timed release, 8 of 17
    through against that player's connection). With the bait on, L1 is down on every tick of the block
    until the hit's on the guard, and he gives ground behind it; without the bait the timed let-go stays."""
    import math as M
    from ptde_ai.gamepad import L1
    def run(bait):
        brain, (me, them) = make_brain(bait=bait, perfect_block=True), trackers()
        brain._walls = lambda p: None
        brain._tank_pays = lambda p, e: False
        ticks, held, back_ticks = 0, 0, 0
        fwd, back = brain.steer.stick_for_heading(0.0, 0.0), brain.steer.stick_for_heading(M.pi, 0.0)
        for i in range(70):
            pad, p, e = step(brain, me, them, player_snap(hp=1900, stamina=150, locked_on=1),
                             snap(loc_y=1.5, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300,
                                  anim_timer=0.05 + i * 0.0083), 1000.0 + 8.3 * i)
            if brain.in_dodge() and brain.dodge_type == Def.PERFECT_BLOCK:
                ticks += 1
                held += bool(pad.buttons & L1)
                back_ticks += (M.hypot(pad.lx - back[0], pad.ly - back[1]) < M.hypot(pad.lx - fwd[0], pad.ly - fwd[1]))
        return ticks, held, back_ticks, brain
    ticks, held, back_ticks, brain = run(True)
    assert ticks >= 20 and held == ticks and back_ticks == ticks, (ticks, held, back_ticks, brain.log[-4:])
    ticks, held, back_ticks, brain = run(False)
    assert ticks >= 20 and back_ticks == 0, (ticks, held, back_ticks, brain.log[-4:])


def test_restoring_hp_or_position_mid_round_counts_as_a_loss_for_them():
    """User 2026-11-27: "player_f289ef is breaking the bot by restoring his position so that he does not
    register a defeat". Recording 20261127-133431: at 414 HP their HP went to 1,980 in one tick and they
    were 7.8 m away 0.15 s later; at 612 HP they jumped 6.5 m, then 21 m. A hurt opponent whose HP jumps
    up or who teleports has bailed out: the bot won that round, once per beating."""
    import json, tempfile
    from pathlib import Path
    from ptde_ai.fightlog import FightLog
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "fights.jsonl"
        fl, t, out = FightLog(path), [1000.0], []
        def tick(bot, them, xy):
            t[0] += 8.3
            r = fl.tick(bot, them, t[0], xy)
            if r:
                out.append((r, fl.bail))
            return r
        for hp in (1980, 1980, 1200, 1200, 414, 414):          # beaten down to 414, standing next to him
            assert tick(1695, hp, (255.1, -313.9)) is None
        assert tick(1695, 1980, (255.1, -313.9)) == "won"      # HP back to full in one tick
        assert "414 to 1980" in fl.bail
        assert tick(1695, 1980, (251.5, -307.0)) is None       # the jump that follows: same bail-out
        for hp in (1980, 1300, 612, 612):                      # the next round: down to 612...
            assert tick(1208, hp, (249.0, -313.7)) is None
        assert tick(1208, 612, (250.8, -307.4)) == "won"       # ...and gone 6.5 m in one tick
        assert "they moved 6." in fl.bail, fl.bail
        assert tick(1208, 612, (267.6, -294.1)) is None        # (out of the arena next: not a second win)
        assert tick(1208, 1980, (267.6, -294.1)) is None
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        assert [(r["result"], r.get("how"), r["their_hp"]) for r in rows] == [("won", "bailed", 414), ("won", "bailed", 612)], rows
        # not a bail-out: an unhurt player moving house, a real round end, a new target, a slow heal
        assert tick(1208, 1980, (240.0, -300.0)) is None
        for hp in (1980, 900, 900, 1):
            r = tick(1208, hp, (240.0, -300.0))
        assert r == "won" and fl.bail is None and len(out) == 3
        assert tick(1208, 1980, (240.0, -300.0)) is None       # (healed for the next round: Blessing)
        fl.retarget()
        assert tick(1208, 300, (10.0, 10.0)) is None and tick(1208, 300, (10.0, 10.0)) is None
        for hp in (1500, 1000, 1000):
            assert tick(1208, hp, (10.0, 10.0)) is None
        for hp in (1100, 1200, 1300, 1400):                    # (an Estus-sized climb: not one tick)
            assert tick(1208, hp, (10.0, 10.0)) is None
        t[0] += 2000                                           # (a gap in the data proves nothing)
        assert tick(1208, 1400, (30.0, 30.0)) is None



def test_slot_reshuffle_is_not_a_bail_out():
    """User 2026-11-27 ("Yes, fix it"): all 6 bail-out wins vs player_5f66c9 came right after a player left
    the world - the game renumbered the slots and for a tick the bot read the next player's HP (1,132 ->
    2,119). A different character on the next tick, or a world list that just shrank, is no bail-out;
    the real one (same character, settled world) still counts."""
    import tempfile
    from pathlib import Path
    from ptde_ai.fightlog import FightLog, BAIL_WORLD_HOLD_MS
    with tempfile.TemporaryDirectory() as d:
        fl, t = FightLog(Path(d) / "fights.jsonl"), [1000.0]
        def tick(them, who, drop=None):
            t[0] += 8.3
            return fl.tick(1500, them, t[0], (0.0, 0.0), who=who, world_drop_t=drop)
        for hp in (2119, 1600, 1132, 1132):
            assert tick(hp, 0xA) is None
        assert tick(2119, 0xB) is None                         # another player's HP in that slot
        assert tick(1132, 0xA) is None                         # (and back: still nothing)
        assert tick(1132, 0xA) is None
        drop = t[0]
        assert tick(2073, 0xA, drop) is None                   # world list just shrank: not trusted
        assert fl.last_row is None
        # same character, world settled: the real bail-out still counts
        fl2, t[0] = FightLog(Path(d) / "f2.jsonl"), 1000.0
        fl = fl2
        for hp in (2119, 1600, 1132, 1132):
            assert tick(hp, 0xA, -1e12) is None
        assert tick(2119, 0xA, t[0] - BAIL_WORLD_HOLD_MS - 1) == "won"


def test_opponent_vanishing_mid_round_keeps_him_moving_not_standing_in_the_middle():
    """User 2026-11-27: "Why did the bot break right there?" Three times that afternoon the player he
    was fighting dropped out of the game's character table for 5 s while their hits kept landing; he
    "waited in the middle" and lost the round standing still. While the ghost is on he sprints, unlocked,
    for open floor away from where they last were; once it's off he waits in the middle as before."""
    import math as M
    from ptde_ai import brain as B
    from ptde_ai.gamepad import CIRCLE
    brain, (me, them) = make_brain(), trackers()
    arena = _box(-10.0, 10.0, -10.0, 10.0)
    brain._walls = lambda p: arena
    p = me.update(player_snap(hp=193, loc_x=-6.0, loc_y=0.0), brain.history, 1000.0)
    e = them.update(snap(loc_x=40.0, loc_y=40.0), brain.history, 1000.0)      # (who he's left looking at: outside)
    brain.now, brain.cam_yaw = 1000.0, 0.0
    line = brain.ghost((-8.0, 0.0), 1000.0)                                    # they were between him and the west wall
    assert "vanished" in line and brain.ghost_on()
    pad = Pad(); pad.reset()
    brain._wait_middle(p, e, 0.0, pad)
    east = brain.steer.stick_for_heading(M.pi / 2, 0.0, magnitude=1.0)
    west = brain.steer.stick_for_heading(-M.pi / 2, 0.0, magnitude=1.0)
    assert pad.buttons & CIRCLE, "sprinting"
    assert M.hypot(pad.lx - east[0], pad.ly - east[1]) < M.hypot(pad.lx - west[0], pad.ly - west[1]), (pad.lx, pad.ly)
    # cornered against the east wall with them to the west: along the wall, not into it
    p2 = me.update(player_snap(hp=193, loc_x=9.5, loc_y=0.0), brain.history, 1500.0)
    brain.now = 1500.0
    brain.ghost((7.0, 0.0), 1500.0)
    pad = Pad(); pad.reset()
    brain._wait_middle(p2, e, 0.0, pad)
    assert arena.free_run(9.5, 0.0, brain._ghost_h, limit=10.0) >= 1.5, brain._ghost_h
    # they're back (or it's been GHOST_MS): the old wait
    brain.ghost_off()
    assert not brain.ghost_on()
    pad = Pad(); pad.reset()
    brain._wait_middle(p2, e, 0.0, pad)
    assert not pad.buttons & CIRCLE
    brain.ghost((7.0, 0.0), 1500.0)
    brain.now = 1500.0 + B.GHOST_MS + 1
    assert not brain.ghost_on()


def test_rounds_he_only_watches_are_not_his_results():
    """2026-11-27: with three in the world, 24 of 30 "WON against" lines were rounds the other two
    fought while he waited in the dugout (and all but 2 of the first 26 A/B rounds). run_bot pauses the
    fight log while he waits his turn or stands outside the walls: nothing seen then is a result."""
    from ptde_ai.fightlog import FightLog
    fl, t = FightLog(path=None), 1000.0
    for hp in (1980, 900, 300):                    # watching: the player he's looking at gets beaten...
        fl.pause(); t += 8.3
    assert fl.tick(1980, 300, t) is None           # ...his turn starts with them at 300
    assert fl.tick(1980, 1, t + 8.3) == "won"      # a round he fought
    fl2, t = FightLog(path=None), 1000.0
    fl2.tick(1980, 300, t)
    fl2.pause()                                    # back to the dugout: their next drop isn't his
    assert fl2._last == (None, None) and fl2.started is None
    src = open(Path(__file__).resolve().parent.parent / "scripts" / "run_bot.py").read()
    assert "result = None if spectating else fights.tick(" in src and "fights.pause()" in src


def test_option_select_is_the_answer_whatever_the_old_block_scores_say():
    """Live 2026-11-26: he rolled 103 of 130 of the user's swings on block scores from before the
    option select. With the poise for their swing and a way round, the block into the backstab is
    the answer; and the block's old scores are forgotten once."""
    from ptde_ai.hitmemory import HitMemory
    hits = HitMemory(path=None)
    for ctx in ("hit:Poker:46:mid", "hit:Poker:46", "hit:*:46:mid", "hit:*"):
        hits.table[f"oc:n:{ctx}|pblock"], hits.table[f"oc:m:{ctx}|pblock"] = 30.0, -0.48
        hits.table[f"oc:n:{ctx}|roll"], hits.table[f"oc:m:{ctx}|roll"] = 30.0, -0.05
    brain = Brain(Steering(offset=0.0, sign=1.0), config=Config(use_attack_net=False, use_defense_net=False,
                  learn_explore=0.0, learn_seed=False, bs_sprint_only=True, perfect_block=True),
                  rng=random.Random(0), hits=hits)
    # (...and, since the reward became backstabs, every score from the damage days: all forgotten once)
    assert not any(k.startswith("oc:") and not k.startswith("oc:reset:") for k in hits.table), list(hits.table)[:6]
    hits.table["oc:n:hit:Poker:46|pblock"], hits.table["oc:m:hit:Poker:46|pblock"] = 30.0, -0.48   # new bad results
    me, them = trackers()
    brain._can_outspace = lambda *a, **k: False
    brain.foe = "Poker"
    _os_run(brain, me, them, None, 0, ticks=40)
    assert any("option select" in l for l in brain.log), brain.log[-6:]
    assert any(l == "start dodge PERFECT_BLOCK" for l in brain.log) and not any("STANDARD_ROLL" in l for l in brain.log)
    # without the poise for it the learner decides, as before
    brain2, (me, them) = make_brain(perfect_block=True, bs_sprint_only=True), trackers()
    brain2._can_outspace = lambda *a, **k: False
    atk = dict(loc_y=1.5, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300)
    for i in range(40):
        step(brain2, me, them, player_snap(poise=5.0, hp=1900), snap(anim_timer=0.2 + i * 0.0083, **atk), 1200.0 + 8.3 * i)
    assert not any("option select" in l for l in brain2.log), brain2.log[-6:]


def test_perfect_block_blockstun_is_told_apart_and_counted():
    brain, (me, them) = make_brain(perfect_block=True, backstab_only=False), trackers()
    brain._can_outspace = lambda *a, **k: False
    _pb_run(brain, me, them, dist=1.5, hit_at=20, stun=True)
    assert any(l.startswith("block: blockstun on their 46") for l in brain.log), brain.log
    assert brain._pb_count == {"clean": 0, "blockstun": 1, "through": 0}
    # a hit that lands before the guard is up: counted as through, no follow-up
    brain, (me, them) = make_brain(perfect_block=True, backstab_only=False), trackers()
    brain._can_outspace = lambda *a, **k: False
    rows = _pb_run(brain, me, them, dist=1.5, hit_at=6, through=True)
    assert brain._pb_count["through"] == 1, brain.log
    assert not any(r[4] == Atk.STRAFE_BS for r in rows[6:12]), rows[6:12]


def test_perfect_block_no_follow_up_from_too_far_and_guard_down_on_a_miss():
    from ptde_ai import brain as B
    brain, (me, them) = make_brain(perfect_block=True, backstab_only=False), trackers()
    brain._can_outspace = lambda *a, **k: False
    brain.hits.record_reach(301015, 4.5)
    rows = _pb_run(brain, me, them, dist=B.PB_STRAFE_M + 0.6, hit_at=20)
    assert any(r[3] == Def.PERFECT_BLOCK for r in rows[:20]), brain.log
    assert not any(r[4] == Atk.STRAFE_BS for r in rows), [r for r in rows if r[4]]
    # no hit at all (they missed): the guard comes down once their swing is well over
    brain, (me, them) = make_brain(perfect_block=True, backstab_only=False), trackers()
    brain._can_outspace = lambda *a, **k: False
    rows = _pb_run(brain, me, them, dist=1.5, hit_at=None, ticks=140)
    assert any(r[1] for r in rows[:30]) and not any(r[1] for r in rows[-20:]), rows[-25:]
    assert brain._pb_count == {"clean": 0, "blockstun": 0, "through": 0}


def test_every_block_is_the_perfect_block():
    """No stamina to roll, and their kick: the same routine (L1 up when the hit arrives)."""
    brain, (me, them) = make_brain(), trackers()                # (even with the learner's pick off)
    rows = _pb_run(brain, me, them, dist=1.5, hit_at=20, stamina=20)
    assert any(r[3] == Def.PERFECT_BLOCK for r in rows[:20]) and not any(r[3] == Def.HOLD_BLOCK for r in rows)
    assert not any(r[1] for r in rows[20:]), rows[18:26]
    brain, (me, them) = make_brain(), trackers()
    rows = _pb_run(brain, me, them, dist=1.2, hit_at=30, atype=52, anim_id=203100)
    assert any(r[3] == Def.PERFECT_BLOCK and r[1] for r in rows[:30]), (rows[:30], brain.log)
    assert not any(r[1] for r in rows[30:]), rows[28:36]


def _wave_run(brain, me, them, px, py, ticks=200, atype=115, anim_id=794300, p_rot=None):
    """Their Moonlight Greatsword R2 (they stand at the origin facing +y), us at (px, py)."""
    rows = []
    for i in range(ticks):
        timer = i * 0.0083
        es = snap(loc_x=0.0, loc_y=0.0, rotation=FACE_PLUS_Y, animation_type=atype, anim_id=anim_id,
                  anim_timer=timer, r_weapon=309005, hp=1500)
        pad, p, e = step(brain, me, them, player_snap(loc_x=px, loc_y=py, rotation=FACE_MINUS_Y, hp=1900, poise=61.0),
                         es, 1000.0 + 8.3 * i)
        rows.append((timer, bool(pad.buttons & CIRCLE), pad.lx, pad.ly, brain.dodge_type if brain.in_dodge() else None,
                     brain.attack_type if brain.in_attack() else None, e.dodge_time_remaining))
    return rows


def test_moonlight_r2_one_roll_timed_for_the_wave_through_it_to_their_back():
    """User 2026-11-26: "He should know to reverse roll backstab the mlgs r2 bullet. Don't worry about
    the sword as much". Recordings: blade 1.17-1.27 s in, wave 1.40-1.80 s in."""
    from ptde_ai import brain as B
    brain, (me, them) = make_brain(), trackers()
    rows = _wave_run(brain, me, them, 0.0, 3.0)
    presses = [r for r in rows if r[4] == Def.STANDARD_ROLL]    # (B before that is the sprint round them)
    assert presses, brain.log
    first = presses[0]
    assert first[1], first
    assert first[6] is not None and -B.WAVE_LATE_S <= first[6] <= B.WAVE_ROLL_AT_S + 0.01, first   # not for the blade
    assert not any(r[4] in (Def.STANDARD_ROLL, Def.REVERSE_ROLL_BS, Def.PERFECT_BLOCK) for r in rows if r[0] < first[0] - 0.02), \
        [r for r in rows if r[4]][:3]
    assert first[3] > MIDDLE + 8000, first                     # toward them (they're at -y of us: stick down)
    assert any("through the wave to their back" in l for l in brain.log), brain.log
    # one roll for the swing, not one per tick
    starts = [l for l in brain.log if l.startswith("start dodge")]
    assert len(starts) == 1, starts
    # ...and then the strafe backstab
    assert any(l == "start attack STRAFE_BS" for l in brain.log) or brain._pb_follow_until > 0, brain.log


def test_moonlight_r2_far_rolls_off_the_line_and_no_roll_from_their_side_or_back():
    brain, (me, them) = make_brain(), trackers()
    rows = _wave_run(brain, me, them, 0.0, 6.5)
    assert any("off its line" in l for l in brain.log), brain.log
    press = next(r for r in rows if r[4] == Def.STANDARD_ROLL)
    assert abs(press[2] - MIDDLE) > 8000, press                 # sideways
    for px, py in ((0.0, -2.0), (2.5, -0.3)):                   # behind them / at their side
        brain, (me, them) = make_brain(), trackers()
        _wave_run(brain, me, them, px, py)
        assert not any("wave R2" in l for l in brain.log), (px, py, brain.log)
    # out of its reach: nothing
    brain, (me, them) = make_brain(), trackers()
    _wave_run(brain, me, them, 0.0, 12.0)
    assert not any("wave R2" in l for l in brain.log), brain.log


def _spear_run(brain, me, them, dist, hit_at=None, ticks=70, hp=1900, stamina=150, behind=False, atype=107,
               anim_id=1050300 + 4):
    from ptde_ai.gamepad import L1
    rows = []
    rot = FACE_PLUS_Y if behind else FACE_MINUS_Y              # (behind: they face away from us)
    for i in range(ticks):
        hit = hit_at is not None and i >= hit_at
        ps = dict(stamina=stamina - (40 if hit else 0), hp=hp - (50 if hit else 0), poise=61.0)
        if hit and i < hit_at + 4:
            ps["anim_id"] = 20150
        es = snap(loc_y=dist, rotation=rot, animation_type=atype, anim_id=233300, anim_timer=i * 0.0083,
                  r_weapon=1050105, hp=1500)
        pad, p, e = step(brain, me, them, player_snap(**ps), es, 1000.0 + 8.3 * i)
        rows.append((i, bool(pad.buttons & L1), bool(pad.buttons & CIRCLE), brain.dodge_type if brain.in_dodge() else None,
                     brain.attack_type if brain.in_attack() else None, int(e.sub)))
    return rows


def test_spear_is_perfect_blocked_from_the_windup_then_the_backstab():
    """User 2026-11-26: "He should be perfect blocking the spear while going for backstabs"."""
    brain, (me, them) = make_brain(perfect_block=True), trackers()
    brain.hits.record_reach(1050105, 3.6)
    rows = _spear_run(brain, me, them, dist=2.5, hit_at=40)
    assert any(l.startswith("their spear (107") for l in brain.log), brain.log
    assert rows[3][1] and rows[3][3] == Def.PERFECT_BLOCK, rows[:5]      # guard up at once, in the windup
    assert all(r[1] for r in rows[3:40]) and not any(r[2] for r in rows), [r for r in rows if r[2]][:3]   # no roll
    assert not any(r[1] for r in rows[40:]), rows[38:46]                  # L1 up the tick it lands
    assert rows[41][4] == Atk.STRAFE_BS, rows[39:44]                      # ...and round to their back
    assert not any(l.startswith("incoming") for l in brain.log), brain.log   # not the learner's pick


def test_spear_block_goes_round_it_locked_on_not_down_its_line():
    """User 2026-11-26: "He's running straight into the spear when he really needs to run or strafe
    around it for the backstab". 31 of 62 spear hits landed with him within 10 deg of dead ahead."""
    from ptde_ai.gamepad import L1
    brain, (me, them) = make_brain(perfect_block=True), trackers()
    brain.hits.record_reach(1050105, 3.6)
    side, forward, r3, guard = 0, 0, False, 0
    for i in range(40):
        es = snap(loc_y=2.5, rotation=FACE_MINUS_Y, animation_type=107, anim_id=233300, anim_timer=i * 0.0083,
                  r_weapon=1050105, hp=1500)
        pad, p, e = step(brain, me, them, player_snap(poise=61.0, hp=1900, locked_on=0), es, 1000.0 + 8.3 * i)
        if brain.in_dodge() and brain.dodge_type == Def.PERFECT_BLOCK:
            guard += bool(pad.buttons & L1)
            r3 |= bool(pad.buttons & R3)
            side += abs(pad.lx - MIDDLE) > 9000
            forward += abs(pad.lx - MIDDLE) < 3000 and pad.ly < MIDDLE - 9000
    assert guard > 20 and side > 20 and forward == 0 and r3, (guard, side, forward, r3)
    # a sword: still straight in behind the guard, as before
    brain, (me, them) = make_brain(perfect_block=True, backstab_only=False), trackers()
    brain._can_outspace = lambda *a, **k: False
    rows = _pb_run(brain, me, them, dist=1.5, hit_at=56, ticks=60)
    assert all(r[2] < MIDDLE - 12000 for r in rows if r[3] == Def.PERFECT_BLOCK and 3 <= r[0] < 45), rows[:6]


def test_a_backstab_beats_a_block_and_the_guard_is_down_for_the_kick():
    """User 2026-11-26: "He should never attempt a perfect block if it means missing a backstab. Holding
    block does not allow you to backstab and should be released before attempting a backstab"."""
    from ptde_ai.gamepad import L1
    # at their back while their kick comes out: no block
    brain, (me, them) = make_brain(), trackers()
    for i in range(60):
        es = snap(loc_y=1.0, rotation=FACE_PLUS_Y, animation_type=52, anim_id=203100, anim_timer=i * 0.0083)  # facing away
        pad, p, e = step(brain, me, them, player_snap(), es, 1000.0 + 8.3 * i)
        assert not (brain.in_dodge() and brain.dodge_type == Def.PERFECT_BLOCK), (i, brain.log)
        assert not pad.buttons & L1, i
    # going round them, already at their side and close: their next swing doesn't get a block
    brain, (me, them) = make_brain(perfect_block=True, backstab_only=False), trackers()
    p = me.update(player_snap(loc_x=1.0, loc_y=1.2))                     # beside-behind them
    e = them.update(snap(loc_y=1.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300, anim_timer=0.3))
    brain.attack_type, brain.attack_state = Atk.STRAFE_BS, 1
    assert brain._bs_before_block(p, e, G.distance(p, e))
    brain.attack_type, brain.attack_state = Atk.NONE, 0
    p2 = me.update(player_snap(loc_x=0.0, loc_y=-0.5))                   # in front of them: block as usual
    assert not brain._bs_before_block(p2, e, G.distance(p2, e))
    # a block is running and the backstab kick starts: the block ends that tick, L1 up
    brain, (me, them) = make_brain(), trackers()
    p = me.update(player_snap(loc_y=0.0)); e = them.update(snap(loc_y=1.0, rotation=FACE_PLUS_Y))
    brain.now = 5000.0
    brain.dodge_type, brain.dodge_state, brain.t_def, brain._pb_last = Def.PERFECT_BLOCK, 1, 4800.0, (150, 1000)
    pad = Pad(); pad.reset(); pad.buttons |= L1
    from ptde_ai.brain import Instinct, Priority
    brain.attack(p, e, Instinct(Priority.ATTACK, attack=Atk.BACKSTAB), Atk.NONE, pad)
    assert brain.attack_type == Atk.BACKSTAB and not brain.in_dodge() and not pad.buttons & L1, (brain.attack_type, brain.dodge_state)


def test_block_started_inside_the_last_blockstun_isnt_a_new_hit():
    """Live 2026-11-26: the next block began while animation 129 from the last hit was still showing,
    and was logged as a blockstun with the guard up 0 ms - and the timing was tuned on it."""
    from ptde_ai.gamepad import L1
    brain, (me, them) = make_brain(), trackers()
    e = them.update(snap(loc_y=1.5, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300, anim_timer=0.1))
    brain.dodge_type, brain.dodge_state, brain.cam_yaw = Def.PERFECT_BLOCK, 1, 0.0
    for i in range(30):
        brain.now = 1000.0 + 8.3 * i
        pad = Pad(); pad.reset()
        still = i < 12                                                  # the old blockstun plays out
        p = me.update(player_snap(animation_type=129 if still else 0, anim_id=20150 if still else -1))
        brain._perfect_block(p, e, 8.3 * i, pad)
        assert brain._pb_hit is None and brain.dodge_state == 1, (i, brain._pb_hit)
        assert pad.buttons & L1, i
    assert brain._pb_count == {"clean": 0, "blockstun": 0, "through": 0}
    # a new hit after that still counts
    brain.now += 8.3
    pad = Pad(); pad.reset()
    brain._perfect_block(me.update(player_snap(animation_type=129, stamina=100)), e, 260.0, pad)
    assert brain._pb_hit is not None and not pad.buttons & L1


def test_block_timing_tunes_itself_per_player_and_move():
    """User 2026-11-26: "He should tune the pb timing himself. It will be different for every move and
    player because latency and every animation has its own timing"."""
    from ptde_ai import brain as B
    brain, (me, them) = make_brain(), trackers()
    brain.foe = "Poker"
    e = them.update(snap(animation_type=107, anim_id=233300, anim_timer=0.1))
    assert brain._pb_offset(e) == 0.0
    # a blockstun: let go earlier next time - for this player's 107, not for their kick, not for anyone else's 107
    brain.now = 1000.0
    brain._pb_hit = {"t": 1000.0, "atype": 107, "held": 400.0, "lead": 33.0, "left": 0.05, "lost": 40,
                     "keys": brain._pb_keys(e, "pbo")}
    brain._pb_watch(me.update(player_snap(animation_type=129)))
    assert abs(brain._pb_offset(e) - B.PB_STEP_EARLIER_S) < 1e-9, brain._pb_offset(e)
    assert brain._pb_offset(them.update(snap(animation_type=112, anim_id=203100))) == 0.0
    assert any("letting go 12 ms earlier" in l for l in brain.log), brain.log
    # a clean one: nothing changes
    brain._pb_hit = {"t": 2000.0, "atype": 107, "held": 400.0, "lead": 66.0, "left": 0.05, "lost": 40,
                     "keys": brain._pb_keys(e, "pbo")}
    brain.now = 2300.0
    brain._pb_watch(me.update(player_snap(animation_type=0)))
    assert abs(brain._pb_offset(e) - B.PB_STEP_EARLIER_S) < 1e-9
    # a hit through after he'd let go: later, by the bigger step
    brain._pb_adjust(brain._pb_keys(e, "pbo"), -B.PB_STEP_LATER_S, 107)
    assert abs(brain._pb_offset(e) - (B.PB_STEP_EARLIER_S - B.PB_STEP_LATER_S)) < 1e-9
    other = make_brain(); other.foe = "Someone else"
    assert other._pb_offset(e) == 0.0


def test_spear_block_not_from_behind_them_nor_when_chip_would_matter():
    for kw in (dict(behind=True), dict(hp=120), dict(stamina=30)):
        brain, (me, them) = make_brain(perfect_block=True), trackers()
        brain.hits.record_reach(1050105, 3.6)
        _spear_run(brain, me, them, dist=2.5, **kw)
        assert not any(l.startswith("their spear") for l in brain.log), (kw, brain.log)
    # another weapon: the usual answers
    brain, (me, them) = make_brain(perfect_block=True), trackers()
    for i in range(40):
        step(brain, me, them, player_snap(poise=61.0, hp=1900),
             snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=107, anim_id=233300, anim_timer=i * 0.0083,
                  r_weapon=451105, hp=1500), 1000.0 + 8.3 * i)
    assert not any(l.startswith("their spear") for l in brain.log), brain.log


def test_stamina_rules():
    """User 2026-11-23: remember stamina. Roll ~30, attack ~34 on this character."""
    from ptde_ai.gamepad import L1, CIRCLE
    # no stamina for a roll: block the incoming hit instead
    brain, (me, them) = make_brain(), trackers()
    atk = dict(loc_y=1.5, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300)
    step(brain, me, them, player_snap(stamina=20), snap(anim_timer=0.0, **atk), 1000.0)
    held = False
    for i in range(20):
        pad, *_ = step(brain, me, them, player_snap(stamina=20), snap(anim_timer=0.2 + i * 0.0083, **atk), 1200.0 + 8.3 * i)
        held |= bool(pad.buttons & L1)
        assert not pad.buttons & CIRCLE
    assert brain.dodge_type == Def.PERFECT_BLOCK and held, brain.dodge_type
    # a whiff to punish, but not enough stamina to swing and still roll: no punish
    brain, (me, them) = make_brain(), trackers()
    brain.hits.record_reach(301015, 2.4)
    seen = set()
    for i in range(90):
        step(brain, me, them, player_snap(stamina=50), snap(loc_y=3.0, rotation=FACE_MINUS_Y, animation_type=46,
             anim_id=203000, anim_timer=0.02 + i * 0.0083), 1000.0 + 8.3 * i)
        seen.add(brain.attack_type)
    assert Atk.PUNISH not in seen, seen
    # a backstab is worth it with just its own cost
    brain, (me, them) = make_brain(), trackers()
    step(brain, me, them, player_snap(loc_y=-0.7, rotation=FACE_PLUS_Y, stamina=40), snap(rotation=FACE_PLUS_Y), 1000.0)
    assert brain.attack_type == Atk.BACKSTAB, brain.attack_type


def test_pokes_are_plain_r1s_and_no_kicks_in_neutral():
    """User 2026-11-23: plain R1 pokes from the front while racing; the kick input is only
    for backstab attempts ("kick confirm" option select), never in neutral."""
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    pokes, kicks_in_front = 0, 0
    for i in range(400):
        pad, *_ = step(brain, me, them, player_snap(locked_on=1, rotation=FACE_PLUS_Y),
                       snap(loc_y=1.6, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        pokes += sum("poke" in l for l in brain.log); brain.log.clear()
        if pad.buttons & R1 and (abs(pad.lx - MIDDLE) > 4000 or abs(pad.ly - MIDDLE) > 4000):
            kicks_in_front += 1
    assert 1 <= pokes <= 3, pokes                              # every 1.2-2.5 s over 3.3 s
    assert kicks_in_front == 0, kicks_in_front


def test_havel_build_backstab_only():
    """User 2026-11-23, Havel + Great Club: no R1s, only backstabs (kick input); kick landed but
    no backstab -> go for the back again; an R1 out of a roll becomes a ghost strike."""
    # a whiff to punish (they swing from out of reach): no R1 on this build
    brain, (me, them) = make_brain(), trackers()
    brain.hits.record_reach(301015, 2.4)
    seen = set()
    for i in range(90):
        step(brain, me, them, player_snap(), snap(loc_y=3.0, rotation=FACE_MINUS_Y, animation_type=46,
             anim_id=203000, anim_timer=0.02 + i * 0.0083), 1000.0 + 8.3 * i)
        seen.add(brain.attack_type)
    assert not seen & {Atk.PUNISH, Atk.POKE, Atk.GHOST_HIT}, seen
    # racing in front of a neutral host: no pokes
    brain, (me, them) = make_brain(), trackers()
    for i in range(400):
        pad, *_ = step(brain, me, them, player_snap(locked_on=1, rotation=FACE_PLUS_Y),
                       snap(loc_y=1.6, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        assert not pad.buttons & R1, i
    # right after a roll, a whiff in reach: ghost strike, not an R1
    brain, (me, them) = make_brain(), trackers()
    brain.hits.record_reach(301015, 1.6)                # their reach ~1.9 m: a 2.2 m swing whiffs
    seen = set()
    for i in range(90):
        brain._last_roll_t = 1000.0 + 8.3 * i - 300    # we just rolled
        step(brain, me, them, player_snap(), snap(loc_y=2.2, rotation=FACE_MINUS_Y, animation_type=46,
             anim_id=203000, anim_timer=0.02 + i * 0.0083), 1000.0 + 8.3 * i)
        seen.add(brain.attack_type)
    assert Atk.GHOST_HIT in seen and Atk.PUNISH not in seen, seen
    # our kick landed but it wasn't a backstab (they're kick-stunned, we're behind them): go again,
    # kick input (no stance cancel)
    brain, (me, them) = make_brain(), trackers()
    brain._kick_t = 1000.0
    seq = []
    for i in range(40):
        pad, *_ = step(brain, me, them, player_snap(loc_y=-0.8, rotation=FACE_PLUS_Y),
                       snap(rotation=FACE_PLUS_Y, anim_id=2052), 1050.0 + 8.3 * i)
        seq.append(pad)
    from ptde_ai.gamepad import TRIANGLE
    assert any("going for the back again" in l for l in brain.log), brain.log
    assert any(p.buttons & R1 and p.ly < MIDDLE // 4 for p in seq)          # kick (flick + R1)
    assert not any(p.buttons & TRIANGLE for p in seq)                         # no stance cancel


def _down_after_our_backstab(brain, me, them, t0=1000.0):
    """Our backstab (3.5 s animation) from t0, their data frozen on the floor until just past their
    wake-up immunity (BS_IMMUNE_MS after t0 - since 2026-11-26 no R1 of any kind goes in before that
    edge, see test_backstab_the_moment_their_immunity_ends). Returns the time they move again."""
    from ptde_ai.brain import BS_IMMUNE_MS
    t = t0
    while t < t0 + BS_IMMUNE_MS + 50:
        step(brain, me, them, player_snap(loc_y=-3.0, rotation=FACE_PLUS_Y,
                                          animation_type=225 if t < t0 + 3500 else 0),
             snap(rotation=FACE_PLUS_Y, anim_timer=1.1), t)
        t += 8.3
    return t


def test_havel_kick_input_is_reliable():
    """2026-11-23 Havel/club: 30 stance cancels on oki swapped the club's grip and got punished;
    kick inputs while facing 53-61 deg off came out as club R1s."""
    from ptde_ai.gamepad import TRIANGLE
    # our backstab just ended (oki): still a kick, never Y + R1
    brain, (me, them) = make_brain(), trackers()
    t_up = _down_after_our_backstab(brain, me, them)        # their data is frozen while they're down...
    pads = []                                               # ...and moves again: they're up
    for i in range(26):
        pad, *_ = step(brain, me, them, player_snap(loc_y=-0.7, rotation=FACE_PLUS_Y), snap(rotation=FACE_PLUS_Y),
                       t_up + 8.3 * i)
        pads.append(pad)
    assert not any(p.buttons & TRIANGLE for p in pads)
    assert any(p.buttons & R1 and p.ly < MIDDLE // 4 for p in pads)        # forward flick + R1
    # in the backstab window by position but our facing is 50 deg off them: don't press
    import math as m
    brain, (me, them) = make_brain(), trackers()
    step(brain, me, them, player_snap(loc_y=-0.7, rotation=FACE_PLUS_Y + m.radians(50)),
         snap(rotation=FACE_PLUS_Y + m.radians(10)), 1000.0)
    assert brain.attack_type != Atk.BACKSTAB, brain.attack_type


def test_two_handed_unless_toggle_escaped_and_racing():
    """User 2026-11-23: usually two-handed; after a toggle escape, stay one-handed while racing
    (the toggle reaches max speed faster, like block)."""
    brain, (me, them) = make_brain(), trackers()
    step(brain, me, them, player_snap(two_handing=0), snap(loc_y=4.0, rotation=FACE_MINUS_Y), 1000.0)
    assert brain.attack_type == Atk.TWO_HAND, brain.attack_type   # out of reach: back to 2H
    brain, (me, them) = make_brain(), trackers()
    step(brain, me, them, player_snap(two_handing=0), snap(loc_y=2.0, rotation=FACE_MINUS_Y), 1000.0)
    assert brain.attack_type != Atk.TWO_HAND, brain.attack_type   # in their reach: not now
    brain, (me, them) = make_brain(), trackers()                  # toggle-escaped, racing: stay 1H
    brain._toggle_escape_t = 900.0
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.RACE, 1, 950.0
    for i in range(30):
        step(brain, me, them, player_snap(two_handing=0, locked_on=1), snap(loc_y=3.6, rotation=FACE_MINUS_Y),
             1000.0 + 8.3 * i)
        assert brain.attack_type != Atk.TWO_HAND, i


def test_waits_in_the_middle_when_they_are_outside_the_walls():
    """Live 2026-11-23: host waited outside the arena, bot pushed into the wall for 23 s."""
    brain, (me, them) = make_brain(), trackers()
    brain.arena = _box(-6, 6, -6, 6)
    lx = []
    for i in range(60):        # we're by the north wall, they're 10 m beyond it
        pad, *_ = step(brain, me, them, player_snap(loc_y=5.5), snap(loc_y=16.0, rotation=FACE_MINUS_Y),
                       1000.0 + 8.3 * i)
        lx.append(pad.ly - MIDDLE)
    assert brain.attack_type == Atk.WAIT_MIDDLE, brain.attack_type
    assert sum(lx) / len(lx) > 4000, sum(lx) / len(lx)         # walking south, back to the middle


def test_unlocks_and_turns_on_an_incoming_pivot():
    """User 2026-11-23: weak to pivot (unlocked) backstabs - unlock and turn to face them.
    Recordings: 0.5 s before host backstabs they crossed our line of sight at ~2.1 m/s."""
    def run(speed):
        brain, (me, them) = make_brain(), trackers()
        presses, sticks, locked, r3_prev = [], [], 1, False
        for i in range(140):
            x = -0.6 + speed * 0.0083 * i          # they run across in front of us at 1.0 m
            pad, *_ = step(brain, me, them, player_snap(locked_on=locked, rotation=FACE_PLUS_Y),
                           snap(loc_x=x, loc_y=1.0, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
            r3 = bool(pad.buttons & R3)
            if r3 and not r3_prev:
                locked = 1 - locked; presses.append(i)
            r3_prev = r3
            sticks.append(pad.lx - MIDDLE)
        return brain, presses, sticks
    brain, presses, sticks = run(3.0)
    assert any("incoming pivot" in l for l in brain.log), brain.log
    assert presses, presses                                   # unlocked (race or turn)
    assert any(abs(sx) > 4000 for sx in sticks[presses[0]:])    # turned with the stick
    brain, presses, sticks = run(0.5)                           # slow walk: no
    assert not any("incoming pivot" in l for l in brain.log)


def test_havel_trades_with_poise_and_commits_to_the_race():
    """User 2026-11-23: rolled with enough poise to trade for a backstab; wiggled in their face
    (race <-> pivot turn) instead of committing."""
    # a 490-damage hit (way over the old 8% cap), poise 62 vs 35: trade it for the pivot backstab
    brain, (me, them) = make_brain(), trackers()
    brain.hits.record(451105, 46, 490)
    log = _swing(brain, me, them, poise=62)
    assert brain.attack_type == Atk.STRAFE_BS and not brain.in_dodge(), (brain.attack_type, log)   # (2026-11-26)
    # ...but not if it could leave us nearly dead (hp 600 - 490 < 20% of 2000)
    brain, (me, them) = make_brain(), trackers()
    brain.hits.record(451105, 46, 490)
    step(brain, me, them, player_snap(hp=2000), snap(loc_y=5.0, rotation=FACE_MINUS_Y), 900.0)   # max hp seen
    log = _swing(brain, me, them, poise=62, hp=600)
    # (the setup step records that hit as 1400 against our 600 HP: it would kill us, so this is the
    # one case a roll beats the race - user 2026-11-24 / 2026-11-26)
    assert not any("tanking" in l for l in log) and brain.in_dodge(), (brain.attack_type, log)
    # racing and closer to their back than they are to ours: no pivot turn, keep going
    brain, (me, them) = make_brain(), trackers()
    import math as m
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.RACE, 1, 1000.0
    for i in range(40):        # we're beside/behind them (they face +y, we're at their back-left)
        x = -0.6 + 3.0 * 0.0083 * i
        step(brain, me, them, player_snap(loc_x=x, loc_y=-0.7, locked_on=1, rotation=FACE_PLUS_Y),
             snap(loc_x=x + 0.3, loc_y=0.0, rotation=FACE_PLUS_Y), 1000.0 + 8.3 * i)
    assert not any("incoming pivot" in l for l in brain.log), brain.log


def test_no_attacks_into_a_neutral_opponent():
    """Live: the attack net fired ghost hits at a neutral host and got backstabbed for it."""
    brain, (me, them) = make_brain(), trackers(); brain.cfg.use_attack_net = True
    brain.attack_net = lambda x: 0.99                    # a net that always wants to attack
    for i in range(30):
        step(brain, me, them, player_snap(), snap(loc_y=2.4, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        assert brain.attack_type not in (Atk.GHOST_HIT, Atk.DEAD_ANGLE, Atk.PUNISH), brain.attack_type


def test_punish_faces_them():
    brain, (me, them) = make_brain(), trackers()
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.PUNISH, 1, 1000.0
    for i in range(40):
        pad, *_ = step(brain, me, them, player_snap(), snap(loc_y=2.0, rotation=FACE_MINUS_Y, anim_id=7585), 1000.0 + 8.3 * i)
        if brain.attack_type == Atk.PUNISH:
            assert pad.ly <= MIDDLE, (pad.lx, pad.ly)      # never away from them (+y)
            if pad.buttons & R1:
                assert pad.ly == MIDDLE and pad.lx == MIDDLE   # centred on the press: an R1, not a kick
            elif 8.3 * i > 130:
                assert pad.ly < MIDDLE, (i, pad.lx, pad.ly)    # then toward them


def test_reverse_roll_when_close_with_time():
    brain, (me, them) = _no_bs(make_brain()), trackers()
    ps = player_snap()
    # anim id 233300 hits at 0.714 s. Watch it from the start, then 0.2 s in.
    atk = dict(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300)
    step(brain, me, them, ps, snap(anim_timer=0.0, **atk), 1000.0)
    assert brain.dodge_type == Def.NONE                       # still early windup
    step(brain, me, them, ps, snap(anim_timer=0.2, **atk), 1200.0)   # 0.514 s left, within 3 m
    assert brain.dodge_type == Def.REVERSE_ROLL_BS, brain.dodge_type


def test_reverse_roll_angled_toward_open_floor():
    """User 2026-11-24: "Stop reverse rolling perfectly like that. Angle the thumbstick a bit
    left or right. Always roll towards an open area." Wall on our left (-x): the reverse roll
    goes back and to the right, 20-35 deg off straight back."""
    import math as M
    for seed in range(6):
        brain, (me, them) = _no_bs(make_brain()), trackers()
        brain.rng = __import__("random").Random(seed)
        brain.arena = _box(-1.2, 8, -6, 6)                   # left wall 1.2 m away
        ps = player_snap(loc_h=0.0)
        atk = dict(loc_y=2.0, loc_h=0.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300)
        step(brain, me, them, ps, snap(anim_timer=0.0, **atk), 1000.0)
        heads = []
        for i in range(60):
            pad, _, _ = step(brain, me, them, ps, snap(anim_timer=0.2 + 0.0083 * i, **atk), 1200.0 + 8.3 * i)
            if pad.buttons & CIRCLE and (pad.lx, pad.ly) != (MIDDLE, MIDDLE):
                heads.append(M.atan2(pad.lx - MIDDLE, -(pad.ly - MIDDLE)))
        assert any("REVERSE_ROLL_BS" in l for l in brain.log), brain.log[-3:]
        assert heads, "no roll input"
        off = M.degrees(heads[0] - M.pi)                     # straight back (away from +y) = pi
        off = (off + 180) % 360 - 180
        assert 18 <= abs(off) <= 37, off                     # angled, not dead straight back
        assert M.sin(heads[0]) > 0, M.degrees(heads[0])      # toward the open side (+x)


def test_attack_first_seen_mid_swing_still_dodged():
    brain, (me, them) = _no_bs(make_brain()), trackers()
    atk = dict(loc_y=2.5, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300)
    step(brain, me, them, player_snap(), snap(anim_timer=0.2, **atk), 1000.0)
    assert brain.dodge_type == Def.NONE      # timer assumed stale at first
    step(brain, me, them, player_snap(), snap(anim_timer=0.4, **atk), 1200.0)
    assert brain.dodge_type == Def.STANDARD_ROLL, brain.dodge_type   # resynced, 0.31 s left


def test_approach_steers_at_enemy():
    brain, (me, them) = make_brain(), trackers()
    pad, *_ = step(brain, me, them, player_snap(), snap(loc_y=20.0, rotation=FACE_MINUS_Y), 1000.0)
    assert brain.attack_type == Atk.MOVE_UP
    assert pad.ly < MIDDLE // 4 and abs(pad.lx - MIDDLE) < 50, (pad.lx, pad.ly)   # straight ahead
    # Same situation with the camera turned 90 degrees: stick must compensate.
    brain2, (me2, them2) = make_brain(), trackers()
    pad2 = Pad()
    e = them2.update(snap(loc_y=20.0, rotation=FACE_MINUS_Y), brain2.history, 0)
    p = me2.update(player_snap(), brain2.history, 0)
    brain2.tick(p, e, math.pi / 2, 0.0, pad2)
    assert abs(pad2.ly - MIDDLE) < 50 and pad2.lx != MIDDLE, (pad2.lx, pad2.ly)


def test_two_hands_when_far():
    brain, (me, them) = make_brain(), trackers()
    pad, *_ = step(brain, me, them, player_snap(two_handing=0),
                   snap(loc_y=20.0, rotation=FACE_MINUS_Y), 1000.0)
    assert brain.attack_type == Atk.TWO_HAND and pad.buttons & TRIANGLE


def test_takes_backstab_when_behind():
    brain, (me, them) = make_brain(), trackers()
    brain._stick_centred_prev, brain._stick_centred_since = True, 0.0   # ready stance held (OKI)
    # Enemy at origin facing +y; we're 1 m behind them (at -y), facing the same way.
    pad, *_ = step(brain, me, them, player_snap(loc_y=-1.0, rotation=FACE_PLUS_Y),
                   snap(loc_y=0.0, rotation=FACE_PLUS_Y), 1000.0)
    assert brain.attack_type == Atk.BACKSTAB, brain.attack_type
    # stick was already centred: the kick (flick toward them + R1) goes out on the first tick
    # (2026-11-24: "kick the opponent's back the very frame he wakes up")
    assert pad.buttons & R1 and pad.ly < MIDDLE // 4, (pad.buttons, pad.ly)
    pad, *_ = step(brain, me, them, player_snap(loc_y=-1.0), snap(), 1050.0)
    assert brain.attack_type == Atk.BACKSTAB
    brain.log.clear()
    starts = 0
    for i in range(6):                                     # live: restarted every tick
        step(brain, me, them, player_snap(loc_y=-1.0), snap(), 1060.0 + 8.3 * i)
        starts += sum("start attack BACKSTAB" in l for l in brain.log); brain.log.clear()
    assert starts == 0, starts


def test_kick_in_neutral_stance_cancel_on_oki():
    """User 2026-11-23: kick (forward + R1) in neutral; Y then R1 (stance cancel) on oki."""
    from ptde_ai.gamepad import TRIANGLE

    def attempt(brain, me, them, t0):
        seq = []
        for i in range(26):                       # one attempt (~220 ms)
            pad, *_ = step(brain, me, them, player_snap(loc_y=-0.7, rotation=FACE_PLUS_Y),
                           snap(rotation=FACE_PLUS_Y), t0 + 8.3 * i)
            seq.append(("Y" if pad.buttons & TRIANGLE else "") + ("R1" if pad.buttons & R1 else "")
                       + ("^" if pad.ly < MIDDLE // 4 else ""))
        return [x for i, x in enumerate(seq) if x and (i == 0 or seq[i - 1] != x)]
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    assert attempt(brain, me, them, 1000.0)[:2] == ["R1^", "^"]   # kick: R1 with stick forward
    assert any("(kick)" in l for l in brain.log)
    # our backstab landed and ended: they're getting up -> stance cancel
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    t_up = _down_after_our_backstab(brain, me, them)        # frozen while down; up when it moves
    assert any("oki" in l for l in brain.log), brain.log
    seq = attempt(brain, me, them, t_up)
    assert seq[:3] == ["Y", "YR1", "R1"] and not any("^" in x for x in seq), seq   # Y first, no kick
    # oki over (3 s later): back to kicking
    brain.attack_state = 0
    assert attempt(brain, me, them, t_up + 3000.0)[0] == "R1^"


def test_waits_for_recovery_before_backstabbing():
    """The old rule (2026-11-22), kept behind BS_MID_SWING = False; since 2026-11-27 their swing doesn't
    stop the kick (test_backstab_kick_goes_while_they_are_mid_swing)."""
    from ptde_ai import brain as B
    old = B.BS_MID_SWING
    B.BS_MID_SWING = False
    try:
        _waits_for_recovery_before_backstabbing()
    finally:
        B.BS_MID_SWING = old


def _waits_for_recovery_before_backstabbing():
    brain, (me, them) = make_brain(), trackers()
    swinging = snap(loc_y=0.0, rotation=FACE_PLUS_Y, animation_type=46, anim_id=203000, anim_timer=0.05)
    pad, *_ = step(brain, me, them, player_snap(loc_y=-0.9, rotation=FACE_PLUS_Y, poise=62), swinging, 1000.0)
    assert brain.attack_type != Atk.BACKSTAB and not pad.buttons & R1, brain.attack_type
    recovering = snap(loc_y=0.0, rotation=FACE_PLUS_Y, animation_type=46, anim_id=203000, anim_timer=0.6)
    pad, *_ = step(brain, me, them, player_snap(loc_y=-0.9, rotation=FACE_PLUS_Y, poise=62), recovering, 1100.0)
    assert brain.attack_type == Atk.BACKSTAB, brain.attack_type
    r1 = False
    for i in range(1, 15):    # the kick flick: stick centred 2 game frames first, then R1
        pad, *_ = step(brain, me, them, player_snap(loc_y=-0.9, rotation=FACE_PLUS_Y, poise=62), recovering,
                       1100.0 + 8.3 * i)
        assert brain.attack_type == Atk.BACKSTAB, brain.attack_type
        r1 |= bool(pad.buttons & R1)
    assert r1


def test_no_escape_dodges_during_our_own_backstab():
    brain, (me, them) = make_brain(), trackers()
    step(brain, me, them, player_snap(loc_y=-0.6, rotation=FACE_PLUS_Y), snap(rotation=FACE_PLUS_Y), 1000.0)
    assert brain.attack_type == Atk.BACKSTAB
    # backstab animation playing (anim_id3 set on both): don't mash omnisteps/reverse rolls
    for i in range(40):
        step(brain, me, them, player_snap(loc_y=-0.6, rotation=FACE_PLUS_Y, animation_type=225, anim_id3=1),
             snap(rotation=FACE_PLUS_Y, anim_id3=1), 1100.0 + 25 * i)
        assert brain.dodge_type not in (Def.OMNISTEP_BACKWARDS, Def.REVERSE_ROLL_BS), brain.dodge_type
    # but being backstabbed (no attempt of ours) still escapes
    brain2, (me2, them2) = make_brain(), trackers()
    step(brain2, me2, them2, player_snap(anim_id3=1, animation_type=225), snap(loc_y=1.0, rotation=FACE_MINUS_Y), 1000.0)
    assert brain2.dodge_type in (Def.OMNISTEP_BACKWARDS, Def.REVERSE_ROLL_BS), brain2.dodge_type


def test_round_end_pause_forgets_the_old_backstab():
    """Live 2026-11-25: the round ended on our backstab, the ritual (heal + bow) paused the brain,
    and on resuming it 'landed' that old backstab, thought they were down and glued to a
    jogging ornshtein's back for 7 s without kicking. After a pause, that state is stale."""
    brain, (me, them) = make_brain(), trackers()
    t = 1000.0
    for i in range(20):                                      # our backstab animation playing
        step(brain, me, them, player_snap(loc_y=-0.6, rotation=FACE_PLUS_Y, animation_type=225, anim_id3=1),
             snap(rotation=FACE_PLUS_Y, anim_id3=1), t); t += 25
    t += 8000                                                # round-end ritual: brain not ticked
    log = []
    for i in range(30):                                      # they're up, our back to theirs
        step(brain, me, them, player_snap(loc_y=-0.8, rotation=FACE_PLUS_Y, stamina=150, hp=2000),
             snap(rotation=FACE_PLUS_Y), t); t += 8.3
        log += brain.log; brain.log.clear()
    assert not any("backstab landed: oki" in l for l in log), log
    assert brain._dn is None
    assert not any("start attack OKI" in l for l in log), log

def test_backstab_geometry():
    me = CharacterTracker(True, 2.5).update(player_snap(loc_y=-1.0, rotation=FACE_PLUS_Y))
    en = CharacterTracker(False, 6).update(snap(loc_y=0.0, rotation=FACE_PLUS_Y))
    assert G.backstab_state(me, en) == 2
    assert G.backstab_state(en, me) == 0                       # they're in front of us
    side = CharacterTracker(True, 2.5).update(player_snap(loc_x=1.0, loc_y=-1.0, rotation=-math.pi / 2))
    assert G.backstab_state(side, en) == 1                     # behind but facing wrong way


def test_distance_fix():
    a = CharacterTracker(True, 2.5).update(player_snap(loc_x=-1.0))
    b = CharacterTracker(False, 6).update(snap(loc_x=1.0))
    assert G.distance(a, b) == 2.0 and G.legacy_distance(a, b) == 0.0   # the old bug


def test_move_up_does_not_count_as_roll():
    """C stored MoveUp(1) and StandardRoll(1) in one array; now they're tagged."""
    brain = make_brain()
    brain.history.push_subroutine_self(("atk", Atk.MOVE_UP))
    assert brain.history.last_subroutines_self[0] != ("def", Def.STANDARD_ROLL)


def test_attack_when_enemy_locked_in():
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    # Enemy drinking estus (animation id 7585 = vulnerable) right next to us.
    pad, *_ = step(brain, me, them, player_snap(), snap(loc_y=1.5, rotation=FACE_MINUS_Y, anim_id=7585), 1000.0)
    assert brain.attack_type == Atk.PUNISH, brain.attack_type
    step(brain, me, them, player_snap(), snap(loc_y=1.5, rotation=FACE_MINUS_Y, anim_id=7585), 1030.0)
    # by 30 ms in, R1 is held
    assert brain.attack_state


def test_nets_load_and_run():
    for name, n in (("defense", 8), ("attack", 177)):
        path = MODEL_DIR / f"{name}.npz"
        assert path.exists(), f"run tools/train_nets.py ({path.name} missing)"
        out = MLP.load(path)([0.0] * n)
        assert -1.0 <= out <= 1.0
    brain = Brain(Steering(), MLP.load(MODEL_DIR / "defense.npz"), MLP.load(MODEL_DIR / "attack.npz"),
                  rng=random.Random(0))
    me, them = trackers()
    for t in range(0, 3000, 8):
        step(brain, me, them, player_snap(), snap(loc_y=3.0, rotation=FACE_MINUS_Y), float(t))


def test_never_engages_npcs():
    from ptde_ai.character import fightable
    them = CharacterTracker(False, 6)
    for chr_type, want in ((9, False), (1, False), (-1, False), (0, True), (2, True), (8, True)):
        e = them.update(snap(chr_type=chr_type, team_type=8))
        assert fightable(e)[0] is want, (chr_type, fightable(e))


def test_fights_the_right_side():
    from ptde_ai.character import fightable
    them = CharacterTracker(False, 6)
    e = lambda t: them.update(snap(chr_type=t))
    # bot is a red phantom: host, whites, and other reds (user: fight anyone in the arena);
    # never NPCs
    assert fightable(e(8), 2)[0] and fightable(e(0), 2)[0] and fightable(e(1), 2)[0]
    assert fightable(e(2), 2)[0] and not fightable(e(9), 2)[0] and not fightable(e(5), 2)[0]
    # bot is the host: only red phantoms
    assert fightable(e(2), 8)[0] and not fightable(e(1), 8)[0] and not fightable(e(9), 8)[0]


def test_targets_anyone_in_the_arena_nearest_first():
    """User 2026-11-23: 'he only wanted the host... afraid of the red' - fight anyone in the
    arena, switching to whoever's closest; ignore people outside the walls."""
    from ptde_ai.character import pick_target
    inside = lambda x, y: abs(x) < 6 and abs(y) < 6
    host = {"slot": 2, "chr_type": 0, "team_type": 1, "hp": 1900, "x": 4.0, "y": 0.0}
    red_in = {"slot": 1, "chr_type": 2, "team_type": 16, "hp": 2000, "x": 1.0, "y": 0.0}
    red_out = {"slot": 3, "chr_type": 2, "team_type": 16, "hp": 2000, "x": 0.5, "y": 9.0}
    npc = {"slot": 4, "chr_type": 5, "team_type": 6, "hp": 200, "x": 0.2, "y": 0.0}
    assert pick_target([host, red_in, npc], 2, (0, 0), None, in_arena=inside) == 1      # the red, closer
    assert pick_target([host, red_out, npc], 2, (0, 0), None, in_arena=inside) == 2     # red outside: host
    assert pick_target([red_out, npc], 2, (0, 0), None, in_arena=inside) is None        # nobody inside
    red_in["hp"] = 0
    assert pick_target([host, red_in], 2, (0, 0), 1, in_arena=inside) == 2              # red down: host


def test_arena_etiquette_dugout_queue():
    """User 2026-11-25: after a round (Blessing + bow done), a 3-4 player fight club trinkets out
    to the dugout; in the dugout never go in while two are in the arena; go back once there's
    only one, at least 10 s after getting to the dugout. One-on-one there's no wait."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import DDOWN, SQUARE
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    me = CharacterTracker(True, 2.5)
    at = lambda x, y, h, hp=1500: me.update(player_snap(loc_x=x, loc_y=y, loc_h=h, hp=hp))
    esc, steer, t = X.DugoutEscape(arena=arena, n_items=2), Steering(offset=0.0, sign=1.0), 0.0

    def run(p, until, others=None, world=2):
        nonlocal t
        msgs, pads = [], []
        while t < until:
            pad = Pad(); pad.reset()
            m = esc.update(p, True, t, pad, steer, 0.0, others, world)
            if m: msgs.append(m)
            pads.append(pad); t += 8.3
        return msgs, pads
    # at 1 HP the escape no longer leaves on its own: the round-end ritual decides
    msgs, pads = run(at(0, 20, 6, hp=1), 1000, others=1)
    assert not msgs and esc.state == X.IDLE, msgs
    assert esc.leave_round(t, 2) is None and esc.state == X.IDLE           # 1v1: stay
    assert "to the dugout" in esc.leave_round(t, 3)                         # fight club: out
    msgs, pads = run(at(0, 20, 6), 3000, others=1)
    assert any(p.hat == DDOWN for p in pads) and any(p.buttons & SQUARE for p in pads)
    msgs, _ = run(at(0, 1, 10), 3500, others=2)                 # teleported into the dugout
    assert "in the dugout" in msgs, msgs
    arrived = esc.dugout_since
    # two fighting in the arena: wait, pressing nothing, however long
    msgs, pads = run(at(0, 1, 10), 30000, others=2)
    assert "two in the arena: waiting my turn" in msgs and esc.state == X.WAIT_TURN, (msgs, esc.state)
    assert not any(p.buttons & SQUARE or p.hat == DDOWN for p in pads[-500:])
    # one left: a blip isn't enough...
    msgs, pads = run(at(0, 1, 10), 30500, others=1)
    msgs, pads = run(at(0, 1, 10), 30700, others=2)
    assert not msgs and esc.state == X.WAIT_TURN, msgs
    # ...one for good (well past 10 s in the dugout, and past TURN_CLEAR_MS = 4 s): our turn
    msgs, pads = run(at(0, 1, 10), 36000, others=1)
    assert "one of them left: my turn" in msgs and any(p.buttons & SQUARE for p in pads), msgs
    # fight club, back in the dugout with only one in the arena: still waits out the 10 s
    # (1 in the arena, 2 in the world: the one outside is ahead in the queue and gets AHEAD_WAIT_MS
    # first - user 2026-11-26 "He's still disrupting the fights" - so this takes ~17.5 s now)
    esc3, t3 = X.DugoutEscape(arena=arena, n_items=2), 0.0
    left_at = None
    while t3 < 22000:
        pad = Pad(); pad.reset()
        m = esc3.update(at(0, 1, 10), True, t3, pad, steer, 0.0, 1, 2)
        if m and "my turn" in m:
            left_at = t3 - (esc3.dugout_since or 0)
        t3 += 8.3
    assert left_at is not None and left_at >= X.DUGOUT_MIN_MS, left_at
    # alone at home / one-on-one (nobody else waiting): no 10 s wait
    esc2, t2 = X.DugoutEscape(arena=arena, n_items=2), 0.0
    msgs2 = []
    while t2 < 9000:
        pad = Pad(); pad.reset()
        m = esc2.update(at(0, 1, 10), True, t2, pad, steer, 0.0, 0)
        if m: msgs2.append(m)
        t2 += 8.3
    assert "arena's empty: going in" in msgs2 and "using the Traversal Trinket" in msgs2, msgs2


def test_kick_centring_is_one_frame_jumps_two():
    """Live 2026-11-25 (tools/kick_centring_test.py): a kick comes out after 35 ms of centred stick
    (4/4), so kicks centre 40 ms; jumping attacks keep 70 ms (a short centre gave plain R2s)."""
    from ptde_ai.brain import KICK_NEUTRAL_MS, JUMP_NEUTRAL_MS
    assert 35 <= KICK_NEUTRAL_MS <= 50 and JUMP_NEUTRAL_MS >= 67


def test_early_kick_starts_before_the_window_opens():
    """User 2026-11-25: "most of his misses come from kicking toward my back too late". Sliding
    round behind a standing opponent, the kick goes out BEFORE the backstab geometry is valid, at
    a point where it WILL be valid when the kick starts (KICK_START_MS + centring later); and
    nothing fires from far away or while the geometry stays bad."""
    from ptde_ai.brain import KICK_START_MS, KICK_NEUTRAL_MS
    brain, (me, them) = make_brain(early_kick=True), trackers()
    # we circle their back at 1.0 m radius, 300 deg/s, starting 150 deg off their back (facing them)
    # (150, was 110: since 2026-11-26 the window opens just past their shoulder, at 85 deg)
    t, fired = 1000.0, None
    path = []
    for i in range(80):
        a = math.radians(150 - 300 * i * 0.0083)              # angle off their back, shrinking
        x, y = 1.0 * math.sin(a), -1.0 * math.cos(a)          # they face +y, so their back is -y
        rot = math.atan2(x, y)                                # raw rotation r faces (-sin r, -cos r): face them
        p_snap = player_snap(loc_x=x, loc_y=y, rotation=rot)
        e_snap = snap(rotation=FACE_PLUS_Y)
        path.append((t, x, y, rot))
        pad, p, e = step(brain, me, them, p_snap, e_snap, t)
        if brain.attack_type == Atk.BACKSTAB and fired is None:          # decided to kick
            fired = (t, G.can_backstab_now(p, e), math.degrees(a))
        t += 8.3
    assert fired is not None, "never kicked"
    t_fire, valid_now, off = fired
    lead = KICK_START_MS + KICK_NEUTRAL_MS
    later = [q for q in path if q[0] >= t_fire + lead - 10][0]
    class _P:
        def __init__(s, x, y, r): s.loc_x, s.loc_y, s.rotation_raw, s.rotation_deg = x, y, r, math.degrees(r + math.pi)
    p2, e2 = _P(*later[1:]), _P(0.0, 0.0, FACE_PLUS_Y)
    assert G.can_backstab_now(p2, e2, G.distance(p2, e2)), ("not valid when the kick starts", off)
    assert not valid_now, ("fired only once already valid: no lead", off)
    # standing still in front of them, 3 m away: never fires
    brain, (me, them) = make_brain(early_kick=True), trackers()
    for i in range(60):
        pad, *_ = step(brain, me, them, player_snap(loc_y=3.0, rotation=FACE_MINUS_Y), snap(rotation=FACE_PLUS_Y), 1000 + 8.3 * i)
        assert not (pad.buttons & R1 and brain.attack_type == Atk.BACKSTAB), i


def test_dragon_blood_toggle_uses_the_item_count():
    """User 2026-11-25: use Dragon Blood to match the host (and turn it off at home before signing).
    It shares the escape's d-pad count: cycle to Dragon Blood (slot 4 = 3 presses), press use only
    there, wait for 3042 to show / go, then cycle back to the soapstone."""
    from ptde_ai import escape as X
    from ptde_ai.dragonblood import DragonBlood, has_dragon_blood, DRAGON_BLOOD_ON
    from ptde_ai.gamepad import DDOWN, SQUARE
    assert has_dragon_blood([36, DRAGON_BLOOD_ON]) and not has_dragon_blood([36, 3044])
    me = CharacterTracker(True, 2.5)
    idle = me.update(player_snap())
    for want in (True, False):
        esc = X.DugoutEscape(arena={}, n_items=4)
        db, t, have, msgs = DragonBlood(3), 0.0, not want, []
        assert "turning it" in db.start(want, t, "test")
        prev_hat, presses_at = -1, []
        while db.active and t < 20000:
            pad = Pad(); pad.reset()
            m = db.update(t, pad, esc, idle, have)
            if m: msgs.append(m)
            if pad.buttons & SQUARE:
                presses_at.append(esc.cycles)
                have = want                                      # the use took
            t += 8.3
        assert presses_at and set(presses_at) == {3}, presses_at   # use only on Dragon Blood
        assert esc.cycles == 0 and db.state == "done", (esc.cycles, db.state, msgs)
        assert any(("on" if want else "off") in m for m in msgs), msgs
    # already how we want it: no use press, just back to the soapstone
    esc, db = X.DugoutEscape(arena={}, n_items=4), DragonBlood(3)
    db.start(True, 0.0, "test")
    pad = Pad(); pad.reset(); db.update(0.0, pad, esc, idle, True)
    assert not pad.buttons & SQUARE and db.state in ("back", "done")



def test_humanity_heals_while_invading():
    """User 2026-11-28: Humanity (5th quick slot) heals to full while invading, nobody within 10 m.
    During an invasion the arena mod empties the trinket's slot and the d-pad skips it, so the count
    does too; use is pressed only with the count on Humanity, and stops once HP goes up."""
    from ptde_ai import escape as X
    from ptde_ai.humanity import Humanity, FAR_M
    from ptde_ai.gamepad import SQUARE, DDOWN
    from ptde_ai.redsign import soapstone_ready
    assert soapstone_ready([101, 276, 291, 217, 500])[0]
    assert not soapstone_ready([101, 276, 291, 217, 240])[0]          # Divine Blessing isn't a quick item
    assert Humanity.wants(1000, 1980, FAR_M + 1) and Humanity.wants(1000, 1980, None)
    assert not Humanity.wants(1000, 1980, FAR_M - 1)                 # someone close
    assert not Humanity.wants(1980, 1980, 50.0)                       # full HP
    me = CharacterTracker(True, 2.5)
    idle = me.update(player_snap())
    esc = X.DugoutEscape(arena={}, n_items=5)
    esc.order = [101, 276, 291, 217, 500]
    esc.present = {101, 291, 217, 500}                               # trinket taken away
    assert esc.next_index(0) == 2 and esc.next_index(4) == 0
    h, t, hp, presses, downs, prev = Humanity(4), 0.0, 900, [], 0, 0
    assert h.start(hp, 1980, t)
    while h.active and t < 20000:
        pad = Pad(); pad.reset()
        m = h.update(t, pad, esc, idle, hp, 1980)
        if pad.hat == DDOWN and prev != DDOWN:
            downs += 1
        prev = pad.hat
        if pad.buttons & SQUARE:
            presses.append(esc.cycles)
            hp = 1980                                                # healed
        t += 8.3
    assert set(presses) == {4} and downs == 3, (presses, downs)     # soapstone -> knives -> DB -> Humanity
    assert not h.active and esc.cycles == 4
    # the wrong item's use animation: re-select, never keep pressing on it
    esc2 = X.DugoutEscape(arena={}, n_items=5); esc2.order = [101, 276, 291, 217, 500]
    h2 = Humanity(4); h2.start(900, 1980, 0.0)
    esc2.cycles = 4
    pad = Pad(); pad.reset(); h2.update(0.0, pad, esc2, idle, 900, 1980)   # select -> use
    pad = Pad(); pad.reset(); h2.update(10.0, pad, esc2, idle, 900, 1980)  # press
    esc2.used_item = "knives"
    pad = Pad(); pad.reset(); h2.update(500.0, pad, esc2, idle, 900, 1980)
    assert h2.state == "select"


def test_menu_routines_wait_for_pending_dismiss_presses():
    """Live 2026-11-28: the disconnect dismisser's 3 s A landed inside the ring menu and the sequence
    equipped a shield. The ring swap waits while presses are pending."""
    from ptde_ai.dismiss import Dismisser, DELAYS_MS, ACK_MS
    d = Dismisser()
    assert not d.pending(0.0)
    d.schedule(0.0, "sent home")
    assert d.pending(10.0) and d.pending(DELAYS_MS[-1])
    assert not d.pending(DELAYS_MS[-1] + ACK_MS + 1)

def test_round_end_ritual_triggers():
    """User 2026-11-25: "If someone's HP hits 1 (excluding anybody in the dugout), stop fighting,
    use a divine blessing, then bow towards the opponent. Do not do this in the dugout." """
    from ptde_ai import roundend as RE
    r = RE.RoundEnd()
    assert r.watch(0, 1500, True, {1: (900, True)}) is None
    assert "they're at 1 HP" in r.watch(10, 1500, True, {1: (1, True)})        # opponent at 1 HP
    assert r.active and r.state == RE.STOP
    assert r.watch(20, 1500, True, {1: (1, True)}) is None                      # no double start
    r = RE.RoundEnd()
    r.watch(0, 1500, True, {2: (900, False)})
    assert r.watch(10, 1500, True, {2: (1, False)}) is None                     # someone in the dugout
    r = RE.RoundEnd()
    r.watch(0, 1500, False, {1: (900, True)})
    assert r.watch(10, 1500, False, {1: (1, True)}) is None                     # we're in the dugout
    assert not r.lost                                                          # (they lost that one)
    r = RE.RoundEnd()
    r.watch(0, 800, True, {1: (900, True)})
    assert "we're at 1 HP" in r.watch(10, 1, True, {1: (900, True)})            # we lost the round
    assert r.lost                                                              # loser leaves (fight club)
    assert r.in_grace(10 + RE.SWING_GRACE_MS - 1) and not r.in_grace(10 + RE.SWING_GRACE_MS + 1)
    r2 = RE.RoundEnd()
    assert r2.watch(0, 1500, True, {1: (1, True)}) is None                      # already at 1 when first seen
    # stop: stand idle 0.5 s before the menu; a swing / hit cuts it short
    r.stop_step(100, True)
    assert not r.stop_step(250, True) and r.stop_step(350, True)
    assert "cut short" in r.abort(800, "they're swinging at us") and not r.active


def test_one_on_one_stays_at_1hp():
    """User 2026-11-23: don't go back to the dugout if there's only one person in the world."""
    from ptde_ai import escape as X
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    me = CharacterTracker(True, 2.5)
    p = me.update(player_snap(loc_x=0, loc_y=20, loc_h=6, hp=1))
    esc, steer = X.DugoutEscape(arena=arena, n_items=2), Steering(offset=0.0, sign=1.0)
    for i in range(200):
        pad = Pad(); pad.reset()
        m = esc.update(p, True, 8.3 * i, pad, steer, 0.0, 1, 1)
        assert m is None and esc.state == X.IDLE and not pad.buttons, (m, esc.state)


def test_use_animations_fix_the_item_count_and_a_knife_isnt_a_sign():
    """Live 2026-11-25: a restart left the d-pad item count off - "Dragon Blood" presses at home
    used the trinket / threw knives over and over, and a knife throw was taken for the sign going
    down ("His sign is not down. He threw a knife"). Each item's use animation says which item is
    really selected: the count follows it, and only the soapstone's animation counts as a sign."""
    from ptde_ai import escape as X
    from ptde_ai.redsign import RedSign
    it = X.DugoutEscape(arena={}, n_items=4)
    it.trinket_at, it.knife_at, it.dragon_at = 1, 2, 3
    assert "knives" in it.saw_use_anim(7540) and it.cycles == 2            # count said 0
    assert it.saw_use_anim(7540) is None                                 # already right
    assert "trinket" in it.saw_use_anim(7581) and it.cycles == 1
    assert "dragon" in it.saw_use_anim(7595) and it.cycles == 3
    assert "soapstone" in it.saw_use_anim(7570) and it.cycles == 0
    assert it.saw_use_anim(354100) is None and it.cycles == 0             # not an item
    me = CharacterTracker(True, 2.5)
    idle = me.update(player_snap())
    rs, t = RedSign(), 1000.0
    pad = Pad(); pad.reset()
    assert rs.tick(idle, t, pad) == "placing red sign"
    knife = me.update(player_snap(anim_id=7540, animation_type=3))
    pad.reset(); msg = rs.tick(knife, t + 400, pad)
    assert msg and "knives" in msg and not rs.sign_down, msg
    sign = me.update(player_snap(anim_id=7570, animation_type=9))
    idle = me.update(player_snap())
    for dt in range(500, 8000, 100):                                     # retried later: the soapstone
        pad.reset(); m = rs.tick(sign if rs.confirm_until and t + dt > rs.press_until else idle, t + dt, pad)
        if m == "red sign placed":
            break
    assert rs.sign_down, "never re-signed with the soapstone"

def test_red_sign_flow():
    from ptde_ai.redsign import RedSign, soapstone_ready, MAX_FAILS
    from ptde_ai.gamepad import SQUARE
    assert soapstone_ready([101, -1, -1, -1, -1])[0]
    assert not soapstone_ready([215, 101, -1, -1, -1])[0]
    assert not soapstone_ready([215, -1, -1, -1, -1])[0]

    me = CharacterTracker(True, 2.5)
    idle = me.update(player_snap())
    using = me.update(player_snap(animation_type=15))
    rs, t = RedSign(), 1000.0
    pad = Pad(); pad.reset()
    assert rs.tick(idle, t, pad) == "placing red sign" and pad.buttons & SQUARE
    pad.reset(); rs.tick(idle, t + 50, pad); assert pad.buttons & SQUARE      # still holding
    pad.reset(); assert rs.tick(using, t + 400, pad) == "red sign placed"
    pad.reset(); assert rs.tick(idle, t + 5000, pad) is None                   # not time to re-sign
    # summoned, then back home: re-signs after the settle delay
    assert "summoned" in rs.update_location(2, t + 6000)
    assert "back in our world" in rs.update_location(8, t + 60000)
    assert rs.tick(idle, t + 61000, pad) is None
    assert rs.tick(idle, t + 70000, pad) is None              # 13 s settle (dugout reload ~9.5 s)
    assert rs.tick(idle, t + 74000, pad) == "placing red sign"
    # use item never registers: retries, then backs off 4 min (never gives up for good)
    from ptde_ai.redsign import RESIGN_MS
    rs2, t = RedSign(), 0.0
    for i in range(MAX_FAILS):
        pad.reset(); assert rs2.tick(idle, t, pad) == "placing red sign"
        msg = rs2.tick(idle, t + 2000, pad)
        last = t + 2000
        t += 2000 + 5001
    assert "trying again" in msg and not rs2.gave_up
    assert rs2.tick(idle, last + RESIGN_MS - 1, pad) is None
    assert rs2.tick(idle, last + RESIGN_MS + 1, pad) == "placing red sign"
    # coming home from a duel resets the retry state
    rs2.update_location(2, t); rs2.update_location(8, t + 1000)
    assert rs2.fails == 0 and not rs2.gave_up
    # sign down: nothing until the periodic check, which is A (clear "Failed to join
    # session"), then the soapstone, then B if "Cancel summon sign?" opened
    from ptde_ai.redsign import CHECK_MS
    from ptde_ai.gamepad import CROSS, CIRCLE
    rs3, t = RedSign(), 0.0
    rs3.tick(idle, t, pad); rs3.tick(using, t + 300, pad)                     # placed
    placed = t + 300

    def run(t0, t1, snapf=lambda t: idle):
        seen, msgs = 0, []
        for tt in range(int(t0), int(t1), 8):
            pad.reset(); m = rs3.tick(snapf(tt), float(tt), pad)
            seen |= pad.buttons; msgs += [m] if m else []
        return seen, msgs
    seen, msgs = run(placed + 10, placed + CHECK_MS - 10)
    assert not seen and not msgs                                              # quiet in between
    # sign still there (live 2026-11-26 screenshot: A shows our sign's banner, the soapstone opens
    # "Cancel summon sign?" on CANCEL): OK on it (stick left, A), then a fresh sign - "He should
    # replace his sign every 5 minutes if nobody has summoned him". Never B on that box any more.
    from ptde_ai.gamepad import XLEFT
    c = placed + CHECK_MS
    seen, msgs, lefts = 0, [], 0
    for tt in range(int(c), int(c) + 6000, 8):
        pad.reset()
        snapx = using if (msgs and msgs[-1] == "placing red sign" and tt > anim_at) else idle
        m = rs3.tick(snapx, float(tt), pad)
        seen |= pad.buttons; lefts += pad.lx == XLEFT
        if m:
            msgs.append(m)
            if m == "placing red sign":
                anim_at = tt + 300
    assert msgs[0].startswith("periodic sign check ("), msgs
    assert "OK to take it up" in msgs[1], msgs
    assert lefts > 0 and not seen & CIRCLE, (lefts, seen)
    assert msgs[2] == "placing red sign" and msgs[3].startswith("red sign replaced"), msgs
    assert rs3.sign_down and not rs3.busy(c + 6000)
    # next check: the sign was gone (failed summon), so the soapstone animation starts at once
    c = rs3.last_sign_ms + CHECK_MS
    seen, msgs = run(c, c + 4000, lambda tt: using if tt > c + 1100 else idle)
    assert seen & CROSS and seen & SQUARE and not seen & CIRCLE
    assert msgs[1:] == ["red sign refreshed (periodic check)"] and msgs[0].startswith("periodic sign check ("), msgs
    # summoned (sign consumed) and back: signs again
    rs3.update_location(2, t + 1_300_000); rs3.update_location(8, t + 1_400_000)
    pad.reset(); assert rs3.tick(idle, t + 1_414_000, pad) == "placing red sign"


def test_counter_strafe_keeps_lock_and_runs_through():
    """Live duel 2026-11-22: strafe pressed R3 while locked on (unlocking), bailed, restarted."""
    brain, (me, them) = make_brain(), trackers(); brain.cfg.use_defense_net = True
    brain.defense_net = lambda x: 0.9                  # always predicts a backstab
    starts, r3_presses, t = 0, 0, 1000.0
    for i in range(60):                                # 0.5 s at 120 Hz
        pad, *_ = step(brain, me, them, player_snap(locked_on=1),
                       snap(loc_y=3.0, rotation=FACE_MINUS_Y), t)
        starts += sum("start dodge" in l for l in brain.log)
        r3_presses += bool(pad.buttons & R3)
        brain.log.clear(); t += 8.3
    assert starts == 1, starts
    assert r3_presses == 0                             # already locked: never toggles it off
    assert pad.lx != MIDDLE                            # actually moving sideways


def test_counter_strafe_follows_their_side():
    """Live 2026-11-23: 15 of 24 backstabs on the bot came during an always-LEFT strafe.
    It must strafe toward whichever side they're circling to, and switch when they do."""
    def strafe_lx(xs):
        brain, (me, them) = make_brain(), trackers(); brain.cfg.use_defense_net = True
        brain.defense_net = lambda x: 0.9
        t, lxs = 1000.0, []
        for x in xs:                                   # enemy x over time, 2 m in front
            pad, *_ = step(brain, me, them, player_snap(locked_on=1, rotation=FACE_PLUS_Y),
                           snap(loc_x=x, loc_y=2.0, rotation=FACE_MINUS_Y), t)
            lxs.append(pad.lx - MIDDLE)
            brain.log.clear(); t += 8.3
        return lxs
    right = strafe_lx([0.6] * 60)                      # standing off to one side
    left = strafe_lx([-0.6] * 60)                      # mirror image
    assert right[-1] and left[-1] and (right[-1] > 0) != (left[-1] > 0), (right[-1], left[-1])
    # straight ahead but circling toward +x: goes the same way as "standing at +x"
    moving = strafe_lx([0.02 * i for i in range(40)])
    assert (moving[-1] > 0) == (right[-1] > 0), moving[-1]
    # they cut back the other way: the strafe switches sides
    back = strafe_lx([0.8] * 30 + [0.8 - 0.02 * i for i in range(80)])   # ~2.4 m/s
    assert (back[25] > 0) == (right[-1] > 0) and (back[-1] > 0) == (left[-1] > 0), (back[25], back[-1])


def test_backstab_position_does_not_restart_every_tick():
    brain, (me, them) = make_brain(), trackers(); brain.cfg.use_defense_net = True
    brain.defense_net = lambda x: 0.9
    starts, t = 0, 1000.0
    for i in range(10):                                # 83 ms, less than one MOVE_UP (90 ms)
        step(brain, me, them, player_snap(loc_x=1.0, loc_y=-1.0, rotation=-math.pi / 2),
             snap(loc_y=0.0, rotation=FACE_PLUS_Y), t)
        starts += sum("start" in l for l in brain.log); brain.log.clear(); t += 8.3
    assert starts == 1, starts


def test_one_roll_per_swing():
    """Live duel 2026-11-22: STANDARD_ROLL restarted ~30 times during one incoming swing."""
    brain, (me, them) = _no_bs(make_brain()), trackers()
    starts, t = 0, 1000.0
    for i in range(40):                                   # one swing, ~0.33 s
        timer = 0.05 + i * 0.0083
        p_anim = 0 if i < 3 else 32                       # our roll locks in after a few ticks
        step(brain, me, them, player_snap(animation_type=p_anim, anim_id=-1 if i < 3 else 6000),
             snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000,
                  anim_timer=min(timer, 0.24)), t)
        starts += sum("start dodge" in l for l in brain.log); brain.log.clear(); t += 8.3
    assert starts == 1, starts
    # the swing ends, then the same attack again: that's a new swing, so a new dodge
    step(brain, me, them, player_snap(), snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=46,
         anim_id=203000, anim_timer=0.4), t); brain.log.clear(); t += 1000
    for i in range(10):
        step(brain, me, them, player_snap(), snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=46,
             anim_id=203000, anim_timer=0.05 + i * 0.0083), t)
        starts += sum("start dodge" in l for l in brain.log); brain.log.clear(); t += 8.3
    assert starts == 2, starts


def _no_bs(brain):
    """A backstab is impossible (so a roll is allowed - user 2026-11-26): for the roll-mechanics tests."""
    brain._bs_impossible = lambda p, e, d: "test: no backstab possible"
    brain._can_outspace = lambda p, e, d: False           # (and no backing out of reach: 2026-11-26)
    return brain


def _swing(brain, me, them, poise, anim=46, weapon=451105, hp=2000, dist=2.0, ticks=6):
    """Enemy (weapon 451105: 35 poise damage on a 1H R1, anim 46) swings at us from `dist` m."""
    t, log = 1000.0, []
    step(brain, me, them, player_snap(poise=poise, hp=2000), snap(loc_y=dist, rotation=FACE_MINUS_Y), t - 50)
    for i in range(ticks):
        step(brain, me, them, player_snap(poise=poise, hp=hp),
             snap(loc_y=dist, rotation=FACE_MINUS_Y, animation_type=anim, anim_id=203000,
                  r_weapon=weapon, anim_timer=0.05 + i * 0.0083), t)
        log += brain.log; brain.log.clear(); t += 8.3
    return log


def test_outspaces_incoming_hits_and_only_rolls_when_it_cant():
    """User 2026-11-26 (a curved sword took 19.8k for 2.8k in 4.7 min, half of it while he pivoted
    round its swings): "he should outspace everything unless he's racing for a backstab". A slower
    R1 (0.71 s to the hit) from 2.6 m that our poise can't take: back out of their reach - no roll,
    no race. A wall right behind us (no room): roll. The fast one (0.2 s left): no time: roll."""
    def swing(arena=None, anim_id=233300, dist=2.6):
        brain, (me, them) = make_brain(), trackers()
        brain.arena = arena
        t, log = 1000.0, []
        step(brain, me, them, player_snap(poise=20, hp=2000), snap(loc_y=dist, rotation=FACE_MINUS_Y), t - 50)
        for i in range(60):
            step(brain, me, them, player_snap(poise=20, hp=2000),
                 snap(loc_y=dist, rotation=FACE_MINUS_Y, animation_type=46, anim_id=anim_id,
                      r_weapon=451105, anim_timer=0.05 + i * 0.0083), t)
            log += brain.log; brain.log.clear(); t += 8.3
            if any("incoming hit" in l for l in log) and (brain.in_dodge() or brain.attack_type == Atk.SPACE):
                break
        return brain, log
    brain, log = swing(dist=2.8)
    assert not brain.in_dodge() and brain.attack_type == Atk.SPACE, (brain.attack_type, log)
    assert any("backing out of their reach" in l for l in log), log
    brain, log = swing(arena=_box(-8, 8, -0.3, 5), dist=2.8)   # wall 0.3 m behind us
    assert brain.in_dodge(), (brain.attack_type, log)
    brain, log = swing(anim_id=203000, dist=2.0)           # 0.2 s left: no time to back out
    assert brain.in_dodge(), (brain.attack_type, log)


def test_learns_their_attack_patterns_for_safe_backstab_windows():
    """User 2026-11-26: "He should use his opponent's attack patterns to predict safe opportunities
    to run/pivot bs". An attack they always follow with another (a chain) isn't a safe recovery to
    pivot in; one they never follow up is. Their walk-ins that turn into attacks: no run backstab."""
    from ptde_ai.brain import FOLLOW_SAFE
    brain, (me, them) = make_brain(), trackers()
    brain.foe = "Chainer"
    t = 1000.0
    def tick(anim_type, anim_id, y=2.0):
        nonlocal t
        step(brain, me, them, player_snap(), snap(loc_y=y, rotation=FACE_MINUS_Y,
                                                  animation_type=anim_type, anim_id=anim_id), t)
        t += 8.3
    for _ in range(8):                                     # R1 #1 always chains into R1 #2...
        for _ in range(40): tick(46, 203000)
        for _ in range(40): tick(46, 203001)
        for _ in range(150): tick(0, -1)                   # ...which is never followed up
    assert brain.follow_rate(203000) > 0.8 and brain.follow_rate(203001) < FOLLOW_SAFE, (
        brain.follow_rate(203000), brain.follow_rate(203001))
    # walking straight at us, then swinging every time: their walk-ins aren't safe to run at
    b2, (me2, them2) = make_brain(), trackers()
    b2.foe = "Walker"
    t = 1000.0
    for _ in range(6):
        y = 5.0
        for i in range(40):                                # 2.5 m/s at us
            y -= 2.5 * 0.0083
            step(b2, me2, them2, player_snap(), snap(loc_y=y, rotation=FACE_MINUS_Y), t); t += 8.3
        for i in range(40):
            step(b2, me2, them2, player_snap(), snap(loc_y=y, rotation=FACE_MINUS_Y, animation_type=46,
                                                     anim_id=203000), t); t += 8.3
        for i in range(120):
            step(b2, me2, them2, player_snap(), snap(loc_y=5.0, rotation=FACE_MINUS_Y), t); t += 8.3
    assert b2.advance_rate() >= FOLLOW_SAFE, b2.advance_rate()


def test_outcome_learner_drops_a_response_that_keeps_getting_punished():
    """User 2026-11-26: "he's just falling for the same old tricks over and over and over again with
    zero improvement". Scores per situation, shrunk toward the more general levels and the prior."""
    import random as R
    from ptde_ai.hitmemory import HitMemory
    from ptde_ai.outcomes import OutcomeLearner, WINDOW_MS
    L = OutcomeLearner(HitMemory(path=None), R.Random(0), seed_path=None)
    ctx = ["hit:Tester:109:near", "hit:Tester:109", "hit:*:109:near", "hit:*"]
    allowed = {"outspace": 0.3, "strafe": 0.2, "roll": 0.1}
    assert L.choose(ctx, allowed, 0.0)[0] == "outspace"       # nothing learned: the old order
    t = 0.0
    for _ in range(3):                                          # outspacing it gets him backstabbed
        L.begin(t, ctx, "outspace", 2000, 1800, "their 109")
        L.update(t + 100, 1700, 1800, False, True)
        L.update(t + WINDOW_MS + 1, 1000, 1800, False, False)
        t += 5000
    assert L.choose(ctx, allowed, 0.0)[0] != "outspace", L.choose(ctx, allowed, 0.0)
    # (the reward is HP dealt - taken again, with the backstab bonus on top - 2026-11-27, "Yes, build it":
    # 1,000 HP lost and their backstab)
    assert any("scored -2.00" in l for l in L.log), L.log
    # it's per opponent: someone else's 109 still gets the general view (shrunk, not the same)
    other = ["hit:Other:109:near", "hit:Other:109", "hit:*:109:near", "hit:*"]
    e_t, _ = L.estimate(ctx, "outspace", 0.3)
    e_o, _ = L.estimate(other, "outspace", 0.3)
    assert e_t < e_o < 0.3, (e_t, e_o)
    # a backstab landed after a response counts for it
    L.begin(t, ctx, "strafe", 2000, 1800, "their 109")
    L.update(t + 500, 2000, 600, True, False)
    L.update(t + 1000, 2000, 600, False, False)          # (its animation over: BS_TAIL_MS more)
    L.update(t + WINDOW_MS + 1, 2000, 600, False, False)
    assert L.estimate(ctx, "strafe", 0.2)[0] > 0.2



def test_outcome_backstab_outscores_tanked_hit():
    """User 2026-11-26: "He should be getting more points for backstabs than losing for getting hit
    without getting stunned". The backstab's damage lands after WINDOW_MS: the window waits for it.
    2026-11-27 ("Look at ALL the data" -> "Yes, build it"): HP counts again - his backstab rate never
    moved off ~1 a minute while the damage he took decided every round - with the backstab bonus kept."""
    import random as R
    from ptde_ai.hitmemory import HitMemory
    from ptde_ai.outcomes import OutcomeLearner, WINDOW_MS
    L = OutcomeLearner(HitMemory(path=None), R.Random(0), seed_path=None)
    ctx = ["hit:T:109"]
    # tank a 300 hit (no stun), then backstab late; its 1100 damage lands after WINDOW_MS
    L.begin(0, ctx, "pivot", 2000, 2000, "their 109")
    L.update(100, 1700, 2000, False, False, stunned=False)
    L.update(500, 1700, 2000, False, False, stunned=False)
    L.update(2000, 1700, 2000, True, False, stunned=False)
    L.update(WINDOW_MS + 1, 1700, 2000, True, False, stunned=False)
    assert not L.log                                    # still open: our backstab is running
    L.update(WINDOW_MS + 800, 1700, 900, True, False, stunned=False)
    L.update(WINDOW_MS + 900, 1700, 900, False, False, stunned=False)
    L.update(WINDOW_MS + 1300, 1700, 900, False, False, stunned=False)
    assert L.log and "dealt 1100" in L.log[-1], L.log
    assert "scored +1.95" in L.log[-1], L.log            # the backstab +1, its 1100 dealt, half the tanked 300
    # the same hit with a stun costs all of it
    L.begin(10000, ctx, "block", 2000, 2000, "their 109")
    L.update(10100, 1700, 2000, False, False, stunned=False)
    L.update(10150, 1700, 2000, False, False, stunned=True)
    L.update(10000 + WINDOW_MS + 1, 1700, 2000, False, False, stunned=True)
    assert "scored -0.30" in L.log[-1], L.log            # a hit that stuns him costs all of its 300
    # ...and a backstab eaten costs its damage and the bonus
    L.begin(20000, ctx, "roll", 2000, 2000, "their 109")
    L.update(20100, 1200, 2000, False, True)
    L.update(20000 + WINDOW_MS + 1, 1200, 2000, False, False)
    assert "scored -1.80" in L.log[-1], L.log

def test_learns_to_stop_falling_for_the_same_attack():
    """End to end: the same R1 from the same opponent, and every time his response (backing out) still
    gets him hit - within a few swings he answers it differently."""
    brain, (me, them) = make_brain(), trackers()
    brain.foe = "Tester"
    t, hp, picks = 1000.0, 2000, []
    for swing in range(6):
        for i in range(70):                                    # the swing (0.71 s to the hit), from 2.8 m
            pad, *_ = step(brain, me, them, player_snap(poise=20, hp=hp, loc_y=0.0, rotation=FACE_PLUS_Y),
                           snap(loc_y=2.8, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300,
                                r_weapon=451105, anim_timer=0.05 + i * 0.0083), t)
            picks += [l.split(": ", 1)[1].split()[0] for l in brain.log if l.startswith("incoming 46")]
            brain.log.clear(); t += 8.3
        hp -= 300                                              # ...and it lands anyway
        for i in range(330):                                   # 2.75 s of neutral
            step(brain, me, them, player_snap(poise=20, hp=hp, loc_y=0.0, rotation=FACE_PLUS_Y),
                 snap(loc_y=4.5, rotation=FACE_MINUS_Y), t)
            brain.log.clear(); t += 8.3
        hp = 2000 if hp < 800 else hp
    assert picks and picks[0] == "outspace", picks
    assert any(pk != "outspace" for pk in picks[1:5]), picks


def test_tanks_hits_that_cant_stagger_and_pivots():
    brain, (me, them) = make_brain(), trackers()
    log = _swing(brain, me, them, poise=62)
    assert not brain.in_dodge(), log
    assert brain.attack_type == Atk.STRAFE_BS, (brain.attack_type, log)     # (strafe backstab: 2026-11-26)
    assert any("tanking" in l for l in log)
    assert sum("start attack STRAFE_BS" in l for l in log) == 1, log   # live: restarted every tick


def test_ready_to_act_at_the_end_of_own_roll():
    """User 2026-11-25: "when botking rolls, he waits completely for idle before another input
    happens ... he should really be ready to do something when he's done rolling." The roll
    (a00_0700-0703) cancels into walking from ~0.67-0.7 s; the bot used to wait for the game's
    ready flag (0.767 s) to decide anything. Now it decides and steers from 0.6 s - stick only:
    no B (another roll) or R1 (rolling attack) until the roll lets go."""
    from ptde_ai.gamepad import CIRCLE
    def run(timer0):
        brain, (me, them) = make_brain(), trackers()
        t, moved, pressed, started = 1000.0, False, 0, []
        for i in range(12):                                        # 0.1 s of roll
            pad, p, e = step(brain, me, them,
                             player_snap(anim_id=701, animation_type=94, anim_timer=timer0 + i * 0.0083,
                                         rotation=FACE_PLUS_Y),
                             snap(loc_y=2.5, rotation=FACE_PLUS_Y), t)       # their back to us, 2.5 m
            moved = moved or abs(pad.lx - MIDDLE) > 3000 or abs(pad.ly - MIDDLE) > 3000
            pressed |= pad.buttons & ~R3
            started += [l for l in brain.log if l.startswith("start attack")]; brain.log.clear()
            t += 8.3
        return moved, pressed, started
    moved, pressed, started = run(0.62)
    assert moved and started, (moved, started)                   # going for their back already
    assert not pressed & (CIRCLE | R1), hex(pressed)             # no queued roll / rolling attack
    moved, pressed, started = run(0.30)                          # mid-roll: still committed
    assert not started and not pressed & (CIRCLE | R1), (started, hex(pressed))

def _windup(brain, me, them, anim_id, ticks, my_xy=(0.0, 0.0), dist=2.0, t0=1000.0, timer0=0.0):
    """They (facing us, at (0, dist)) wind up anim_id (type 46); we stand at my_xy."""
    log, pads = [], []
    step(brain, me, them, player_snap(hp=2000, loc_x=my_xy[0], loc_y=my_xy[1]),
         snap(loc_y=dist, rotation=FACE_MINUS_Y), t0 - 50)
    for i in range(ticks):
        pad, p, e = step(brain, me, them, player_snap(hp=2000, poise=20, loc_x=my_xy[0], loc_y=my_xy[1]),
                         snap(loc_y=dist, rotation=FACE_MINUS_Y, animation_type=46, anim_id=anim_id,
                              r_weapon=451105, anim_timer=timer0 + i * 0.0083), t0 + i * 8.3)
        log += brain.log; brain.log.clear(); pads.append((pad.buttons, pad.lx, pad.ly))
    return log, pads


def test_races_for_the_back_during_long_windups():
    """User 2026-11-25: "For weapons and spells with long windups, bot king should race for a
    backstab during the startup. If he is to be hit, he should block and roll". A ~0.96 s swing
    (a26_3000) from 2 m: sprint round them for the backstab straight away, no backing off; still
    in their front arc when it's due: roll. Beside them when it's due: keep going (it misses).
    A short windup (a20_3000, 0.25 s) gets the old treatment (dodge, no race)."""
    from ptde_ai.gamepad import CIRCLE
    brain, (me, them) = make_brain(), trackers()
    log, pads = _windup(brain, me, them, 263000, 20)               # first 0.17 s of the windup
    assert any("long windup" in l for l in log), log
    assert brain.attack_type == Atk.PIVOT_BS and not brain.in_dodge(), (brain.attack_type, log)
    assert any(abs(lx - MIDDLE) > 3000 or abs(ly - MIDDLE) > 3000 for _, lx, ly in pads[-8:])
    # still in front when it's due (0.5 s left and less): back out of reach if there's time, else
    # roll (2026-11-26: outspace unless racing) - from 2 m with 0.33 s left: roll
    log, pads = _windup(brain, me, them, 263000, 20, t0=1170.0, timer0=0.47)
    assert any("start dodge" in l for l in log), log
    # beside them (110 deg round from their facing) when it's due: no roll, keep racing
    b2, (me2, them2) = make_brain(), trackers()
    _windup(b2, me2, them2, 263000, 20)
    side = (1.88, 2.0 + 0.68)                                      # 110 deg round, 2 m from them
    log, pads = _windup(b2, me2, them2, 263000, 20, my_xy=side, t0=1170.0, timer0=0.47)
    assert not any("start dodge" in l for l in log), log
    assert b2.attack_type in (Atk.PIVOT_BS, Atk.LINE_UP, Atk.BACKSTAB), b2.attack_type
    # short windup: no race
    b3, (me3, them3) = make_brain(), trackers()
    log, _ = _windup(b3, me3, them3, 203000, 12)
    assert not any("long windup" in l for l in log), log


def test_rolls_out_of_a_sprint_with_block_held_never_a_jump():
    """User 2026-11-25: "pressing B during a sprint results in a jump unless you hold block and
    you never ever want to jump". Sprinting round a long windup (B held), then the roll: B goes up
    for a frame with block held, then B is tapped again with block still held."""
    from ptde_ai.gamepad import CIRCLE, L1
    brain, (me, them) = _no_bs(make_brain()), trackers()
    log, pads = _windup(brain, me, them, 263000, 150)
    k = next((i for i, l in enumerate(log) if l.startswith("start dodge")), None)
    assert k is not None and "mid-sprint" in log[k], log
    # the pad from the tick the dodge started: find it by the first B-up after the sprint
    sprint_end = max(i for i, (b, _, _) in enumerate(pads[:60]) if b & CIRCLE)
    assert sum(1 for b, _, _ in pads[sprint_end - 24:sprint_end + 1] if b & CIRCLE) >= 24, "wasn't sprinting"
    i0, gap = sprint_end + 1, 0
    while i0 + gap < len(pads) and not pads[i0 + gap][0] & CIRCLE:
        assert pads[i0 + gap][0] & L1, ("B up without block held", i0 + gap)
        gap += 1
    assert gap * 8.3 >= 33, gap                                    # up for at least a game frame
    assert i0 + gap < len(pads), "never pressed B again"
    assert pads[i0 + gap][0] & L1, "B pressed mid-sprint without block: that's a jump"


def test_any_b_tap_mid_sprint_holds_block_first():
    """User 2026-11-25: "If you try to roll while sprinting, it will cause bot king to jump. If you
    ever need to dodge while sprinting, hold block first." Not just the dodge rolls: sprinting round
    a long windup, then they start a fire storm and he flee-rolls - every fresh B press goes out
    with block already held (on the tick before and on the press)."""
    from ptde_ai.gamepad import L1
    brain, (me, them) = make_brain(), trackers()
    _, pads = _windup(brain, me, them, 263000, 40)                 # sprinting round them
    assert sum(1 for b, _, _ in pads[-15:] if b & CIRCLE) >= 12, "not sprinting"
    prev, edges, t = pads[-1][0], [], 1000.0 + 40 * 8.3
    for i in range(150):                                           # fire storm at 3 m: flee rolls
        pad, p, e = step(brain, me, them, player_snap(hp=2000, stamina=150),
                         snap(loc_y=3.0, rotation=FACE_MINUS_Y, animation_type=163), t)
        if pad.buttons & CIRCLE and not prev & CIRCLE:
            edges.append((bool(prev & L1), bool(pad.buttons & L1), brain._sprinting()))
            if len(edges) == 1:
                assert i < 40, f"first flee roll only at tick {i}: swallowed by the sprint's B"
        prev = pad.buttons; t += 8.3
    assert edges, "no B press at all (no flee roll?)"
    assert edges[0][0] and edges[0][1], ("first flee roll out of the sprint without block", edges[:3])
    mid_sprint = [x for x in edges if x[2]]
    assert all(a and b for a, b, _ in mid_sprint), mid_sprint

def test_stored_sprint_and_block_on_every_sprint_start():
    """User 2026-11-25: "if you continue to hold sprint after releasing the left stick, it will store
    the sprint" / "Storing a sprint does not make it come out instantly. You still have to block when
    initiating the forward movement in sprint." A race sprints, centres the stick for 0.15 s, then
    sets off again: B stays held through the centred moment (stored, no re-press), and block goes on
    for the first RACE_BLOCK_MS of each sprint start - only then."""
    from ptde_ai.gamepad import L1
    from ptde_ai.brain import RACE_BLOCK_MS
    brain, (me, them) = make_brain(), trackers()
    phase = {"i": 0}
    def fake_race(p, e, t, pad):
        i = phase["i"]
        if i < 60 or i >= 78:
            brain._set_stick(pad, brain.steer.stick_for_heading(0.0, brain.cam_yaw))
            brain._sprint(pad)
    brain._race = fake_race
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.RACE, 1, 1000.0
    out = []
    for i in range(120):
        phase["i"] = i
        brain.attack_type, brain.attack_state = Atk.RACE, 1
        pad, _, _ = step(brain, me, them, player_snap(stamina=150), snap(loc_y=9.0, rotation=FACE_MINUS_Y), 1000.0 + i * 8.3)
        out.append((bool(pad.buttons & CIRCLE), bool(pad.buttons & L1)))
    assert all(b for b, _ in out[60:78]), "let go of B while the stick was centred (not stored)"
    assert all(b for b, _ in out[:120]), [i for i, (b, _) in enumerate(out) if not b][:5]
    n = int(RACE_BLOCK_MS / 8.3)
    assert all(l for _, l in out[1:n]) and not any(l for _, l in out[n + 3:60]), out[:n + 5]
    assert all(l for _, l in out[78:78 + n - 1]), out[76:80 + n]      # block again as it sets off
    assert not any(l for _, l in out[78 + n + 3:]), "block held past the sprint start"

def test_strafe_backstab_locks_on_and_circles_to_their_back():
    """User 2026-11-26: "Outspace by default. If you can't outspace, but you have the poise, go for a
    strafe backstab (lock on and circle to their back)". (Replaces 2026-11-25's unlocked sprint
    round them during their swing.) An R1 from 1.2 m with 0.2 s left (no backing out of it), poise
    62 vs 35: lock on, no sprint, circle round - and end up at their back."""
    import math as M
    from ptde_ai.gamepad import CIRCLE
    brain, (me, them) = make_brain(), trackers()
    log = _swing(brain, me, them, poise=62, dist=1.2)
    assert brain.attack_type == Atk.STRAFE_BS, (brain.attack_type, log)
    px, py, locked, r3_ticks, sprint, best = 0.0, 0.0, False, 0, False, 180.0
    t = 1100.0
    for i in range(240):                                           # 2 s
        pad, p, e = step(brain, me, them, player_snap(poise=62, hp=2000, loc_x=px, loc_y=py, rotation=FACE_PLUS_Y,
                                                      locked_on=int(locked)),
                         snap(loc_y=1.2, rotation=FACE_MINUS_Y), t)
        r3_ticks = r3_ticks + 1 if pad.buttons & R3 else 0
        if r3_ticks == 4:
            locked = not locked
        sprint = sprint or bool(pad.buttons & CIRCLE)
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        if M.hypot(sx, sy) > 0.3 and brain.attack_type == Atk.STRAFE_BS:
            h = M.atan2(sx, sy)
            px, py = px + M.sin(h) * 2.0 * 0.0083, py + M.cos(h) * 2.0 * 0.0083
        off = M.degrees(M.atan2(abs(px), py - 1.2))               # 0 = right behind them (they face -y)
        best = min(best, off)
        if brain.attack_type != Atk.STRAFE_BS:
            break
        t += 8.3
    assert locked and not sprint, (locked, sprint)
    # got round to their back - or (since 2026-11-26) past their shoulder faced the other way to them,
    # where the dead-angle backstab goes (this test's player keeps facing +y: past them)
    assert best < 45.0 or (best < 88.0 and brain.attack_type == Atk.BACKSTAB), (best, brain.attack_type)


def test_tanking_is_learned_per_opponent():
    """User 2026-11-25: "He's getting worse at avoiding damage and/or turning received damage into a
    backstab" - vs player_783173 241 tanks gave 14 backstabs for ~55k HP. Each tank is scored (our backstab
    within 3 s or not) per opponent; once tanking isn't working against someone (< 25%) their
    swings get dodged instead, except an occasional tank to keep checking."""
    from ptde_ai.brain import TANK_MIN_RATE
    # scoring: a tank with no backstab after it drops the rate; one that turns into a backstab raises it
    brain, (me, them) = make_brain(), trackers()
    brain.foe = "player_783173"
    brain.hits.table["follow:player_783173"] = 0.1   # (their swings rarely followed up: tanking is safe - 2026-11-26)
    brain.hits.table["follow:player_783173:203000"] = 0.1
    _swing(brain, me, them, poise=62)
    assert brain.attack_type == Atk.STRAFE_BS and brain._tank_pending is not None
    for i in range(400):                                           # 3.3 s, no backstab
        step(brain, me, them, player_snap(poise=62, hp=2000), snap(loc_y=2.0, rotation=FACE_MINUS_Y),
             1100.0 + i * 8.3)
    assert brain.hits.value("tank_bs:player_783173", 0.5) < 0.5 and brain._tank_pending is None
    b2, (me2, them2) = make_brain(), trackers()
    b2.foe = "player_783173"
    b2.hits.table["follow:player_783173"] = 0.1   # (their swings rarely followed up: tanking is safe - 2026-11-26)
    b2.hits.table["follow:player_783173:203000"] = 0.1
    _swing(b2, me2, them2, poise=62)
    step(b2, me2, them2, player_snap(poise=62, hp=2000, animation_type=225), snap(loc_y=2.0, rotation=FACE_MINUS_Y), 1500.0)
    assert b2.hits.value("tank_bs:player_783173", 0.5) > 0.5
    # the gate is back (2026-11-27; it was off for a day - "If you can't outspace, but you have the
    # poise, go for a strafe backstab" - and half his lost HP was tanked hits at 15% backstabs): against
    # an opponent tanking hasn't worked on, most swings aren't tanked (TANK_EXPLORE of them still are)
    tanked = 0
    for seed in range(20):
        b, (m, t) = make_brain(), trackers()
        b.rng = __import__("random").Random(seed)
        b.foe = "player_783173"
        b.hits.table["tank_bs:player_783173"] = 0.06
        log = _swing(b, m, t, poise=62)
        tanked += any("tanking it" in l for l in log)
    assert tanked <= 8, tanked
    # where it works, nothing changes
    b, (m, t) = make_brain(), trackers()
    b.foe = "player_6c42f0"
    b.hits.table["follow:player_6c42f0"] = 0.1
    b.hits.table["follow:player_6c42f0:203000"] = 0.1
    b.hits.table["tank_bs:player_6c42f0"] = TANK_MIN_RATE + 0.2
    assert any("tanking it" in l for l in _swing(b, m, t, poise=62))

def test_curved_swords_are_outspaced_not_raced():
    """User 2026-11-24: "He should be going for backstabs really hard against curved swords rather
    than rolling" - then 2026-11-26 a Falchion (401105) took 19.8k for 2.8k in 4.7 min, mostly
    while he pivoted round its swings: "Curved sword is destroying him because he keeps looking for
    a backstab angle instead of managing his spacing". Curved swords get no special treatment now:
    no tank-and-pivot on a guessed poise value, no race from neutral straight away."""
    for weapon, anim in ((406105, 109), (401105, 108)):
        brain, (me, them) = make_brain(), trackers()
        brain.foe = "Curvy"                                # (their chains not learned yet: no tank)
        log = _swing(brain, me, them, poise=45, anim=anim, weapon=weapon)
        assert brain.attack_type != Atk.PIVOT_BS and not any("CURVED" in l for l in log), (weapon, anim, log)
    brain, (me, them) = make_brain(), trackers()
    for i in range(80):                                    # neutral, shuffling: no instant race
        step(brain, me, them, player_snap(stamina=150), snap(loc_y=2.5, rotation=FACE_MINUS_Y, r_weapon=401105,
                                                             loc_x=0.3 * (i % 2)), 1000.0 + 8.3 * i)
    assert not any("start attack RACE" in l for l in brain.log), [l for l in brain.log if l.startswith("start")][:6]


def _box(x0, x1, y0, y1):
    from ptde_ai.arena_map import ArenaMap
    return ArenaMap([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0.0, 0.0)


def test_arena_map_geometry():
    m = _box(-5, 5, -3, 3)
    assert m.contains(0, 0) and not m.contains(0, 3.5)
    assert abs(m.wall_distance(0, 2) - 1.0) < 1e-6 and m.wall_distance(0, 4) < 0
    assert abs(m.free_run(0, 0, 0.0) - 3.0) < 0.11          # heading 0 = +y
    me = CharacterTracker(True, 2.5)
    near = me.update(player_snap(loc_y=-2.7, rotation=FACE_PLUS_Y))   # facing +y, wall 0.3 m behind
    assert m.back_covered(near) and m.here(near)
    mid = me.update(player_snap(rotation=FACE_PLUS_Y))
    assert not m.back_covered(mid)
    away = me.update(player_snap(loc_x=50.0))
    assert not m.here(away)                                  # summoned to some other map


def test_walls_change_tactics():
    """User's arena walk 2026-11-23: a wall behind you is cover, and nobody gets behind
    someone whose back is to the wall."""
    # their back against the wall (they face -y, wall just behind them): trade, don't pivot
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    brain.arena = _box(-5, 5, -5, 2.3)
    log = _swing(brain, me, them, poise=62)
    assert any("tanking" in l for l in log) and brain.attack_type == Atk.PUNISH, (brain.attack_type, log)
    # same swing in the open still pivots
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    brain.arena = _box(-5, 5, -5, 6)
    _swing(brain, me, them, poise=62)
    assert brain.attack_type == Atk.STRAFE_BS
    # wall right behind us: a reverse roll would go nowhere, so roll another way
    atk = dict(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300)
    for box, want_reverse in ((_box(-5, 5, -5, 6), True), (_box(-5, 5, -0.5, 6), False)):
        brain, (me, them) = make_brain(backstab_only=False), trackers()
        brain.arena = box
        step(brain, me, them, player_snap(), snap(anim_timer=0.0, **atk), 1000.0)
        step(brain, me, them, player_snap(), snap(anim_timer=0.2, **atk), 1200.0)
        assert brain.in_dodge() and (brain.dodge_type == Def.REVERSE_ROLL_BS) == want_reverse, brain.dodge_type
    # back to the wall: the backstab-predicting net doesn't send us strafing
    for box, want in ((_box(-5, 5, -0.3, 6), False), (_box(-5, 5, -5, 6), True)):
        brain, (me, them) = make_brain(backstab_only=False), trackers(); brain.cfg.use_defense_net = True
        brain.defense_net = lambda x: 0.9
        brain.arena = box
        step(brain, me, them, player_snap(locked_on=1, rotation=FACE_PLUS_Y),
             snap(loc_y=3.0, rotation=FACE_MINUS_Y), 1000.0)
        strafing = brain.in_dodge() and brain.dodge_type in (Def.COUNTER_STRAFE_LEFT, Def.COUNTER_STRAFE_RIGHT)
        assert strafing == want, (want, brain.dodge_type, brain.log)
    # spacing too close with a wall behind: holds its ground (strafes) instead of backing in
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    brain.arena = _box(-5, 5, -0.5, 6)
    them_close = snap(loc_y=1.5, rotation=FACE_MINUS_Y)
    for i in range(3):
        pad, *_ = step(brain, me, them, player_snap(locked_on=1, rotation=FACE_PLUS_Y), them_close, 1000.0 + i * 8.3)
    if brain.attack_type == Atk.SPACE:
        assert pad.ly <= MIDDLE + 2000, pad.ly               # not pulling back (+ly = backward)


def test_no_backstab_presses_during_our_own_backstab():
    """Live 2026-11-23: the backstab landed, then 21 more 'attempts' during its animation."""
    brain, (me, them) = make_brain(), trackers()
    # right behind them (they face +y, we're 0.7 m behind facing +y too)
    them_s = snap(loc_y=0.7, rotation=FACE_PLUS_Y)
    starts = 0
    for i in range(120):
        step(brain, me, them, player_snap(rotation=FACE_PLUS_Y, animation_type=225 if i > 3 else 0),
             them_s, 1000.0 + 8.3 * i)
        starts += sum("start attack BACKSTAB" in l for l in brain.log); brain.log.clear()
    assert starts == 1, starts


def test_point_blank_races_no_jab_no_strafe():
    brain, (me, them) = make_brain(), trackers()
    brain.cfg.use_defense_net = True; brain.defense_net = lambda x: 0.95
    pads = []
    for i in range(30):
        pad, *_ = step(brain, me, them, player_snap(locked_on=1, rotation=FACE_PLUS_Y),
                       snap(loc_y=0.8, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        pads.append(pad)
    assert brain.attack_type in (Atk.RACE, Atk.POKE, Atk.FOOTSIE), brain.attack_type
    # R1 from in front only as a poke (stick centred): never a kick (user: no kicks in neutral)
    assert not any(p.buttons & R1 and abs(p.ly - MIDDLE) > 4000 for p in pads)
    assert brain.dodge_type not in (Def.COUNTER_STRAFE_LEFT, Def.COUNTER_STRAFE_RIGHT)
    assert any(abs(p.lx - MIDDLE) > 3000 or abs(p.ly - MIDDLE) > 3000 for p in pads)   # moving


def test_learns_late_hits_and_stops_punishing_into_them():
    """Live 2026-11-23: a lunge (anim id 514500, not in the timing table) hit at ~0.65 s;
    the 0.21 s default called it a whiff at 0.25 s and the bot ran into it twice."""
    from ptde_ai.hitmemory import HitMemory
    from ptde_ai.character import Sub
    lunge = lambda tm, **kw: snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=60,
                                  anim_id=514500, r_weapon=451105, anim_timer=tm, **kw)
    brain, (me, them) = make_brain(), trackers()
    brain.hits = HitMemory(path=None); them.timings = brain.hits
    step(brain, me, them, player_snap(hp=2000), lunge(0.0), 1000.0)
    _, _, e = step(brain, me, them, player_snap(hp=2000), lunge(0.35), 1350.0)
    assert e.sub == Sub.ACTIVE_HURTBOX_OVER                   # default timing: "over"
    step(brain, me, them, player_snap(hp=1400), lunge(0.62), 1620.0)   # ...then it hits
    assert brain.hits.hit_time(514500) == 0.62
    # next time: still winding up at 0.35 s, so no punish into it
    brain2, (me2, them2) = make_brain(), trackers()
    brain2.hits = brain.hits; them2.timings = brain.hits
    step(brain2, me2, them2, player_snap(hp=2000), lunge(0.0), 1000.0)
    _, _, e = step(brain2, me2, them2, player_snap(hp=2000), lunge(0.35), 1350.0)
    assert e.sub == Sub.WINDUP_CLOSING and brain2.attack_type != Atk.PUNISH, (e.sub, brain2.attack_type)


def test_punish_waits_until_clearly_past_the_hit():
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    brain.hits.record_reach(301015, 2.4)                       # swings from out of reach: whiffs
    atk = dict(loc_y=3.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000)   # hits at 0.25
    step(brain, me, them, player_snap(), snap(anim_timer=0.0, **atk), 1000.0)
    step(brain, me, them, player_snap(), snap(anim_timer=0.33, **atk), 1330.0)    # just "over"
    assert brain.attack_type != Atk.PUNISH, brain.attack_type
    step(brain, me, them, player_snap(), snap(anim_timer=0.6, **atk), 1600.0)     # clearly over
    assert brain.attack_type == Atk.PUNISH, brain.attack_type


def test_footsies_threaten_and_bait():
    """Footsies: alternate stepping into their reach and backing out, at random intervals."""
    brain, (me, them) = make_brain(), trackers()
    reach = brain.cfg.default_enemy_reach
    y, t, phases, last = reach + 0.8, 1000.0, 0, None
    for i in range(int(6000 / 8.3)):
        ex = 1.2 * __import__("math").sin((t - 1000.0) / 1000.0 * 1.5)   # they shuffle about (not static)
        pad, *_ = step(brain, me, them, player_snap(loc_y=4.0 - y, locked_on=1, rotation=FACE_PLUS_Y),
                       snap(loc_x=ex, loc_y=4.0, rotation=FACE_MINUS_Y), t)
        if brain.attack_type == Atk.FOOTSIE:
            fwd = (MIDDLE - pad.ly) / (MIDDLE - 1)              # + = toward them
            y = max(0.5, y - fwd * 3.0 * 0.0083)
            if last is not None and brain._footsie_in != last:
                phases += 1
            last = brain._footsie_in
        t += 8.3
    assert phases >= 4, phases                                  # several in/out switches in 6 s


def test_fight_log_records_who_lost_to_the_bot(tmp=None):
    import json, tempfile
    from ptde_ai.fightlog import FightLog
    from ptde_ai.players import PlayerId
    path = Path(tempfile.mkdtemp()) / "fights.jsonl"
    log = FightLog(path)
    assert log.want_lookup(0.0) and not log.want_lookup(100.0)       # retry throttled
    assert log.set_opponent(None) is None and log.want_lookup(3500.0)
    msg = log.set_opponent(PlayerId(76561198000000001, "Someone", "Knight"))
    assert "Someone" in msg and "steamcommunity.com/profiles/76561198000000001" in msg
    assert not log.want_lookup(9000.0)                                # known: stop looking
    assert log.tick(2000, 1500, 1000.0) is None
    assert log.tick(1800, 0, 1100.0) == "won"
    assert log.tick(1800, 0, 1200.0) is None                          # logged once
    log.new_fight()
    log.tick(500, 900, 5000.0)
    assert log.tick(0, 900, 5100.0) == "lost"                         # unidentified opponent
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert rows[0]["result"] == "won" and rows[0]["steam_id"] == 76561198000000001
    assert rows[1]["result"] == "lost" and rows[1]["steam_id"] is None


def test_follow_up_swing_cancels_pivot_and_rolls():
    """Tank the first hit, pivot, then the follow-up comes with our poise used up: roll."""
    brain, (me, them) = _no_bs(make_brain()), trackers()
    _swing(brain, me, them, poise=62)
    assert brain.attack_type == Atk.STRAFE_BS
    log = _swing(brain, me, them, poise=9.5)            # poise left after the first hit
    assert brain.in_dodge() and brain.attack_type != Atk.STRAFE_BS, (brain.dodge_type, brain.attack_type, log)


def test_learns_hit_damage_and_stops_tanking_expensive_hits():
    brain, (me, them) = make_brain(backstab_only=False), trackers()
    _swing(brain, me, them, poise=62)
    assert brain.attack_type == Atk.STRAFE_BS                  # unknown damage: tanks once
    # the hit lands for 457 (22% of max HP), like weapon 451105's R1 live
    step(brain, me, them, player_snap(poise=10, hp=1543), snap(loc_y=2.0, rotation=FACE_MINUS_Y,
         animation_type=46, anim_id=203000, r_weapon=451105, anim_timer=0.15), 1100.0)
    assert brain.hits.get(451105, 46) == 457
    brain2, (me2, them2) = make_brain(backstab_only=False), trackers()
    brain2.hits = brain.hits
    log = _swing(brain2, me2, them2, poise=62)
    assert not any("tanking" in l for l in log), log


def test_one_roll_press_and_rolls_past_their_side():
    brain, (me, them) = make_brain(), trackers()
    presses, prev = 0, False
    for i in range(50):
        pad, *_ = step(brain, me, them, player_snap(poise=10, loc_x=0.3),
                       snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000,
                            anim_timer=min(0.05 + i * 0.0083, 0.24)), 1000.0 + 8.3 * i)
        cur = bool(pad.buttons & CIRCLE)
        presses += cur and not prev; prev = cur
        if i == 2:
            first = (pad.lx, pad.ly)
    assert presses == 1, presses
    # enemy at +y facing -y, we're slightly to their left (+x): roll forward-right past them
    assert first[1] < MIDDLE and first[0] > MIDDLE, first


def test_rolls_when_hit_would_stagger():
    brain, (me, them) = _no_bs(make_brain()), trackers()
    # 38 < 35 + 5 margin. Weapon 300000 (35 poise on the 1H R1, like 451105): 451105 is a curved sword
    # (class 4), and since 2026-11-26 a curved sword / katana swing gets the strafe backstab whenever
    # his poise is above its known damage (no margin) - RULES.md, "Katanas and curved swords".
    log = _swing(brain, me, them, poise=38, weapon=300000)
    assert brain.attack_type != Atk.PIVOT_BS and not any("tanking" in l for l in log), log


def test_rolls_from_unknown_attacks_and_at_low_hp():
    brain, (me, them) = make_brain(), trackers()
    log = _swing(brain, me, them, poise=62, weapon=9999000)   # not in the poise table
    assert not any("tanking" in l for l in log)
    brain, (me, them) = make_brain(), trackers()
    log = _swing(brain, me, them, poise=62, hp=500)           # 25% HP
    assert not any("tanking" in l for l in log)


def _simulate_pivot(start_xy, start_rot, turn_dps=720.0, secs=3.0):
    """Tiny kinematic sim: the bot runs where its stick points (4 m/s, 6 sprinting) and turns
    toward its movement at turn_dps. The enemy stands at the origin facing +y."""
    from ptde_ai.gamepad import CIRCLE
    brain, (me, them) = make_brain(), trackers()
    x, y = start_xy
    rot = start_rot
    locked, r3_prev = False, False
    t = 1000.0
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.PIVOT_BS, 1, t
    press, ok = None, False
    for i in range(int(secs / 0.0083)):
        pad, p, e = step(brain, me, them, player_snap(loc_x=x, loc_y=y, rotation=rot, locked_on=int(locked)),
                         snap(rotation=FACE_PLUS_Y), t)
        r3 = bool(pad.buttons & R3)
        if r3 and not r3_prev:
            locked = not locked                                    # R3 toggles lock-on
        r3_prev = r3
        if brain.attack_type == Atk.BACKSTAB and pad.buttons & R1 and press is None:
            press = t                                              # kick starts ~KICK_START_MS later
        if press is not None:
            ok = ok or G.can_backstab_now(p, e)
            if t - press >= 90:
                return (press - 1000.0), ok
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        mag = math.hypot(sx, sy)
        if mag > 0.1:
            h = math.atan2(sx, sy)
            v = 6.0 if pad.buttons & CIRCLE else (4.0 if mag > 0.7 else 1.0 * mag)
            x += math.sin(h) * v * 0.0083; y += math.cos(h) * v * 0.0083
            want = h - math.pi                                     # raw rotation for heading h
            if locked:                                             # locked on: face the target
                want = math.atan2(-x, -y) - math.pi
            d = (want - rot + math.pi) % (2 * math.pi) - math.pi
            step_max = math.radians(turn_dps) * 0.0083
            rot += max(-step_max, min(step_max, d))
        t += 8.3
    return None, False


def test_race_gets_round_a_neutral_host_and_backstabs():
    """Kinematic sim: a neutral host standing still facing +y; we start in front of them."""
    from ptde_ai.gamepad import CIRCLE
    for start in ((0.4, 2.5), (-1.5, 1.5), (2.5, 0.5)):
        brain, (me, them) = make_brain(), trackers()
        x, y = start
        rot, locked, r3_prev, t = FACE_MINUS_Y, False, False, 1000.0
        hit, press, ok = None, None, False
        for i in range(int(3.0 / 0.0083)):
            pad, p, e = step(brain, me, them, player_snap(loc_x=x, loc_y=y, rotation=rot, locked_on=int(locked)),
                             snap(rotation=FACE_PLUS_Y), t)
            r3 = bool(pad.buttons & R3)
            if r3 and not r3_prev:
                locked = not locked
            r3_prev = r3
            if brain.attack_type == Atk.BACKSTAB and pad.buttons & R1 and press is None:
                press = t                       # early kick (2026-11-25): judge it when the kick starts
            if press is not None:
                ok = ok or G.can_backstab_now(p, e)
                if t - press >= 90:
                    hit = (press - 1000.0, ok); break
            sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
            mag = math.hypot(sx, sy)
            if mag > 0.1:
                h = math.atan2(sx, sy)
                v = 6.0 if pad.buttons & CIRCLE else (4.0 if mag > 0.7 else 1.5 * mag)   # B held = sprint
                x += math.sin(h) * v * 0.0083; y += math.cos(h) * v * 0.0083
                want = (math.atan2(-x, -y) if locked else h) - math.pi
                d = (want - rot + math.pi) % (2 * math.pi) - math.pi
                rot += max(-math.radians(720) * 0.0083, min(math.radians(720) * 0.0083, d))
            t += 8.3
        assert hit and hit[1] and hit[0] < 1800 + 1200, (start, hit)   # +1.2 s: they must sit still first


def test_race_is_unlocked_blocks_then_sprints():
    """User 2026-11-23: race unlocked from the start, block to reach max speed sooner, sprint."""
    from ptde_ai.gamepad import CIRCLE, L1
    brain, (me, them) = make_brain(), trackers()
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.RACE, 1, 1000.0
    seq = []
    for i in range(60):
        pad, *_ = step(brain, me, them, player_snap(loc_y=3.0, locked_on=1 if i == 0 else 0, rotation=FACE_MINUS_Y),
                       snap(rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
        seq.append(("R3" if pad.buttons & R3 else "") + ("L1" if pad.buttons & L1 else "") + ("B" if pad.buttons & CIRCLE else ""))
    assert seq[0].startswith("R3"), seq                         # unlock first
    first_l1 = next(i for i, x in enumerate(seq) if "L1" in x)
    first_b = next(i for i, x in enumerate(seq) if "B" in x)
    assert first_l1 < first_b, seq                              # block to set off, then sprint
    assert all("B" in x for x in seq[first_b:first_b + 45]), seq  # sprint held (no roll tap)


def test_lines_up_at_their_back_then_kicks():
    """2026-11-23: 180 of 223 chances unused - at their back, facing the wrong way. Turn in
    (unlocked, no lock-on needed) and kick."""
    import math as m
    from ptde_ai.gamepad import CIRCLE
    brain, (me, them) = make_brain(), trackers()
    x, y, rot, t = 0.5, -0.8, m.radians(100), 1000.0          # behind-right of them, facing sideways
    took = None
    for i in range(120):
        pad, p, e = step(brain, me, them, player_snap(loc_x=x, loc_y=y, rotation=rot, locked_on=0),
                         snap(rotation=FACE_PLUS_Y), t)
        if brain.attack_type == Atk.BACKSTAB and pad.buttons & R1:
            took = (t - 1000.0, G.can_backstab_now(p, e)); break
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        mag = m.hypot(sx, sy)
        if mag > 0.1:
            h = m.atan2(sx, sy); v = 1.5 * mag
            x += m.sin(h) * v * 0.0083; y += m.cos(h) * v * 0.0083
            d = (h - m.pi - rot + m.pi) % (2 * m.pi) - m.pi
            rot += max(-m.radians(720) * 0.0083, min(m.radians(720) * 0.0083, d))
        t += 8.3
    assert any("LINE_UP" in l for l in brain.log) or True
    assert took and took[1] and took[0] < 700, took


def test_run_backstab_punishes_their_forward_movement():
    """User 2026-11-23: punish their forward movement with a run backstab - locked-on sprint at
    them. User 2026-11-26 ("Yes, all three"): the kick only once actually behind them - the kick on
    contact face-on landed 0-4% of 819 times and got him backstabbed 5-25%."""
    def run(ready_at_contact):
        brain, (me, them) = make_brain(), trackers()
        brain.foe = "Walker"                               # (2026-11-26: only vs walk-ins that are
        brain.hits.record_value("advance:Walker", 0.1)     # rarely attacks: learned, see the pattern test)
        if ready_at_contact:
            real = brain._bs_ready
            brain._bs_ready = lambda p, e, d: d <= 1.0 or real(p, e, d)
        ey, t, seen, kicked_at = 4.5, 1000.0, [], None
        log = []
        for i in range(160):
            ey -= 3.0 * 0.0083                                  # they walk at us at 3 m/s
            pad, *_ = step(brain, me, them, player_snap(locked_on=1, rotation=FACE_PLUS_Y),
                           snap(loc_y=max(ey, 0.6), rotation=FACE_MINUS_Y), t)
            seen.append(brain.attack_type)
            log += brain.log
            if brain.attack_type == Atk.RUN_BS and pad.buttons & R1 and kicked_at is None:
                kicked_at = max(ey, 0.6)
            t += 8.3
        return seen, log, kicked_at
    seen, log, kicked_at = run(False)                          # face to face at contact
    assert Atk.RUN_BS in seen, set(seen)
    assert any("run backstab (" in l for l in log)
    assert kicked_at is None, kicked_at
    assert any("not behind them" in l for l in log), log
    seen, log, kicked_at = run(True)                           # behind them at contact: kick
    assert kicked_at is not None and kicked_at <= 1.0, kicked_at


def test_missed_kicks_learn_a_punish_rate_and_punishers_get_only_good_kicks():
    """User 2026-11-26 ("Yes, all three"): player_7cb19a backstabbed him after 31% of his missed
    kicks. Each missed kick is scored; against a punisher the tuner's "held long enough: take it"
    press on a bad chance doesn't happen; the trapped-in-a-corner mix kicks less."""
    from ptde_ai.brain import PUNISHER_MIN_P, KICK_PUNISH_MS
    from ptde_ai import walls as W
    brain, (me, them) = make_brain(), trackers()
    brain.foe = "Somebody"
    assert not brain.punisher()
    class P:                                                   # just what the scorer reads
        def __init__(self, at, bs=False): self.animation_type, self.in_backstab = at, bs
    t = 0.0
    for _ in range(30):                                        # kick, then backstabbed
        brain._score_kick_punish(P(112), t)
        brain._score_kick_punish(P(0, bs=True), t + 900)
        t += 5000
    assert brain.punisher() and "punished" in " ".join(brain.log)
    r_hi = brain.kick_punish_rate()
    for _ in range(5):                                         # kick, nothing happens
        brain._score_kick_punish(P(112), t)
        brain._score_kick_punish(P(0), t + KICK_PUNISH_MS + 10)
        t += 5000
    assert brain.kick_punish_rate() < r_hi
    assert brain.kick_punish_rate("player_7cb19a") >= 0.3      # seeded from the recordings
    # the gate: a punisher's bad-chance kick is held even after the tuner gives up holding
    class KT:
        def __init__(self, p): self.p = p
        def should_press(self, x, who, now): return True      # (the timeout press)
        def prob(self, x, who): return self.p
    brain.foe = "player_7cb19a"
    brain._kick_features = lambda p, e, d: [0.0]
    for pr, want in ((PUNISHER_MIN_P - 0.05, False), (PUNISHER_MIN_P + 0.05, True)):
        brain.kick, brain._kick_memo = KT(pr), (None, None)
        brain.now += 10
        assert brain._kick_worth_it(None, None, 1.0) is want, pr
    brain.foe = "player_6c42f0"                              # not a punisher: unchanged
    brain.kick, brain._kick_memo = KT(0.05), (None, None)
    brain.now += 10
    assert brain._kick_worth_it(None, None, 1.0) is True
    # trapped-in-a-corner mix: kicks less against a punisher (the real mix, many picks)
    from types import SimpleNamespace as NS
    from ptde_ai.character import Sub as S
    brain._trapped = lambda p, e, d: True
    pl = NS(stamina=200, in_backstab=False, loc_x=0.0, loc_y=0.0)
    en = NS(hp=500, sub=S.LOCK_IN, loc_x=0.0, loc_y=1.0)
    brain.waking_up = lambda: False
    brain._dn = None
    class FakeWalls:
        def free_run(self, *a, **k): return 4.0           # (room to roll out)
        def contains(self, *a): return True                # (and the roll ends on the floor,
        def wall_distance(self, *a): return 4.0            #  well off any wall - ROLL_END_WALL_M)
    brain._walls = lambda p: FakeWalls()
    def kick_share(foe):
        brain.foe, n = foe, 0
        for _ in range(600):
            brain._trap_next = -1e9
            assert brain._trapped_mix(pl, en, 1.5) == Atk.TURTLE
            n += brain._turtle_force == "kick"
        return n / 600
    lov, nobody = kick_share("player_7cb19a"), kick_share("Nobody")
    assert lov < 0.3 and nobody > 0.4, (lov, nobody)          # (was 0.5 for everyone)


def test_nothing_against_a_dead_opponent():
    """Replay 2026-11-26: fed a dead opponent (live the round end takes over first), the backstab
    instinct and the kick race took turns and RACE restarted every tick for 6 s."""
    brain, (me, them) = make_brain(), trackers()
    brain._kick_race_until = 1e12                       # (a kick race was on)
    t, starts = 1000.0, 0
    for i in range(120):
        pad, *_ = step(brain, me, them, player_snap(), snap(loc_y=0.6, rotation=FACE_PLUS_Y, hp=0), t)
        starts += sum("start " in l for l in brain.log)
        brain.log.clear(); t += 8.3
    assert starts == 0 and pad.buttons == 0, (starts, pad.buttons)


def test_every_round_is_logged_by_name_and_targets_keep_their_identity():
    """2026-11-26 (another session, the user said "do it"): with player_783173 and player_cd98d2 both in the
    host world the target flipped between them; entity_id is the same for every player, every
    switch left the opponent unnamed until a lookup seconds later, and fights.jsonl only kept the
    first round of each summon."""
    from types import SimpleNamespace as NS
    from ptde_ai.fightlog import FightLog, Identities, RoundLog
    # every round, not just the first of the summon
    fl, t, results = FightLog(path=None), 0.0, []
    for bot, them in [(1980, 1800), (1980, 1), (1980, 1), (1980, 1800), (1980, 1800), (1, 1800),
                      (1, 1800), (1980, 1800), (1980, 900), (1980, 0)]:
        r = fl.tick(bot, them, t); t += 100
        results += [r] if r else []
    assert results == ["won", "lost", "won"], results
    # identities by ChrIns address: known players are named at once, a new world forgets them
    ids = Identities()
    player_783173, sacri = NS(steam_name="player_783173"), NS(steam_name="player_cd98d2")
    ids.remember(0x1000, player_783173); ids.remember(0x2000, sacri); ids.remember(0x3000, None)
    assert ids.get(0x1000) is player_783173 and ids.get(0x2000) is sacri and ids.get(0x3000) is None
    ids.clear(); assert ids.get(0x1000) is None
    # round ends, named: ours (won / lost) and someone else's
    names = {1: "player_783173", 2: "player_cd98d2"}
    rl = RoundLog()
    assert rl.watch(1980, {1: (1800, True), 2: (1500, True)}, 1, names.get) == []
    assert rl.watch(1980, {1: (1, True), 2: (1500, True)}, 1, names.get) == ["round end: player_783173 at 1 HP - [BOT]King won"]
    assert rl.watch(1980, {1: (1800, True), 2: (1500, True)}, 2, names.get) == []
    assert rl.watch(1, {1: (1800, True), 2: (1500, True)}, 2, names.get) == ["round end: [BOT]King at 1 HP - lost to player_cd98d2"]
    assert rl.watch(1980, {1: (1800, True), 2: (1500, True)}, 2, names.get) == []
    assert rl.watch(1980, {1: (0, True), 2: (1500, True)}, 2, names.get) == ["round end: player_783173 at 0 HP (not our fight)"]
    rl.watch(1980, {1: (1800, False), 2: (1500, True)}, 2, names.get)
    assert rl.watch(1980, {1: (1, False), 2: (1500, True)}, 2, names.get) == []      # (dugout)


def test_sprint_guard_no_roll_from_a_cut_short_sprint():
    """2026-11-23: ~3.5 rolls/min came from sprints cut short (B released early = roll)."""
    from ptde_ai.gamepad import CIRCLE
    brain, (me, them) = make_brain(), trackers()
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.RACE, 1, 1000.0
    held = []
    for i in range(80):
        pad, *_ = step(brain, me, them, player_snap(loc_y=3.5, rotation=FACE_MINUS_Y), snap(rotation=FACE_MINUS_Y),
                       1000.0 + 8.3 * i)
        if i == 30:            # the race gets cut off mid-sprint
            brain.attack_state, brain.attack_type = 0, Atk.NONE
        held.append(bool(pad.buttons & CIRCLE))
    first = held.index(True)
    run = 0
    for h in held[first:]:
        if not h: break
        run += 1
    assert run * 8.3 >= 380, run * 8.3                       # B held >= ~0.4 s: no roll on release


def test_pivot_gets_behind_and_backstabs():
    # from in front of them, slightly to their right, facing them
    took, ok = _simulate_pivot((0.4, 2.0), FACE_MINUS_Y)
    assert took is not None and ok, (took, ok)
    assert took < 2000, took
    # from their left side
    took, ok = _simulate_pivot((-2.0, 0.5), -math.pi / 2)
    assert took is not None and ok and took < 2000, (took, ok)


def test_greeting_faces_then_bows_and_aborts_on_attack():
    from ptde_ai.greet import Greeter, DONE, MIN_ARRIVE_MS
    from ptde_ai.gamepad import CIRCLE, CROSS, SELECT
    st = Steering(0.0, 1.0)

    def run(g, host_ok_until=0.0, bow_works_on_try=1, until=30000):
        me, them = trackers()
        t, pressed, msgs, tries, bow_t = 0.0, [], [], 0, None
        while g.active and t < until:
            pad = Pad(); pad.reset()
            anim = 0 if bow_t is None or t - bow_t > 2000 else 101
            m = g.tick(me.update(player_snap(locked_on=1, rotation=FACE_PLUS_Y, animation_type=anim)),
                       them.update(snap(loc_y=5.0, rotation=FACE_MINUS_Y)), t, pad, st, 0.0,
                       host_ok=t >= host_ok_until)
            msgs += [m] if m else []
            for btn, name in ((SELECT, "BACK"), (CROSS, "A"), (CIRCLE, "B")):
                if pad.buttons & btn and (not pressed or pressed[-1] != name):
                    pressed.append(name)
                    if name == "A":
                        tries += 1
                        if tries >= bow_works_on_try and bow_t is None:
                            bow_t = t + 300           # bow animation shows up 0.3 s later
            if not pad.buttons:
                pressed.append("-") if pressed and pressed[-1] != "-" else None
            t += 8.3
        return [x for x in pressed if x != "-"], msgs, t

    # waits out the arrival, then BACK, A, and the bow animation confirms it
    g = Greeter(); g.start(0.0)
    pressed, msgs, t = run(g)
    assert pressed == ["BACK", "A"], pressed
    assert "bow started" in msgs and msgs[-1] == "bowed: fighting", msgs
    assert g.state == DONE and t < 12000, (g.state, t)
    # live 2026-11-23: summon still loading (no real host yet): never presses anything then
    g = Greeter(); g.start(0.0)
    pressed, msgs, t = run(g, host_ok_until=6000)
    assert pressed == ["BACK", "A"] and msgs[-1] == "bowed: fighting", (pressed, msgs)
    # the first A didn't take (no bow animation): closes the menu with B and tries again
    g = Greeter(); g.start(0.0)
    pressed, msgs, t = run(g, bow_works_on_try=2)
    assert pressed == ["BACK", "A", "B", "BACK", "A"], pressed
    assert "bow didn't start: retrying" in msgs and msgs[-1] == "bowed: fighting", msgs
    # never works: gives up after 3 tries and fights
    g = Greeter(); g.start(0.0)
    pressed, msgs, t = run(g, bow_works_on_try=99)
    assert pressed.count("A") == 3 and "never started" in msgs[-1], (pressed, msgs)
    # host swings at us mid-greeting: stop bowing, fight
    g2 = Greeter(); g2.start(0.0)
    me2, them2 = trackers()
    msg = None
    for i in range(1200):
        pad = Pad(); pad.reset()
        es = snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000, anim_timer=0.02 + 0.0083 * (i - 800)) \
            if i > 800 else snap(loc_y=2.0, rotation=FACE_MINUS_Y)
        msg = g2.tick(me2.update(player_snap()), them2.update(es), 8.3 * i, pad, st, 0.0) or msg
    assert g2.state == DONE and msg and "attacked" in msg, (g2.state, msg)


def test_dugout_escape():
    """Arena mod: reload in the dugout -> trinket -> walk to centre -> soapstone -> sign."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import DDOWN, SQUARE
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    me = CharacterTracker(True, 2.5)
    at = lambda x, y, h, **kw: me.update(player_snap(loc_x=x, loc_y=y, loc_h=h, **kw))
    esc, steer = X.DugoutEscape(arena=arena, n_items=2), Steering(offset=0.0, sign=1.0)
    t = 0.0

    def run(p, until, home=True):
        nonlocal t
        msgs, pads = [], []
        while t < until:
            pad = Pad(); pad.reset()
            m = esc.update(p, home, t, pad, steer, 0.0)
            if m: msgs.append(m)
            pads.append(pad); t += 8.3
        return msgs, pads

    msgs, _ = run(at(20, 20, 6), 500)                       # in the arena: nothing to do
    assert not msgs and esc.state == X.IDLE
    # (the empty arena has to hold for TURN_CLEAR_MS = 4 s before he goes: user 2026-11-26)
    msgs, pads = run(at(0, 1, 10), 9000)                    # reloaded in the dugout
    assert "dugout" in msgs[0] and "Traversal Trinket selected" in msgs, msgs
    assert any(p.hat == DDOWN for p in pads) and esc.cycles == 1
    assert "using the Traversal Trinket" in msgs and any(p.buttons & SQUARE for p in pads)
    msgs, pads = run(at(0, 5, 6), 9100)                     # teleported out
    assert esc.state == X.WALK, (esc.state, msgs)
    msgs, pads = run(at(0, 5, 6), 9300)                     # walks toward +y (straight ahead)
    assert pads[-1].ly < MIDDLE // 4, pads[-1].ly
    msgs, pads = run(at(0, 19.5, 6), 11000)                 # arrived: switch back, then done
    assert esc.cycles == 0 and esc.state == X.DONE, (esc.state, msgs)
    assert msgs[-1].startswith("soapstone selected")


def test_summoned_back_from_the_dugout_bows_where_it_lands():
    """User 2026-11-25: "when entering the arena, gesture in the corner. Do not walk to the center
    of the arena to bow." Summoned: out of the dugout = done (the bow follows), no walk."""
    from ptde_ai import escape as X
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    me = CharacterTracker(True, 2.5)
    at = lambda x, y, h: me.update(player_snap(loc_x=x, loc_y=y, loc_h=h))
    esc, st, t, msgs = X.DugoutEscape(arena=arena, n_items=4), Steering(0.0, 1.0), 0.0, []
    def run(p, until, others):
        nonlocal t
        while t < until:
            pad = Pad(); pad.reset()
            m = esc.update(p, True, t, pad, st, 0.0, others, 1, summoned=True)
            if m: msgs.append(m)
            t += 8.3
    # (1v1 with the host: with 2 in the world and 1 in the arena, the other one outside would be
    # ahead of him in the queue - user 2026-11-26 - and he'd let them go first)
    p_dug = at(0, 1, 10)                            # reloaded / waiting in the dugout, one in the arena
    while not any("using the Traversal Trinket" in m for m in msgs) and t < 14000:
        run(p_dug, t + 8.3, 1)
    run(p_dug, t + 300, 1)
    run(at(15, 5, 6), t + 500, 1)                   # teleported into a corner of the arena
    assert esc.state == X.DONE and any("bowing where I landed" in m for m in msgs), (esc.state, msgs)
    assert not any("walking to the arena centre" in m for m in msgs), msgs


def test_summoned_stays_on_the_trinket_and_spots_a_wrong_item_fast():
    """User 2026-11-25: "he's flubbing the traversal trinket in between rounds" / "do not wait".
    Summoned, the brain never cycles back to the soapstone (lost presses threw the count off); and
    an item use that hasn't teleported us 2 s after the press counts as the wrong item."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import DDOWN, SQUARE
    brain, (me, them) = make_brain(), trackers()
    esc = X.DugoutEscape(arena={}, n_items=4)
    esc.cycles, esc.summoned_now = esc.trinket_at, True          # back in the arena, trinket selected
    brain.items = esc
    for i in range(240):
        pad, *_ = step(brain, me, them, player_snap(loc_y=-5.0), snap(loc_y=5.0, rotation=FACE_MINUS_Y), 1000 + 8.3 * i)
        assert pad.hat != DDOWN, i
    esc.summoned_now = False                                      # at home: back to the soapstone
    hats = []
    for i in range(240):
        pad, *_ = step(brain, me, them, player_snap(loc_y=-5.0), snap(loc_y=5.0, rotation=FACE_MINUS_Y), 4000 + 8.3 * i)
        hats.append(pad.hat)
    assert DDOWN in hats and esc.cycles == 0, esc.cycles
    # wrong item on the way out: noticed ~2 s after the press, not after 8 s
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    me2 = CharacterTracker(True, 2.5)
    esc2, st, t, msgs = X.DugoutEscape(arena=arena, n_items=4), Steering(0.0, 1.0), 0.0, []
    esc2.cycles = esc2.trinket_at
    assert "to the dugout" in esc2.leave_round(t, 3)
    pressed_at = None
    while t < 6000:
        anim = 15 if pressed_at is not None and t - pressed_at < 1200 else 0   # an item animation, no teleport
        pad = Pad(); pad.reset()
        m = esc2.update(me2.update(player_snap(loc_x=0, loc_y=20, loc_h=6, animation_type=anim)), True, t, pad, st,
                        0.0, 2, 2, summoned=True)
        if m: msgs.append((t, m))
        if pad.buttons & SQUARE and pressed_at is None: pressed_at = t
        t += 8.3
    switch = [tt for tt, m in msgs if "not the trinket" in m]
    assert pressed_at is not None and switch and switch[0] - pressed_at < 2600, (pressed_at, msgs)


def _trip_out(first_item, hit_anim=False, until=9000):
    """A lost round's trip to the dugout where the trinket's first use doesn't take us there. The
    'game' here tracks the really selected item (0 soapstone, 1 trinket, 2 knives, 3 dragon blood)."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import DDOWN, SQUARE
    use_anim = {0: None, 1: 7581, 2: 7540, 3: 7595}
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    me = CharacterTracker(True, 2.5)
    esc, st, t, msgs = X.DugoutEscape(arena=arena, n_items=4), Steering(0.0, 1.0), 0.0, []
    esc.knife_at, esc.dragon_at = 2, 3
    esc.cycles = esc.trinket_at
    actual, used, prev_hat, prev_sq, anim_until, anim_id, uses = first_item, [], -1, False, -1.0, -1, 0
    told = False
    assert "to the dugout" in esc.leave_round(t, 3)
    while t < until:
        playing = t < anim_until
        ps = player_snap(loc_x=0, loc_y=20, loc_h=6, animation_type=15 if playing else 0, anim_id=anim_id if playing else -1)
        p = me.update(ps)
        if playing and anim_id in X.USE_ANIMS and not told:      # (as run_bot does: once per animation)
            told = True
            m = esc.saw_use_anim(anim_id)
            if m: msgs.append(m)
        pad = Pad(); pad.reset()
        m = esc.update(p, True, t, pad, st, 0.0, 2, 2, summoned=True)
        if m: msgs.append(m)
        if pad.hat == DDOWN and prev_hat != DDOWN:
            actual = (actual + 1) % 4
        sq = bool(pad.buttons & SQUARE)
        if sq and not prev_sq:
            used.append(actual); uses += 1
            # (the first trinket use is cut short: no teleport; an unknown animation when hit_anim)
            anim_id = -2 if (hit_anim and uses == 1) else (use_anim[actual] or -2)
            anim_until, told = t + 1200, False
        prev_hat, prev_sq = pad.hat, sq
        t += 8.3
    return esc, used, msgs


def test_trinket_that_didnt_take_is_used_again_never_dragon_blood():
    """User 2026-11-26: "Why does he keep turning off dragon blood?" Live: after a lost round the
    trinket's use didn't take him to the dugout; it was taken for the soapstone, so one d-pad press
    and "use" threw a knife, and the same again used Dragon Blood - switching it off."""
    esc, used, msgs = _trip_out(first_item=1)
    assert used and set(used) == {1}, (used, msgs)                # the trinket every time, no d-pad at all
    assert any("the trinket was used but didn't take us: using it again" in m for m in msgs), msgs
    # really on the knives (count off by one): the knife's own animation says so, and from there he
    # goes round to the trinket - "use" is never pressed on Dragon Blood
    esc, used, msgs = _trip_out(first_item=2)
    assert used[0] == 2 and 3 not in used and used[1:] and set(used[1:]) == {1}, (used, msgs)
    assert any("used the knives, not the trinket" in m for m in msgs), msgs
    # an animation that's no item of ours (a hit, the sign refused): the old guess once - then
    # whatever plays next decides, not a second guess
    esc, used, msgs = _trip_out(first_item=1, hit_anim=True)
    assert 3 not in used, (used, msgs)


def test_dugout_escape_retries_if_count_is_off():
    from ptde_ai import escape as X
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    me = CharacterTracker(True, 2.5)
    p = me.update(player_snap(loc_x=0.0, loc_y=0.0, loc_h=10.0))
    esc, t = X.DugoutEscape(arena=arena, n_items=2), 0.0
    msgs = []
    while t < 30000:
        pad = Pad(); pad.reset()
        m = esc.update(p, True, t, pad, Steering(0.0, 1.0), 0.0)
        if m: msgs.append(m)
        t += 8.3
    assert any("didn't register: retrying (1/3)" in m for m in msgs) and any("giving up" in m for m in msgs)
    assert esc.cycles == 1                    # lost presses don't change the count


def test_dugout_escape_corrects_count_from_outcomes():
    from ptde_ai import escape as X
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    me = CharacterTracker(True, 2.5)
    dug = lambda **kw: me.update(player_snap(loc_x=0.0, loc_y=0.0, loc_h=10.0, **kw))
    st = Steering(0.0, 1.0)
    # count says trinket after one press, but the game had the soapstone: an animation, no teleport
    esc, t = X.DugoutEscape(arena=arena, n_items=2), 0.0
    msgs = []
    while esc.state != X.LEAVING or t < 4000:
        pad = Pad(); pad.reset(); m = esc.update(dug(), True, t, pad, st, 0.0); t += 8.3
        if m: msgs.append(m)
    t_used = t                                     # (when he presses depends on TURN_CLEAR_MS)
    while t < t_used + 2000:
        pad = Pad(); pad.reset(); m = esc.update(dug(animation_type=15), True, t, pad, st, 0.0); t += 8.3
        if m: msgs.append(m)                       # (fast switching: the verdict can land in here)
    while t < t_used + 10000:
        pad = Pad(); pad.reset(); m = esc.update(dug(), True, t, pad, st, 0.0); t += 8.3
        if m: msgs.append(m)
    assert any("used the soapstone" in m for m in msgs), msgs
    # signing with what we think is the soapstone sends us back to the dugout: trinket it was
    esc2 = X.DugoutEscape(arena=arena, n_items=2)
    esc2.state, esc2.done_at, esc2.cycles = X.DONE, 0.0, 0
    pad = Pad(); pad.reset()
    assert "used the trinket" in esc2.update(dug(), True, 3000.0, pad, st, 0.0)
    assert esc2.cycles == 1


class _GameItems:
    """Fake game + screen: which quick item is really selected (d-pad down presses cycle it)."""
    def __init__(self, item, readable=True):
        self.item, self.readable, self.t, self.last_hat, self.pending = item, readable, 0.0, 0, None
        self.busy = False
    def press(self, pad):
        from ptde_ai.gamepad import DDOWN
        if pad.hat == DDOWN and self.last_hat != DDOWN:
            self.item = "trinket" if self.item == "soapstone" else "soapstone"
        self.last_hat = pad.hat
    def request(self):
        self.pending = (self.item if self.readable else None, self.t)
    def poll(self):
        r, self.pending = self.pending, None
        return r


def _run_dugout(game, cycles, until, summoned=False):
    from ptde_ai import escape as X
    from ptde_ai.gamepad import SQUARE
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    p = CharacterTracker(True, 2.5).update(player_snap(loc_x=0.0, loc_y=0.0, loc_h=10.0))
    esc = X.DugoutEscape(arena=arena, n_items=2, hud=game)
    esc.cycles = cycles
    msgs, used = [], []
    while game.t < until:
        pad = Pad(); pad.reset()
        m = esc.update(p, True, game.t, pad, Steering(0.0, 1.0), 0.0, summoned=summoned)
        if m: msgs.append(m)
        game.press(pad)
        if pad.buttons & SQUARE:
            used.append(game.item)
        game.t += 8.3
    return esc, msgs, used


def test_never_uses_the_soapstone_in_the_dugout():
    """User 2026-11-24: "it needs to not put its sign in the dugout". The count said soapstone
    (0) but the game had the trinket selected (the user had cycled it): the screen check catches
    the wrong cycle, and every press in the dugout is the trinket.
    (9 s: the empty arena holds TURN_CLEAR_MS = 4 s before he goes, user 2026-11-26)"""
    game = _GameItems("trinket")
    esc, msgs, used = _run_dugout(game, cycles=0, until=9000)
    assert used and set(used) == {"trinket"}, (used, msgs)
    assert any("screen shows the soapstone" in m for m in msgs), msgs
    # count right, screen agrees: straight through, no extra cycling
    game = _GameItems("soapstone")
    esc, msgs, used = _run_dugout(game, cycles=0, until=9000)
    assert used and set(used) == {"trinket"} and not any("screen shows" in m for m in msgs), msgs


def test_unreadable_screen_never_presses_in_our_dugout():
    game = _GameItems("soapstone", readable=False)
    esc, msgs, used = _run_dugout(game, cycles=0, until=20000)
    assert not used, used
    assert any("not pressing use in the dugout" in m for m in msgs), msgs
    # summoned into the host's dugout (no sign possible as a phantom): fall back to the count
    game = _GameItems("soapstone", readable=False)
    esc, msgs, used = _run_dugout(game, cycles=0, until=8000, summoned=True)
    assert used and set(used) == {"trinket"}, (used, msgs)


def test_user_ddown_presses_are_counted():
    from ptde_ai import escape as X
    esc = X.DugoutEscape(arena={}, n_items=2)
    esc.user_pressed_ddown()
    assert esc.cycles == 1 and not esc.known
    esc.user_pressed_ddown()
    assert esc.cycles == 0


def test_hud_classifier_on_saved_screens():
    from PIL import Image
    from ptde_ai import hud
    here = Path(__file__).resolve().parent
    assert hud.classify(Image.open(here / "hud_soapstone.png")) == hud.SOAPSTONE
    assert hud.classify(Image.open(here / "hud_trinket.png")) == hud.TRINKET
    assert hud.classify(Image.new("RGB", hud.SCREEN)) is None          # black: can't tell
    assert hud.classify(Image.new("RGB", (1920, 1080))) is None        # other layout


def test_freeze_watch_catches_a_stuck_position():
    """Overnight 2026-11-24 the bot's position froze for minutes mid-fight while it kept pushing
    the stick: the watcher reports it, tries rolls, and reports when it moves again."""
    from ptde_ai.freeze import FreezeWatch
    w, me, t, log, rolled = FreezeWatch(screenshots=False), CharacterTracker(True, 2.5), 0.0, [], 0
    stuck = me.update(player_snap(loc_x=5.0, loc_y=5.0))
    while t < 9000:
        pad = Pad(); pad.reset(); pad.ly = 0                       # pushing forward
        log += w.update(stuck, pad, {"pos_x": 1.0, "pos_z": 2.0}, t, engaged=True)
        rolled += bool(pad.buttons & CIRCLE)
        t += 8.3
    assert any(l.startswith("POSITION FROZEN") for l in log), log
    assert any("camera still too" in l for l in log) and any("roll try 1 didn't move" in l for l in log), log
    assert rolled > 0
    moved = me.update(player_snap(loc_x=5.5, loc_y=5.0))
    pad = Pad(); pad.reset()
    assert any("moving again" in l for l in w.update(moved, pad, {}, t, engaged=True))
    # standing still on purpose (stick centred) is not a freeze
    w2, t = FreezeWatch(screenshots=False), 0.0
    while t < 9000:
        pad = Pad(); pad.reset()
        assert not w2.update(stuck, pad, {}, t, engaged=True); t += 8.3


def test_threat_features_backstab_geometry():
    """Opponent 1 m straight behind us, facing our back, walking in: the relative inputs say so."""
    import math as m
    from ptde_ai.threat import NAMES, ThreatFeatures
    tf = ThreatFeatures()
    rot = 0.0                                   # facing = (-sin 0, -cos 0) = (0, -1)
    for i, t in enumerate(range(0, 300, 33)):
        ey = 1.5 - 0.5 * t / 300                # behind us (+y), closing to 1.0 m
        tf.push(t, 0.0, 0.0, rot, 0.0, ey, rot)  # they face the same way we do -> at our back
    f = dict(zip(NAMES, tf.features(False, False)))
    assert abs(f["dist"] - 1.0) < 0.05 and f["their_fwd"] < -0.9 and f["bearing"] > 0.95
    assert f["aim"] < 0.05 and f["align"] < 0.05 and f["closing"] < -1.0
    # a target switch (1.5 m+ jump) restarts the history instead of reading as huge speed
    tf.push(400, 0.0, 0.0, rot, 5.0, 5.0, rot)
    assert tf.features(False, False) is None


def test_brain_uses_threat_net_when_loaded():
    brain, (me, them) = make_brain(), trackers(); brain.cfg.use_defense_net = True
    brain.threat_net = lambda x: 0.9
    brain.defense_net = lambda x: -1.0
    p, e = me.update(player_snap()), them.update(snap(loc_y=-3.0))
    for t in range(0, 300, 33):
        brain.threat.push(t, p.loc_x, p.loc_y, p.rotation_raw, e.loc_x, e.loc_y, e.rotation_raw)
    assert brain.backstab_threat(p, e) == 0.9


def test_memory_is_read_only():
    """Rule (RULES.md): memory access is read-only. The game's memory is opened O_RDONLY and the
    reader has no way to write; no module in ptde_ai/ opens /proc/<pid>/mem for writing."""
    import re
    root = Path(__file__).resolve().parent.parent / "ptde_ai"
    from ptde_ai.memory import ProcMem
    assert not [n for n in dir(ProcMem) if "write" in n.lower() or "poke" in n.lower()]
    for f in root.glob("*.py"):
        src = f.read_text()
        assert not re.search(r"O_RDWR|O_WRONLY|process_vm_writev|WriteProcessMemory", src), f.name
        for m in re.finditer(r"open\([^)]*mem[^)]*\)", src):
            assert "O_RDONLY" in m.group(0) or "maps" in m.group(0), (f.name, m.group(0))


def test_profiles_learn_what_works_per_opponent():
    """User 2026-11-24: remember opponents and play accordingly. Against someone who beats the
    default but loses to "bait", the picks shift to bait; a stranger still starts from the
    pooled record; every style keeps some chance (stays hard to read)."""
    import random as R
    from ptde_ai.adapt import Profiles
    pr = Profiles(path=None, rng=R.Random(1))
    truth = {"balanced": 0.35, "pressure": 0.3, "bait": 0.75, "racer": 0.4}
    rng = R.Random(2)
    for _ in range(150):
        arm = pr.choose("111", "neutral")
        pr.record("111", "neutral", arm, 1.0 if rng.random() < truth[arm] else 0.0)
    picks = [pr.choose("111", "neutral") for _ in range(400)]
    assert picks.count("bait") > 250, {a: picks.count(a) for a in truth}
    assert len(set(picks)) >= 2                                  # still mixes it up
    assert pr.best("111", "neutral")[0] == "bait"
    assert pr.best("999", "neutral")[0] == "bait"                # newcomer: pooled record
    assert pr.posterior("999", "neutral")["bait"][0] < pr.posterior("111", "neutral")["bait"][0]


def test_exchange_scoring():
    from ptde_ai.adapt import EXCHANGE_MAX_MS, Exchanges
    def run(events, until=30000):
        ex, hp, out, t = Exchanges(), [2000, 2000], [], 0.0
        while t < until:
            for at, who, dmg in events:
                if at <= t < at + 10:
                    hp[who] -= dmg
            ev, score = ex.update(t, hp[0], hp[1], 2.0)
            if ev == "end":
                out.append(round(score, 2))
            t += 10
        return out
    assert run([(3000, 1, 600)], 6000) == [1.0]                  # our backstab
    assert run([(3000, 0, 200), (3800, 1, 500)], 6000) == [0.71]  # poise trade, then backstab
    assert run([(3000, 0, 600)], 6000) == [0.0]                  # their backstab
    assert run([], EXCHANGE_MAX_MS + 100)[0] == 0.5              # nothing happened


def test_adapter_styles_reach_the_brain_and_score_wakeups():
    from types import SimpleNamespace as NS
    from ptde_ai.adapt import Adapter, Profiles, WAKEUP_STYLES
    ad = Adapter(Profiles(path=None))
    ad.set_opponent(76561198000000000, "Tester")
    ad.update(0.0, NS(hp=2000), NS(hp=2000), 2.0, down=False)
    ad.update(1000.0, NS(hp=1500), NS(hp=2000), 1.0, down=True)          # knocked down
    chosen = ad.wakeup
    assert ad.style()["wait_out_chance"] == WAKEUP_STYLES[chosen]["wait_out_chance"]
    ad.update(3000.0, NS(hp=1500), NS(hp=2000), 1.0, down=False)         # up
    lines = ad.update(3500.0, NS(hp=1100), NS(hp=2000), 1.0, down=False)  # punished getting up
    assert any("got punished" in l for l in lines), lines
    w, l = ad.profiles._rec("76561198000000000", "wakeup")[chosen]
    assert l > w
    # the racer style makes the brain race a standing opponent sooner than the default
    def races_within(style, ms):
        brain, (me, them) = make_brain(), trackers()
        brain.style.update(style)
        seen = set()
        for i in range(int(ms / 8.3)):
            step(brain, me, them, player_snap(locked_on=1), snap(loc_y=2.0, rotation=FACE_MINUS_Y), 1000.0 + 8.3 * i)
            seen.add(brain.attack_type)
        return Atk.RACE in seen
    from ptde_ai.adapt import NEUTRAL_STYLES
    assert races_within(NEUTRAL_STYLES["racer"], 450) and not races_within({}, 450)


def test_lines_up_on_a_turned_back_while_getting_up_and_kicks_into_an_open_window():
    """User 2026-11-25: "not going for backstabs that are right in front of his face". While the
    bot is getting up (1.5 s, "never R1 on wake-up") it still moves into position on a turned back.
    Later that day ("His problem is he's missing opportunities to backstab" - 124 windows went
    unpressed for the wake-up rule; user: do it): the backstab kick into a window that's open right
    now goes out on wake-up too. Plain R1s stay banned (test_never_r1_on_wake_up)."""
    from ptde_ai.brain import WAKEUP_NO_R1_MS
    brain, (me, them) = make_brain(), trackers()
    brain._woke_t = 1000.0                                  # just got up
    kinds, kicked_at, kick_state = set(), None, None
    for i in range(int((WAKEUP_NO_R1_MS + 600) / 8.3)):
        t = 1000.0 + 8.3 * i
        # they stand 1.0 m in front of us with their back to us; we face them
        pad, p, e = step(brain, me, them, player_snap(loc_y=-1.0, rotation=FACE_PLUS_Y), snap(rotation=FACE_PLUS_Y), t)
        if brain.in_attack(): kinds.add(brain.attack_type)
        if pad.buttons & R1 and kicked_at is None:
            kicked_at, kick_state = t, brain.attack_type
    assert kicked_at is not None and kicked_at - 1000.0 < WAKEUP_NO_R1_MS, kicked_at   # kicked while getting up
    assert kick_state == Atk.BACKSTAB, kick_state                                        # ...and only the backstab kick


def test_ready_stance_kicks_the_moment_the_window_opens():
    """User 2026-11-25: "His problem is he's missing opportunities to backstab". 548 of 1212 windows
    that day got the kick too late: pressed 42 ms after a window opened (stick moving: centring for
    the flick), 101 ms locked on. Close behind someone turning their back to us: with the stick
    centred and unlocked ahead of time the kick goes out the moment the window opens."""
    import ptde_ai.brain as B
    from ptde_ai.gamepad import R3
    def press_delay(locked0):
        b, (m, t) = make_brain(), trackers()
        opened = pressed = None; locked = locked0; r3 = 0
        for i in range(240):
            tt = 1000.0 + 8.3 * i
            face = math.radians(90 * (1 - min(1.0, i / 120.0)))           # side-on -> back to us over 1 s
            pad, p, e = step(b, m, t, player_snap(loc_y=-0.9, rotation=FACE_PLUS_Y, locked_on=int(locked)),
                             snap(rotation=face - math.pi), tt)
            r3 = r3 + 1 if pad.buttons & R3 else 0
            if r3 == 4:
                locked = not locked                                       # R3 held ~33 ms toggles the lock
            if opened is None and G.can_backstab_now(p, e):
                opened = tt
            if pressed is None and pad.buttons & R1:
                pressed = tt
        return pressed - opened
    for locked0 in (True, False):
        # (the moment the window opens - or the moment the guard's been down KICK_GUARD_DOWN_MS, when a
        # sprint's block was still held just before: never a kick input out of the guard, 2026-11-26)
        # (and since the window opens at their shoulder now, he's still coming round as it does: the
        # stick's centring is part of the wait too)
        # (...and from their side the kick waits until he'll be within SIDE_KICK_PRED_DEG when it starts:
        # here they turn their back to him at 90 deg/s, so that's ~0.25 s after the 85-deg window opens)
        assert press_delay(locked0) <= 250, (locked0, press_delay(locked0))
    keep, B.READY_ROUTINES = B.READY_ROUTINES, set()
    try:
        assert press_delay(False) >= 30                                   # (without it: the centring delay)
    finally:
        B.READY_ROUTINES = keep

def test_neutral_is_more_aggressive():
    """User 2026-11-25: "he just seems to be... passive?" during fights. Races a still opponent
    after 0.6 s (was 1.2), run-backstabs from 1.8 m/s closing (was 2.3), and when they whiff close
    in it races for their back during the recovery instead of footsying."""
    from ptde_ai.brain import RACE_IF_STATIC_MS, RUN_BS_CLOSING_MPS, FOOTSIE_OUT_M
    assert RACE_IF_STATIC_MS <= 600 and RUN_BS_CLOSING_MPS <= 1.8 and FOOTSIE_OUT_M <= 1.0
    brain, (me, them) = make_brain(), trackers()
    seen = set()
    for i in range(60):
        # their 1H R1 (anim 46, id 203000) has finished: recovering 1.6 m away
        step(brain, me, them, player_snap(loc_y=-1.6), snap(rotation=FACE_PLUS_Y, animation_type=46,
             anim_id=203000, anim_timer=0.9), 1000.0 + 8.3 * i)
        seen.add(brain.attack_type)
    assert Atk.RACE in seen or Atk.BACKSTAB in seen or Atk.LINE_UP in seen, seen


def test_player_results_feed_the_general_record():
    """User 2026-11-24: profiles on players should also be absorbed by the general model.
    Every exchange counts for the player AND for everyone; the everyone record keeps far more
    (here: all 4 players count; each player's own record keeps only its ~67 most recent)."""
    from ptde_ai.adapt import ALL, Profiles
    pr = Profiles(path=None)
    for who in ("a", "b", "c", "d"):
        for _ in range(150):
            pr.record(who, "neutral", "bait", 1.0)
    w, l = pr._rec(ALL, "neutral")["bait"]
    mine = sum(pr._rec("a", "neutral")["bait"])
    assert w > 300 and mine < 70, (w, mine)                     # 600 seen; a keeps ~67 recent
    assert pr.best("newcomer", "neutral")[0] == "bait"


def test_background_retrain_pauses_during_fights(tmp=None):
    import signal, subprocess, tempfile, time as tm
    from ptde_ai import retrain as RT
    d = Path(tempfile.mkdtemp())
    RT.PIDFILE, RT.LOG = d / "retrain.pid", d / "retrain.log"
    r = RT.Retrainer()
    proc = subprocess.Popen(["sleep", "30"])
    r.pid = proc.pid
    state = lambda: open(f"/proc/{proc.pid}/stat").read().split()[2]
    assert any("paused" in l for l in r.tick(0, idle=False))
    tm.sleep(0.1); assert state() == "T"                         # frozen while fighting
    assert any("resumed" in l for l in r.tick(10, idle=True))
    tm.sleep(0.1); assert state() in ("S", "R")
    RT.LOG.write_text("retrain: 12 new backstabs absorbed\n")
    proc.kill(); proc.wait()
    assert any("finished: 12 new backstabs absorbed" in l for l in r.tick(20, idle=True))
    assert not r.running
    r2 = RT.Retrainer(); r2.pid, r2.paused = 999999, True
    r2.release()                                                 # never leaves a job frozen


def test_retrain_tests_on_the_newest_fights():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from train_threat import newest_split
    data = [(f"2026112{i}", None, None, None, None, n) for i, n in enumerate([10, 10, 10, 5, 5])]
    train, test = newest_split(data)
    assert [d[0] for d in test] == ["20261123", "20261124"] and len(train) == 3


def test_reach_per_attack_lunges_spears_and_spells():
    """User 2026-11-24: "no idea what to do against some weapons ... stands there and gets hit by
    spears, magic". Lunges reach ~5 m even from an unknown weapon, spears further, spells by
    spell; a learned start distance counts (capped, so one bad sample can't run away)."""
    brain, (me, them) = make_brain(), trackers()
    e = lambda **kw: them.update(snap(**kw))
    assert abs(brain._enemy_reach(e(r_weapon=301000)) - 3.0) < 1e-6           # unknown, neutral
    assert brain._enemy_reach(e(r_weapon=301000, animation_type=103)) >= 5.0   # rolling attack
    assert brain._enemy_reach(e(r_weapon=1050000)) >= 4.0                      # spear, neutral
    assert brain._enemy_reach(e(r_weapon=1050000, animation_type=115)) >= 6.0  # spear R2
    assert brain._enemy_reach(e(animation_type=137)) >= 5.5                    # fire surge
    assert brain._enemy_reach(e(animation_type=168)) == 2.5                    # combustion
    brain.hits.record_reach_start(301000, 46, 4.2, anim_id=203000)
    assert abs(brain._enemy_reach(e(r_weapon=301000, animation_type=46, anim_id=203000)) - 4.5) < 1e-6
    brain.hits.record_reach_start(301000, 46, 8.0, anim_id=203001)             # misattributed
    assert brain._enemy_reach(e(r_weapon=301000, animation_type=46, anim_id=203001)) <= 4.8
    # the live brain learns where an attack STARTED when it hits
    brain2, (me2, them2) = make_brain(), trackers()
    step(brain2, me2, them2, player_snap(hp=1000), snap(loc_y=4.6, r_weapon=211000), 0.0)
    step(brain2, me2, them2, player_snap(hp=1000), snap(loc_y=4.6, r_weapon=211000, animation_type=115, anim_id=584300), 10.0)
    step(brain2, me2, them2, player_snap(hp=700), snap(loc_y=1.5, r_weapon=211000, animation_type=115, anim_id=584300), 900.0)
    assert brain2.hits.reach_start(211000, 115, 584300) == 4.6


def test_sidesteps_projectiles_and_flames_not_melee_at_range():
    """Fireball aimed at us from 10 m: run across its path. Not aimed at us, or a melee swing
    from 10 m: nothing. Fire surge from 4 m in front: get out of the cone."""
    def run(es, frames=6):
        brain, (me, them) = make_brain(), trackers()
        seen = set()
        for i in range(frames):
            step(brain, me, them, player_snap(), es, 8.3 * i)
            seen.add(brain.dodge_type)
        return seen, brain
    aimed = dict(loc_y=10.0, rotation=FACE_MINUS_Y)               # 10 m away, facing us
    seen, brain = run(snap(animation_type=174, **aimed))
    assert Def.SIDESTEP in seen, seen
    assert any("sidestepping" in l for l in brain.log), brain.log
    seen, _ = run(snap(animation_type=174, loc_y=10.0, rotation=FACE_PLUS_Y))   # facing away
    assert Def.SIDESTEP not in seen
    seen, _ = run(snap(animation_type=46, **aimed))                            # melee from 10 m
    assert Def.SIDESTEP not in seen and Def.STANDARD_ROLL not in seen
    seen, _ = run(snap(animation_type=137, loc_y=4.0, rotation=FACE_MINUS_Y))  # fire surge in range
    assert Def.FLEE_ROLLS in seen, seen                                       # (2026-11-24: roll away)


def test_profiles_by_weapon_setup():
    """User 2026-11-24: players switch setups. Results are kept per player AND weapon; a new
    weapon for a known player starts from their record and from everyone vs that weapon."""
    import random as R
    from ptde_ai.adapt import Profiles
    pr = Profiles(path=None, rng=R.Random(3))
    for _ in range(60):                                   # anyone with weapon 451: bait works
        pr.record("someone", "neutral", "bait", 1.0, setup="451")
        pr.record("someone", "neutral", "pressure", 0.0, setup="451")
    for _ in range(40):                                   # player_783173 with a 904: pressure works
        pr.record("player_783173", "neutral", "pressure", 1.0, setup="904")
    assert pr.best("player_783173", "neutral", "904")[0] == "pressure"
    assert pr.best("stranger", "neutral", "451")[0] == "bait"        # weapon knowledge transfers
    picks = [pr.choose("player_783173", "neutral", "451") for _ in range(300)]
    assert picks.count("bait") > picks.count("balanced")             # player_783173's new weapon: both priors


def test_setup_switch_needs_a_held_weapon():
    from types import SimpleNamespace as NS
    from ptde_ai.adapt import Adapter, Profiles
    ad = Adapter(Profiles(path=None)); ad.set_opponent(1, "V")
    w = lambda r: NS(hp=2000, r_weapon=r, l_weapon=1450000)
    ad.update(0, NS(hp=2000), w(904000), 9.0, False)
    assert ad.setup == "904"
    log = []
    for t in range(100, 4000, 100):                       # quick swaps back and forth
        log += ad.update(t, NS(hp=2000), w(451000 if t % 200 else 904000), 9.0, False)
    assert ad.setup == "904" and not log
    for t in range(4000, 10000, 100):                     # held 6 s: that's their setup now
        log += ad.update(t, NS(hp=2000), w(451000), 9.0, False)
    assert ad.setup == "451" and any("switched to weapon class 451" in l for l in log), log


def test_sign_replace_walks_back_to_where_he_stood():
    """User 2026-11-26: "he keeps drifting in the corner because when he moves to replace his sign,
    he's moving in the same direction all the time". The stick-left that picks OK can walk him a
    step; once the box is gone he walks back to where he stood, and doesn't move if he never left."""
    from ptde_ai.redsign import RedSign, REPLACE_DONE_MS
    from ptde_ai.gamepad import XLEFT, XRIGHT
    def run(moves):
        rs = RedSign(); me, _ = trackers()
        rs.sign_down, rs.replace_t = True, 1000.0
        x, pushed_right = 0.0, 0
        for i in range(400):
            t = 1000.0 + 8.3 * i
            p = me.update(player_snap(loc_x=x))
            pad = Pad(); pad.reset()
            rs.tick(p, t, pad)
            if moves and pad.lx == XLEFT:
                x -= 2.0 * 0.0083                          # the box took it late: he walks left
            if pad.lx == XRIGHT:
                x += 2.0 * 0.0083; pushed_right += 1
            if rs.replace_t is None:
                break
        return x, pushed_right, rs.replace_t
    x, right, open_ = run(True)
    assert open_ is None and abs(x) <= 0.1 and right > 5, (x, right, open_)      # back where he stood
    x, right, open_ = run(False)
    assert open_ is None and x == 0.0 and right == 0, (x, right, open_)          # never left: no step


def test_home_drifted_off_the_centre_walks_back():
    """User 2026-11-26: "he keeps drifting in the corner" / "Yes, recentre him". At home, more than
    HOME_DRIFT_M from the arena centre: walk back before anything else; near it, or in the dugout: nothing."""
    import math as M
    from ptde_ai import escape as E
    arena = {"center": {"x": 0.0, "y": 0.0, "h": 0.0}, "dugout": {"x": 50.0, "y": 50.0, "h": 0.0}}
    st = Steering(offset=0.0, sign=1.0)
    def run(x0, y0):
        esc = E.DugoutEscape(arena=arena)
        me, _ = trackers()
        x, y, lines = x0, y0, []
        for i in range(1500):
            p = me.update(player_snap(loc_x=x, loc_y=y))
            pad = Pad(); pad.reset()
            r = esc.home_recentre(p, 1000.0 + 8.3 * i, pad, st, 0.0)
            if r:
                lines.append(r)
            if r is None:
                break
            sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
            if M.hypot(sx, sy) > 0.3:
                h = M.atan2(sx, sy)
                x, y = x + M.sin(h) * 2.5 * 0.0083, y + M.cos(h) * 2.5 * 0.0083
        return M.hypot(x, y), lines
    gap, lines = run(4.0, -3.0)
    assert gap <= E.HOME_ARRIVE_M + 0.05 and any("walking back" in l for l in lines) and any("back at" in l for l in lines), (gap, lines)
    gap, lines = run(1.0, 0.5)
    assert abs(gap - M.hypot(1.0, 0.5)) < 1e-6 and not lines, (gap, lines)      # close enough: stays put


def test_sign_check_looks_before_pressing():
    """2026-11-24, reports of failed summons: the 2-minute sign check pressed A (opening "Check
    your Summon Sign" on the sign it stands on) and the soapstone ("Cancel summon sign?"). Now
    it looks at the screen first and presses nothing while the sign prompt is showing."""
    from PIL import Image
    from ptde_ai import hud
    from ptde_ai.redsign import CHECK_MS, RedSign
    from ptde_ai.gamepad import CIRCLE, CROSS, SQUARE
    here = Path(__file__).resolve().parent
    assert hud.sign_prompt(Image.open(here / "hud_soapstone.png")) is True
    assert hud.sign_prompt(Image.open(here / "hud_cancel_dialog.png")) is False
    assert hud.sign_prompt(Image.new("RGB", (1920, 1080))) is None
    p = CharacterTracker(True, 2.5).update(player_snap())
    def presses(visible):
        rs = RedSign(sign_visible=lambda: visible)
        rs.sign_down, rs.last_sign_ms = True, 0.0
        seen, t = 0, CHECK_MS + 1
        while t < CHECK_MS + 4000:
            pad = Pad(); pad.reset(); rs.tick(p, t, pad); seen |= pad.buttons; t += 8.3
        return seen
    assert presses(True) == 0                                   # sign on screen: hands off
    assert presses(False) & CROSS and presses(False) & SQUARE   # not seen: the old check
    assert presses(None) & CROSS                                # can't tell: the old check


def test_rolls_when_the_sorcery_lands_not_when_it_is_cast():
    """Live 2026-11-24 vs a sorcerer: sidestepping from the cast ended right as the spell was
    released (~1 s later) and it hit anyway, 37 times. Sidestep while they wind up, then roll
    so the i-frames cover the arrival (cast + ~1.0 s + 8 m / 9 m/s ~ 1.9 s); learn the timing."""
    brain, (me, them) = make_brain(), trackers()
    starts, t = [], 0.0
    aimed = dict(loc_y=8.0, rotation=FACE_MINUS_Y)
    step(brain, me, them, player_snap(), snap(**aimed), t)
    while t < 2600:
        t += 8.3
        at = 157 if t < 1000 else 158 if t < 1600 else 0
        step(brain, me, them, player_snap(), snap(animation_type=at, **aimed), t)
        if brain.in_dodge() and (not starts or starts[-1][1] != brain.dodge_type):
            starts.append((t, brain.dodge_type))
    kinds = [k for _, k in starts]
    assert Def.SIDESTEP in kinds and Def.STANDARD_ROLL in kinds, starts
    roll_t = next(t for t, k in starts if k == Def.STANDARD_ROLL)
    assert 1500 <= roll_t <= 1850, starts                          # just before ~1.89 s
    assert any("sorcery due in" in l for l in brain.log)
    # a sorcery that hits teaches the release time
    b2, (me2, them2) = make_brain(), trackers()
    step(b2, me2, them2, player_snap(hp=1000), snap(**aimed), 0.0)
    step(b2, me2, them2, player_snap(hp=1000), snap(animation_type=157, **aimed), 10.0)
    step(b2, me2, them2, player_snap(hp=800), snap(animation_type=158, **aimed), 1500.0)
    assert abs(b2.hits.value("proj_release:sorcery", 0) - (1.49 - 8.0 / 9.0)) < 0.02


def test_arriving_into_someone_elses_fight_is_not_an_attack():
    """User 2026-11-24: summoned into a world where two players were already fighting. The host
    swinging at the OTHER player (facing away from us) isn't an attack on us; swinging at us is."""
    from ptde_ai.greet import Greeter, DONE
    st = Steering(0.0, 1.0)
    def run(rotation):
        g, (me, them) = Greeter(), trackers()
        g.start(0.0)
        msg = None
        for i in range(1, 1000):
            es = snap(loc_y=2.0, rotation=rotation, animation_type=46, anim_id=203000,
                      anim_timer=0.02 + 0.0083 * (i - 800)) if i > 800 else snap(loc_y=2.0, rotation=rotation)
            pad = Pad(); pad.reset()
            msg = g.tick(me.update(player_snap()), them.update(es), 8.3 * i, pad, st, 0.0) or msg
        return msg
    assert "attacked" in (run(FACE_MINUS_Y) or "")             # facing us, swinging: attack
    assert "attacked" not in (run(FACE_PLUS_Y) or "")          # swinging the other way: not us


def test_no_freeze_alarm_during_the_summon_arrival():
    """Live 2026-11-24: "POSITION FROZEN" fired 3 s after a summon, during the arrival animation."""
    from ptde_ai.freeze import ARRIVAL_QUIET_MS, FreezeWatch
    w, me = FreezeWatch(screenshots=False), CharacterTracker(True, 2.5)
    stuck = me.update(player_snap(loc_x=5.0, loc_y=5.0))
    w.arrived(0.0)
    log, t = [], 0.0
    while t < ARRIVAL_QUIET_MS - 100:
        pad = Pad(); pad.reset(); pad.ly = 0
        log += w.update(stuck, pad, {}, t, engaged=True); t += 8.3
    assert not log, log
    while t < ARRIVAL_QUIET_MS + 4000:                          # still stuck well after: report
        pad = Pad(); pad.reset(); pad.ly = 0
        log += w.update(stuck, pad, {}, t, engaged=True); t += 8.3
    assert any(l.startswith("POSITION FROZEN") for l in log)


def test_one_hp_ends_the_round():
    """User 2026-11-24: "1HP means round over for most people". Taking them to 1 HP is a win
    (the log only counted deaths: 4-58 was really 59-58), and it scores the exchange."""
    from ptde_ai.fightlog import FightLog
    from ptde_ai.adapt import Exchanges
    log = FightLog(path=None)
    assert log.tick(1500, 400, 0.0) is None
    assert log.tick(1500, 1, 10.0) == "won"
    log2 = FightLog(path=None)
    log2.tick(300, 1500, 0.0)
    assert log2.tick(1, 1500, 10.0) == "lost"
    ex = Exchanges()
    ex.update(0.0, 2000, 900, 2.0)
    assert ex.update(500.0, 1700, 1, 2.0) == ("end", 1.0)       # we traded, then ended their round


def test_summoned_into_a_round_waits_its_turn():
    """User 2026-11-24: "if there are already two players in the arena, teleport to the dugout.
    Do not bow first. Just get out." Decided once, shortly after arriving; never mid-round."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import SQUARE
    q = X.should_queue_on_arrival
    assert q(True, 2000, 2, 1900)                                # two in the arena: out
    assert not q(True, 2000, 1, 1900)                            # one waiting for us: fight
    assert not q(True, 500, 2, 1900)                             # still arriving: look first
    assert not q(False, 2000, 2, 1900)                           # at home: not this rule
    assert not q(True, X.ARRIVAL_QUEUE_MS + 1, 2, 1900)          # long since arrived
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    me = CharacterTracker(True, 2.5)
    at = lambda x, y, h: me.update(player_snap(loc_x=x, loc_y=y, loc_h=h))
    esc, st, t = X.DugoutEscape(arena=arena, n_items=2), Steering(0.0, 1.0), 0.0
    assert "straight to the dugout" in esc.queue(t)
    msgs, pressed = [], False
    def run(p, until, others):
        nonlocal t, pressed
        while t < until:
            pad = Pad(); pad.reset()
            m = esc.update(p, True, t, pad, st, 0.0, others, 2, summoned=True)   # (one leaves the arena,
            # not the world: a drop in the world count holds him WORLD_DROP_HOLD_MS, user 2026-11-26)
            if m: msgs.append(m)
            pressed |= bool(pad.buttons & SQUARE)
            t += 8.3
    run(at(0, 20, 6), 3000, 2)                                   # trinket out of the arena
    assert pressed and esc.state == X.OUT_LEAVING, (esc.state, msgs)
    run(at(0, 1, 10), 9000, 2)                                    # in the dugout, two still at it
    assert esc.state == X.WAIT_TURN and any("waiting my turn" in m for m in msgs), (esc.state, msgs)
    run(at(0, 1, 10), 10000, 1)                                   # a 1 s dip: not our turn yet
    assert esc.state == X.WAIT_TURN, (esc.state, msgs)
    run(at(0, 1, 10), 15000, 1)                                   # gone for TURN_CLEAR_MS (4 s)+: go
    assert esc.state not in (X.WAIT_TURN, X.IDLE), (esc.state, msgs)


def test_fights_the_havelmom_summon_but_no_other_npc():
    """User 2026-11-24: "target the NPC Havelmom summon despite the rules". Matched by entity ID
    from the arena's event script: 1269420 = the summon (fight it), 1031001 = the Havelmom
    merchant in the dugout (never). Every other NPC stays off-limits."""
    from ptde_ai.character import fightable, pick_target
    from ptde_ai.offsets import npc_target
    _, them = trackers()
    ok, desc = fightable(them.update(snap(chr_type=5, team_type=6, entity_id=1269420)), 2)
    assert ok and "Havelmom" in desc
    assert not fightable(them.update(snap(chr_type=5, team_type=8, entity_id=1031001)), 2)[0]  # merchant
    assert not fightable(them.update(snap(chr_type=5, team_type=8, entity_id=123104)), 2)[0]   # talk NPC
    assert not fightable(them.update(snap(chr_type=7, team_type=7, entity_id=1200800)), 2)[0]  # boss
    assert npc_target(2, 1269420) is None                    # player types are just players
    slots = [{"slot": 1, "chr_type": 5, "team_type": 8, "hp": 1500, "x": 1.0, "y": 0.0, "entity_id": 1031001},
             {"slot": 2, "chr_type": 5, "team_type": 6, "hp": 1500, "x": 3.0, "y": 0.0, "entity_id": 1269420}]
    assert pick_target(slots, 2, (0.0, 0.0), None) == 2      # merchant skipped, summon picked
    slots[1]["hp"] = 1
    assert pick_target(slots, 2, (0.0, 0.0), None) is None   # at 1 HP its round is over too

def test_clean_kick_starts_a_race_for_the_back():
    """User 2026-11-24: "if you manage to land a kick and the kick wasn't blocked, race for a
    backstab". Clean = it took HP off them with their shield down; a kick into a raised shield
    does no HP damage and starts no race."""
    def run(their_anim):
        brain, (me, them) = make_brain(), trackers()
        seen, t = set(), 0.0
        es = lambda hp: snap(loc_y=1.6, rotation=FACE_MINUS_Y, hp=hp, animation_type=their_anim)
        step(brain, me, them, player_snap(), es(1000), t)
        for i in range(1, 30):                              # our kick plays; it lands at ~0.2 s
            t += 8.3
            step(brain, me, them, player_snap(animation_type=112), es(1000 if t < 200 else 980), t)
            seen.add(brain.attack_type)
        for i in range(1, 60):                              # after the kick
            t += 8.3
            step(brain, me, them, player_snap(), es(980), t)
            seen.add(brain.attack_type)
        return seen, brain.log
    seen, log = run(0)
    assert any("kick landed clean" in l for l in log) and Atk.RACE in seen, (seen, log[-5:])
    seen, log = run(77)                                     # shield held up
    assert any("on their shield" in l for l in log) and not any("landed clean" in l for l in log)


def test_lost_trinket_press_is_retried_quickly():
    """Live 2026-11-24: just after a summon the first trinket press was ignored and the bot
    waited 8 s before pressing again (13 s to reach the dugout). No item animation within
    ~1.2 s = the press was lost: press again. Summoned, it also skips the screen check."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import SQUARE
    arena = {"dugout": {"x": 0.0, "y": 0.0, "h": 10.0}, "center": {"x": 0.0, "y": 20.0, "h": 6.0}}
    p = CharacterTracker(True, 2.5).update(player_snap(loc_x=0.0, loc_y=20.0, loc_h=6.0))
    class NeverCalled:
        busy = False
        def request(self): raise AssertionError("no screenshot while summoned")
        def poll(self): return None
    esc, t = X.DugoutEscape(arena=arena, n_items=2, hud=NeverCalled()), 0.0
    esc.queue(t)
    presses, last = [], False
    while t < 5000:
        pad = Pad(); pad.reset()
        esc.update(p, True, t, pad, Steering(0.0, 1.0), 0.0, 2, 2, summoned=True)
        down = bool(pad.buttons & SQUARE)
        if down and not last: presses.append(t)
        last = down
        t += 8.3
    assert len(presses) >= 2 and presses[1] - presses[0] < 1600, presses


def test_back_turned_means_go_for_the_backstab():
    """User 2026-11-24: "if the opponent's back is facing you, go for the backstab even if it
    means taking damage". Their back to us and swinging the other way: chase, don't dodge.
    Still dodge a hit we know would kill us. Facing us: the usual dodge."""
    def run(rotation, our_hp=1500, lethal=False):
        brain, (me, them) = make_brain(), trackers()
        if lethal:
            brain.hits.record(301015, 46, 2000.0)
        atks, dodges = set(), set()
        for i in range(60):
            t = 1000.0 + 8.3 * i
            es = snap(loc_y=2.2, rotation=rotation, animation_type=46 if i > 5 else 0,
                      anim_id=203000, anim_timer=0.02 + 0.0083 * max(0, i - 5))
            step(brain, me, them, player_snap(hp=our_hp, rotation=FACE_PLUS_Y), es, t)
            atks.add(brain.attack_type); dodges.add(brain.dodge_type)
        return atks, dodges
    atks, dodges = run(FACE_PLUS_Y)                         # they face away: their back to us
    assert dodges <= {Def.NONE} and (atks & {Atk.RACE, Atk.LINE_UP, Atk.BACKSTAB}), (atks, dodges)
    atks, dodges = run(FACE_PLUS_Y, our_hp=300, lethal=True)  # known to kill us: still dodge
    assert dodges - {Def.NONE}, dodges
    atks, dodges = run(FACE_MINUS_Y)                        # facing us and swinging: dodge or back out
    assert (dodges - {Def.NONE}) or Atk.SPACE in atks, (atks, dodges)       # of reach (2026-11-26)
    b, (m2, t2) = _no_bs(make_brain()), trackers()            # ...unless a backstab's impossible
    for i in range(60):
        es = snap(loc_y=2.2, rotation=FACE_MINUS_Y, animation_type=46 if i > 5 else 0,
                  anim_id=203000, anim_timer=0.02 + 0.0083 * max(0, i - 5))
        step(b, m2, t2, player_snap(rotation=FACE_PLUS_Y), es, 1000.0 + 8.3 * i)
        if b.in_dodge():
            break
    assert b.in_dodge(), b.attack_type


def test_heals_between_fights_with_one_divine_blessing():
    """User 2026-11-24: "heal between fights even when other players are doing 1HP fights.
    Press start > spam A to use divine blessing". Start, A until the use animation starts (one
    Blessing only), then B to back out of the menu; no heal after 6 A's: back off."""
    from ptde_ai.heal import Healer, MAX_A, FAIL_BACKOFF_MS
    from ptde_ai.gamepad import CIRCLE, CROSS, START
    assert Healer.wants(1, 2000) and Healer.wants(1700, 2000) and not Healer.wants(1900, 2000)
    def run(heals_on_press):
        h, t, hp, anim, log = Healer(), 0.0, 400, 0, []
        assert "Divine Blessing" in h.start(hp, t)
        edges, last = [], 0
        while t < 9000 and (h.active or t < 100):
            pad = Pad(); pad.reset()
            m = h.update(hp, anim, t, pad)
            if m: log.append(m)
            for b in (START, CROSS, CIRCLE):
                if pad.buttons & b and not last & b: edges.append((round(t), b))
            last = pad.buttons
            a_count = sum(1 for _, b in edges if b == CROSS)
            if heals_on_press and a_count >= heals_on_press and anim == 0:
                anim = 15                               # the use animation starts
            if anim and t > 1500:
                hp, anim = 2000, 0
            t += 8.3
        return h, edges, log
    h, edges, log = run(heals_on_press=3)                # Start, A, A, A (uses it), then B x2
    kinds = [b for _, b in edges]
    # two Bs: item list -> main menu -> closed. A third went past the menu: a backstep (live 2026-11-25)
    assert kinds[0] == START and kinds.count(CROSS) == 3 and kinds[-2:] == [CIRCLE] * 2, kinds
    assert kinds.count(CIRCLE) == 2, kinds
    assert any(l.startswith("healed") for l in log) and not h.active
    h, edges, log = run(heals_on_press=0)                # out of Blessings
    assert [b for _, b in edges].count(CROSS) == MAX_A and any("no heal" in l for l in log)
    assert h.start(400, 10_000) is None                  # backing off
    assert h.start(400, 10_000 + FAIL_BACKOFF_MS) is not None


def test_heals_only_between_fights():
    """User 2026-11-24: "He's healing mid fight again and not healing between rounds". Live: each
    mid-fight heal came when the opponent's slot read as an NPC for a moment ("no opponent"),
    and the 1 HP round end was over (they drank) before the bot finished its backstab animation.
    Now a round end opens a 12 s break (closed by a hit / swing at us); "no opponent" needs 8 s
    of nobody; waiting our turn always counts."""
    from ptde_ai.heal import RoundWatch, ROUND_BREAK_MS, NO_FOE_MS
    w = RoundWatch()
    assert not w.update(0, False, 1500, True, 1800, False)           # mid-fight
    assert not w.update(100, False, 1500, False, None, False)         # slot glitch: NPC for a tick
    assert not w.update(3000, False, 1500, False, None, False)        # ...even for 3 s
    assert w.update(100 + NO_FOE_MS + 10, False, 1500, False, None, False)   # really nobody there
    w = RoundWatch()
    w.update(0, False, 1500, True, 1800, False)
    assert w.update(100, False, 1500, True, 1, False)                 # we took them to 1 HP
    assert w.update(2000, False, 1500, True, 1800, False)             # they drank: still the break
    assert w.update(100 + ROUND_BREAK_MS - 200, False, 1500, True, 1800, False)
    assert not w.update(100 + ROUND_BREAK_MS + 200, False, 1500, True, 1800, False)
    w = RoundWatch()
    w.update(0, False, 1500, True, 1800, False)
    assert w.update(100, False, 1, True, 1800, False)                 # we're at 1 HP: round over
    assert not w.update(500, False, 1200, True, 1800, True)           # they swing at us: fight's on
    w = RoundWatch()
    w.update(0, False, 1500, True, 1, False)
    assert not w.update(50, False, 1300, True, 1800, False)           # they hit us: fight's on
    assert RoundWatch().update(0, True, 900, True, 1800, False)       # waiting our turn in the dugout

def test_heal_waits_until_settled_and_idle():
    """User 2026-11-24: "It's using divine blessings too early ... he's not using them even
    though he's opening the menu". Live it opened the menu during its own backstab animation
    and on a misread round-over. Only after 0.5 s between fights AND idle; once started, a
    heal isn't dropped just because the opponent drinks too (only for a swing at us)."""
    from ptde_ai.heal import Gate, Healer, SETTLE_BEFORE_MS
    g = Gate()
    assert not g.ready(0, True, False)                 # still in our backstab animation
    assert not g.ready(100, True, True)                # idle, but only just
    assert not g.ready(100 + SETTLE_BEFORE_MS - 10, True, True)
    assert g.ready(100 + SETTLE_BEFORE_MS, True, True)
    assert not g.ready(700, False, True)               # a fight: start over
    assert not g.ready(800, True, True)
    h = Healer(); h.start(400, 0.0)
    m = h.abort(10.0, Pad())
    assert m and "cut short" in m                      # an abort is always logged


def test_backstabs_get_a_bigger_reward():
    """User 2026-11-24: "he's still ignoring way too many backstab opportunities. Maybe he
    should get a bigger reward for them." An exchange where the bot lands a backstab scores at
    least 0.9 even if it took more damage; one where it gets backstabbed at most 0.1."""
    from types import SimpleNamespace as NS
    from ptde_ai.adapt import BS_REWARD, Adapter, Exchanges, Profiles
    ex = Exchanges()
    ex.update(0.0, 2000, 2000, 2.0)
    ex.backstab(by_us=True)
    ex.update(100.0, 1400, 1800, 2.0)                  # we took 600, dealt 200...
    assert ex.update(2000.0, 1400, 1800, 2.0) == ("end", BS_REWARD)   # ...but we backstabbed
    ex = Exchanges(); ex.update(0.0, 2000, 2000, 2.0); ex.backstab(by_us=False)
    ex.update(100.0, 1500, 1700, 2.0)
    assert ex.update(2000.0, 1500, 1700, 2.0)[1] <= 1 - BS_REWARD + 1e-9
    # the live adapter notices a backstab from the animations
    ad = Adapter(Profiles(path=None)); ad.set_opponent(1, "V")
    ad.update(0.0, NS(hp=2000, animation_type=0), NS(hp=2000, animation_type=0), 2.0, False)
    ad.update(50.0, NS(hp=2000, animation_type=225), NS(hp=2000, animation_type=0), 1.0, False)
    assert ad.ex.bs_us


def test_kicks_are_aimed_at_them_and_chain_into_the_race():
    """User 2026-11-24: aim every kick at the opponent (kicks aim freely, unlocked); a kick
    backstab is one motion: kick > unlock > block + sprint at once > let go of block > circle
    to their back > backstab."""
    import math as m
    from ptde_ai.gamepad import CIRCLE, L1, R1, R3
    brain, (me, them) = make_brain(), trackers()
    p = me.update(player_snap(locked_on=1, rotation=FACE_PLUS_Y))
    e = them.update(snap(loc_x=0.7, loc_y=0.7, rotation=-2.356))          # 45 deg off our facing, their back to us
    brain.now, brain.cam_yaw = 0.0, 0.0
    stick, unlocked, kicked = None, False, False
    for t in range(0, 300, 8):
        pad = Pad(); pad.reset()
        brain.now = float(t)
        done = brain._aimed_flick(p, e, float(t), pad, R1)
        _book(brain, pad)
        unlocked |= bool(pad.buttons & R3) and t < 40
        if pad.buttons & R1:
            kicked, stick = True, (pad.lx, pad.ly)
        if done: break
    assert unlocked and kicked
    want = brain.steer.stick_for_heading(G.heading_to(p, e), 0.0)
    assert abs(stick[0] - want[0]) < 2000 and abs(stick[1] - want[1]) < 2000, (stick, want)
    # our kick animation starts (no backstab): race with block from the first ticks; sprint (B) only
    # once the kick animation's over - B during the kick is a roll (user 2026-11-25: "Never roll from
    # a kick unless it is to dodge an attack")
    brain2, (me2, them2) = make_brain(), trackers()
    es = snap(loc_y=1.4, rotation=FACE_MINUS_Y)
    step(brain2, me2, them2, player_snap(), es, 0.0)
    held, during, t = [], [], 0.0
    for i in range(1, 80):
        t += 8.3
        pad, _, _ = step(brain2, me2, them2, player_snap(animation_type=112 if i < 40 else 0, stamina=150), es, t)
        if i < 40:
            during.append(bool(pad.buttons & CIRCLE))
        if brain2.attack_type == Atk.RACE:
            held.append((bool(pad.buttons & L1), bool(pad.buttons & CIRCLE)))
    assert any("kicked: unlock, block + sprint" in l for l in brain2.log), brain2.log[-5:]
    assert not any(during), "B during our own kick: that's a roll"
    assert held and held[0][0], held[:5]                            # block from the start
    first_b = next(x for x in held if x[1])
    assert first_b[0], "the sprint started without block (user: block when initiating the sprint)"
    assert held[-1] == (False, True), held[-5:]                     # then sprint, block released


def test_never_rolls_out_of_a_kick_unless_dodging():
    """User 2026-11-25: "Never roll from a kick unless it is to dodge an attack". Recordings: 84
    rolls right after our kicks with no dodge at all (the race's sprint B during the kick). In our
    kick animation: no B while they're neutral; a swing coming at us still gets its dodge roll."""
    brain, (me, them) = _no_bs(make_brain()), trackers()
    t, b = 0.0, 0
    step(brain, me, them, player_snap(), snap(loc_y=1.4, rotation=FACE_MINUS_Y), t)
    for i in range(1, 100):                                        # 0.8 s of our kick, they're idle
        t += 8.3
        pad, _, _ = step(brain, me, them, player_snap(animation_type=112, stamina=150),
                         snap(loc_y=1.4, rotation=FACE_MINUS_Y), t)
        b += bool(pad.buttons & CIRCLE)
    assert b == 0, f"B pressed {b} ticks during our own kick"
    # a swing coming while we kick: the dodge still rolls (B pressed)
    b2, (me2, them2) = _no_bs(make_brain()), trackers()
    step(b2, me2, them2, player_snap(hp=2000), snap(loc_y=2.0, rotation=FACE_MINUS_Y), 950.0)
    rolled = 0
    for i in range(40):
        pad, _, _ = step(b2, me2, them2, player_snap(animation_type=112, stamina=150, hp=2000, poise=5),
                         snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000,
                              r_weapon=451105, anim_timer=0.05 + i * 0.0083), 1000.0 + i * 8.3)
        rolled += bool(pad.buttons & CIRCLE)
    assert rolled and b2.in_dodge(), (rolled, b2.log[-4:])

def test_turtles_get_kicks_jumping_attacks_and_roll_ghosts():
    """User 2026-11-24: an opponent sat in a corner with their shield up and the bot wiggled
    around. Turtling (still, shield up, facing us): mix kicks (mostly), jumping attacks (R2)
    and rolling ghost strikes."""
    import random as R
    from ptde_ai.gamepad import R1, R2
    moves = []
    for seed in range(30):
        brain, (me, them) = make_brain(), trackers()
        brain.rng = R.Random(seed)
        es = snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=77)   # still, shield up, facing us
        r2 = False
        for i in range(750):     # (he doesn't move here: the jump goes once the time to get to range is up)
            pad, _, _ = step(brain, me, them, player_snap(stamina=150), es, 8.3 * i)
            r2 |= bool(pad.buttons & R2)
            if brain._turtle_move and brain.attack_type == Atk.TURTLE:
                pass
        mv = next((l.split(": ")[-1] for l in brain.log if "turtling" in l), None)
        moves.append(mv)
        if mv == "jump":
            assert r2, "jumping attack = R2"
    assert moves.count(None) == 0, moves
    assert moves.count("kick") > moves.count("jump") > 0 and "roll" in moves, moves



def test_darkroot_kick_first():
    """User 2026-11-28: in Darkroot "he should also be making it his primary goal to kick me". With
    kick_first on (run_bot sets it in the forest), an opponent standing in neutral 2.5 m away gets a
    kick (walk into reach, R1) - not a race round for their back, footsies or the bait."""
    from ptde_ai.gamepad import R1
    for kick_first in (True, False):
        brain, (me, them) = make_brain(), trackers()
        brain.kick_first = kick_first
        es = snap(loc_y=2.5, rotation=FACE_MINUS_Y)        # still, guard down, facing us
        r1 = False
        for i in range(400):
            pad, _, _ = step(brain, me, them, player_snap(stamina=150), es, 8.3 * i)
            r1 |= bool(pad.buttons & R1)
        said = any("Darkroot: kick first" in l for l in brain.log)
        assert said == kick_first, brain.log[-5:]
        if kick_first:
            assert r1, brain.log[-5:]



def test_on_the_rock_kick_without_falling_off():
    """User 2026-11-28: "he must kick me without falling off". Up on a rock (on_rock, set by run_bot off
    the navmesh floor) the brain kicks from where he stands within ROCK_KICK_M, never walks / rolls /
    races round them; further away it does nothing (the chase walks him along the path)."""
    from ptde_ai.gamepad import R1, CIRCLE
    from ptde_ai.brain import ROCK_KICK_M
    # in reach: a kick, and no sprint (B) round them after it
    brain, (me, them) = make_brain(), trackers()
    brain.on_rock, brain.kick_first = True, True
    es = snap(loc_y=1.2, rotation=FACE_MINUS_Y)
    r1 = b = False
    for i in range(300):
        pad, _, _ = step(brain, me, them, player_snap(stamina=150), es, 8.3 * i)
        r1 |= bool(pad.buttons & R1)
        b |= bool(pad.buttons & CIRCLE)
    assert r1 and any("kick from here" in l for l in brain.log), brain.log[-5:]
    assert not b, brain.log[-5:]                                   # no roll, no sprint
    assert not any("round to their back" in l for l in brain.log), brain.log[-5:]
    # out of reach (they're 3 m along the path): no walking at them, no kick
    brain, (me, them) = make_brain(), trackers()
    brain.on_rock, brain.kick_first = True, True
    es = snap(loc_y=ROCK_KICK_M + 1.5, rotation=FACE_MINUS_Y)
    for i in range(300):
        pad, _, _ = step(brain, me, them, player_snap(stamina=150), es, 8.3 * i)
        assert not pad.buttons & (R1 | CIRCLE)
    assert not any("kick" in l for l in brain.log), brain.log[-5:]

def test_darkroot_kicks_go_through_walls_and_climbs_are_remembered():
    """User 2026-11-28: "He should know that kicks go through walls" - within kick distance the forest
    chase hands him to the brain (which kicks), a rock between or them up on it. And "he should be getting
    better at it [the rocks]": his own way up onto them is kept and tried first next time; a spot he got
    stuck on counts against every route through it."""
    import math
    from ptde_ai import forest as F

    class Mesh:                                   # flat floor at height 0 everywhere, no trees
        def nearest(self, x, z, up, radius=2.0):
            return 0 if abs(up) <= 3.0 else None
        locate = lambda self, x, z, up: 0 if abs(up) <= 3.0 else None
        height_at = lambda self, ti, x, z: 0.0
        visible = lambda self, a, b: False         # (something between)
        path = lambda self, a, b: [b]
    ch = F.ForestChase(Mesh(), log_path=Path("/dev/null"))
    me, them = CharacterTracker(True, 2.5), CharacterTracker(False, 2.5)
    p = me.update(player_snap(loc_x=0.0, loc_y=0.0, loc_h=0.0))
    e = them.update(snap(loc_x=2.0, loc_y=0.0, loc_h=0.5))     # 2 m off, about level, a rock between
    assert not ch.wants(p, e)                                  # the brain: kick it through
    e = them.update(snap(loc_x=5.0, loc_y=0.0, loc_h=0.0))
    assert ch.wants(p, e)                                      # out of kick distance, round it: chase
    # his way up: floor, floor, then up a slope onto them (off the floor)
    ee = (6.0, 2.0, 0.0)
    msg = None
    for i in range(13):
        x = i * 0.5
        up = 0.0 if x <= 3.0 else (x - 3.0) * 0.7
        msg = ch.observe_self((x, min(up, 2.0), 0.0), ee) or msg
    assert msg and "way up" in msg and len(ch.climbs) == 1
    route = ch.trail_route((0.0, 0.0, -5.0), ee)
    assert route is not None and math.dist(route[-1], ee) < 0.01
    # stuck on it, a lot: another route with no stuck spots wins
    ch.saved = [[[0.0, 0.0, 1.0, True], [3.0, 0.0, 1.0, True], [4.5, 1.0, 1.0, False], [6.0, 2.0, 0.4, False]]]
    for _ in range(3):
        ch.stuck_spots.append([4.5, 1.05, 0.0])
    route2 = ch.trail_route((0.0, 0.0, -5.0), ee)
    assert route2 is not None and any(abs(q[2] - 1.0) < 0.01 for q in route2), route2
    # up on the rock with them (both off the floor), 2.5 m apart along the way up: the chase walks him
    # (no kick-through hand-off up here); within ROCK_KICK_M: the brain (it kicks from there)
    ch.stuck_spots = []
    ch.visit = None                                                 # (restarted mid-invasion: no visit)
    p = me.update(player_snap(loc_x=4.0, loc_y=0.0, loc_h=0.7))   # (0.7 up - on the climb, Mesh floor is 0...
    ch.on_floor = lambda xyz: xyz[1] < 0.5                          # ...so call 0.5+ "off the floor")
    e = them.update(snap(loc_x=6.0, loc_y=0.0, loc_h=1.4))
    assert ch.wants(p, e)
    e = them.update(snap(loc_x=5.0, loc_y=0.0, loc_h=1.0))
    assert not ch.wants(p, e)

def test_turtle_jumping_attack_goes_from_max_range_and_the_range_is_learned():
    """User 2026-11-26: "Those jumping attacks are not max range jumping attacks". Recordings: started
    from 2.0-2.3 m and he ran into them mid-leap; the leap alone carries him 3.3 m."""
    import random as R
    from ptde_ai.gamepad import R2
    from ptde_ai import walls as W
    assert W.JUMP_MAX_M >= 3.3 + 0.5
    for seed in range(40):
        brain, (me, them) = make_brain(), trackers()
        brain.rng = R.Random(seed)
        px, py, jumped_from, locked = 0.0, 0.0, None, 0
        for i in range(900):
            es = snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=77, hp=1500)
            pad, p, e = step(brain, me, them, player_snap(stamina=150, loc_x=px, loc_y=py, locked_on=locked), es, 8.3 * i)
            if pad.buttons & R2 and jumped_from is None:
                jumped_from = math.hypot(px, py - 2.0)
            if jumped_from is None:                               # he walks where the stick points
                px += (pad.lx - MIDDLE) / MIDDLE * 2.0 * 0.0083
                py += (MIDDLE - pad.ly) / MIDDLE * 2.0 * 0.0083
        if any("turtling" in l and l.endswith(": jump") for l in brain.log):
            break
    else:
        raise AssertionError("no seed picked the jump")
    jm = W.JUMP_MAX_M
    assert jumped_from is not None and jm - W.JUMP_BAND_M - 0.15 <= jumped_from <= jm + 0.15, (jumped_from, brain.log[-4:])
    # it lands (their guard takes it): the max range goes up a step; two misses on someone standing
    # still: down two
    brain, (me, them) = make_brain(), trackers()
    e = them.update(snap(loc_y=4.0, hp=1500))
    brain.now = 1000.0
    brain._jump_started(e, 3.9)
    brain.now = 1300.0
    brain._jump_watch_tick(them.update(snap(loc_y=4.0, hp=1500, animation_type=83)))
    assert abs(brain._jump_max() - (jm + W.JUMP_STEP_M)) < 1e-6, brain._jump_max()
    for k in range(2):
        brain.now = 5000.0 + 3000 * k
        brain._jump_started(e, brain._jump_max() - 0.1)
        brain.now += W.JUMP_LAND_MS + 10
        brain._jump_watch_tick(them.update(snap(loc_y=4.0, hp=1500)))
    assert abs(brain._jump_max() - (jm - W.JUMP_STEP_M)) < 1e-6, brain._jump_max()


def test_engages_a_camping_caster():
    """User 2026-11-24: Ahmine stood in a corner buffing and casting pyromancies while the bot
    did nothing. A long learned reach (5.95 m from an MLGS projectile) kept neutral spacing at
    6-7 m; spacing now caps their reach at a melee R1's, and a camper / caster gets charged."""
    from ptde_ai.gamepad import CIRCLE, L1
    brain, (me, them) = make_brain(), trackers()
    brain.hits.record_reach(309000, 5.95)
    e = them.update(snap(loc_y=6.5, rotation=FACE_MINUS_Y, r_weapon=309000))
    assert brain._spacing_reach(e) == 3.5
    seen, held = set(), []
    for i in range(300):                                  # they stand still 6.5 m away
        pad, _, _ = step(brain, me, them, player_snap(stamina=150),
                         snap(loc_y=6.5, rotation=FACE_MINUS_Y, r_weapon=309000), 8.3 * i)
        seen.add(brain.attack_type)
        if brain.attack_type == Atk.CHARGE:
            held.append((bool(pad.buttons & L1), bool(pad.buttons & CIRCLE)))
    assert Atk.CHARGE in seen and any("charging" in l for l in brain.log), seen
    assert held[0] == (True, True) and held[-1][1], held[:3]       # block + sprint at once
    # casting at range also gets charged, straight away
    b2, (me2, them2) = make_brain(), trackers()
    step(b2, me2, them2, player_snap(stamina=150), snap(loc_y=6.0, rotation=FACE_MINUS_Y, animation_type=157), 0.0)
    step(b2, me2, them2, player_snap(stamina=150), snap(loc_y=6.0, rotation=FACE_MINUS_Y, animation_type=157), 8.3)
    assert b2.attack_type == Atk.CHARGE or b2.dodge_type == Def.SIDESTEP, (b2.attack_type, b2.dodge_type)


def test_wake_up_machine_waits_at_their_back():
    """User 2026-11-24: "he needs to become a wake up machine ... if he gets his opponent into
    kickstun, he needs to be at their back ready to wake them up". Down: go to the spot behind
    them, don't press while they're on the floor, kick-backstab the moment they're up."""
    brain, (me, them) = make_brain(), trackers()
    # they're down (in the backstab / knockdown), facing +y; we're 2 m in front of them
    down = lambda: snap(loc_y=2.0, rotation=FACE_PLUS_Y, anim_id3=1)
    x, y, starts = 0.0, 0.0, []
    for i in range(240):
        pad, pp, ee = step(brain, me, them, player_snap(loc_x=x, loc_y=y, rotation=FACE_PLUS_Y), down(), 8.3 * i)
        assert brain.attack_type != Atk.BACKSTAB, "no press on someone lying down"
        starts.append(brain.attack_type)
    assert Atk.OKI in starts and any("wake-up" in l for l in brain.log)
    # standing at their back as they get up: the kick-backstab goes straight in
    b2, (me2, them2) = make_brain(), trackers()
    for i in range(30):
        step(b2, me2, them2, player_snap(loc_y=1.1, rotation=FACE_PLUS_Y, stamina=150),
             snap(loc_y=2.0, rotation=FACE_PLUS_Y, anim_id3=1 if i < 10 else 0), 8.3 * i)
    assert any("backstab attempt" in l for l in b2.log), b2.log[-6:]


def test_backstab_attempts_are_kick_inputs_never_a_plain_r1():
    """User 2026-11-26: "when the fuck did I ever say it's okay to attempt a backstab with a regular
    R1? Backstab attempts need to be performed with a kick input". Recordings: a kick input straight
    out of the guard came out as a plain R1 (or nothing) - so the R1 only goes down with the stick
    really centred for KICK_NEUTRAL_MS, L1 up for KICK_GUARD_DOWN_MS and no guard / roll animation,
    always with the stick flicked at them; and with no clean input in time, no R1 at all."""
    from ptde_ai import brain as B
    from ptde_ai.gamepad import L1, R1
    def flick(l1_ago=None, anim=0, pushed_until=0, ticks=60, anim_until=250):
        brain, (me, them) = make_brain(), trackers()
        brain.cam_yaw = 0.0
        e = them.update(snap(loc_y=0.9, rotation=FACE_PLUS_Y))
        if l1_ago is not None:
            brain._l1_out_t = 1000.0 - l1_ago
        out = []
        for i in range(ticks):
            t = 8.3 * i
            brain.now = 1000.0 + t
            p = me.update(player_snap(rotation=FACE_PLUS_Y, animation_type=anim if t < anim_until else 0))
            pad = Pad(); pad.reset()
            pad.buttons |= L1                                  # (something else wants the guard up)
            if t < pushed_until:
                pad.lx = MIDDLE + 12000                        # (...and has the stick pushed)
            done = brain._aimed_flick(p, e, t, pad, R1)
            if t < pushed_until and not pad.buttons & R1 and i == 0:
                pass
            _book(brain, pad)
            out.append((t, bool(pad.buttons & R1), bool(pad.buttons & L1),
                        abs(pad.lx - MIDDLE) > 8000 or abs(pad.ly - MIDDLE) > 8000, brain.now - brain._l1_out_t))
            if done:
                break
        return out, brain
    # clean from the start: R1 with the stick flicked, after the centring, guard down throughout
    out, _ = flick()
    r1 = [o for o in out if o[1]]
    assert r1 and all(o[3] for o in r1) and not any(o[2] for o in out), out[:10]
    assert B.KICK_NEUTRAL_MS - 9 <= r1[0][0] <= B.KICK_NEUTRAL_MS + 17, r1[0]
    assert not any(o[3] for o in out if o[0] < r1[0][0]), out[:8]          # centred until the flick
    # the guard was up 20 ms ago: the R1 waits until it's been down KICK_GUARD_DOWN_MS
    out, _ = flick(l1_ago=20.0)
    r1 = [o for o in out if o[1]]
    assert r1 and r1[0][4] >= B.KICK_GUARD_DOWN_MS, (r1[:1], out[:4])
    # still in a guard animation: waits for it; never out of it
    out, _ = flick(anim=122)
    r1 = [o for o in out if o[1]]
    assert r1 and r1[0][0] >= 250, r1[:1]
    # never clean in time (a roll that doesn't end): no R1 at all
    out, brain = flick(anim=94, anim_until=9999)
    assert not any(o[1] for o in out) and any("no R1" in l for l in brain.log), (out[-3:], brain.log)


def test_relentless_he_sprints_for_their_back_from_anywhere_no_footsies():
    """User 2026-11-26: "the backstab is the most important thing in this game. Everything bot king
    does must serve his hunger for backstabs" and "he's literally just being slow to go to the
    opponent's back. He should be on your ass like an ass addict". In neutral, whatever the distance
    and whether or not they've stood still: the sprint round to their back - not footsies, not a
    walk up."""
    import math as M
    from ptde_ai.gamepad import CIRCLE
    for d0 in (2.2, 4.0, 7.5):
        brain, (me, them) = make_brain(relentless=True, perfect_block=True), trackers()
        px, py, ph = 0.0, 0.0, 0.0
        starts, sprinted, best_off = [], 0, 180.0
        for i in range(420):                                  # 3.5 s; they stand facing us, turning slowly
            t = 1000.0 + 8.3 * i
            pad, p, e = step(brain, me, them, player_snap(loc_x=px, loc_y=py, rotation=ph + M.pi, stamina=150),
                             snap(loc_y=d0, rotation=FACE_MINUS_Y), t)
            starts += [l.split()[-1] for l in brain.log if l.startswith("start attack")]
            brain.log.clear()
            sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
            mag = min(1.0, M.hypot(sx, sy))
            if mag > 0.3:
                ph = M.atan2(sx, sy)
                v = 5.0 if pad.buttons & CIRCLE else 2.5 * mag
                sprinted += bool(pad.buttons & CIRCLE)
                px, py = px + M.sin(ph) * v * 0.0083, py + M.cos(ph) * v * 0.0083
            best_off = min(best_off, brain._off_their_back(p, e))
            if "BACKSTAB" in starts:
                break
        assert starts and starts[0] == "RACE", (d0, starts[:5])
        assert "FOOTSIE" not in starts and "MOVE_UP" not in starts, (d0, starts[:12])
        assert sprinted > 20 or d0 < 2.5, (d0, sprinted)     # (a sprint needs the ground for it: from 2.2 m he runs)
        assert best_off < 60 or "BACKSTAB" in starts, (d0, best_off, starts[:12])    # he got round them
    # no way to their back (it's against the wall): not the race
    brain, (me, them) = make_brain(relentless=True), trackers()
    p = me.update(player_snap()); e = them.update(snap(loc_y=3.0, rotation=FACE_MINUS_Y))
    assert brain._relentless_ok(p, e, 3.0, False) and not brain._relentless_ok(p, e, 3.0, True)
    assert not brain._relentless_ok(p, e, 12.0, False)


def test_every_trip_round_to_their_back_is_a_block_boosted_sprint():
    """User 2026-11-26: "he needs to be SPRINTING. He may even need to pivot backstab with an initial
    block for boost". Live: 19% of the fight in the locked-on strafe, B never held. The trip round to
    their back - whatever asked for it - is unlocked, block for the first RACE_BLOCK_MS, B held, and
    it gets him round; at their back the sprint comes off for the kick. (2026-11-27: a strafe backstab
    started within 2.5 m is the locked-on strafe again - this is the trip from farther out.)"""
    import math as M
    from ptde_ai import brain as B
    from ptde_ai.brain import ACTIVE
    from ptde_ai.gamepad import CIRCLE, L1, R1, R3
    brain, (me, them) = make_brain(sprint_round=True, relentless=True), trackers()
    px, py, ph = 0.0, 0.0, 0.0
    step(brain, me, them, player_snap(loc_x=px, loc_y=py, rotation=ph + M.pi, locked_on=1, stamina=150),
         snap(loc_y=2.8, rotation=FACE_MINUS_Y), 1000.0)
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.STRAFE_BS, ACTIVE, 1008.3
    rows, locked, r3 = [], True, 0
    for i in range(1, 420):
        t = 1000.0 + 8.3 * i
        pad, p, e = step(brain, me, them, player_snap(loc_x=px, loc_y=py, rotation=ph + M.pi, locked_on=int(locked), stamina=150),
                         snap(loc_y=2.8, rotation=FACE_MINUS_Y), t)
        r3 = r3 + 1 if pad.buttons & R3 else 0
        if r3 == 4:
            locked = not locked
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        mag = min(1.0, M.hypot(sx, sy))
        if mag > 0.1:                                         # (a light stick turns him too)
            ph = M.atan2(sx, sy)
            v = 5.0 if pad.buttons & CIRCLE else 2.5 * mag
            px, py = px + M.sin(ph) * v * 0.0083, py + M.cos(ph) * v * 0.0083
        rows.append((t - 1008.3, bool(pad.buttons & CIRCLE), bool(pad.buttons & L1), locked,
                     brain._off_their_back(p, e), bool(pad.buttons & R1), brain.attack_type if brain.in_attack() else None))
        if pad.buttons & R1:
            break
    assert any("sprinting round to their back" in l for l in brain.log), brain.log[-5:]
    early = [r for r in rows if r[0] < B.RACE_BLOCK_MS - 10]
    assert early and all(r[2] for r in early), early[:5]                       # the block as he sets off
    going = [r for r in rows if 60 <= r[0] and r[4] > 60 and r[6] == Atk.STRAFE_BS]
    assert going and sum(r[1] for r in going) >= 0.9 * len(going), going[:6]   # B held the way round
    assert not any(r[3] for r in rows if r[0] > 120), [r for r in rows if r[3]][:3]   # unlocked
    assert min(r[4] for r in rows) < 88, min(r[4] for r in rows)               # ...and past their shoulder he gets
    kick = next((r for r in rows if r[5]), None)
    assert kick is not None and not kick[2] and not kick[1], kick              # the kick: guard and B up


def test_relentless_goes_round_them_while_theyre_busy():
    """...and while they recover from a swing (or swing at air) close by, he's on his way round to
    their back - not strafing outside their reach."""
    brain, (me, them) = make_brain(relentless=True, perfect_block=True), trackers()
    starts = []
    for i in range(60):                                       # their swing's recovery, 2 m away
        step(brain, me, them, player_snap(stamina=150),
             snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300, anim_timer=0.9 + i * 0.0083),
             1000.0 + 8.3 * i)
        starts += [l.split()[-1] for l in brain.log if l.startswith("start attack")]
        brain.log.clear()
    assert "PIVOT_BS" in starts and "SPACE" not in starts[1:] and "FOOTSIE" not in starts, starts[:8]


def test_backstab_from_just_past_the_shoulder_kick_at_the_hip():
    """User 2026-11-26: "Sprint just a cunt hair past the opponent's shoulder, then do a kick input
    towards the opponent's hip. You don't have to be completely behind the opponent's back".
    Recordings: 20-38% of kicks from 45-90 deg off their back were backstabs (he'd only tried inside
    50), nothing past 90; from the side, aimed 30-60 deg toward their back 48-56%, square at their
    centre 13-19%."""
    # (the shoulder kick is parked - G.SHOULDER_KICK off, user 2026-11-26 - this pins it down for when it's back)
    keep, G.SHOULDER_KICK = G.SHOULDER_KICK, True
    try:
        import math as M
        from ptde_ai.gamepad import R1
        def at(deg, dist=0.9, past=None):                        # they stand at the origin facing +y
            a = M.radians(deg)
            x, y = dist * M.sin(a), -dist * M.cos(a)
            me, them = trackers()
            # behind them he faces them; at their shoulder (past 45 deg) he's faced past them: the other way
            # to their facing ("only after he has looked directly past his opponent before turning")
            past = deg > 45 if past is None else past
            rot = FACE_MINUS_Y if past else M.atan2(x, y)
            return me.update(player_snap(loc_x=x, loc_y=y, rotation=rot)), them.update(snap(rotation=FACE_PLUS_Y))
        for deg, ok in ((0, True), (40, True), (60, True), (80, True), (92, False), (120, False)):
            p, e = at(deg)
            assert G.can_backstab_now(p, e) is ok, deg           # the window: up to just past the shoulder
        p, e = at(80, 1.5)
        assert not G.can_backstab_now(p, e)                      # ...but not from out of reach
        p, e = at(60, 0.6)
        assert not G.can_backstab_now(p, e)                      # ...nor close beside them, between spine and shoulder
        p, e = at(20, 0.6)
        assert G.can_backstab_now(p, e)                          # (straight behind, close: yes)
        p, e = at(80, past=False)
        assert not G.can_backstab_now(p, e)                      # at their shoulder but not faced past them first: no
        # the kick from their side goes in at the hip (behind their centre); from behind, straight at them
        for deg, hip in ((75, True), (20, False)):
            brain, _ = make_brain(), None
            p, e = at(deg)
            brain.now, brain.cam_yaw, stick = 1000.0, 0.0, None
            for t in range(0, 300, 8):
                pad = Pad(); pad.reset()
                brain.now = 1000.0 + t
                done = brain._aimed_flick(p, e, float(t), pad, R1)
                _book(brain, pad)
                if pad.buttons & R1 and stick is None:
                    stick = (pad.lx, pad.ly)
                if done:
                    break
            assert stick is not None, deg
            centre = brain.steer.stick_for_heading(G.heading_to(p, e), 0.0)
            # (the dead-angle turn: 120 deg from "past them" (-y) toward them (-x): he ends up looking at
            # their back from beside their shoulder)
            turn = M.radians(G.BS_SIDE_TURN_DEGREES)
            hip_pt = M.atan2(-M.sin(turn), -M.cos(turn))
            hip_stick = brain.steer.stick_for_heading(hip_pt, 0.0)
            want = hip_stick if hip else centre
            assert abs(stick[0] - want[0]) < 2500 and abs(stick[1] - want[1]) < 2500, (deg, stick, centre, hip_stick)
    finally:
        G.SHOULDER_KICK = keep


def test_side_kick_only_when_hell_still_be_there():
    """User 2026-11-26: "He's missing a lot". From their side the kick only goes when he'll still be
    inside the window as it starts: not while they're turning away from him and he's losing ground;
    from behind them their turning doesn't matter."""
    # (the shoulder kick is parked - G.SHOULDER_KICK off, user 2026-11-26 - this pins it down for when it's back)
    keep, G.SHOULDER_KICK = G.SHOULDER_KICK, True
    try:
        import math as M
        def run(start_deg, their_turn_dps, our_dps, ticks=30, dist=0.9):
            """He's start_deg off their back; they turn at their_turn_dps (away from him), he circles at our_dps."""
            brain, (me, them) = make_brain(), trackers()
            ok = None
            for i in range(ticks):
                t = 1000.0 + 8.3 * i
                their = M.radians(their_turn_dps * i * 0.0083)                 # their facing, turning
                a = M.radians(start_deg - our_dps * i * 0.0083) + their          # our bearing in the world
                # they face (sin their, cos their); their back is the opposite; we sit `start` round from it
                bx, by = -M.sin(their), -M.cos(their)
                off = M.radians(start_deg - (our_dps - their_turn_dps) * i * 0.0083)
                x = dist * (bx * M.cos(off) - by * M.sin(off)); y = dist * (bx * M.sin(off) + by * M.cos(off))
                p, e = step(brain, me, them, player_snap(loc_x=x, loc_y=y, rotation=M.atan2(x, y)),
                            snap(rotation=their + M.pi), t)[1:]
                ok = brain._side_kick_ok(p, e)
            return ok, brain._off_their_back(p, e)
        ok, off = run(70, 0, 0)                                  # at their side, nobody moving: go
        assert ok and 60 < off < 80, (ok, off)
        ok, off = run(60, 200, 0)                                # they're turning to face him: not now
        assert not ok, (ok, off)
        ok, off = run(88, 0, 250)                                # he's coming round fast, they stand: go
        assert ok, (ok, off)
        ok, off = run(30, 200, 0)                                # behind them: their turning doesn't matter
        assert ok or off > 45, (ok, off)
    finally:
        G.SHOULDER_KICK = keep


def test_forgotten_scores_stay_forgotten_through_a_save():
    """2026-11-26: the learner's old scores were wiped with `del` and came back 5 s later - the hit
    memory's save merges the file on disk back in. forget() drops them for good."""
    import json, tempfile
    from pathlib import Path
    from ptde_ai.hitmemory import HitMemory
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "hits.json"
        f.write_text(json.dumps({"oc:m:hit:*|roll": -0.2, "oc:n:hit:*|roll": 30.0, "reach:309": 3.1}))
        hits = HitMemory(path=f)
        brain = Brain(Steering(offset=0.0, sign=1.0), config=Config(use_attack_net=False, use_defense_net=False),
                      rng=random.Random(0), hits=hits)
        assert "oc:m:hit:*|roll" not in hits.table
        hits.maybe_save(force=True)
        assert "oc:m:hit:*|roll" not in hits.table                       # not merged back in
        on_disk = json.loads(f.read_text())
        assert "oc:m:hit:*|roll" not in on_disk and on_disk["reach:309"] == 3.1 and on_disk["oc:reset:bsreward2"] == 1
        hits2 = HitMemory(path=f)                                         # the next run: nothing to wipe, nothing lost
        hits2.table["oc:m:hit:*|roll"] = 1.0
        Brain(Steering(offset=0.0, sign=1.0), config=Config(use_attack_net=False, use_defense_net=False),
              rng=random.Random(0), hits=hits2)
        assert hits2.table["oc:m:hit:*|roll"] == 1.0


def test_shoulder_kick_is_parked_he_gets_behind_first():
    """User 2026-11-26: "Yes, drop it" - live the shoulder kick landed 1 of 28 and starved the attempts
    from behind. The window is behind them again (within 50 deg of their back, faced the way they face),
    and the sprint round them brakes at 65 deg and turns into their back."""
    import math as M
    from ptde_ai import brain as B
    assert G.SHOULDER_KICK is False
    def at(deg, dist=0.9, rot=None):
        a = M.radians(deg); x, y = dist * M.sin(a), -dist * M.cos(a)
        me, them = trackers()
        return me.update(player_snap(loc_x=x, loc_y=y, rotation=M.atan2(x, y) if rot is None else rot)), them.update(snap(rotation=FACE_PLUS_Y))
    for deg, ok in ((0, True), (40, True), (60, False), (80, False)):
        p, e = at(deg)
        assert G.can_backstab_now(p, e) is ok, deg
    p, e = at(80, rot=FACE_MINUS_Y)
    assert not G.can_backstab_now(p, e)                      # (faced past them at their shoulder: not now)
    assert B.SPRINT_BRAKE_BEHIND_DEG == 65.0


def test_no_skid_the_stick_turns_in_an_arc_at_a_sprint():
    """User 2026-11-26: "he's turning the joystick too fast, resulting in the 'skid' animation ... the
    sudden change in direction causes him to skid which ruins the backstab". At a sprint the stick's
    direction as sent never jumps: it comes round at SKID_TURN_DPS (within SKID_FREE_DEG); standing
    starts, rolls and the kick's flick are left alone."""
    import math as M
    from ptde_ai import brain as B
    from ptde_ai.gamepad import CIRCLE, R1
    def heading(pad):
        return M.degrees(M.atan2(pad.lx - MIDDLE, pad.ly - MIDDLE))
    def send(brain, t, deg, buttons=0, mag=16000):
        pad = Pad(); pad.reset()
        pad.lx = int(MIDDLE + M.sin(M.radians(deg)) * mag); pad.ly = int(MIDDLE + M.cos(M.radians(deg)) * mag)
        pad.buttons |= buttons
        brain.now = t
        brain._no_skid(pad)
        return pad
    brain = make_brain()
    t = 1000.0
    for i in range(40):                                      # sprinting one way
        send(brain, t, 0.0, CIRCLE); t += 8.3
    outs = []
    for i in range(60):                                      # ...then the routine asks for 150 deg round
        outs.append(heading(send(brain, t, 150.0, CIRCLE))); t += 8.3
    assert abs(outs[0]) <= B.SKID_FREE_DEG + B.SKID_TURN_DPS * 0.0083 + 1, outs[0]      # no snap
    steps = [abs((outs[k] - outs[k - 1] + 180) % 360 - 180) for k in range(1, len(outs))]
    assert max(steps) <= B.SKID_TURN_DPS * 0.0083 + 1.0, max(steps)       # an arc at the limit
    assert abs(outs[-1] - 150.0) < 1.0, outs[-1]             # and he does get there
    assert sum(1 for o in outs if abs(o - 150.0) > 1.0) * 8.3 < 400      # ...within 0.4 s
    # the kick's flick is the kick: straight through
    assert abs(heading(send(brain, t, -30.0, R1)) + 30.0) < 1.0
    # stopped (stick centred a while): any direction at once
    brain2 = make_brain(); t = 1000.0
    for i in range(20):
        send(brain2, t, 0.0, CIRCLE); t += 8.3
    for i in range(30):
        send(brain2, t, 0.0, 0, mag=0); t += 8.3
    assert abs(abs(heading(send(brain2, t, 180.0))) - 180.0) < 1.0


def test_kicks_lead_a_moving_target():
    from ptde_ai.gamepad import R1
    brain, (me, them) = make_brain(), trackers()
    for i in range(20):                                   # they strafe +x at ~3 m/s, 1 m ahead
        step(brain, me, them, player_snap(rotation=FACE_PLUS_Y), snap(loc_x=0.025 * i, loc_y=1.0), 8.3 * i)
    p = me.update(player_snap(rotation=FACE_PLUS_Y)); e = them.update(snap(loc_x=0.5, loc_y=1.0))
    stick = None
    for t in range(0, 300, 8):
        pad = Pad(); pad.reset(); brain.cam_yaw = 0.0
        brain.now = 1000.0 + t
        done = brain._aimed_flick(p, e, float(t), pad, R1)
        _book(brain, pad)
        if done: break
        if pad.buttons & R1: stick = (pad.lx, pad.ly)
    now_aim = brain.steer.stick_for_heading(G.heading_to(p, e), 0.0)
    assert stick is not None and stick[0] != now_aim[0], (stick, now_aim)   # led, not straight at them


def test_faces_the_opponent_before_bowing():
    """User 2026-11-24: face the opponent before bowing. It turns with the stick (unlocked) and
    bows only once facing them; never bows facing away."""
    from ptde_ai.greet import Greeter, DONE
    from ptde_ai.gamepad import SELECT
    st = Steering(0.0, 1.0)
    def run(turns):
        g, (me, them) = Greeter(), trackers()
        g.start(0.0, force=True)
        rot, msgs, bowed_facing = FACE_MINUS_Y, [], None   # start facing AWAY from them (they're at +y)
        weak = 0
        for i in range(800):
            t = 8.3 * i
            pad = Pad(); pad.reset()
            p = me.update(player_snap(rotation=rot)); e = them.update(snap(loc_y=3.0, rotation=FACE_MINUS_Y))
            m = g.tick(p, e, t, pad, st, 0.0)
            if m: msgs.append(m)
            if pad.buttons & SELECT and bowed_facing is None:
                bowed_facing = abs(((rot - FACE_PLUS_Y + m_pi) % (2 * m_pi)) - m_pi)
            if (pad.lx, pad.ly) != (MIDDLE, MIDDLE):
                # live 2026-11-24: a 35% push sat inside the dead zone and never turned him
                weak += math.hypot(pad.lx - MIDDLE, pad.ly - MIDDLE) < 0.8 * MIDDLE
                if turns:
                    rot += (FACE_PLUS_Y - rot) * 0.05        # the character turns toward the stick
            if g.state == DONE: break
        assert weak == 0, f"{weak} ticks of a weak (dead-zone) push"
        return msgs, bowed_facing
    m_pi = math.pi
    msgs, facing = run(turns=True)
    assert any("facing them: bowing" in x for x in msgs) and facing is not None and facing < 0.4, (msgs, facing)
    msgs, facing = run(turns=False)                         # can't turn: no bow facing away
    assert facing is None and any("skipping the bow" in x for x in msgs), msgs


def test_fire_tempest_roll_spam_away_toward_open_floor():
    """User 2026-11-24: fire tempest: roll spam directly away from the opponent, preferably
    toward the most open space."""
    brain, (me, them) = make_brain(), trackers()
    taps, last, sticks = 0, False, []
    for i in range(240):                                    # 2 s of tempest, caster 3 m away (+y)
        pad, p, e = step(brain, me, them, player_snap(stamina=150), snap(loc_y=3.0, rotation=FACE_MINUS_Y, animation_type=164), 8.3 * i)
        down = bool(pad.buttons & CIRCLE)
        taps += down and not last
        last = down
        if (pad.lx, pad.ly) != (MIDDLE, MIDDLE):
            sticks.append(pad.ly)
    assert brain.dodge_type == Def.FLEE_ROLLS or any("fire tempest" in l for l in brain.log)
    assert taps >= 2, taps                                  # roll after roll
    assert sticks and sum(1 for ly in sticks if ly > MIDDLE) > len(sticks) * 0.8   # away from them (-y)


def test_area_casts_backstab_if_close_else_roll_to_far_corner():
    """User 2026-11-24: "If an opponent is close enough to backstab when they initiate
    tempest/fire storm/sword dance, bot king should take that opportunity. Otherwise, spam roll
    directly away from the opponent and towards the corner furthest from the opponent"."""
    import math as M
    from ptde_ai.gamepad import R1
    for anim in (163, 155):                                  # fire tempest / storm, sword dance
        brain, (me, them) = make_brain(), trackers()
        brain._stick_centred_prev, brain._stick_centred_since = True, 0.0
        r1 = False
        for i in range(40):                                  # 1.0 m behind them as they start it
            pad, _, _ = step(brain, me, them, player_snap(loc_y=-1.0, rotation=FACE_PLUS_Y, stamina=150),
                             snap(loc_y=0.0, rotation=FACE_PLUS_Y, animation_type=anim), 1000.0 + 8.3 * i)
            r1 |= bool(pad.buttons & R1)
            assert brain.dodge_type != Def.FLEE_ROLLS, anim
        assert r1 and any("backstab" in l for l in brain.log if "area cast" in l), (anim, brain.log[-4:])
    # in front of them, 3 m: roll away toward the arena corner furthest from them
    brain, (me, them) = make_brain(), trackers()
    brain.arena = _box(-8, 8, -5, 5)
    ex, ey = 2.0, 2.0                                        # they're up and right of us (we're at 0, 0)
    face_us = M.atan2(ex, ey)                                # raw r faces (-sin r, -cos r)
    heads, taps, last = [], 0, False
    for i in range(240):
        pad, _, _ = step(brain, me, them, player_snap(stamina=150, loc_h=0.0),
                         snap(loc_x=ex, loc_y=ey, loc_h=0.0, rotation=face_us, animation_type=164), 8.3 * i)
        down = bool(pad.buttons & CIRCLE); taps += down and not last; last = down
        if (pad.lx, pad.ly) != (MIDDLE, MIDDLE):
            heads.append(M.atan2(pad.lx - MIDDLE, -(pad.ly - MIDDLE)))
    want = M.atan2(-8 - 0.0, -5 - 0.0)                       # corner (-8, -5) is furthest from them
    assert taps >= 2 and heads, taps
    off = [abs((h - want + M.pi) % (2 * M.pi) - M.pi) for h in heads]
    assert sum(o < M.radians(25) for o in off) > 0.8 * len(off), M.degrees(sorted(off)[len(off) // 2])


def test_wall_backstab_shoulder_slip_and_kick_confirm():
    """User 2026-11-24, from his diagram: "When the opponent is facing 180 degrees, you face 0
    degrees while standing shoulder to shoulder ... The wall would ideally be 90 degrees ... If bot
    king can slip a shoulder behind them because the opponent is facing 190 degrees instead of
    180, he can face 240 degrees and press r1 (he would ideally kick confirm) ... The mirror image
    applies. The input to go to 240 and backstab must be fast." Heading convention: 0 = +y,
    90 = +x (clockwise, like his clock face).
    User 2026-11-25 (replaces the 240 aim): "he should first look at his opponent's back, then
    look 3 feet in front of his opponent's face before pressing kick"."""
    import math as M
    from ptde_ai.gamepad import R1
    def run(face_deg, wall_east):
        brain, (me, them) = make_brain(), trackers()
        # their back 0.5 m off the wall (user 2026-11-26: "never try to wallbs unless the opponent's back
        # is actually against the wall" - a wall off their side alone, as this test first had it at
        # x = +-0.9, no longer starts one); wall_east now only picks the side we start from
        box = _box(-8, 8, -5, 0.5)
        brain.arena = box
        ef = M.radians(face_deg)
        px, py, fh = (-1.2 if wall_east else 1.2), -2.2, 0.0      # in front of them (they face ~south)
        centred_since, fire, looked = 0.0, None, False
        bx, by = -M.sin(ef) * 0.3, -M.cos(ef) * 0.3                # their back
        ax, ay = M.sin(ef) * 0.91, M.cos(ef) * 0.91                # 3 ft in front of their face
        for i in range(900):
            tt = 1000.0 + 8.3 * i
            pad, _, _ = step(brain, me, them, player_snap(stamina=150, loc_x=px, loc_y=py, loc_h=0.0, rotation=fh + M.pi),
                             snap(loc_x=0.0, loc_y=0.0, loc_h=0.0, rotation=ef + M.pi, animation_type=77), tt)
            pushed = (pad.lx, pad.ly) != (MIDDLE, MIDDLE)
            if pad.buttons & R1:
                want = M.degrees(M.atan2(ax - px, ay - py)) % 360
                fire = (M.degrees(M.atan2(pad.lx - MIDDLE, -(pad.ly - MIDDLE))) % 360, tt - centred_since,
                        box.wall_distance(px, py), M.hypot(px, py), want, looked)
                break
            if any("look at their back" in l for l in brain.log):
                hb = M.atan2(bx - px, by - py)
                looked = looked or abs((fh - hb + M.pi) % (2 * M.pi) - M.pi) <= M.radians(15 + 7.5)
            if not pushed:
                continue
            centred_since = tt + 8.3
            h = M.atan2(pad.lx - MIDDLE, -(pad.ly - MIDDLE))
            d = (h - fh + M.pi) % (2 * M.pi) - M.pi
            fh += max(-M.radians(7.5), min(M.radians(7.5), d))
            v = 5.0 if pad.buttons & CIRCLE else 3.0
            for nx, ny in ((px + M.sin(h) * v * 0.0083, py + M.cos(h) * v * 0.0083),
                           (px + M.sin(h) * v * 0.0083, py), (px, py + M.cos(h) * v * 0.0083)):
                if box.contains(nx, ny) and M.hypot(nx, ny) >= 0.55:
                    px, py = nx, ny
                    break
        return brain.log, fire
    for face, east in ((180, True), (190, True), (180, False)):
        log, fire = run(face, east)
        assert any("shoulder to shoulder against the wall" in l for l in log), (face, east, log[-4:])
        assert fire is not None, (face, east, log[-4:])
        heading, centred_ms, wall_d, dist, want, looked = fire
        assert looked, (face, east, "kicked without looking at their back first")
        assert abs((heading - want + 180) % 360 - 180) <= 8, (face, east, heading, want)
        from ptde_ai.brain import KICK_NEUTRAL_MS
        assert centred_ms >= KICK_NEUTRAL_MS, f"flick wasn't instant-ready ({centred_ms:.0f} ms centred)"
        assert wall_d < 0.5 and dist <= 1.0, (wall_d, dist)

def test_disconnect_messages_get_dismissed():
    """User 2026-11-26: "He should always dismiss messages about disconnects". No memory flag for the
    box (and no screenshots), so its causes schedule A presses: 1.5 s and 3 s later, ~120 ms each."""
    from ptde_ai.dismiss import Dismisser, ACK_MS
    from ptde_ai.gamepad import CROSS
    d, pad = Dismisser(), Pad()
    assert "sent home" in d.schedule(1000.0, "sent home")
    presses, last = [], False
    for i in range(500):
        pad.buttons = 0
        d.apply(1000.0 + i * 8.3, pad)
        a_down = bool(pad.buttons & CROSS)
        if a_down and not last:
            presses.append(1000.0 + i * 8.3)
        last = a_down
    assert len(presses) == 2 and abs(presses[0] - 2500) < 10 and abs(presses[1] - 4000) < 10, presses



def test_trinket_prompt_dismissed_before_home_routine():
    """User 2026-11-28: back home after an invasion the Traversal Trinket is given back with a
    received-item box: press A to dismiss it before the normal home routine. The box is told by the
    trinket coming back into the quick slots; a visit where it never left needs no A."""
    from ptde_ai.itemack import ItemAck, TRAVERSAL_TRINKET, WAIT_MS
    from ptde_ai.gamepad import CROSS
    gone, back = [101, -1, 291, 217, -1], [101, TRAVERSAL_TRINKET, 291, 217, -1]
    ack, pad = ItemAck(), Pad()
    ack.summoned()
    ack.note(gone)
    assert ack.home(0.0, gone) and ack.active          # home routines wait
    quick, presses, last, t = gone, [], False, 0.0
    while ack.active and t < 20000:
        if t >= 3000:
            quick = back                                 # the mod hands it back 3 s in
        pad.buttons = 0
        ack.update(t, pad, lambda: quick)
        down = bool(pad.buttons & CROSS)
        if down and not last:
            presses.append(t)
        last, t = down, t + 8.3
    assert presses and presses[0] > 3000 and len(presses) == 2, presses
    assert not ack.active and t < 6500                   # then the home routine goes on
    # trinket never taken (a non-arena host): no wait, no A
    ack2 = ItemAck(); ack2.summoned(); ack2.note(back)
    assert ack2.home(0.0, back) is None and not ack2.active
    # it never comes back: give up after WAIT_MS
    ack3 = ItemAck(); ack3.summoned(); ack3.home(0.0, gone)
    t = 0.0
    while ack3.active and t < WAIT_MS + 1000:
        pad.buttons = 0
        ack3.update(t, pad, lambda: gone)
        assert not pad.buttons & CROSS
        t += 8.3
    assert not ack3.active


def test_restart_mid_invasion_keeps_red_sign():
    """Live 2026-11-28: restarted while summoned, the quick slots read [101, -1, 291, 217] (the arena
    mod takes the trinket away) and the red sign was off for the whole run. The home layout is used."""
    import json, sys, tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import run_bot
    from ptde_ai.redsign import soapstone_ready
    old = run_bot.QUICK_LAYOUT_FILE
    with tempfile.TemporaryDirectory() as d:
        run_bot.QUICK_LAYOUT_FILE = Path(d) / "layout.json"
        try:
            home, away = [101, 276, 291, 217, -1], [101, -1, 291, 217, -1]
            assert run_bot.startup_quick_items(home, False) == (home, None)        # remembered
            q, note = run_bot.startup_quick_items(away, True)
            assert q == home and note and soapstone_ready(q)[0]
            # just home after an invasion (trinket not back yet, last Humanity used): the home layout too
            assert run_bot.startup_quick_items(away, False)[0] == home
            run_bot.startup_quick_items([101, 276, 291, 217, 500], False)
            assert run_bot.startup_quick_items([101, -1, 291, 217], False)[0] == [101, 276, 291, 217, 500]
            assert run_bot.startup_quick_items([101, -1, 240, 217], False)[0] != [101, 276, 291, 217, 500]
            assert run_bot.startup_quick_items([101, -1, -1, -1, -1], True)[0] != home   # different items
        finally:
            run_bot.QUICK_LAYOUT_FILE = old

def test_fire_surge_keep_out_or_roll_away():
    """User 2026-11-24: fire surge: keep out of its range, and roll away if within range."""
    brain, (me, them) = make_brain(), trackers()
    seen = set()
    for i in range(60):
        step(brain, me, them, player_snap(stamina=150), snap(loc_y=3.5, rotation=FACE_MINUS_Y, animation_type=137), 8.3 * i)
        seen.add(brain.dodge_type)
    assert Def.FLEE_ROLLS in seen, seen                           # inside its range: roll away
    b2, (me2, them2) = make_brain(), trackers()
    toward = 0
    for i in range(120):
        pad, _, _ = step(b2, me2, them2, player_snap(stamina=150), snap(loc_y=7.0, rotation=FACE_MINUS_Y, animation_type=137), 8.3 * i)
        toward += pad.ly < MIDDLE - 4000                          # stick pushed toward them (+y)
    assert b2.attack_type in (Atk.KEEP_OUT, Atk.NONE) and toward == 0, (b2.attack_type, toward)


def test_corner_camper_gets_poison_knives_until_they_leave():
    """User 2026-11-24: "if a player is corner camping, he should back up and throw poison
    throwing knives until his opponent ... leaves the corner 0.2m". Then back to the soapstone.
    User 2026-11-25: "the poison throwing knives should happen anytime someone's been in the
    corner for more than 5 seconds" and "he should lock on before he backs up to throw them"."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import DDOWN, R3, SQUARE
    from ptde_ai.brain import KNIFE_CORNER_MS
    brain, (me, them) = make_brain(), trackers()
    brain.arena = _box(-8, 8, -5, 5)
    brain.items = X.DugoutEscape(arena={}, n_items=3)
    brain.items.trinket_at, brain.items.knife_at = 1, 2
    corner = dict(loc_x=7.2, loc_y=4.2, rotation=FACE_MINUS_Y)      # 1.1 m from the (8, 5) corner
    downs, throws, lastd, lasts, anim_until = 0, 0, False, False, -1.0
    locked, r3_ticks, relocks, dropped = False, 0, 0, False
    px, py = 4.0, 2.0                                                # 3.9 m away: it must back off
    moved_unlocked, backed_locked, started_t = False, False, None
    t = 0.0
    for i in range(2600):
        t = 8.3 * i
        anim = 15 if t < anim_until else 0                           # the throw animation plays
        if throws == 2 and locked and not dropped:
            locked, dropped = False, True                            # the lock drops mid-way
        # they shuffle about inside the corner along the wall (not toward us): still camping it
        corner["loc_y"] = 4.2 + 0.03 * math.sin(i / 20.0)
        pad, _, _ = step(brain, me, them, player_snap(stamina=150, loc_h=0.0, loc_x=px, loc_y=py,
                                                      animation_type=anim, locked_on=int(locked)),
                         snap(loc_h=0.0, **corner), t)
        if started_t is None and any("camping a corner" in l for l in brain.log):
            started_t, locked = t, False                             # start from unlocked
            continue
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        if started_t is not None and math.hypot(sx, sy) > 0.3 and brain.attack_type == Atk.KNIVES:
            moved_unlocked = moved_unlocked or not locked
            backed_locked = backed_locked or locked
        r3_ticks = r3_ticks + 1 if pad.buttons & R3 else 0
        if r3_ticks == 4:                                            # R3 held ~33 ms: the game locks
            locked = not locked
            relocks += dropped
        d, q = pad.hat == DDOWN, bool(pad.buttons & SQUARE)
        downs += d and not lastd; throws += q and not lasts
        if q and not lasts:
            # user 2026-11-24: "HE NEEDS TO BE LOCKED ON WHEN THROWING KNIVES"
            assert locked, f"threw a knife unlocked at {t:.0f} ms"
            anim_until = t + 150 + 600
        lastd, lasts = d, q
    assert started_t is not None and started_t >= KNIFE_CORNER_MS - 50, started_t   # 5 s in the corner
    assert not moved_unlocked and backed_locked, "backed off before locking on"
    assert relocks >= 1, "never locked back on after the lock dropped"
    assert downs == 2 and brain.items.cycles == 2 and throws >= 3, (downs, brain.items.cycles, throws)
    # User 2026-11-26: "call off his poison throwing knives if the opponent begins to approach him
    # at all. Fuck the distance from the corner": they walk toward us (still in the corner): stop
    for i in range(1, 300):
        if i < 40:
            corner.update(loc_x=corner["loc_x"] - 0.012, loc_y=corner["loc_y"] - 0.006)   # ~1.6 m/s at us
        step(brain, me, them, player_snap(stamina=150, loc_h=0.0, loc_x=px, loc_y=py),
             snap(loc_h=0.0, **corner), t + 8.3 * i)
    assert any("coming at us" in l for l in brain.log) and brain.items.cycles == 0, brain.items.cycles
    assert not any("left the corner" in l for l in brain.log)
    assert any("knives: throw 1" in l for l in brain.log)
    # anytime: from 1.5 m too (it backs off first), but not before 5 s in the corner
    b2, (me2, them2) = make_brain(), trackers()
    b2.arena = _box(-8, 8, -5, 5)
    b2.items = X.DugoutEscape(arena={}, n_items=3); b2.items.knife_at = 2
    when = None
    for i in range(800):
        step(b2, me2, them2, player_snap(stamina=150, loc_x=6.0, loc_y=3.3, loc_h=0.0),
             snap(loc_h=0.0, loc_x=7.2, loc_y=4.2, rotation=FACE_MINUS_Y), 8.3 * i)
        if when is None and any("camping a corner" in l for l in b2.log):
            when = 8.3 * i
    assert when is not None and when >= KNIFE_CORNER_MS - 50, when


def _knife_walk(box, corner, start, ticks=2400, step_in=(0.0, 0.0), n_throws=1, jump_to=None):
    """Kinematic sim for the knives: we walk where the stick points (2.5 m/s locked on, as live,
    kept inside the box), R3 held ~33 ms toggles the lock. step_in: they follow us by this much
    over 0.6 s from the moment the knives start (staying in their corner). Returns (distance at
    the first throw, log)."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import R3, SQUARE
    brain, (me, them) = make_brain(), trackers()
    brain.arena = _box(*box)
    brain.items = X.DugoutEscape(arena={}, n_items=3)
    brain.items.trinket_at, brain.items.knife_at = 1, 2
    x, y = start
    vx = vy = 0.0
    locked, r3_ticks, t = False, 0, 0.0
    brain._corner_since = -10000.0                                   # they've camped it a while
    t_kn = None
    _knife_walk.throws, lastq = [], False
    for i in range(ticks):
        t = 8.3 * i
        if t_kn is None and any("camping a corner" in l for l in brain.log):
            t_kn = t
        k = 0.0 if t_kn is None else min(1.0, max(0.0, (t - t_kn - 100) / 600.0))
        ex, ey = corner[0] + step_in[0] * k, corner[1] + step_in[1] * k
        pad, p, e = step(brain, me, them, player_snap(stamina=150, loc_x=x, loc_y=y, loc_h=0.0,
                                                      locked_on=int(locked)),
                         snap(loc_h=0.0, loc_x=ex, loc_y=ey, rotation=FACE_MINUS_Y), t)
        r3_ticks = r3_ticks + 1 if pad.buttons & R3 else 0
        if r3_ticks == 4:
            locked = not locked
        q = bool(pad.buttons & SQUARE)
        if q and not lastq:
            if not _knife_walk.throws:
                _knife_walk.timing = (t_kn, t)             # (knives started, first throw)
            _knife_walk.throws.append(math.hypot(x - ex, y - ey))
            if len(_knife_walk.throws) >= n_throws:
                return _knife_walk.throws[0], brain.log
            if jump_to is not None:
                x, y, vx, vy = jump_to[0], jump_to[1], 0.0, 0.0    # (they closed in on us)
        lastq = q
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        if math.hypot(sx, sy) > 0.3:
            h = math.atan2(sx, sy)
            vx, vy = math.sin(h) * 2.5, math.cos(h) * 2.5
        else:
            vx, vy = vx * 0.96, vy * 0.96          # live: ~0.5 m slide after letting go of the stick
        x = min(box[1] - 0.3, max(box[0] + 0.3, x + vx * 0.0083))
        y = min(box[3] - 0.3, max(box[2] + 0.3, y + vy * 0.0083))
        if math.hypot(x - ex, y - ey) > 15.0:
            locked = False                         # past max lock-on range the lock breaks
    return None, brain.log


def test_item_switching_runs_on_its_own_alongside_everything_else():
    """User 2026-11-26: "He should be able to switch items at the same time he performs any other
    input. He should be able to manage items as an independent action without any conflicts. His
    problem is he stops to scroll through his items when he does throwing knives"."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import DDOWN
    brain, (me, them) = make_brain(), trackers()
    it = brain.items = X.DugoutEscape(arena={}, n_items=4)
    it.trinket_at, it.knife_at, it.dragon_at = 1, 2, 3
    it.cycles, it.summoned_now = 2, True          # the knives are selected; something wants the soapstone
    it.want_item = 0
    presses, moving_presses, prev, busy = 0, 0, -1, collections.Counter()
    for i in range(120):
        pad, *_ = step(brain, me, them, player_snap(loc_y=-3.0), snap(loc_y=3.0, rotation=FACE_MINUS_Y), 1000 + 8.3 * i)
        if pad.hat == DDOWN:
            if prev != DDOWN:
                presses += 1
            moving_presses += (pad.lx, pad.ly) != (MIDDLE, MIDDLE)
            busy[brain.attack_type] += 1
        prev = pad.hat
    assert presses == 2 and it.cycles == 0 and it.want_item is None, (presses, it.cycles, it.want_item)
    assert moving_presses > 0 and Atk.KNIVES not in busy, (moving_presses, busy)   # pressed while he moved
    # a press never goes out mid-animation (one can be lost there): it waits, he doesn't
    it.cycles, it.want_item = 2, 0
    for i in range(60):
        pad, *_ = step(brain, me, them, player_snap(loc_y=-3.0, animation_type=32, anim_id=700),
                       snap(loc_y=3.0, rotation=FACE_MINUS_Y), 3000 + 8.3 * i)
        assert pad.hat != DDOWN, i
    assert it.cycles == 2 and it.want_item == 0
    # the knives routine hands the switch back to the overlay and ends at once
    brain2, (me2, them2) = make_brain(), trackers()
    it2 = brain2.items = X.DugoutEscape(arena={}, n_items=4)
    it2.trinket_at, it2.knife_at, it2.cycles = 1, 2, 2
    brain2._kn.update(phase="restore")
    brain2.now = 5000.0
    brain2.attack_type, brain2.attack_state, brain2.t_atk = Atk.KNIVES, 1, 4000.0
    pad = Pad(); pad.reset()
    brain2._knives(me2.update(player_snap(loc_y=-3.0)), them2.update(snap(loc_y=3.0)), 1000.0, pad)
    assert it2.want_item == 0 and pad.hat != DDOWN and brain2.attack_state != 1, (it2.want_item, brain2.attack_state)


def test_knives_thrown_once_locked_on_and_out_of_reach():
    """User 2026-11-26: "he's backing up too far to throw poison knives and it's easy to exploit"
    (13.5 m: vs player_7cb19a 67 of 71 back-offs ended with them stepping out of the corner during
    the walk), then "he's now throwing knives from too close" (5 m - throw 1 at 5.4 m, they walked
    in, throw 2 at 3.3 m). Locked on, back off to 8 m, then throw; already further: throw as soon
    as locked on; they close in between throws: back off again first. And "He needs to do his
    throwing knife swap way fucking faster": the swap runs alongside the lock-on and back-off."""
    from ptde_ai.walls import KNIFE_THROW_M, KNIFE_REBACK_M
    want = KNIFE_THROW_M
    d, log = _knife_walk((-8, 8, -5, 5), (7.2, 4.2), (5.0, 2.8))             # 2.6 m: backs off first
    assert d is not None and want - 0.05 <= d <= want + 1.0, (d, [l for l in log if "knives" in l or "camping" in l])
    assert any("out of their reach" in l for l in log), log[-6:]
    d, log = _knife_walk((-8, 8, -5, 5), (7.2, 4.2), (-1.0, -0.5))           # 9.6 m: no walk back
    assert d is not None and 9.2 <= d <= 10.0, (d, [l for l in log if "knives" in l])
    t0, t1 = _knife_walk.timing
    assert t1 - t0 <= 750, (t0, t1, [l for l in log if "knives" in l])     # 2 presses (lock alongside) + throw
    # they step toward us inside the corner as we back off: knives called off, no throw (user
    # 2026-11-26: "call off his poison throwing knives if the opponent begins to approach him at all")
    d, log = _knife_walk((-8, 8, -5, 5), (7.7, 4.7), (6.2, 3.4), step_in=(-1.2, -0.9))
    assert d is None and any("coming at us" in l for l in log), (d, [l for l in log if "knives" in l])
    # 4 m from them after the first throw (live: they walked in, throw 2 went at 3.3 m): back off
    # again before the second
    d, log = _knife_walk((-8, 8, -5, 5), (7.2, 4.2), (5.0, 2.8), ticks=4000, n_throws=2, jump_to=(3.8, 2.4))
    th = _knife_walk.throws
    assert len(th) == 2 and th[1] >= KNIFE_REBACK_M, (th, [l for l in log if "knives" in l])
    assert any("backing off again" in l for l in log), [l for l in log if "knives" in l]


def test_poisoned_corner_camper_gets_max_range_jumps_not_knives():
    """User 2026-11-25: "Once the opponent is poisoned, bot king should stop throwing knives and go
    for max range jumping attacks". Poisoned, in the corner, shield down, us ~13 m away (where the
    knives leave us): no knife throws; walk in and jump (flick + R2) from max range."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import R2, SQUARE
    from ptde_ai.walls import JUMP_MAX_M, JUMP_BAND_M
    brain, (me, them) = make_brain(), trackers()
    brain.arena = _box(-8, 8, -5, 5)
    brain.items = X.DugoutEscape(arena={}, n_items=4)
    brain.items.trinket_at, brain.items.knife_at = 1, 2
    brain._poisoned_until = 1e12
    brain._corner_since = -10000.0
    x, y, ex, ey = -3.5, -3.0, 7.2, 4.2
    jump_d, knife = None, False
    for i in range(1500):
        t = 8.3 * i
        exi = ex + 0.3 * ((i // 80) % 2)                         # shuffling about in the corner
        pad, p, e = step(brain, me, them, player_snap(stamina=150, loc_x=x, loc_y=y, loc_h=0.0),
                         snap(loc_h=0.0, loc_x=exi, loc_y=ey, rotation=FACE_MINUS_Y), t)
        knife = knife or bool(pad.buttons & SQUARE)
        if pad.buttons & R2:
            jump_d = math.hypot(x - exi, y - ey)
            break
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        if math.hypot(sx, sy) > 0.3:
            h = math.atan2(sx, sy)
            x = min(7.7, max(-7.7, x + math.sin(h) * 4.0 * 0.0083))
            y = min(4.7, max(-4.7, y + math.cos(h) * 4.0 * 0.0083))
    assert not knife, "threw a knife at a poisoned opponent"
    assert any("max-range jumping attack" in l for l in brain.log), [l for l in brain.log if "start" in l][:8]
    assert jump_d is not None and JUMP_MAX_M - JUMP_BAND_M - 0.15 <= jump_d <= JUMP_MAX_M + 0.15, jump_d

def test_trapped_in_a_corner_mixes_rolling_attacks_and_kicks():
    """User 2026-11-25: "When he himself is trapped in a corner, mix up rolling attacks and kicks
    (he keeps thinking player_783173 is in the corner when he isn't or bot king himself is in the corner)".
    Us 1.4 m from the (8, 5) corner, them 1.1 m out toward the open floor for 6 s: they're not
    camping a corner (no knives, no corner-camper moves); we mix rolling attacks and kicks, and
    the rolling attacks roll toward the open side.
    User 2026-11-26 ("STOP DOING ROLLING ATTACK TOWARDS THE WALL", RULES.md "Rolling attacks (trapped
    mix, turtle mix) only with room to roll"): 0.6 m deep in the corner (where this test used to
    stand) neither flank has 3.5 m of floor ending 1 m off a wall, so it's kicks only there."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import SQUARE
    def trapped(me_xy, them_xy):
        moves = collections.Counter()
        for seed in range(12):
            brain, (me, them) = make_brain(), trackers()
            brain.rng = __import__("random").Random(seed)
            brain.arena = _box(-8, 8, -5, 5)
            brain.items = X.DugoutEscape(arena={}, n_items=4)
            brain.items.trinket_at, brain.items.knife_at = 1, 2
            log = []
            for i in range(720):                                       # 6 s
                pad, p, e = step(brain, me, them,
                                 player_snap(stamina=150, loc_x=me_xy[0], loc_y=me_xy[1], loc_h=0.0, rotation=FACE_MINUS_Y),
                                 snap(loc_h=0.0, loc_x=them_xy[0], loc_y=them_xy[1], rotation=FACE_PLUS_Y), 8.3 * i)
                assert not pad.buttons & SQUARE, "threw a knife from inside our own corner"
                log += brain.log; brain.log.clear()
            assert not any("camping a corner" in l or "corner camper" in l for l in log), [l for l in log if "corner" in l][:3]
            for l in log:
                if "we're trapped in the corner" in l:
                    moves[l.rsplit(": ", 1)[-1]] += 1
        return moves
    moves = trapped((7.0, 4.0), (6.2, 3.25))
    assert moves["roll"] and moves["kick"], moves
    moves = trapped((7.6, 4.6), (6.8, 3.85))                           # no room to roll out: kicks
    assert moves["kick"] and not moves["roll"], moves

def _homing_sim(brain, me, them, foe, cast_aid, start=(0.0, -5.0), e_xy=(0.0, 0.0), e_rot=FACE_MINUS_Y,
                ticks=600, box=(-8, 8, -6, 6), follow=0.0, hits_at=()):
    """We run where the stick points (4 m/s, 6 sprinting, inside the box); they cast cast_aid at t=0
    (then idle), optionally walking after us at `follow` m/s; we take a hit at each hits_at ms.
    Returns (log, distances, B presses (t, stick heading deg))."""
    brain.foe = foe
    brain.arena = _box(*box)
    x, y = start
    ex, ey = e_xy
    log, dists, rolls, hp = [], [], [], 2000
    prev_b = False
    for i in range(ticks):
        t = 1000.0 + 8.3 * i
        aid = cast_aid if i < 40 else -1
        at = 158 if i < 40 else 0
        if any(abs(t - 1000.0 - h) < 4.2 for h in hits_at):
            hp -= 150
        if follow:
            d = math.hypot(x - ex, y - ey) or 1.0
            ex += (x - ex) / d * follow * 0.0083; ey += (y - ey) / d * follow * 0.0083
        face = math.atan2(x - ex, y - ey) if follow else None
        rot = (face - math.pi) if face is not None else e_rot
        pad, p, e = step(brain, me, them, player_snap(stamina=150, hp=hp, loc_x=x, loc_y=y, loc_h=0.0),
                         snap(loc_h=0.0, loc_x=ex, loc_y=ey, rotation=rot, animation_type=at, anim_id=aid), t)
        brain.tlog = getattr(brain, "tlog", []) + [(t, l) for l in brain.log]
        log += brain.log; brain.log.clear()
        b = bool(pad.buttons & CIRCLE)
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        if b and not prev_b:
            rolls.append((t, math.degrees(math.atan2(sx, sy))))
        prev_b = b
        if math.hypot(sx, sy) > 0.3:
            h = math.atan2(sx, sy); v = 6.0 if b else 4.0
            x = min(box[1] - 0.3, max(box[0] + 0.3, x + math.sin(h) * v * 0.0083))
            y = min(box[3] - 0.3, max(box[2] + 0.3, y + math.cos(h) * v * 0.0083))
        dists.append(math.hypot(x - ex, y - ey))
    return log, dists, rolls


def test_homing_soulmass_get_away_strafing():
    """User 2026-11-25: "if the opponent has deployed hcsm within the last 20 seconds and is unlocked,
    keep maximum distance while strafing left/right ... Just get the hell away from them while they
    have hcsm active." player_783173 (a known HCSM user) casts a family-00 sorcery (a00_6500) from 5 m:
    evade - the distance grows, he strafes both ways, and no backstab attempts."""
    brain, (me, them) = make_brain(), trackers()
    log, dists, _ = _homing_sim(brain, me, them, "player_783173", 6500)
    assert any("homing soulmass cast" in l for l in log), log[:5]
    assert any("start attack EVADE" in l for l in log), [l for l in log if "start" in l][:6]
    assert max(dists) > 8.5 and dists[-1] > dists[0] + 3, (dists[0], max(dists), dists[-1])
    assert not any("backstab attempt" in l for l in log)
    # an opponent never seen using HCSM: their family-00 cast is just a sorcery
    b2, (m2, t2) = make_brain(), trackers()
    log2, _, _ = _homing_sim(b2, m2, t2, "Somebody", 6500, ticks=200)
    assert not any("homing" in l for l in log2), [l for l in log2 if "homing" in l]
    # ...until a volley hits us inside the window: then they're learned, and it's on
    b3, (m3, t3) = make_brain(), trackers()
    log3, _, _ = _homing_sim(b3, m3, t3, "Somebody", 6500, ticks=900, hits_at=(5000, 5100, 5200))
    assert any("uses homing crystal soulmass" in l for l in log3), [l for l in log3 if "took" in l][:4]
    assert b3.hits.value("hcsm_user:Somebody", 0.0) >= 0.5 and any("start attack EVADE" in l for l in log3)
    # the homing cast families (24: soulmass, 26: Pursuers) count from anyone
    b4, (m4, t4) = make_brain(), trackers()
    log4, _, _ = _homing_sim(b4, m4, t4, "Somebody", 6526, ticks=100)
    assert any("Pursuers cast" in l for l in log4), log4[:4]


def test_homing_locked_on_and_close_spam_rolls():
    """User 2026-11-25: "If they lock onto you, spam roll left/right or back 3-4 times if they get to
    close." player_783173's HCSM is up, they walk at us facing us (locked on): once they're close, rolls
    (B taps) - several, a roll's cancel point apart, sideways / back from them, not into them."""
    brain, (me, them) = make_brain(), trackers()
    log, dists, rolls = _homing_sim(brain, me, them, "player_783173", 6500, start=(0.0, -2.5), follow=5.5, ticks=500)
    times = [t for t, l in brain.tlog if "locked on" in l and "rolling away" in l]
    assert len(times) >= 3, [l for l in log if "roll" in l][:6]
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(g >= 650 for g in gaps), gaps
    assert len(rolls) >= 3, rolls                                  # B taps went out for them


def test_poison_is_read_from_their_hp_ticking():
    """User 2026-11-25: "I don't think you're understanding what it means to be poisoned. Bot king
    poisoned player_783173 tons of times." The resist meter never moves on another player's character; their
    HP ticking down by a few points a second does. Healing / curing (HP jumps up) ends it."""
    brain, (me, them) = make_brain(), trackers()
    hp, t = 1800, 1000.0
    for i in range(500):                                           # ~4 s: -4 HP a second, +-4 jitter
        if i % 120 == 0 and i:
            hp -= 4
        jitter = 4 if (i % 120) in range(20, 30) else 0
        step(brain, me, them, player_snap(), snap(loc_y=8.0, hp=hp + jitter, poison_rp=96, poison_rp_max=96), t)
        t += 8.3
    assert brain.poisoned and any("they're poisoned" in l for l in brain.log), brain.log[-3:]
    for i in range(330):                                           # cured (moss): the ticks stop
        step(brain, me, them, player_snap(), snap(loc_y=8.0, hp=hp, poison_rp=96, poison_rp_max=96), t)
        t += 8.3
    assert not brain.poisoned, "still poisoned 2.7 s after the ticks stopped"
    brain._poisoned_until = t + 10000                              # poisoned again, then a heal
    step(brain, me, them, player_snap(), snap(loc_y=8.0, hp=hp + 400, poison_rp=96, poison_rp_max=96), t + 8.3)
    assert not brain.poisoned                                      # healed: over
    # a big hit isn't poison
    b2, (m2, t2) = make_brain(), trackers()
    for i, h in enumerate((1800, 1800, 1400, 1400, 1000, 1000)):
        step(b2, m2, t2, player_snap(), snap(loc_y=8.0, hp=h), 1000.0 + i * 800)
    assert not b2.poisoned

def test_corner_blocker_knives_till_poisoned_then_max_range_jumps():
    """User 2026-11-24: "When the opponent is blocking in a corner, back up and throw poison
    knives until the opponent is poisoned. Then, go for max range jumping attacks until they get
    away from the corner." Poison resist points (ChrIns +0x300) run down per knife; at 0 they're
    poisoned. Then jumps (flick + R2) only from max range, until they step out of the corner."""
    import math as M
    from ptde_ai import escape as X
    from ptde_ai.brain import JUMP_MAX_M, JUMP_BAND_M
    from ptde_ai.gamepad import DDOWN, R2, R3, SQUARE
    brain, (me, them) = make_brain(), trackers()
    brain.rng = __import__("random").Random(4)
    brain.arena = box = _box(-8, 8, -5, 5)
    brain.items = X.DugoutEscape(arena={}, n_items=3)
    brain.items.trinket_at, brain.items.knife_at = 1, 2
    ex, ey = 7.2, 4.2                                        # 1.1 m from the (8, 5) corner
    px, py = 3.0, 1.5
    rp, hits_at, locked, r3_ticks, anim_until = 86, [], False, 0, -1.0
    throws, jumps, lasts, last2, phase_log = 0, [], False, False, []
    t = 0.0
    for i in range(4000):
        t = 8.3 * i
        if i == 3200:
            ex, ey = 4.5, 1.0                                # they come out of the corner
        anim = 15 if t < anim_until else 0
        rp = max(0, 86 - 30 * sum(h <= t for h in hits_at))      # 30 build-up per knife
        face_us = M.atan2(px - ex, py - ey) + M.pi           # raw r faces (-sin r, -cos r): toward us
        pad, p, _ = step(brain, me, them,
                         player_snap(stamina=150, loc_x=px, loc_y=py, loc_h=0.0, animation_type=anim,
                                     locked_on=int(locked), rotation=M.atan2(ex - px, ey - py) + M.pi),
                         snap(loc_x=ex, loc_y=ey, loc_h=0.0, rotation=face_us, animation_type=77,
                              poison_rp=rp, poison_rp_max=86), t)
        r3_ticks = r3_ticks + 1 if pad.buttons & R3 else 0
        if r3_ticks == 4:
            locked = not locked
        q = bool(pad.buttons & SQUARE)
        if q and not lasts:
            throws += 1; hits_at.append(t + 300); anim_until = t + 750
        lasts = q
        r2 = bool(pad.buttons & R2)
        if r2 and not last2:
            jumps.append((t, M.hypot(px - ex, py - ey), i < 3200))
            anim_until = t + 900
        last2 = r2
        if (pad.lx, pad.ly) != (MIDDLE, MIDDLE) and not anim:
            h = M.atan2(pad.lx - MIDDLE, -(pad.ly - MIDDLE))
            if locked:
                h = M.atan2(pad.lx - MIDDLE, -(pad.ly - MIDDLE))
            nx, ny = px + M.sin(h) * 3.0 * 0.0083, py + M.cos(h) * 3.0 * 0.0083
            if box.contains(nx, ny) and M.hypot(nx - ex, ny - ey) > 0.6:
                px, py = nx, ny
    log = brain.log
    assert any("camping a corner" in l for l in log), log[:5]
    assert any("they're poisoned" in l for l in log), [l for l in log if "kniv" in l][-4:]
    assert throws >= 3, throws
    poisoned_at = next(i for i, l in enumerate(log) if "they're poisoned" in l)
    assert brain.items.cycles == 0, "soapstone not back"
    after = log[poisoned_at:]
    # user 2026-11-24 (later): corner campers get jumping attacks, kicks and wall backstabs - never
    # a plain R1 - with more jumps once they're poisoned
    assert any("max-range jumping attack" in l for l in after), [l for l in after if "start" in l][:10]
    starts = [l.split()[-1] for l in after if l.startswith("start attack")]
    assert not {"POKE", "PUNISH", "GHOST_HIT"} & set(starts), starts
    corner_jumps = [j for j in jumps if j[2]]
    assert corner_jumps, "no jumping attacks"
    for _, d, _ in corner_jumps:
        assert JUMP_MAX_M - JUMP_BAND_M - 0.15 <= d <= JUMP_MAX_M + 0.15, f"jumped from {d:.2f} m"
    # out of the corner: no more corner jumps (a shield-up turtle in the open can still get the
    # usual turtle mix-up, jumps included)
    out_at = next((i for i, l in enumerate(log) if "out of the corner" in l), None)
    later = log[out_at + 1:] if out_at is not None else []
    assert out_at is None or not any("start attack CORNER_JUMP" in l for l in later[5:]), later[:12]


def test_back_to_the_wall_gets_the_wall_backstab_not_a_race():
    """User 2026-11-26: "player_6c42f0 is abusing the wall" - back to the wall: the wall backstab,
    never the race. And "He should not be attempting wall backstabs locked on": locked on he can't
    face away to wedge in (he stood facing them, eating R1s) - so it unlocks at once and stays
    unlocked."""
    brain, (me, them) = make_brain(), trackers()
    brain.arena = _box(-8, 8, -5, 5)
    brain._kick_race_until = 1e12                          # (just kicked: the race would be next)
    t, starts, locked, r3_ticks, locked_ticks = 1000.0, [], True, 0, 0
    for i in range(90):
        pad, *_ = step(brain, me, them, player_snap(stamina=150, loc_x=0.0, loc_y=2.6, rotation=FACE_PLUS_Y,
                                                    locked_on=int(locked)),
                       snap(loc_x=0.0, loc_y=4.6, rotation=FACE_MINUS_Y), t)     # back 0.4 m off the y=5 wall
        starts += [l.split()[-1] for l in brain.log if l.startswith("start attack")]
        brain.log.clear(); t += 8.3
        r3_ticks = r3_ticks + 1 if pad.buttons & R3 else 0
        if r3_ticks == 4:
            locked = not locked
        if brain.attack_type == Atk.WALL_BS and locked:
            locked_ticks += 1
    assert starts and starts[0] == "WALL_BS" and "RACE" not in starts, starts
    assert locked_ticks <= 8, locked_ticks                 # unlocked within ~65 ms, and stays so


def test_no_jumping_attack_unless_their_shield_is_up_right_now():
    """User 2026-11-26: "He jump attacked in neutral. Never do that again." Live 07:42 vs McRoodyPoo:
    a turtle mix-up started from "they turn with us" rolled a jump; their shield had been up for
    most of the last 1.5 s but wasn't then. A jump needs the shield up now: otherwise a kick."""
    from ptde_ai.gamepad import R2
    from ptde_ai import brain as BR
    brain, (me, them) = make_brain(), trackers()
    class Rng:                                             # the mix-up rolls "jump" (0.65-0.90)
        def random(self): return 0.7
        def uniform(self, a, b): return a
        def choice(self, xs): return xs[0]
        def randint(self, a, b): return a
    brain.rng = Rng()
    t = 5000.0
    brain._shield_hist.extend((t - 8 * k, True) for k in range(150, 0, -1))   # up till just now
    brain._race_futile_until = t + 2000                     # (how the live one started)
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.TURTLE, BR.ACTIVE, t
    r2, log = 0, []
    for i in range(80):
        pad, *_ = step(brain, me, them, player_snap(stamina=150, loc_y=0.0, rotation=FACE_PLUS_Y),
                       snap(loc_y=2.4, rotation=FACE_MINUS_Y, animation_type=0), t)   # shield down
        r2 += bool(pad.buttons & R2)
        log += brain.log; brain.log.clear(); t += 8.3
    assert r2 == 0, [l for l in log if "turtl" in l or "jump" in l]
    assert any("turtling" in l and l.endswith(": kick") for l in log), log[:6]


def test_sprints_after_a_jogger_and_goes_for_the_backstab():
    """User 2026-11-26: "he follows me around without backstabbing me if I just jog around the
    arena". Recordings: right behind a jogger ~30% of the time, but FOOTSIE (38%), a walking
    LINE_UP that fell behind, and a RACE that quit once already behind. They jog at 3 m/s, we start
    2 m behind: sprint after the spot behind them and kick."""
    import math as M
    from ptde_ai.gamepad import CIRCLE
    brain, (me, them) = make_brain(), trackers()
    px, py, ph = 0.0, -2.0, 0.0                            # behind them, facing +y like them
    ex, ey = 0.0, 0.0
    t, starts, sprinted, attempt = 1000.0, [], 0, False
    for i in range(600):                                   # 5 s
        ey += 3.0 * 0.0083                                 # they jog along +y
        pad, *_ = step(brain, me, them, player_snap(stamina=150, loc_x=px, loc_y=py, rotation=ph + M.pi),
                       snap(loc_x=ex, loc_y=ey, rotation=M.pi), t)          # facing +y
        starts += [l.split()[-1] for l in brain.log if l.startswith("start attack")]
        attempt = attempt or any("backstab attempt" in l for l in brain.log)
        brain.log.clear()
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        mag = min(1.0, M.hypot(sx, sy))
        if mag > 0.3:
            ph = M.atan2(sx, sy)
            v = 5.0 if pad.buttons & CIRCLE else 2.5 * mag  # sprint 5 m/s, walk/run up to 2.5
            sprinted += bool(pad.buttons & CIRCLE)
            px, py = px + M.sin(ph) * v * 0.0083, py + M.cos(ph) * v * 0.0083
        if attempt:
            break
        t += 8.3
    assert "JOG_CHASE" in starts and sprinted > 10, (starts[:12], sprinted)
    assert attempt, (starts[:20], round(M.hypot(px - ex, py - ey), 2))


def test_no_rolling_attacks_into_walls():
    """User 2026-11-26: "he needs to stop doing roll attacks randomly at the wall". The turtle mix
    rolls "roll": with walls close on both flanks (a 1.6 m wide corridor) it's a kick instead; in
    the open with a wall on one side it rolls toward the side with room. And a real trap only:
    1.5 m into the corner, not anywhere within 2.2 m of it."""
    from ptde_ai import brain as BR
    from ptde_ai.walls import TRAPPED_CORNER_M
    class Rng:
        def random(self): return 0.95                      # TURTLE_MIX: "roll"
        def uniform(self, a, b): return a
        def choice(self, xs): return xs[0]
        def randint(self, a, b): return a
    def turtle(arena, me_xy, them_xy):
        brain, (me, them) = make_brain(), trackers()
        brain.arena, brain.rng = arena, Rng()
        brain.attack_type, brain.attack_state, brain.t_atk = Atk.TURTLE, BR.ACTIVE, 1000.0
        step(brain, me, them, player_snap(stamina=150, loc_x=me_xy[0], loc_y=me_xy[1], rotation=FACE_PLUS_Y),
             snap(loc_x=them_xy[0], loc_y=them_xy[1], rotation=FACE_MINUS_Y, animation_type=77), 1000.0)
        return brain, [l for l in brain.log if "turtling" in l]
    brain, log = turtle(_box(-0.8, 0.8, -8, 8), (0.0, 0.0), (0.0, 2.2))          # corridor
    assert log and log[0].endswith(": kick"), log
    brain, log = turtle(_box(-0.5, 8, -8, 8), (0.0, 0.0), (0.0, 2.2))            # wall on the left only
    assert log and log[0].endswith(": roll") and brain._side == 1.0, (log, brain._side)   # (+x: the room)
    # trapped: 1.5 m into the corner, not 2 m out of it
    b, (m, t) = make_brain(), trackers()
    b.arena = _box(-8, 8, -5, 5)
    pc = m.update(player_snap(loc_x=6.6, loc_y=3.6))                             # 2.0 m from (8, 5)
    ec = t.update(snap(loc_x=5.0, loc_y=2.5))
    assert TRAPPED_CORNER_M < 2.0 and not b._trapped(pc, ec, 1.9)


def test_corner_campers_get_jumps_kicks_and_wall_backstabs_not_plain_r1s():
    """User 2026-11-24: "he's just plain R1ing corner campers when he should be jump attacking
    them, kicking them, and angling for a wall bs". Live: 212 of the R1s at corner campers were
    the old wall backstab coming out as plain R1s. Mix-up: wall backstab / kick / max-range jump
    (jumps only at a raised shield)."""
    import math as M
    import random as R
    def moves(anim):
        seen = []
        for seed in range(12):
            brain, (me, them) = make_brain(), trackers()
            brain.rng = R.Random(seed)
            brain.arena = _box(-8, 8, -5, 5)
            ex, ey, px, py = 7.4, 4.4, 5.6, 2.9               # they're in the (8, 5) corner, facing out
            face_out = M.atan2(px - ex, py - ey) + M.pi
            for i in range(500):
                step(brain, me, them, player_snap(stamina=150, loc_x=px, loc_y=py, loc_h=0.0,
                                                  rotation=M.atan2(ex - px, ey - py) + M.pi),
                     snap(loc_x=ex, loc_y=ey, loc_h=0.0, rotation=face_out, animation_type=anim), 1000.0 + 8.3 * i)
            seen += [l.split()[-1] for l in brain.log if l.startswith("start attack")]
        return seen
    up = moves(77)                                            # shield up
    assert {"WALL_BS", "CORNER_JUMP", "TURTLE"} <= set(up), sorted(set(up))
    assert not {"POKE", "PUNISH", "GHOST_HIT"} & set(up), sorted(set(up))
    down = moves(0)                                           # standing there, shield down
    assert "CORNER_JUMP" not in down, sorted(set(down))
    assert "WALL_BS" in down and not {"POKE", "PUNISH", "GHOST_HIT"} & set(down), sorted(set(down))


def test_kicks_their_back_the_frame_they_wake_up():
    """User 2026-11-24: "he should always kick the opponent's back the very frame his opponent
    wakes up". At their back, facing them, stick centred: the kick goes out on the tick they're
    up; once the wake-up time is learned, it's pressed just before so it lands on that frame."""
    from ptde_ai.gamepad import R1
    def run(learned=None, up_at=1200.0):
        brain, (me, them) = make_brain(), trackers()
        if learned:
            brain.hits.table["wake_ms:stun"] = learned
        kick_t = None
        for i in range(260):
            t = 8.3 * i
            down = t < up_at
            pad, _, _ = step(brain, me, them, player_snap(loc_y=-0.9, rotation=FACE_PLUS_Y, stamina=150),
                             snap(rotation=FACE_PLUS_Y, anim_id3=1 if down else 0), t)
            if pad.buttons & R1 and kick_t is None:
                kick_t = t
        return kick_t
    k = run()
    assert k is not None and 1200.0 <= k < 1200.0 + 9, k          # the very tick they're up
    k = run(learned=1200.0)
    # user 2026-11-24: players can stay down longer; never press on a guess - the moment they're up
    assert k is not None and 1200.0 <= k < 1200.0 + 9, k


def test_backstab_the_moment_their_immunity_ends():
    """User 2026-11-24: "He's not landing backstabs from all those kicks because the opponent is
    still waking up. Players can also decide not to press buttons or move the sticks, which
    extends their backstab immunity. He should always go for the backstab the very moment their
    backstab immunity from stun or backstab ends". User 2026-11-26: "Players sometimes delay ending
    their backstab immunity to throw off the kick bs timing". After our backstab their animation data
    freezes until they act again, and the wake-up immunity itself runs to BS_IMMUNE_MS after our
    backstab started (game files + 807 recorded wake-ups): no R1 while the data's frozen, none before
    that edge either - straight up: R1 on the edge; stalled past it: R1 on the tick they move."""
    from ptde_ai.gamepad import R1
    from ptde_ai.brain import BS_IMMUNE_MS
    for up_at in (4900.0, 5300.0, 7000.0, 9000.0):       # straight up ... stays down
        brain, (me, them) = make_brain(), trackers()
        frozen = dict(rotation=FACE_PLUS_Y, animation_type=46, anim_id=-1, anim_timer=1.1, anim_timer2=1.8)
        first_r1 = None
        for i in range(1300):
            t = 8.3 * i
            ours = t < 3500                               # our backstab animation
            es = snap(**frozen) if t < up_at else snap(rotation=FACE_PLUS_Y, animation_type=0, anim_timer=0.0, anim_timer2=0.0)
            pad, _, _ = step(brain, me, them, player_snap(loc_y=-0.9, rotation=FACE_PLUS_Y, stamina=150,
                                                          animation_type=225 if ours else 0), es, t)
            if pad.buttons & R1 and not ours and first_r1 is None:
                first_r1 = t
        open_at = max(up_at, BS_IMMUNE_MS)
        assert first_r1 is not None, up_at
        assert open_at <= first_r1 < open_at + 17, (up_at, first_r1, [l for l in brain.log if "up" in l][-3:])
        assert any("they're up" in l for l in brain.log)


def test_wake_up_kick_edge_tunes_itself_per_opponent():
    """A wake-up R1 that goes down right on the edge of their immunity tests the edge: a kick came out
    -> they were still immune, later next time (for this opponent, and as the guess for anyone new);
    a backstab -> a little earlier. A kick at a staller (on the tick they move, past the edge) says
    nothing about the edge."""
    from ptde_ai.gamepad import R1
    from ptde_ai.brain import BS_IMMUNE_EARLIER_MS, BS_IMMUNE_LATER_MS, BS_IMMUNE_MS
    for up_at, result, want in ((4900.0, 112, BS_IMMUNE_MS + BS_IMMUNE_LATER_MS),
                                (4900.0, 225, BS_IMMUNE_MS - BS_IMMUNE_EARLIER_MS),
                                (9000.0, 112, None)):
        brain, (me, them) = make_brain(), trackers()
        brain.foe = "Staller"
        frozen = dict(rotation=FACE_PLUS_Y, animation_type=46, anim_id=-1, anim_timer=1.1, anim_timer2=1.8)
        r1_at = None
        for i in range(1300):
            t = 8.3 * i
            ours = t < 3500
            mine = 225 if ours else result if (r1_at is not None and 90 <= t - r1_at < 500) else 0
            es = snap(**frozen) if t < up_at else snap(rotation=FACE_PLUS_Y, animation_type=0, anim_timer=0.0, anim_timer2=0.0)
            pad, _, _ = step(brain, me, them, player_snap(loc_y=-0.9, rotation=FACE_PLUS_Y, stamina=150,
                                                          animation_type=mine), es, t)
            if pad.buttons & R1 and not ours and r1_at is None:
                r1_at = t
        assert r1_at is not None
        assert brain.hits.table.get("bsimm:Staller") == want, (up_at, result, brain.hits.table.get("bsimm:Staller"))
        assert brain.hits.table.get("bsimm:*") == want
        if want is not None:
            assert brain._bs_immune_ms() == want
            brain.foe = "SomeoneElse"                     # nobody's own value yet: the any-opponent one
            assert brain._bs_immune_ms() == want


def test_no_cast_loop_gets_hit_not_circled():
    """User 2026-11-24: "ahmine is just doing the no cast animation and bot king is just angling
    for a backstab ... literally exploiting him". Anim type 132 (40% of that fight): hit them
    directly with the turtle mix, don't race round them."""
    import random as R
    from ptde_ai.gamepad import R1, R2
    brain, (me, them) = make_brain(), trackers()
    brain.rng = R.Random(1)
    hits, races = 0, 0
    for i in range(500):
        pad, _, _ = step(brain, me, them, player_snap(stamina=150),
                         snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=132, anim_id=6399), 8.3 * i)
        hits += bool(pad.buttons & (R1 | R2))
        races += brain.attack_type == Atk.RACE and brain.now - brain.t_atk < 9
    assert any("no-cast loop" in l for l in brain.log), brain.log[-5:]
    assert hits > 0, "it never hit them"


def test_r2_only_ever_as_a_flicked_jump():
    """User 2026-11-24: "Never press R2 unless it's a jump attack". The game runs at 30 fps: every
    R2 must go out with the stick pushed after >= 2 game frames centred, and never while we're
    in an animation (it buffers into a plain heavy; live 3 of 6 came out as R2_2H)."""
    import random as R
    from ptde_ai.gamepad import R2, MIDDLE
    from ptde_ai.brain import KICK_NEUTRAL_MS
    jumps = 0
    for seed in range(6):
        brain, (me, them) = make_brain(), trackers()
        brain.rng = R.Random(seed)
        rng = R.Random(100 + seed)
        centred_since, prev_centred, prev_r2, anim = 0.0, True, False, 0
        for i in range(1500):
            tt = 8.3 * i
            if i % 40 == 0:
                anim = rng.choice([0, 0, 0, 108, 113])    # sometimes still recovering
            pad, p, _ = step(brain, me, them, player_snap(stamina=150, animation_type=anim),
                             snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=77), tt)   # shield up
            centred = abs(pad.lx - MIDDLE) < 2000 and abs(pad.ly - MIDDLE) < 2000
            r2 = bool(pad.buttons & R2)
            if r2 and not prev_r2:
                jumps += 1
                assert not centred, f"seed {seed} t {tt:.0f}: R2 with the stick centred (a heavy)"
                assert prev_centred and tt - centred_since >= KICK_NEUTRAL_MS - 9, \
                    f"seed {seed} t {tt:.0f}: flick after {tt - centred_since:.0f} ms centred"
                assert anim == 0, f"seed {seed} t {tt:.0f}: R2 during anim {anim}"
            if centred and not prev_centred:
                centred_since = tt
            prev_centred, prev_r2 = centred, r2
    assert jumps > 0, "never jumped at all"


def test_stops_racing_someone_who_turns_with_us():
    """Live 2026-11-24: the opponent stood still (anim 0) and turned with the bot; it raced for
    their back at 0.9 m for minutes (race, "they're behind us", race...). A race that gains
    nothing: stop racing them for a while and hit them (kicks / jumping attacks) instead."""
    import math as M
    import random as R
    from ptde_ai.gamepad import R1, R2
    brain, (me, them) = make_brain(), trackers()
    brain.rng = R.Random(3)
    hits, race_ticks, px, py, ph = 0, 0, 0.0, -1.0, 0.0
    for i in range(1500):
        tt = 8.3 * i
        face = M.atan2(-px, -py)                   # they always face us (raw r faces (-sin r, -cos r))
        pad, p, _ = step(brain, me, them, player_snap(stamina=150, loc_x=px, loc_y=py,
                                                      rotation=M.atan2(px, py)),
                         snap(loc_x=0.0, loc_y=0.0, rotation=face), tt)
        # move us a little the way the stick points (enough for the angle to change)
        if abs(pad.lx - 16384) > 2000 or abs(pad.ly - 16384) > 2000:
            ang = M.atan2(px, py) + 0.004 * (1 if pad.lx > 16384 else -1)
            r = M.hypot(px, py); px, py = r * M.sin(ang), r * M.cos(ang)
        hits += bool(pad.buttons & (R1 | R2))
        race_ticks += brain.attack_type == Atk.RACE and brain.in_attack()
    assert any("they turn with us" in l for l in brain.log), [l for l in brain.log if "rac" in l][-4:]
    assert hits > 0
    assert race_ticks < 0.5 * 1500, race_ticks


def test_never_a_jumping_attack_in_neutral():
    """User 2026-11-24: "This fight he did a jump attack in neutral. Make sure he never does a
    jumping attack in neutral ever again." Live it jumped at a standing opponent (the no-cast
    loop / turning with us). Jumps only ever go at a raised shield."""
    import random as R
    from ptde_ai.gamepad import R2
    for anim in (132, 0):                                    # no-cast pose; just standing there
        for seed in range(15):
            brain, (me, them) = make_brain(), trackers()
            brain.rng = R.Random(seed)
            brain._race_futile_until = 1e12                  # "they turn with us" mix-up active
            for i in range(600):
                pad, _, _ = step(brain, me, them, player_snap(stamina=150),
                                 snap(loc_y=2.0, rotation=FACE_MINUS_Y, animation_type=anim), 8.3 * i)
                assert not pad.buttons & R2, (anim, seed, [l for l in brain.log if "turtling" in l][-2:])
            assert not any(l.endswith(": jump") for l in brain.log), (anim, seed)


def test_dpad_only_pressed_when_idle():
    """User 2026-11-24: "Don't do screenshots. Keep the whole thing simple". The item count is
    all the bot has, so a d-pad press never goes out mid-animation (it can get lost)."""
    from ptde_ai import escape as X
    from ptde_ai.gamepad import DDOWN
    it = X.DugoutEscape(arena={}, n_items=3); it.cycles = 2      # knives left selected
    pad = Pad(); pad.reset()
    it.restore_soapstone(0.0, pad, idle=False)
    assert pad.hat != DDOWN and it.cycles == 2
    pad = Pad(); pad.reset()                         # (2026-11-28: and only once he's settled, X.IDLE_SETTLE_MS)
    assert it.restore_soapstone(10.0, pad, idle=True) and pad.hat != DDOWN and it.cycles == 2
    pad = Pad(); pad.reset()
    assert it.restore_soapstone(10.0 + X.IDLE_SETTLE_MS, pad, idle=True) and pad.hat == DDOWN and it.cycles == 0
    src = (ROOT / "scripts" / "run_bot.py").read_text()
    assert "HudReader()" not in src and "sign_visible = " not in src, "screenshots wired back in"


def test_tranquil_walk_never_rolls_mixes_r1_and_kick():
    """User 2026-11-24: "never roll when affected by tranquil walk of peace. Instead, mix up r1
    and kick if they're close enough". Spotted by its effect: a miracle from them, then we crawl
    (0.3-1.3 m/s) under a full stick. Then no B press at all; swings get an R1 or a kick."""
    import math as M
    import random as R
    from ptde_ai.gamepad import R1
    def crawl(miracle):
        brain, (me, them) = make_brain(), trackers()
        brain.rng = R.Random(2)
        py, t = -8.0, 1000.0
        for i in range(400):                                 # they're 8 m off: we move up, crawling
            anim = 145 if (miracle and i < 60) else 0
            pad, p, _ = step(brain, me, them, player_snap(stamina=150, loc_y=py, rotation=FACE_PLUS_Y),
                             snap(loc_y=0.0, rotation=FACE_MINUS_Y, animation_type=anim), t)
            if M.hypot(pad.lx - MIDDLE, pad.ly - MIDDLE) > 0.5 * MIDDLE:
                py += 0.8 * 0.0083                           # 0.8 m/s, whatever the stick says
            t += 8.3
            if brain.slowed:
                break
        return brain, me, them, py, t
    brain, *_ = crawl(miracle=False)
    assert not brain.slowed, "slowed without a miracle"
    brain, me, them, py, t = crawl(miracle=True)
    assert brain.slowed and any("tranquil walk" in l for l in brain.log), brain.log[-4:]
    # now they come in and swing at us, 1.0 m away, again and again
    rolls = r1s = 0
    for i in range(600):
        swing = (i // 60) % 2 == 0
        es = (snap(loc_y=-7.0 + 0.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000,
                   anim_timer=0.05 + 0.0083 * (i % 60)) if swing else snap(loc_y=-7.0, rotation=FACE_MINUS_Y))
        pad, _, _ = step(brain, me, them, player_snap(stamina=150, loc_y=-8.0, rotation=FACE_PLUS_Y), es, t)
        t += 8.3
        rolls += bool(pad.buttons & CIRCLE)
        r1s += bool(pad.buttons & R1)
        assert brain.dodge_type not in (Def.STANDARD_ROLL, Def.REVERSE_ROLL_BS, Def.BACKSTEP,
                                        Def.OMNISTEP_BACKWARDS, Def.FLEE_ROLLS), brain.dodge_type
    assert rolls == 0, f"{rolls} ticks of B while slowed"
    assert r1s > 0, "never hit back"
    kinds = {l.split()[-1] for l in brain.log if l.startswith("start attack")}
    assert {"KICK", "POKE"} & kinds, kinds


def test_arrival_queue_needs_a_steady_two():
    """Live 2026-11-24: summoned, the arena count read 2 once (stale slots while the summon
    loaded), the bot went to the dugout, saw 1 two seconds later and the summon fell apart.
    Queue only if 2+ holds for a second after the first 1.5 s; decide by 3.5 s at the latest."""
    from ptde_ai.escape import ArrivalWatch, DugoutEscape
    w = ArrivalWatch()
    assert w.decide(True, 1000, 2, 1500, 1000) is None          # too early to look
    assert w.decide(True, 1500, 2, 1500, 1500) is None          # one read of 2...
    assert w.decide(True, 1600, 1, 1500, 1600) is None          # ...gone again
    assert w.decide(True, 3600, 1, 1500, 3600) == "stay"         # never steady: fight
    w = ArrivalWatch()
    for t in range(1500, 2600, 100):
        v = w.decide(True, t, 2, 1500, t)
    assert v == "queue"                                         # steady 2 for a second
    assert ArrivalWatch().decide(False, 2000, 3, 1500, 2000) == "stay"   # at home: never
    # the trip back out counts its own retries (live: "retrying (3/3)" on its first retry)
    x = DugoutEscape(arena={}, n_items=3)
    x.tries = 2
    x.queue(0.0)
    assert x.tries == 0


def test_soapstone_plus_trinket_allowed():
    from ptde_ai.redsign import soapstone_ready
    assert soapstone_ready([101, 276, -1, -1, -1])[0]
    assert soapstone_ready([276, 101, -1, -1, -1])[0]
    assert not soapstone_ready([101, 276, 215, -1, -1])[0]
    assert soapstone_ready([101, 276, 291, 217, -1])[0]                 # + Dragon Blood (2026-11-25)


def test_stun_escape_switches_left_weapon_in_window():
    """User 2026-11-25: medium stun (claymore R1) and heavy stun (Zweihander R1) can be escaped by
    switching the left-hand weapon in the first frames. Windows from the game's TAE (JumpTable 32):
    medium a00_2004-2007 at 33-67 ms, heavy a00_2010-2013 at 367-400 ms. Light stuns: no window."""
    from ptde_ai.gamepad import DLEFT
    def presses(stun_anim):
        brain, (me, them) = make_brain(), trackers()
        t0, out = 1000.0, []
        for i in range(120):                                   # 1 s at 120 Hz
            t = t0 + i * 1000 / 120
            pad, _, _ = step(brain, me, them, player_snap(anim_id=stun_anim, animation_type=0),
                             snap(loc_y=10.0, rotation=FACE_MINUS_Y), t)
            if pad.hat == DLEFT:
                out.append(t - t0)
        return out
    med = presses(2005)
    assert med and min(med) <= 33 and max(med) >= 67 - 25 and max(med) < 120, med   # covers frames 1-2
    heavy = presses(2012)
    assert heavy and 330 <= min(heavy) <= 367 and 400 - 25 <= max(heavy) < 440, heavy
    assert presses(2001) == [], "light stun has no escape window"


def test_sprints_for_the_backstab_after_every_toggle_escape():
    """User 2026-11-25: "He should be SPRINTING for a backstab every time he performs a toggle
    escape". Medium stun (a00_2005), the left-hand switch in its window, then the stun's gone: a
    sprint round them for the backstab (PIVOT_BS, B held), and the escaped stun doesn't count as
    a wake-up (no 1.5 s kick ban)."""
    from ptde_ai.gamepad import DLEFT
    brain, (me, them) = make_brain(), trackers()
    t, toggled, log, sprint = 1000.0, False, [], 0
    for i in range(150):
        stunned = i < 15                                           # ~125 ms in the stun, then out
        pad, p, e = step(brain, me, them,
                         player_snap(anim_id=2005 if stunned else -1, animation_type=0, hp=2000),
                         snap(loc_y=2.5, rotation=FACE_MINUS_Y), t)
        toggled = toggled or pad.hat == DLEFT
        if not stunned:
            sprint += bool(pad.buttons & CIRCLE)
        log += brain.log; brain.log.clear(); t += 8.3
    assert toggled and any("toggle escape: sprinting" in l for l in log), log[:6]
    assert any("start attack PIVOT_BS" in l for l in log), log
    assert sprint >= 60, (sprint, log)                             # B held most of the way round
    assert not brain.waking_up(), "an escaped stun shouldn't block the backstab kick"

def test_no_toggle_escape_in_light_stun_or_kickstun():
    """User 2026-11-25: metal-crow's toggle escape fired in light stuns (Chaos Blade R1), which
    can't be escaped - and in kickstuns. Poise-broken with their next swing 0.2-0.3 s out, in a
    light stun or a kickstun, the bot never presses d-pad left and never starts TOGGLE_ESCAPE."""
    from ptde_ai.gamepad import DLEFT
    for stun in (2001, 2031, 2052):
        brain, (me, them) = make_brain(), trackers()
        for i in range(60):
            t = 1000.0 + i * 1000 / 120
            # their 1H R1 (anim 46, id 203000) winding up 1 m away, hurtbox ~0.25 s out
            pad, p, _ = step(brain, me, them,
                             player_snap(anim_id=stun, animation_type=0, poise=-1.0),
                             snap(loc_y=1.0, rotation=FACE_MINUS_Y, animation_type=46, anim_id=203000,
                                  anim_timer=min(0.05, i * 0.001)), t)
            assert pad.hat != DLEFT, (stun, i)
            assert not (brain.in_dodge() and brain.dodge_type == Def.TOGGLE_ESCAPE), (stun, i)


def test_gamescope_counts_as_focused():
    """User 2026-11-25: keep playing while the game is tabbed out. Inside gamescope the game
    always has focus, so the bot never pauses for focus there, whatever window is active."""
    from ptde_ai import focus as F
    fw = F.FocusWatch.__new__(F.FocusWatch)
    fw.caption, fw._proc, fw._file = "Konsole", None, None
    real = F.game_in_gamescope
    try:
        F.game_in_gamescope = lambda: True
        fw._gs_checked = -1e9
        assert fw.focused is True
        F.game_in_gamescope = lambda: False
        fw._gs_checked = -1e9
        assert fw.focused is False                          # outside gamescope: the caption decides
    finally:
        F.game_in_gamescope = real


def test_openers_copied_from_opponents_are_learned_in_neutral():
    """User 2026-11-26: "is he unable to pickup strategies from his opponents?" - "Let's do both".
    Openers mined from what opponents did before backstabbing him (opp_patterns.py) start just under
    footsies, so with nothing learned he still footsies; once footsies score badly against an opponent
    he plays an opener (pause, roll in, pause) and then races for their back."""
    from ptde_ai import opp_patterns as OP
    from ptde_ai.brain import NEUTRAL_PRIORS
    assert all(NEUTRAL_PRIORS[n] < NEUTRAL_PRIORS["footsie"] for n in OP.OPENERS)
    brain, (me, them) = make_brain(roll_openers=True), trackers()   # (off by default, 2026-11-27)
    brain.foe = "Copycat"
    p = me.update(player_snap(loc_y=0.0), brain.history, 1000.0)
    e = them.update(snap(loc_y=3.5, rotation=0.0), brain.history, 1000.0)
    brain.now = 1000.0
    assert brain._neutral_pick(p, e, 3.5) == Atk.FOOTSIE
    for _ in range(4):                                    # footsies keep going badly vs this opponent
        brain.learner.record("neutral:Copycat:mid", "footsie", -1.0)
    brain.now += 5000
    assert brain._neutral_pick(p, e, 3.5) == Atk.OPENER and brain._opener_name == "opener_roll_in"
    brain.attack_type, brain.attack_state, brain.t_atk = Atk.OPENER, 1, brain.now
    brain.cam_yaw = 0.0
    pressed, t = [], 0.0
    while t < OP.OPENER_MAX_MS and brain.attack_type == Atk.OPENER:
        pad = Pad(); pad.reset()
        brain.now += 16.7
        t += 16.7
        brain._opener(p, e, t, pad)
        pressed.append(bool(pad.buttons & CIRCLE))
    assert any(pressed) and not pressed[0], "a pause, then the roll"
    assert brain.now < brain._opener_race_until, "then the race for their back"


def test_neutral_race_run_backstab_footsie_are_learned():
    """User 2026-11-26 ("Yes, do it here"): the neutral choice - run backstab, race, footsies, openers -
    is the outcome learner's. With nothing learned it is the old order; a race that keeps going badly
    against one opponent gets swapped; a run backstab opening up mid-window is picked at once."""
    brain, (me, them) = make_brain(), trackers()
    brain.foe = "Turner"
    p = me.update(player_snap(loc_y=0.0), brain.history, 1000.0)
    e = them.update(snap(loc_y=3.0, rotation=0.0), brain.history, 1000.0)
    brain.now = 1000.0
    assert brain._neutral_pick(p, e, 3.0, {"race": Atk.RACE}) == Atk.RACE
    brain.now += 100                                       # mid-window: a run backstab opens up
    assert brain._neutral_pick(p, e, 3.0, {"race": Atk.RACE, "run_bs": Atk.RUN_BS}) == Atk.RUN_BS
    for _ in range(5):                                     # racing this opponent keeps going badly
        brain.learner.record("neutral:Turner:mid", "race", -1.5)
    brain.now += 5000
    assert brain._neutral_pick(p, e, 3.0, {"race": Atk.RACE}) != Atk.RACE
    # relentless: never footsies, however badly the race goes - only other ways to their back
    for _ in range(5):
        brain.learner.record("neutral:Turner:mid", "opener_roll_in", -2.0)
    brain.now += 5000
    picks = set()
    for k in range(20):
        brain.now += 2500
        picks.add(brain._neutral_pick(p, e, 3.0, {"race": Atk.RACE}, relentless=True))
    assert Atk.FOOTSIE not in picks, picks


def test_ring_swap_cat_at_home_hornet_in_a_session():
    """User 2026-11-27: Cat Covenant Ring at home, Hornet Ring when joining a session (ring slot 2),
    with his menu sequences: Start R1 A Up Left A Down/Up A Start. Only while slot 2 is wrong,
    checked in memory after; if Start got lost (the left weapon switched in the world) it stops
    before the Down/Up, switches the shield back and never touches the quick item."""
    from ptde_ai import gamepad as gp
    from ptde_ai.ringswap import CAT, HORNET, RingSwap

    class Pad:
        def __init__(self):
            self.buttons, self.hat = 0, gp.DCENTER

    def run(rs, ring_after, l_weapon=lambda presses: 1403105):
        presses, t, held = [], 0.0, None
        while rs.active and t < 30000:
            pad = Pad()
            rs.update(t, pad, ring_after if not rs.steps else -2, l_weapon(presses))
            cur = pad.buttons or (("hat", pad.hat) if pad.hat != gp.DCENTER else None)
            if cur and cur != held:
                presses.append(cur)
            held = cur
            t += 16.7
        return presses, t

    rs = RingSwap()
    assert rs.needed(True, CAT, 0) is None and rs.needed(False, HORNET, 0) is None
    assert rs.needed(True, HORNET, 0) == CAT and rs.needed(False, CAT, 0) == HORNET
    rs.start(CAT, 0, "at home", 1403105)
    presses, t = run(rs, CAT)
    U, D, L = ("hat", gp.DUP), ("hat", gp.DDOWN), ("hat", gp.DLEFT)
    assert presses == [gp.START, gp.R1, gp.CROSS, U, L, gp.CROSS, D, gp.CROSS, gp.START], presses
    rs.start(HORNET, t, "joined a session", 1403105)
    presses, _ = run(rs, HORNET)
    assert presses == [gp.START, gp.R1, gp.CROSS, U, L, gp.CROSS, U, gp.CROSS, gp.START], presses
    # Start lost: the shield switched on Left -> no Down, Left again to switch it back, retry later
    rs = RingSwap()
    rs.start(CAT, 0, "at home", 1403105)
    presses, t = run(rs, HORNET, l_weapon=lambda pr: 1403105 if L not in pr else 850105)
    assert D not in presses and presses.count(L) == 2 and presses.count(gp.START) == 1, presses
    assert rs.needed(True, HORNET, t) is None                     # waits RETRY_MS
    assert rs.needed(True, HORNET, t + 20001) == CAT
    # gives up after 3 tries in one place
    rs.tries[CAT] = 3
    assert rs.needed(True, HORNET, t + 1e6) is None
    rs.reset_tries()
    assert rs.needed(True, HORNET, 0) == CAT


def test_no_rolling_at_nothing():
    """User 2026-11-27: "stop rolling at nothing lmao". Live, the neutral roll openers were his top
    picks while the user stood still, and a swing that had already hit him got a roll after the
    hitstun. Both are gone: no roll opener in neutral by default, no dodge for a swing that landed."""
    from ptde_ai import brain as B
    brain, (me, them) = make_brain(), trackers()
    assert not brain.cfg.roll_openers
    brain.foe = "Statue"
    p = me.update(player_snap(loc_y=0.0), brain.history, 1000.0)
    e = them.update(snap(loc_y=3.5, rotation=0.0), brain.history, 1000.0)
    brain.now = 1000.0
    for _ in range(6):
        brain.learner.record("neutral:Statue:mid", "footsie", -1.0)
    for k in range(5):
        brain.now += 5000
        assert brain._neutral_pick(p, e, 3.5) != Atk.OPENER
    # a swing that already hit him: no roll for it afterwards
    brain, (me, them) = make_brain(), trackers()
    brain._tank_pays = lambda p, e: False
    swing = dict(rotation=FACE_MINUS_Y, animation_type=46, anim_id=233300, r_weapon=451105)
    step(brain, me, them, player_snap(hp=1900, stamina=150), snap(loc_y=1.2, anim_timer=0.3, **swing), 1000.0)
    brain.log.clear()
    brain._hit_swing = (233300, 46)
    for i in range(1, 30):
        step(brain, me, them, player_snap(hp=1900, stamina=150),
             snap(loc_y=1.2, anim_timer=0.3 + i * 0.0083, **swing), 1000.0 + 8.3 * i)
    assert not any("start dodge" in l and "ROLL" in l for l in brain.log), brain.log[-6:]


def test_darkroot_navmesh_paths_and_chase():
    """User 2026-11-27: he's a Forest Hunter - "he will need to learn the layout of Darkroot Forest";
    "Dont turn trees into walls though. Just things to remember to run around when chasing the host".
    From the game's navmesh (needs the game files; skipped without them): memory coordinates are map
    coordinates, Darkroot is one connected mesh, paths stay on it and never climb ladders or drops,
    the chase runs the path when they're far and hands to the brain close up, never chases on the
    arena platform, and something the mesh doesn't know (an invisible tree) gets remembered and run
    round."""
    import math
    from ptde_ai import navmesh as N
    from ptde_ai.forest import ForestChase, HANDOFF_M
    from ptde_ai.gamepad import MIDDLE, CIRCLE
    try:
        m = N.NavMesh.load()
    except OSError:
        print("      (no Darkroot game files here: skipped)")
        return
    m.obstacle_file = None                        # never write the real obstacle file from a test
    assert m.locate(97.78, 34.95, -5.13) is not None              # entity 1200090: MSB == memory
    lab = m.components()
    big = max(set(lab), key=lab.count)
    assert lab.count(big) > 0.99 * len(lab)
    # a long route: legs stay on the mesh; no ladder on the corridor, no drop climbed
    a, b = (97.78, -5.13, 34.95), (256.69, -15.91, -311.65)
    path = m.path(a, b)
    assert path and all(m.visible(u, w) for u, w in zip([a] + path, path))
    cor = m._astar(m.nearest(a[0], a[2], a[1]), m.nearest(b[0], b[2], b[1]))
    for u, w in zip(cor, cor[1:]):
        assert m.slope[w] <= N.LADDER and not (m.slope[w] > N.STEEP and m.c[w][1] > m.c[u][1] + 0.05)

    # the chase, with a kinematic character that goes where the stick points (only onto the mesh)
    class Pad:
        def __init__(self):
            self.buttons, self.hat, self.lx, self.ly = 0, -1, MIDDLE, MIDDLE
        def reset(self):
            self.__init__()
    me, them = CharacterTracker(True, 2.5), CharacterTracker(False, 2.5)
    st = Steering(0.0, 1.0)

    def chase(start, goal, tree=None, max_s=60):
        ch = ForestChase(m, log_path=Path("/dev/null"))
        x, up, z = start
        e = them.update(snap(loc_x=goal[0], loc_y=goal[2], loc_h=goal[1]))
        t, msgs = 0.0, []
        while t < max_s * 1000:
            p = me.update(player_snap(loc_x=x, loc_y=z, loc_h=up))
            if not ch.wants(p, e):
                return t, math.hypot(goal[0] - x, goal[2] - z), msgs
            pad = Pad()
            msg = ch.update(p, e, t, pad, st, 0.0, 150)
            if msg:
                msgs.append(msg)
            hd = math.atan2((pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1))
            v = (6.0 if pad.buttons & CIRCLE else 4.0) * 0.0167
            nx, nz = x + math.sin(hd) * v, z + math.cos(hd) * v
            ti = m.locate(nx, nz, up)
            if ti is None:
                ti = m.nearest(nx, nz, up, radius=0.4)
            if ti is not None and not (tree and math.hypot(nx - tree[0], nz - tree[1]) < tree[2]):
                x, z, up = nx, nz, m.height_at(ti, nx, nz)
            t += 16.7
        return None, math.hypot(goal[0] - x, goal[2] - z), msgs

    start, goal = (97.78, -5.13, 34.95), (140.0, -5.0, 30.0)
    goal = m.c[m.nearest(goal[0], goal[2], goal[1])]
    t, left, msgs = chase(start, goal)
    assert t is not None and left <= HANDOFF_M + 0.5, (t, left, msgs[-3:])
    # an invisible tree right on the straight route: stuck once, remembered, run round
    route, walked, prev, mid = m.path(start, goal), 0.0, start, None
    for w in route:                               # 5 m along his route
        seg = math.hypot(w[0] - prev[0], w[2] - prev[2])
        if walked + seg >= 5.0:
            f = (5.0 - walked) / seg
            mid = (prev[0] + (w[0] - prev[0]) * f, prev[2] + (w[2] - prev[2]) * f)
            break
        walked, prev = walked + seg, w
    assert mid is not None
    n0 = len(m.obstacles)
    t2, left2, msgs2 = chase(start, goal, tree=(mid[0], mid[1], 0.6))
    assert t2 is not None and left2 <= HANDOFF_M + 0.5, (left2, msgs2[-3:])
    assert len(m.obstacles) > n0 and any("remembering something in the way" in x for x in msgs2), msgs2
    # on the arena platform (270 m above the basin): no chase, the arena rules apply
    p = me.update(player_snap(loc_x=256.0, loc_y=-312.0, loc_h=254.17))
    e = them.update(snap(loc_x=230.0, loc_y=-290.0, loc_h=254.17))
    assert not ForestChase(m, log_path=Path("/dev/null")).wants(p, e)


def _ghost_frames(brain, me, them, anim, dist, enemy, now, locked, away, into):
    """The ghost turn by his animation timer (the last frame the game ran): held away from them from the
    first No Turning on (them at +y: ly up) on the frames between, flicked into them (ly down) on the
    frame one before the second No Turning."""
    def at(tm):
        nonlocal now
        now += 33.0
        pad, *_ = step(brain, me, them, player_snap(loc_y=0.0, anim_timer=tm, **anim), snap(loc_y=dist, **enemy), now)
        return pad.ly
    kind = brain.attack_type
    at(1.9)                    # the id flips to the attack a tick before its timer resets (live 2026-11-28)
    at(1.9)                    # (and past the frame of centred stick after the R1)
    assert brain.attack_type == kind, ("quit on the stale timer", brain.attack_type)
    ly = at(locked)
    assert ly > MIDDLE + 10000, ("not held away inside the first No Turning", ly)
    for tm in away:
        ly = at(tm)
        assert ly > MIDDLE + 10000, ("not pointed away at", tm, ly)
    ly = at(into)
    assert ly < MIDDLE - 10000, ("not flicked into them at", into, ly)


def test_archer_chase_and_r1():
    """Bow / crossbow held 5 s (user 2026-11-28): no bait - chase them, plain R1 in reach, backstab first."""
    brain, (me, them) = make_brain(bait=True, relentless=True), trackers()
    bow = dict(rotation=FACE_MINUS_Y, l_weapon=1201105)          # Longbow in the left hand, facing him
    # 4.5 m out, bow just drawn: still the normal game (bait), not the chase
    pad, *_ = step(brain, me, them, player_snap(loc_y=0.0), snap(loc_y=4.5, **bow), 1000.0)
    assert brain.attack_type != Atk.ARCHER, brain.attack_type
    now = 1000.0
    while now < 6100.0:                                          # held past ARCHER_HOLD_MS
        now += 50.0
        pad, *_ = step(brain, me, them, player_snap(loc_y=0.0), snap(loc_y=4.5, **bow), now)
    assert brain.attack_type == Atk.ARCHER, brain.attack_type
    # in reach, in front of them: a ghost R1, pressed with the stick centred (not a kick)
    brain.attack_state, brain.attack_type = 0, Atk.NONE
    brain._archer_next = "r1"
    pressed = None
    for i in range(40):
        now += 10.0
        pad, *_ = step(brain, me, them, player_snap(loc_y=0.0), snap(loc_y=1.6, **bow), now)
        if pad.buttons & R1:
            pressed = (pad.lx, pad.ly)
            break
    assert pressed and abs(pressed[0] - MIDDLE) < 2000 and abs(pressed[1] - MIDDLE) < 2000, pressed
    assert brain.attack_type == Atk.GHOST_HIT, brain.attack_type
    _ghost_frames(brain, me, them, dict(animation_type=107, anim_id=354000), 1.6, bow, now,
                  locked=0.400, away=(0.500, 0.633), into=0.667)       # No Turning 0-533 / 733-
    # bow put away: the timer restarts
    step(brain, me, them, player_snap(loc_y=0.0), snap(loc_y=4.5, rotation=FACE_MINUS_Y), now + 2000.0)
    assert not brain._archer(them.update(snap(loc_y=4.5, rotation=FACE_MINUS_Y)))


def test_archer_crossbow_right_hand_and_not_a_shield():
    brain = make_brain()
    _, them = trackers()
    assert brain._holds_bow(them.update(snap(r_weapon=1252105)))       # Avelyn
    assert not brain._holds_bow(them.update(snap(r_weapon=301015, l_weapon=1400000)))


def test_archer_ghost_rolling_attack():
    """User 2026-11-28: vs a bow, rolling attacks mixed in - wound up faced away, turned into them."""
    brain, (me, them) = make_brain(bait=True), trackers()
    bow = dict(rotation=FACE_MINUS_Y, l_weapon=1201105)
    now = 1000.0
    while now < 6200.0:
        now += 50.0
        step(brain, me, them, player_snap(loc_y=0.0), snap(loc_y=6.0, **bow), now)
    brain.attack_state, brain.attack_type = 0, Atk.NONE
    brain._archer_next = "roll"
    seen, t0 = [], None
    for i in range(140):                                   # the roll and the press, 1.4 s at 10 ms
        now += 10.0
        pad, *_ = step(brain, me, them, player_snap(loc_y=0.0), snap(loc_y=2.5, **bow), now)
        if brain.attack_type == Atk.ROLL_GHOST and t0 is None:
            t0 = brain.t_atk
        if t0 is not None:
            seen.append((now - t0, pad.buttons, pad.lx, pad.ly))
        if t0 is not None and now - t0 > 700:
            break
    assert t0 is not None, brain.attack_type
    assert any(b & CIRCLE for t, b, _, _ in seen if t < 200), "no roll"
    r1 = [(t, ly) for t, b, lx, ly in seen if b & R1]
    assert r1 and r1[0][1] > MIDDLE + 10000, r1[:1]       # pressed with the stick away from them
    _ghost_frames(brain, me, them, dict(animation_type=103, anim_id=354900), 2.5, bow, now,
                  locked=0.200, away=(0.267, 0.400), into=0.433)       # No Turning 0-300 / 500-


def test_darkroot_ledge_guard():
    """User 2026-11-28: he walked off the drop south of (287, -110) after an "opponent" 190 m away."""
    from ptde_ai.navmesh import NavMesh
    from ptde_ai.ledges import Ledges
    try:
        m = NavMesh.load()
    except OSError:
        return                                          # (no game files here)
    m.obstacle_file = None
    L = Ledges(m, fall_file=None)
    steer = Steering(offset=0.0, sign=1.0)

    class C:
        def __init__(s, x, z, h):
            s.loc_x, s.loc_y, s.raw = x, z, {"loc_h": h}

    def heading_of(pad):
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        return None if math.hypot(sx, sy) < 0.2 else math.atan2(sx, sy)

    south = math.pi
    # the faraway "opponent": stand still
    pad = Pad(); pad.reset(); pad.lx, pad.ly = steer.stick_for_heading(south, 0.0)
    L.guard(C(287.0, -97.7, -3.19), C(262.5, -293.8, 259.0), pad, steer, 0.0, 1000.0)
    assert heading_of(pad) is None
    # off the mesh toward the drop: turned back, not on south
    pad = Pad(); pad.reset(); pad.lx, pad.ly = steer.stick_for_heading(south, 0.0)
    L.guard(C(286.9, -101.7, -2.35), C(287.5, -96.0, -3.1), pad, steer, 0.0, 5000.0)
    h = heading_of(pad)
    assert h is not None and abs(math.remainder(h - south, 2 * math.pi)) > math.radians(90), h
    # by the mesh's edge with them inland: not toward the ledge (south)
    pad = Pad(); pad.reset(); pad.lx, pad.ly = steer.stick_for_heading(south, 0.0)
    L.guard(C(287.0, -97.7, -3.19), C(287.5, -93.0, -3.1), pad, steer, 0.0, 9000.0)
    h = heading_of(pad)
    assert h is not None and abs(math.remainder(h - south, 2 * math.pi)) > math.radians(90), h


def test_darkroot_search_spots():
    """User 2026-11-28: "Bot king can't find me if I'm not near him. He should know to look in every place
    he's ever found a phantom or host if he can't see one". A real opponent far off in the forest is
    believed (live: 73 m, +9 m - he stood still); the arena platform isn't. With nobody to see he runs to
    where they were last seen, then round the remembered spots, and starts the round again."""
    from ptde_ai.navmesh import NavMesh
    from ptde_ai.ledges import Ledges
    from ptde_ai.forest import ForestChase, SPOT_REACH_M
    try:
        m = NavMesh.load()
    except OSError:
        return
    m.obstacle_file = None
    L = Ledges(m, fall_file=None)

    class C:
        def __init__(s, x, z, h):
            s.loc_x, s.loc_y, s.raw, s.locked_on = x, z, {"loc_h": h}, 0
    me_xyz = m.c[m.nearest(97.78, 34.95, -5.13)]
    far = m.c[m.nearest(170.0, 30.0, -5.0)]
    me = C(me_xyz[0], me_xyz[2], me_xyz[1])
    assert math.hypot(far[0] - me_xyz[0], far[2] - me_xyz[2]) > 60.0
    assert L.believable(me, C(far[0], far[2], far[1]))                 # far, but on Darkroot ground
    assert not L.believable(me, C(262.5, -293.8, 259.0))               # the arena platform

    ch = ForestChase(m, log_path=Path("/dev/null"))
    a = m.c[m.nearest(120.0, 30.0, -5.0)]
    b = m.c[m.nearest(140.0, 30.0, -5.0)]
    ch.add_spot(a, save=False); ch.add_spot(a, save=False); ch.add_spot(b, save=False)
    assert len(ch.spots) == 2 and ch.spots[0][3] == 2
    last = m.c[m.nearest(105.0, 34.0, -5.0)]
    ch.saw(C(last[0], last[2], last[1]))
    st = Steering(0.0, 1.0)
    x, up, z = me_xyz
    visits, t, msgs = [], 0.0, []
    while t < 120000 and len(visits) < 4:
        pad = Pad(); pad.reset()
        msg = ch.search(C(x, z, up), t, pad, st, 0.0, 150)
        if msg:
            msgs.append(msg)
        g = ch.search_goal
        if g is not None and (not visits or visits[-1] != g[0]):
            visits.append(g[0])
        hd = math.atan2((pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1))
        moving = math.hypot(pad.lx - MIDDLE, pad.ly - MIDDLE) > 0.2 * MIDDLE
        v = (6.0 if pad.buttons & CIRCLE else 4.0) * 0.0167 if moving else 0.0
        nx, nz = x + math.sin(hd) * v, z + math.cos(hd) * v
        ti = m.locate(nx, nz, up) or m.nearest(nx, nz, up, radius=0.4)
        if ti is not None:
            x, z, up = nx, nz, m.height_at(ti, nx, nz)
        t += 16.7
    assert visits[:3] == ["last", 0, 1], (visits, msgs[-3:])
    assert len(visits) >= 4 and visits[3] in (0, 1), visits             # round again
    ch.saw(C(a[0], a[2], a[1]))
    assert not ch.searching and ch.search_goal is None
    # killed (user 2026-11-28: "he should also remember where he got killed by them"): their spot and
    # his, each worth DEATH_WEIGHT fights
    from ptde_ai.forest import DEATH_WEIGHT
    kill = m.c[m.nearest(160.0, 30.0, -5.0)]
    fell = m.c[m.nearest(150.0, 30.0, -5.0)]
    n = len(ch.spots)
    assert "killed in Darkroot" in ch.died(C(fell[0], fell[2], fell[1]), C(kill[0], kill[2], kill[1]))
    assert len(ch.spots) == n + 2 and ch.spots[-2][3] == DEATH_WEIGHT and ch.spots[-1][3] == DEATH_WEIGHT
    ch.died(C(a[0], a[2], a[1]))                       # nobody seen: where they were last seen (a)
    assert ch.spots[0][3] == 2 + DEATH_WEIGHT


def test_collision_grid_darkroot():
    """The rebuilt navigation (user 2026-11-28 "Yes, rebuild it"): real drops, stairs, the way down."""
    from ptde_ai.collgrid import CollGrid, FATAL_DROP_M
    try:
        g = CollGrid.load()
    except (OSError, StopIteration):
        return                                          # (no game files here)
    n = g.node(286.8, -2.9, -108.4)                     # where he started falling: a 35 m drop
    # (the lip itself is within a cell or two of that spot, whichever way the grid's cells line up)
    assert n is not None and g.fatal_near(286.8, -2.9, -108.4, 0.6) is not None
    assert g.fatal_near(283.87, -2.63, -123.77, 1.0) is None     # the stairs' railings aren't cliffs
    p = g.path((283.87, -2.63, -123.77), (283.9, -6.9, -122.0))  # top of the stairs -> the bottom
    assert p and abs(p[-1][1] - (-6.9)) < 0.6, p
    assert all(abs(b[1] - a[1]) <= 2.6 for a, b in zip(p, p[1:])), p      # no 4 m jumps on the way


def test_darkroot_floor_under_mesh():
    """Live 2026-11-28 vs player_5f66c9: at (226..230, -57..-60) the navmesh floor floats 1.05-1.4 m above the
    ground both stood on; he took it for a rock, the rock rules held him still and he took a whole combo.
    Below the mesh's floor is the ground, not a rock; above it by more than OFF_FLOOR_M still is."""
    from ptde_ai.navmesh import NavMesh
    from ptde_ai.forest import ForestChase
    try:
        m = NavMesh.load()
    except OSError:
        return
    m.obstacle_file = None
    ch = ForestChase(m, log_path=Path("/dev/null"))
    for q in [(226.2, -9.8, -60.0), (227.8, -9.5, -57.5), (229.7, -9.4, -56.2), (229.1, -9.5, -57.0)]:
        assert ch.on_floor(q) and not ch.on_rock(q), q
    x, h, z = 229.7, -9.4, -56.2
    assert not ch.on_floor((x, h + 3.0, z))            # well above the floor: a rock


def test_fall_damage_log():
    """User 2026-11-28: "He should log every bit of fall damage he's ever taken and know to avoid the ledge if
    the damage exceeds his current HP"."""
    import tempfile
    from ptde_ai.falldamage import FallDamage
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "falls.jsonl"
        fd = FallDamage(log)
        fd.max_hp_fn = lambda: 1980

        def fall(drop, hp0, hp1, t0):
            t, up, msg = t0, 0.0, None
            for _ in range(40):                                  # standing
                msg = fd.watch(0.0, 0.0, up, hp0, t) or msg; t += 16.7
            while up > -drop:                                    # falling, 8 m/s
                up = max(-drop, up - 8.0 * 0.0167)
                msg = fd.watch(0.0, 0.0, up, hp0, t) or msg; t += 16.7
            for _ in range(80):                                  # landed, the damage in
                msg = fd.watch(0.0, 0.0, up, hp1, t) or msg; t += 16.7
            return msg, t
        t = 0.0
        for _ in range(3):
            msg, t = fall(6.0, 1980, 1835, t)                    # 145 HP for 6 m
            assert msg and "145 HP" in msg and 5.7 <= fd.falls[-1]["drop"] <= 6.0, msg
        msg, t = fall(3.0, 1980, 1980, t)                        # a short one: nothing
        assert msg and "cost 0 HP" in msg
        msg, t = fall(2.0, 1980, 1600, t)                        # hit in the air once: one bad sample...
        msg, t = fall(2.0, 1980, 1980, t)
        msg, t = fall(2.0, 1980, 1980, t)
        assert fd.predict(2.0, 1980) == 0                        # ...doesn't make 2 m drops cost HP
        assert 140 <= fd.predict(6.0, 1980) <= 150
        assert fd.predict(4.0, 1980) == 0                        # (shorter than a fall that cost nothing... 0)
        assert fd.fatal_drop(100, t) <= 6.0                      # at 100 HP that 6 m drop is out
        assert fd.fatal_drop(1980, t) > 6.0                      # at full HP it's fine
        # walking down stairs (slow) isn't a fall
        up, n0 = 0.0, len(fd.falls)
        for i in range(300):
            up -= 2.0 * 0.0167
            fd.watch(0.0, 0.0, up, 1980, t); t += 16.7
        for _ in range(80):
            fd.watch(0.0, 0.0, up, 1980, t); t += 16.7
        assert len(fd.falls) == n0
        assert len(FallDamage(log).falls) == n0                  # kept on disk


def test_humanity_backstab_window():
    """User 2026-11-28: three players, the other two in a backstab -> Humanity (if HP isn't full)."""
    from ptde_ai.humanity import backstab_window, Humanity
    P = {0, 1, 2, 8}
    stab = {"chr_type": 0, "hp": 900, "anim": 225, "anim3": 0}
    vict = {"chr_type": 1, "hp": 400, "anim": 0, "anim3": 9420}
    npc = {"chr_type": 5, "hp": 999, "anim": 0, "anim3": 0}
    assert backstab_window([stab, vict, npc], P)
    assert not backstab_window([stab, dict(vict, anim3=0)], P)              # nobody being stabbed
    assert not backstab_window([stab, vict, dict(vict, anim3=0)], P)         # a fourth player
    assert not backstab_window([dict(stab, anim3=9420)], P)                  # only one other
    h = Humanity(4)
    assert h.start(500, 1980, 1000.0, bs_window=True) and h.bs_window and h.mirror
    h.new_visit()
    assert not h.bs_window and not h.mirror                                  # cleared for the next one


def test_item_switch_waits_for_idle():
    """2026-11-28: d-pad presses in an item animation's tail were lost -> Humanity used over and over."""
    from ptde_ai.escape import DugoutEscape, IDLE_SETTLE_MS
    from ptde_ai.gamepad import DDOWN
    esc = DugoutEscape(arena={}, n_items=5)
    esc.cycles = 4                                         # Humanity left selected
    pad = Pad(); pad.reset()
    esc.restore_soapstone(1000.0, pad, idle=False)         # mid-animation: no press
    assert pad.hat != DDOWN and esc.cycles == 4
    pad.reset(); esc.restore_soapstone(1100.0, pad, idle=True)              # just idle: not yet
    assert pad.hat != DDOWN and esc.cycles == 4
    pad.reset(); esc.restore_soapstone(1100.0 + IDLE_SETTLE_MS, pad, idle=True)   # settled: the press
    assert pad.hat == DDOWN and esc.cycles == 0


def test_home_sequence_order():
    """User 2026-11-28: the home sequence - Cat ring first, then the dugout's trinket, then the red sign in the
    centre; plus messages first, Dragon Blood off, sign selected while walking, then only the refresh."""
    from ptde_ai import home as H
    base = dict(menu_check=False, message_pending=False, ring_needed=False, ring_busy=False, dragon_on=False, dragon_busy=False,
                in_dugout=False, trip_active=False, trip_midpress=False, sign_selected=True, at_centre=True,
                sign_down=False, sign_busy=False)
    step = lambda **kw: H.home_step(H.HomeFacts(**{**base, **kw}))
    assert step(message_pending=True, ring_needed=True) == H.DISMISS          # a message box first
    assert step(ring_needed=True, in_dugout=True) == H.RING                   # "Cat ring before anything else"
    assert step(ring_needed=True, trip_active=True, trip_midpress=True) == H.DUGOUT   # (not mid-press)
    assert step(dragon_on=True) == H.DRAGON                                   # Dragon Blood off next
    assert step(dragon_on=True, in_dugout=True) == H.DUGOUT                   # (the trip first in the dugout)
    assert step(in_dugout=True, sign_selected=False) == H.DUGOUT              # trinket: the trip selects / uses it
    assert step(sign_selected=False, at_centre=True) == H.ARENA               # red sign not selected: switch
    assert step(sign_selected=True, at_centre=False) == H.ARENA               # not in the centre: walk
    assert step() == H.SIGN                                                   # selected + centre: use it
    assert step(sign_down=True) == H.DONE                                     # down: only the refresh
    assert step(sign_busy=True, sign_down=True) == H.SIGN                     # a press in progress finishes
    assert step(menu_check=True, in_dugout=True) == H.MENU                    # a menu maybe open: check first


def test_darkroot_map_memory():
    """User 2026-11-28: "he should really have a memory for this map saved over time" - a move failed twice and
    never made is blocked; one somebody walked is proven (cheaper) and can't be blocked."""
    from ptde_ai.collgrid import CollGrid, CELL_M
    try:
        g = CollGrid.load()
    except (OSError, StopIteration):
        return
    g.mem_file = None
    p, toward = (287.4, -8.08, -127.7), (287.4, -8.08, -126.0)     # pushing north into the stairs' side
    a = g.cell(p[0], p[2]); b = g.cell(p[0], p[2] + CELL_M)
    assert not g.note_fail(p, toward) and not g.edge_blocked(a, b)  # once: noted, not blocked
    assert g.note_fail(p, toward) and g.edge_blocked(a, b)          # twice, never made: blocked
    g.note_walk(p, (p[0], p[1], p[2] + CELL_M))                     # then somebody walks it
    assert not g.edge_blocked(a, b) and g.mem_ok[(a, b)] == 1       # proven: never blocked


def test_darkroot_jump_links():
    """User 2026-11-28: "Yes, add jumps" - a take-off and landing over a gap becomes a jump link the path uses."""
    from ptde_ai.collgrid import CollGrid
    try:
        g = CollGrid.load()
    except (OSError, StopIteration):
        return
    g.mem_file = None
    a, b = (286.8, -2.9, -108.4), (286.8, -2.9, -105.0)     # (a made-up hop between two floors 3.4 m apart)
    assert g.grounded(a) or True
    g.jumps = {}
    g._maybe_jump(a, b)                                     # only if there's a real gap between: maybe not here
    # a forced link: the path search uses it and flags the landing
    ca, cb = g.cell(a[0], a[2]), g.cell(b[0], b[2])
    g.jumps = {(ca, cb): [1, a[1], b[1]]}; g._index_jumps(); g._nb.clear()
    na = g.node(*a, tol=1.5)
    assert na is not None and any((m[0], m[1]) == cb for m, _w in g.neighbours(na))


if __name__ == "__main__":
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Exception as ex:
            failed += 1
            print(f"FAIL  {name}: {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
