"""Kick-backstab self-tuning (ptde_ai/kicktune.py)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ptde_ai import kicktune as K   # noqa: E402


def _trained():
    """Synthetic fights: close + square behind lands, far / wide misses."""
    rng = random.Random(1)
    ex = {"foe": []}
    for _ in range(300):
        d, a = rng.uniform(0.5, 1.3), rng.uniform(0, 70)
        p = 0.9 if (d < 0.9 and a < 25) else 0.1
        ex["foe"].append((K.features(d, a, a, 0, 0, 30), 1.0 if rng.random() < p else 0.0))
    t = K.KickTuner(path=None)
    t.refit(ex)
    return t


def test_no_model_always_presses():
    t = K.KickTuner(path=None)
    assert t.should_press(K.features(1.3, 60, 60, 0, 0, 30), "foe", 0.0)


def test_learns_where_kicks_land():
    t = _trained()
    good = t.prob(K.features(0.7, 10, 10, 0, 0, 30), "foe")
    bad = t.prob(K.features(1.25, 55, 55, 0, 0, 30), "foe")
    assert good > 0.6 and bad < 0.3, (good, bad)


def test_volunteered_back_is_pressed_instantly():
    """User: if they volunteer their back even for a frame, take it - never hold that."""
    t = _trained()
    assert t.should_press(K.features(0.8, 5, 5, 0, 0, 30), "foe", 0.0)


def test_bad_kick_holds_while_improving_but_never_past_the_cap():
    t = _trained()
    now, pressed_at = 0.0, None
    for i in range(100):                                  # getting a little better each tick
        x = K.features(1.3 - i * 0.001, 65 - i * 0.2, 65, 0, 0, 30)
        if t.should_press(x, "foe", now):
            pressed_at = now
            break
        now += 8.3
    assert pressed_at is not None and 0 < pressed_at <= K.HOLD_MAX_MS + 9, pressed_at


def test_mediocre_kick_that_stops_improving_is_taken():
    t = _trained()
    x = K.features(1.0, 30, 30, 0, 0, 30)
    p = t.prob(x, "foe")
    assert K.FLOOR_P <= p < K.PRESS_P, p
    t.should_press(x, "foe", 0.0)                         # first look: no trend yet
    assert t.should_press(x, "foe", 8.3)                  # same again: not improving -> press


def test_attempt_outcome_is_recorded():
    t = K.KickTuner(path=None)
    x = K.features(0.8, 10, 10, 0, 0, 30)
    t.pressed(x, "foe", 0.0)
    assert t.update(100.0, 0) is None                     # not resolved yet
    assert t.update(150.0, K.BS_ANIM_TYPE) is True
    t.pressed(x, "foe", 1000.0)
    assert t.update(1400.0, 0) is False
    assert [y for _, y in t.data["foe"]] == [1.0, 0.0]


def test_per_opponent_model_needs_data_and_leans_on_shared():
    t = _trained()
    assert "foe" in t.per
    assert t.prob(K.features(0.7, 10, 10, 0, 0, 30), "stranger") is not None   # falls back to shared


def test_brain_holds_a_bad_kick_briefly_and_takes_a_good_one_at_once():
    """Hooked into Brain._bs_ready: a volunteered back (close, square) goes the same tick; a
    wide one 1.25 m off waits at most HOLD_MAX_MS. No tuner = old behaviour."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_brain import make_brain, trackers, step, player_snap, snap, FACE_PLUS_Y
    from ptde_ai.brain import Atk
    for (x, y), want_hold in (((0.0, -0.75), False), ((0.6, -1.1), True)):
        brain, (me, them) = make_brain(), trackers()
        brain.kick, brain.foe = _trained(), "foe"
        t, first = 1000.0, None
        for i in range(80):
            step(brain, me, them, player_snap(loc_x=x, loc_y=y, rotation=FACE_PLUS_Y, stamina=150, hp=2000),
                 snap(rotation=FACE_PLUS_Y), t)
            if first is None and any("backstab attempt" in l for l in brain.log):
                first = t - 1000.0
            brain.log.clear(); t += 8.3
        assert first is not None, (x, y)
        if want_hold:
            assert 0 < first <= 2 * K.HOLD_MAX_MS, first
        else:
            assert first < 100, first


def test_learns_from_every_kick_right_away():
    """User 2026-11-25: "constantly learning and evolving" - each kick nudges that opponent's
    model at once (no refit, no restart); misses lower the chance from that spot, hits raise it."""
    t = _trained()
    x = K.features(1.0, 30, 30, 0, 0, 30)
    before = t.prob(x, "foe")
    for i in range(5):
        t.pressed(x, "foe", i * 1000.0); t.update(i * 1000.0 + 400, 0)       # 5 misses
    after_miss = t.prob(x, "foe")
    for i in range(5, 15):
        t.pressed(x, "foe", i * 1000.0); t.update(i * 1000.0 + 50, K.BS_ANIM_TYPE)   # 10 hits
    assert after_miss < before < t.prob(x, "foe"), (before, after_miss, t.prob(x, "foe"))
    # a new opponent gets their own model from their first kick
    t.pressed(x, "newguy", 0.0); t.update(400.0, 0)
    assert "newguy" in t.per


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for n, f in tests:
        try:
            f(); print("ok   ", n)
        except AssertionError as ex:
            fails += 1; print("FAIL ", n, ex)
    print(f"\n{len(tests) - fails}/{len(tests)} passed")
    sys.exit(1 if fails else 0)
