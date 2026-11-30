"""Recordings -> rounds for both players, with choices read from the state machine."""
import gzip
import json
import math
import tempfile
from pathlib import Path

from hollow import actions as A
from hollow import recordings as R

I = A.INDEX


def tick(t, p, e):
    base = {"loc_h": 0.0, "poise": 0.0, "anim_id": 0, "anim_timer": 0.0, "r_weapon": 451000}
    return {"t": t, "mode": "bot", "p": {**base, "stamina": 150.0, "two_handing": 1, **p}, "e": {**base, **e}}


def fight():
    """p stands; e walks in for 1 s, swings (state 46) and it lands at 733 ms; then e wins the round."""
    rows, t = [{"t": 0.0, "event": "summoned"}], 0.0
    ex, php = 5.0, 1500
    for i in range(30):                                   # e walks toward p at 2.5 m/s
        ex -= 2.5 / 30
        rows.append(tick(t, {"loc_x": 0, "loc_y": 0, "rotation": 0.0, "hp": php, "animation_type": 0},
                         {"loc_x": 0, "loc_y": ex, "rotation": 0.0, "hp": 1400, "animation_type": 0}))
        t += 33.4
    for i in range(30):                                   # the swing
        if i == 22:
            php -= 500
        rows.append(tick(t, {"loc_x": 0, "loc_y": 0, "rotation": 0.0, "hp": php, "animation_type": 0 if i < 22 else 500},
                         {"loc_x": 0, "loc_y": ex, "rotation": 0.0, "hp": 1400, "animation_type": 46, "anim_id": 514000,
                          "anim_timer": i * 0.0334}))
        t += 33.4
    rows.append(tick(t, {"loc_x": 0, "loc_y": 0, "rotation": 0.0, "hp": 1, "animation_type": 0},
                     {"loc_x": 0, "loc_y": ex, "rotation": 0.0, "hp": 1400, "animation_type": 0}))
    return rows


def test_both_players_get_an_episode_with_choices_from_state_changes():
    eps = R.convert(fight())
    assert [e.source for e in eps] == ["recording:p", "recording:e"]
    p, e = eps
    assert len(p) == len(e) == 60 and p.done and e.done
    assert (e.act_a[:29] == I["move_toward"]).all()       # walking in, relative to the opponent
    assert e.act_a[29] == I["r1"]                         # the frame before state 46 appears: the choice
    assert (e.act_a[30:59] == -1).all()                   # committed: no visible choice
    assert (p.act_a[:50] == I["stand"]).all()
    assert e.rew_a[-1] == 1.0 and p.rew_a[-1] == -1.0     # e won the round
    assert e.rew_a.sum() > 1.0 and p.rew_a.sum() < -1.0   # plus the damage, early in training
    assert p.mask_a[0][I["roll_left"]] and e.mask_a.all() # the opponent's stamina isn't recorded: nothing masked


def test_rolls_get_their_direction_from_where_they_went_and_states_map_to_inputs():
    n = 12
    me = [R.Char(x=0.1 * i, y=0.0) for i in range(n)]                       # rolling toward +x
    foe = [R.Char(x=0.0, y=3.0)] * n                                          # opponent toward +y: that's to the right
    assert R.choices([0] + [32] * (n - 1), me, foe)[0] == I["roll_right"]
    back = [R.Char(x=0.0, y=-0.1 * i) for i in range(n)]
    assert R.choices([0] + [94] * (n - 1), back, foe)[0] == I["roll_away"]
    assert R.STATE_ACTION[38] == "backstep" and R.STATE_ACTION[52] == "kick" and R.STATE_ACTION[53] == "jump_attack"
    assert R.STATE_ACTION[16] == "item" and R.STATE_ACTION[217] == "swap_left" and R.STATE_ACTION[89] == "r2"
    assert 132 not in R.STATE_ACTION                                           # casts: left unknown
    sprint = [R.Char(x=0.0, y=0.2 * i) for i in range(4)]                      # 6 m/s toward the opponent
    assert R.choices([0] * 4, sprint, [R.Char(y=30.0)] * 4)[0] == I["sprint_toward"]


def test_rounds_are_cut_at_one_hp_and_resume_when_both_are_healthy():
    rows = fight()
    t = rows[-1]["t"]
    for i in range(20):                                   # still at 1 HP: between rounds, not a round
        t += 33.4; rows.append(tick(t, {"hp": 1, "animation_type": 0}, {"hp": 1400, "animation_type": 0}))
    for i in range(40):                                   # healed: a second round begins (and is cut off unfinished)
        t += 33.4; rows.append(tick(t, {"hp": 1500, "animation_type": 0, "loc_x": 0, "loc_y": 0},
                                    {"hp": 1400, "animation_type": 0, "loc_x": 0, "loc_y": 4}))
    eps = R.convert(rows)
    assert len(eps) == 4 and eps[0].done and not eps[2].done and len(eps[2]) == 39


def test_reads_gzipped_recordings_and_the_recorded_facing_convention():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "20261130-000000.jsonl.gz"
        with gzip.open(path, "wt") as f:
            for row in fight():
                f.write(json.dumps(row) + "\n")
        assert len(R.convert(R.load(path))) == 2
    c = R._char({"loc_x": 1.0, "loc_y": 2.0, "rotation": 0.0, "hp": 5}, 10.0)
    assert abs(abs(c.facing) - math.pi) < 1e-9 and c.stamina is None and c.two_hand is None   # raw 0 faces -y


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
