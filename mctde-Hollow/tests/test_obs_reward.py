"""The observation vector and the round reward."""
import math

from hollow import obs
from hollow.frames import AnimFacts, kind
from hollow.latency import FRAME_MS, Latency
from hollow.obs import Char
from hollow.reward import Reward, round_over


class OneSwing:
    """Frame data for a single attack animation (Murakumo's two-handed R1), kind-only otherwise."""
    def facts(self, anim, weight_rate=0.0):
        if anim == 514000:
            return AnimFacts(anim, "attack", hits=((733, 867),), act_ms=933, swap=((1267, 3000),), flags={7: ((0, 567),)})
        if anim == 2004:
            return AnimFacts(anim, "reaction", act_ms=1033, swap=((33, 67),))
        return AnimFacts(anim, kind(anim))


def test_kinds_come_from_the_games_numbering():
    assert [kind(a) for a in (0, 700, 2004, 233000, 514000, 235000, 6100, 6300, 6800, 7585, 9000)] == \
        ["neutral", "roll", "reaction", "attack", "attack", "left", "death", "cast", "gesture", "item", "thrown"]


def test_size_is_fixed_and_positions_are_relative():
    lat = Latency()
    me, foe = Char(x=0, y=0, facing=0.0), Char(x=0, y=2, facing=math.pi)     # facing each other, 2 m apart
    v = obs.build(me, foe, lat)
    assert len(v) == obs.size() and all(isinstance(x, float) for x in v)
    assert abs(v[0] - 2 / obs.DIST_SCALE) < 1e-9
    assert abs(v[6] - 1.0) < 1e-9 and abs(v[7] - 1.0) < 1e-9                   # each is in front of the other
    behind = obs.build(Char(x=0, y=3, facing=math.pi), foe, lat)                  # now standing behind them
    assert behind[6] < 1e-9
    moved = obs.build(Char(x=5, y=5, facing=0.0), Char(x=5, y=7, facing=math.pi), lat)
    assert all(abs(a - b) < 1e-9 for a, b in zip(v, moved))                      # same picture anywhere on the map
    assert len(obs.build(me, foe, lat, last_action=3, n_actions=33)) == obs.size(33)


def test_their_hit_is_reported_early_by_the_packet_interval_and_ours_is_not():
    lat = Latency()
    me, foe = Char(), Char(y=2, facing=math.pi, anim=514000, anim_ms=400.0)
    v = obs.build(me, foe, lat, frames=OneSwing())
    base = 15 + len(obs._char_part(Char(), AnimFacts(0, "neutral"), 0.0))        # where the opponent's part starts
    part = v[base:]
    k = 7 + len(obs.KINDS)
    assert part[7 + obs.KINDS.index("attack")] == 1.0 and part[k] == 1.0
    assert abs(part[k + 1] - (733 - 400 - 5 * FRAME_MS) / 1000) < 1e-6         # could land 167 ms before the frames say
    assert abs(part[k + 2] - (867 - 400) / 1000) < 1e-6 and abs(part[k + 4] - (933 - 400) / 1000) < 1e-6
    mine = obs.build(Char(anim=514000, anim_ms=400.0), Char(y=2), lat, frames=OneSwing())[15:]
    assert abs(mine[k + 1] - (733 - 400) / 1000) < 1e-6                           # our own swing: no uncertainty
    stunned = obs.build(Char(anim=2004, anim_ms=50.0), Char(y=2), lat, frames=OneSwing())[15:]
    assert stunned[k + 5] == 1.0                                                  # the swap-escape window is open


def test_where_they_see_me_is_its_own_input():
    lat = Latency()
    foe = Char(y=0, facing=0.0)                                                   # facing +y
    me = Char(x=0, y=-1.0, facing=0.0)                                            # behind them now
    same = obs.build(me, foe, lat)
    lagged = obs.build(me, foe, lat, seen_me=(0.0, 1.0, math.pi))                 # they still see me in front
    assert same[9] < 1e-9 and abs(lagged[9] - 1.0) < 1e-9 and lagged[10] > 0 and same[10] == 0.0


def test_reward_is_the_round_with_damage_fading_out():
    r = Reward(damage_weight_start=1.0, fade_rounds=10)
    assert abs(r.step(1000, 900, 1000, 700, 1000, 1000) - 0.2) < 1e-9             # dealt 30%, took 10%
    assert r.step(900, 1000, 700, 700, 1000, 1000) == 0.0                         # healing isn't negative damage
    assert r.end(500, 1, False) == 1.0 and r.end(1, 500, False) == -1.0
    assert r.end(800, 800, True) == -1.0                                          # running out the clock loses for both
    assert r.end(1, 1, False) == 0.0
    assert r.rounds == 4 and abs(r.damage_weight - 0.6) < 1e-9
    r.rounds = 50
    assert r.damage_weight == 0.0 and r.step(1000, 0, 1000, 1000, 1000, 1000) == 0.0
    assert round_over(1, 500) and round_over(500, 0) and not round_over(2, 500)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
