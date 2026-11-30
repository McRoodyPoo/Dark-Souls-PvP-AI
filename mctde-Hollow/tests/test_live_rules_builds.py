"""The live backend against a fake game, the always-rules hook, and the build population."""
import math
import random

from hollow import actions as A
from hollow.buildsearch import Population
from hollow.live import LiveDuel, to_char
from hollow.obs import Char
from hollow.reward import Reward
from hollow.rules import Rules, stay_inside

I = A.INDEX


class Snap:
    def __init__(self, **v):
        self.values = v


class FakeGame:
    """Stands in for memory, the pad and the clock: the opponent loses 300 HP every 10 frames."""
    def __init__(self):
        self.t, self.frames = 0.0, 0
        self.foe_hp, self.sent = 1500, []
        self.lx = self.ly = 16384; self.buttons = 0; self.hat = -1
    def player(self): return Snap(loc_x=0.0, loc_y=0.0, rotation=0.0, hp=1400, stamina=120.0, anim_id=0, anim_timer=0.0, two_handing=1)
    def enemy(self): return Snap(loc_x=0.0, loc_y=2.0, rotation=0.0, hp=self.foe_hp, anim_id=0, anim_timer=0.0)
    def max_hp(self): return 1400
    def camera(self): return Snap(yaw=0.0)
    def send(self):
        self.sent.append((self.lx, self.ly, self.buttons, self.hat))
    def reset(self):
        self.lx = self.ly = 16384; self.buttons = 0; self.hat = -1
    def clock(self): return self.t
    def sleep(self, s):
        self.t += s; self.frames += 1
        if self.frames % 10 == 0:
            self.foe_hp = max(1, self.foe_hp - 300)


class Steer:
    offset, sign = 0.0, 1.0


def test_memory_facing_convention():
    c = to_char(Snap(loc_x=1.0, loc_y=2.0, rotation=0.0, hp=10), 20.0)
    assert abs(abs(c.facing) - math.pi) < 1e-9 and c.stamina is None       # raw 0 faces -y


def test_live_duel_runs_a_round_against_a_fake_game():
    g = FakeGame()
    env = LiveDuel(g, g, Steer(), reward=Reward(damage_weight_start=1.0), clock=g.clock, sleep=g.sleep)
    o, m = env.reset()
    assert len(o) == env.obs_size and len(m) == A.N and all(m)
    total, done, steps = 0.0, False, 0
    while not done:
        o, m, r, done, info = env.step(I["move_toward"] if steps else I["r1"])
        total += r; steps += 1
    assert info["won"] is True and steps == 50 and abs(total - 1.8) < 1e-6   # four 300 HP hits (0.2 each), then the win
    lx, ly, buttons, _hat = g.sent[1]
    assert buttons & A.R1                                  # the tap went to the pad
    assert g.sent[5][1] < 100                              # toward the opponent = stick forward (they're where the camera looks)
    assert g.sent[-1] == (16384, 16384, 0, -1)             # pad released when the round ends
    assert info["ping_bucket"] == 20                       # no Link: the default delay, rounded for the log


def test_a_rule_can_forbid_but_never_leaves_nothing():
    rule = stay_inside((0.0, 0.0), radius=10.0, margin=1.0)
    foe = Char(x=0.0, y=0.0)
    edge = Char(x=0.0, y=9.5)                              # at the edge, opponent toward the centre
    rules = Rules([rule])
    m = rules.apply({"me": edge, "foe": foe}, [True] * A.N)
    assert not m[I["move_away"]] and not m[I["roll_away"]] and m[I["move_toward"]] and m[I["r1"]] and m[I["move_left"]]
    assert all(rules.apply({"me": Char(x=0.0, y=3.0), "foe": foe}, [True] * A.N))
    nothing = Rules([lambda ctx, mask: [False] * len(mask)])
    assert all(nothing.apply({}, [True] * A.N))            # a rule that would forbid everything is ignored


def test_population_keeps_what_credibly_wins_and_fills_up_with_changes():
    pop = Population(["a", "b", "c", "d"], seed=1)
    for _ in range(40): pop.result("a", True)
    pop.result("b", True)                                  # 1 of 1: lucky, not proven
    for i in range(40): pop.result("c", i % 2 == 0)
    assert pop.ranked()[0] == "a" and pop.ranked()[1] == "c"
    new = pop.next_generation(keep=2, mutate_fn=lambda b, rng: b + "'")
    assert new[:2] == ["a", "c"] and len(new) == 4 and all(x in ("a'", "c'") for x in new[2:])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
