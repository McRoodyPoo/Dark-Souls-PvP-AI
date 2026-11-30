"""The learner: shapes, masks, the store, learning a tiny task, copying choices, saving."""
import random

import torch

from hollow import actions as A
from hollow import partners
from hollow.learn.dqn import Config, Learner
from hollow.learn.loop import Repeat, play_round
from hollow.learn.net import QNet
from hollow.learn.replay import Episode, Replay
from hollow.toy import ToyDuel, Versus


class Match:
    """Four lights, four buttons: reward for pressing the lit one. Eight steps a round."""
    obs_size, n_actions = 4, 4

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def _obs(self):
        self.lit = self.rng.randrange(4)
        return [1.0 if i == self.lit else 0.0 for i in range(4)], [True] * 4

    def reset(self):
        self.t = 0
        return self._obs()

    def step(self, a):
        r = 1.0 if a == self.lit else 0.0
        self.t += 1
        o, m = self._obs()
        return o, m, r, self.t >= 8, {"won": None}


def test_network_shapes_and_memory():
    net = QNet(10, 5, hidden=16)
    q, h = net(torch.zeros(3, 7, 10))
    assert q.shape == (3, 7, 5) and h.shape == (1, 3, 16)
    q2, _ = net(torch.zeros(3, 1, 10), h)
    assert q2.shape == (3, 1, 5)


def test_never_picks_a_masked_action():
    lr = Learner(6, 4, Config(hidden=16))
    mask = [False, True, False, False]
    assert all(lr.act([0.0] * 6, mask, None, epsilon=e)[0] == 1 for e in (0.0, 1.0) for _ in range(20))


def test_store_samples_padded_stretches_and_favours_recent_rounds():
    rep = Replay(recency=0.5, seed=1)
    for n in range(6):
        ep = Episode()
        for t in range(5):
            ep.add([float(n)] * 3, [True, True], t % 2, 1.0)
        rep.add(ep.finish([float(n)] * 3, [True, True]))
    b = rep.sample(64, 8)
    assert b["obs"].shape == (64, 9, 3) and b["valid"][:, :5].all() and not b["valid"][:, 5:].any()
    assert b["done"][:, 4].all() and not b["done"][:, :4].any()
    assert (b["obs"][:, 0, 0] >= 4).mean() > 0.6           # mostly the latest rounds
    small = Replay(max_steps=12)
    for n in range(6):
        ep = Episode(); [ep.add([0.0], [True], 0, 0.0) for _ in range(5)]; small.add(ep.finish([0.0], [True]))
    assert small.steps <= 12 + 5 and len(small.episodes) <= 3


def test_learns_a_tiny_task_from_the_store():
    env, rep = Match(), Replay()
    lr = Learner(4, 4, Config(hidden=32, lr=3e-3, burn_in=0, length=8, batch=32, gamma=0.5))
    for _ in range(40):
        rep.add(play_round(env, lr.policy(epsilon=1.0, frozen=False))[0])
    for _ in range(300):
        lr.learn(rep)
    score = sum(sum(play_round(env, lr.policy())[0].rew_a) for _ in range(20)) / 20
    assert score > 7.0, score                                # 8 is perfect, 2 is chance


def test_copies_recorded_choices_and_skips_unknown_ones():
    rep, rng = Replay(), random.Random(0)
    for _ in range(40):                                      # a "recording" of someone who always presses the lit button
        ep = Episode("recording")
        for t in range(8):
            lit = rng.randrange(4)
            ep.add([1.0 if i == lit else 0.0 for i in range(4)], [True] * 4, lit if t % 4 else -1, 0.0)
        rep.add(ep.finish([0.0] * 4, [True] * 4))
    lr = Learner(4, 4, Config(hidden=32, lr=3e-3, burn_in=0, length=8))
    for _ in range(300):
        lr.imitate(rep)
    assert sum(sum(play_round(Match(1), lr.policy())[0].rew_a) for _ in range(10)) / 10 > 7.0


def test_saves_and_loads_and_frozen_copies_stop_changing():
    lr = Learner(4, 4, Config(hidden=16))
    old = lr.policy()                                        # a past version for the league
    again = Learner.from_state(lr.state())
    o, m = [1.0, 0, 0, 0], [True] * 4
    assert again.act(o, m)[0] == lr.act(o, m)[0]
    before = old(o, m, None)[0]
    rep = Replay()
    for _ in range(10):
        rep.add(play_round(Match(), lr.policy(epsilon=1.0, frozen=False))[0])
    for _ in range(50):
        lr.learn(rep)
    assert old(o, m, None)[0] == before


def test_plays_and_learns_on_the_test_duel_without_errors():
    env = Repeat(Versus(ToyDuel(seed=2), partners.r1_spammer()), frames=3)
    lr = Learner(env.obs_size, env.n_actions, Config(hidden=32, burn_in=4, length=16, batch=8))
    rep = Replay()
    for _ in range(3):
        ep, info = play_round(env, lr.policy(epsilon=0.5, frozen=False))
        rep.add(ep)
        assert ep.done and ep.obs_a.shape[1] == env.obs_size and ep.mask_a.shape[1] == A.N
    assert all(lr.learn(rep) >= 0 for _ in range(5))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
