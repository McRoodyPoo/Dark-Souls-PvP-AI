"""Playing rounds and feeding the store: the same loop for the live game and the test duel."""
from __future__ import annotations

from .. import actions as A
from .replay import Episode

STAND = A.INDEX["stand"]


class Repeat:
    """Decide every `frames` game frames and hold the choice in between (30 decisions a second is
    more than most choices need, and fewer decisions per round make the round result easier to
    learn from). The driver still presses taps once: a held "r1" is one press per decision."""

    def __init__(self, env, frames: int = 3):
        self.env, self.frames = env, max(1, frames)
        self.obs_size, self.n_actions = env.obs_size, env.n_actions

    def reset(self):
        return self.env.reset()

    def step(self, action: int):
        total = 0.0
        for k in range(self.frames):
            obs, mask, r, done, info = self.env.step(action if k == 0 or _held(action) else STAND)
            total += r
            if done:
                break
        return obs, mask, total, done, info


def _held(action: int) -> bool:
    """Movement, guard and sprint continue while held; a tap is pressed on the first frame only."""
    a = A.ACTIONS[action]
    return a.tap == 0 and a.hat == A.DCENTER


def play_round(env, policy, epsilon_policy=None, source: str = "live", max_steps: int = 100_000):
    """One round. policy: (obs, mask, memory) -> (action, memory). -> (Episode, info of the last step)"""
    ep = Episode(source)
    obs, mask = env.reset()
    memory, info = None, {}
    for _ in range(max_steps):
        action, memory = (epsilon_policy or policy)(obs, mask, memory)
        nxt, nmask, r, done, info = env.step(action)
        ep.add(obs, mask, action, r)
        obs, mask = nxt, nmask
        if done:
            break
    return ep.finish(obs, mask, done=bool(info.get("won") is not None or info.get("timed_out") or done)), info
