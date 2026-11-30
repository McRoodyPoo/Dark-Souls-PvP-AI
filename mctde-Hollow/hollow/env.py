"""The shape every duel has, wherever it runs.

One bot's side of a duel: each game frame it gets an observation (hollow/obs.py) and a mask of the
actions that can do anything (hollow/actions.py), and answers with one action. Rewards follow
hollow/reward.py. The same interface is served by the live game (hollow/live.py), by King's
recordings replayed as data (hollow/recordings.py), and by the test duel (hollow/toy.py), so the
learner never knows which one it is in.
"""
from __future__ import annotations

from typing import Callable, Protocol

FPS = 30
STEP_MS = 1000.0 / FPS


class Env(Protocol):
    obs_size: int
    n_actions: int

    def reset(self) -> tuple[list, list]:
        """-> (observation, action mask)"""

    def step(self, action: int) -> tuple[list, list, float, bool, dict]:
        """-> (observation, action mask, reward, round over, info). info["won"] is True / False /
        None (timeout or double KO) on the tick the round ends."""


# A policy: (observation, mask, its own memory or None) -> (action index, new memory)
Policy = Callable[[list, list, object], tuple[int, object]]
