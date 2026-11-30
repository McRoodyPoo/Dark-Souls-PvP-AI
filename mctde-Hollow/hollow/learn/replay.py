"""The store of experience: every round fought, kept and learned from many times.

Hours of real fighting are the scarce thing, so nothing is used once and thrown away. Rounds from
live play, from self-play and from converted recordings all go in here in the same form, which is
also how the recordings give a head start. Old rounds against a weaker past opponent go stale, so
sampling favours recent ones (each round back counts `recency` times as much as the one before).
"""
from __future__ import annotations

import random

import numpy as np


class Episode:
    """One round from one side. `actions` may hold -1 where the choice is unknown (some recorded
    frames): those steps teach the network about outcomes but are skipped as choices."""

    def __init__(self, source: str = "live"):
        self.source = source
        self.obs, self.masks, self.actions, self.rewards = [], [], [], []
        self.final_obs = self.final_mask = None
        self.done = False

    def add(self, obs, mask, action: int, reward: float) -> None:
        self.obs.append(obs); self.masks.append(mask); self.actions.append(action); self.rewards.append(reward)

    def finish(self, final_obs, final_mask, done: bool = True) -> "Episode":
        self.final_obs, self.final_mask, self.done = final_obs, final_mask, done
        self.obs_a = np.asarray(self.obs + [final_obs], dtype=np.float32)
        self.mask_a = np.asarray(self.masks + [final_mask], dtype=bool)
        self.act_a = np.asarray(self.actions, dtype=np.int64)
        self.rew_a = np.asarray(self.rewards, dtype=np.float32)
        self.obs = self.masks = self.actions = self.rewards = None
        return self

    def __len__(self) -> int:
        return len(self.act_a)


class Replay:
    def __init__(self, max_steps: int = 2_000_000, recency: float = 0.999, seed: int = 0):
        self.max_steps, self.recency = max_steps, recency
        self.episodes: list[Episode] = []
        self.steps = 0
        self.rng = random.Random(seed)

    def add(self, episode: Episode) -> None:
        if len(episode) == 0:
            return
        self.episodes.append(episode)
        self.steps += len(episode)
        while self.steps > self.max_steps and len(self.episodes) > 1:
            self.steps -= len(self.episodes.pop(0))

    def sample(self, batch: int, length: int):
        """`batch` stretches of `length` steps -> dict of arrays, time-major inside each stretch:
        obs [B, L+1, O], mask [B, L+1, A], action [B, L], reward [B, L], done [B, L] (the round ended
        on that step), valid [B, L] (a real step, not padding)."""
        n = len(self.episodes)
        weights = [self.recency ** (n - 1 - i) * len(e) for i, e in enumerate(self.episodes)]
        picks = self.rng.choices(self.episodes, weights=weights, k=batch)
        o_dim, a_dim = picks[0].obs_a.shape[1], picks[0].mask_a.shape[1]
        out = {"obs": np.zeros((batch, length + 1, o_dim), np.float32), "mask": np.ones((batch, length + 1, a_dim), bool),
               "action": np.zeros((batch, length), np.int64), "reward": np.zeros((batch, length), np.float32),
               "done": np.zeros((batch, length), bool), "valid": np.zeros((batch, length), bool)}
        for b, e in enumerate(picks):
            start = self.rng.randrange(0, max(1, len(e) - length + 1))
            k = min(length, len(e) - start)
            out["obs"][b, :k + 1] = e.obs_a[start:start + k + 1]
            out["mask"][b, :k + 1] = e.mask_a[start:start + k + 1]
            out["action"][b, :k] = e.act_a[start:start + k]
            out["reward"][b, :k] = e.rew_a[start:start + k]
            out["valid"][b, :k] = True
            if e.done and start + k == len(e):
                out["done"][b, k - 1] = True
        return out
