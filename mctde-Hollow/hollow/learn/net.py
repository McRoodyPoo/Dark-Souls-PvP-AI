"""The network: small, with a short memory.

Inputs are a few dozen numbers from memory, so the network is small enough to run at 30 decisions a
second on the CPU beside the game. A recurrent layer gives it a memory of the last several seconds:
what this opponent has been doing in this fight, which King never had. It outputs one value per
action ("how good is each option from here"), in the dueling form.
"""
from __future__ import annotations

import torch
from torch import nn


class QNet(nn.Module):
    def __init__(self, obs_size: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.obs_size, self.n_actions, self.hidden = obs_size, n_actions, hidden
        self.body = nn.Sequential(nn.Linear(obs_size, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.memory = nn.GRU(hidden, hidden, batch_first=True)
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, n_actions)

    def forward(self, obs: torch.Tensor, h: torch.Tensor | None = None):
        """obs: [batch, time, obs_size]; h: [1, batch, hidden] or None. -> (q [batch, time, actions], h)"""
        x, h = self.memory(self.body(obs), h)
        adv = self.advantage(x)
        return self.value(x) + adv - adv.mean(dim=-1, keepdim=True), h


def masked(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """q with unavailable actions pushed out of reach of an argmax."""
    return q.masked_fill(~mask, -1e9)
