"""The learner: values for each option, learned from the store of rounds.

Recurrent double Q-learning over discrete actions with an action mask - the off-policy family
docs/DESIGN.md argues for (it reuses every hour of fighting; the recordings go in the same store).
This is the first of the two candidates to compare; the comparison against a second (a discrete
soft actor-critic) is on the roadmap and should be run on the converted recordings, not assumed.

Each update takes stretches of consecutive frames: the first `burn_in` only warm up the network's
memory, the rest are learned from.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import torch
from torch import nn

from .net import QNet, masked


@dataclass
class Config:
    hidden: int = 128
    lr: float = 3e-4
    gamma: float = 0.997            # per decision; with 10 decisions a second, a horizon of about half a minute
    batch: int = 32
    burn_in: int = 10
    length: int = 40                # learned steps per stretch (after the burn-in)
    tau: float = 0.01               # how fast the target network follows
    grad_clip: float = 10.0
    seed: int = 0


class Learner:
    def __init__(self, obs_size: int, n_actions: int, cfg: Config | None = None):
        self.cfg = cfg or Config()
        torch.manual_seed(self.cfg.seed)
        self.net = QNet(obs_size, n_actions, self.cfg.hidden)
        self.target = copy.deepcopy(self.net)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        self.rng = random.Random(self.cfg.seed)
        self.updates = 0

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def act(self, obs, mask, h=None, epsilon: float = 0.0):
        """-> (action, new memory). With probability epsilon a random available action (the memory
        still advances)."""
        q, h = self.net(torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1), h)
        m = torch.as_tensor(mask, dtype=torch.bool)
        if self.rng.random() < epsilon:
            return self.rng.choice([i for i, ok in enumerate(mask) if ok]), h
        return int(masked(q[0, 0], m).argmax()), h

    def policy(self, epsilon: float = 0.0, frozen: bool = True):
        """A (obs, mask, memory) -> (action, memory) policy. frozen: a copy that no longer learns
        (what goes into the league as a past version)."""
        who = self._frozen_copy() if frozen else self
        return lambda obs, mask, memory: who.act(obs, mask, memory, epsilon)

    def _frozen_copy(self) -> "Learner":
        c = Learner.__new__(Learner)
        c.cfg, c.net, c.rng = self.cfg, copy.deepcopy(self.net).eval(), random.Random(self.rng.random())
        return c

    # ------------------------------------------------------------------ learning
    def learn(self, replay) -> float:
        c = self.cfg
        b = replay.sample(c.batch, c.burn_in + c.length)
        obs = torch.as_tensor(b["obs"]); mask = torch.as_tensor(b["mask"])
        action = torch.as_tensor(b["action"]); reward = torch.as_tensor(b["reward"])
        done = torch.as_tensor(b["done"]); valid = torch.as_tensor(b["valid"]).clone()
        valid[:, :c.burn_in] = False
        valid &= action >= 0                                # frames whose choice isn't known
        q_all, _ = self.net(obs)                            # [B, L+1, A]
        q = q_all[:, :-1].gather(-1, action.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            best = masked(q_all[:, 1:], mask[:, 1:]).argmax(-1, keepdim=True)          # choose with the online net
            q_next = self.target(obs)[0][:, 1:].gather(-1, best).squeeze(-1)           # value it with the target net
            goal = reward + c.gamma * q_next * (~done)
        loss = (nn.functional.smooth_l1_loss(q, goal, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), c.grad_clip)
        self.opt.step()
        with torch.no_grad():
            for t, s in zip(self.target.parameters(), self.net.parameters()):
                t.mul_(1 - c.tau).add_(c.tau * s)
        self.updates += 1
        return float(loss.detach())

    def imitate(self, replay, margin: float = 0.8) -> float:
        """One step of copying the choices in the store (the head start from recordings): the chosen
        action's value must beat every other available one by `margin`."""
        c = self.cfg
        b = replay.sample(c.batch, c.burn_in + c.length)
        obs = torch.as_tensor(b["obs"][:, :-1]); mask = torch.as_tensor(b["mask"][:, :-1])
        action = torch.as_tensor(b["action"]); valid = torch.as_tensor(b["valid"]).clone()
        valid[:, :c.burn_in] = False
        valid &= action >= 0
        q, _ = self.net(obs)
        a = action.clamp(min=0).unsqueeze(-1)
        chosen = q.gather(-1, a).squeeze(-1)
        others = masked(q + margin, mask).scatter(-1, a, -1e9).max(-1).values
        loss = (torch.relu(others - chosen) * valid).sum() / valid.sum().clamp(min=1)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), c.grad_clip)
        self.opt.step()
        self.target.load_state_dict(self.net.state_dict())
        return float(loss.detach())

    # ------------------------------------------------------------------ saving
    def state(self) -> dict:
        return {"net": self.net.state_dict(), "obs_size": self.net.obs_size, "n_actions": self.net.n_actions,
                "hidden": self.net.hidden, "updates": self.updates}

    @classmethod
    def from_state(cls, state: dict, cfg: Config | None = None) -> "Learner":
        cfg = cfg or Config(hidden=state["hidden"])
        me = cls(state["obs_size"], state["n_actions"], cfg)
        me.net.load_state_dict(state["net"])
        me.target.load_state_dict(state["net"])
        me.updates = state.get("updates", 0)
        return me
