"""The league: who a bot spars with.

Two bots alone chase each other in circles: each learns the other's quirks and forgets how to beat
last week's version. So every bot also meets saved past versions of itself and of its rival, and
partners that play like people (hollow/partners.py), in fixed shares. A new version is saved every
so often and stays in the pool. Results are kept per pairing (hollow/evaluate.py).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .evaluate import Results


@dataclass
class Member:
    name: str                               # a bot, e.g. "murakumo"
    version: int
    policy: object                          # (obs, mask, memory) -> (action, memory)
    kind: str = "past"                      # "current" | "past" | "partner"


@dataclass
class League:
    directory: Path
    shares: dict = field(default_factory=lambda: {"current": 0.5, "past": 0.3, "partner": 0.2})
    seed: int = 0

    def __post_init__(self):
        self.directory = Path(self.directory)
        self.members: list[Member] = []
        self.results = Results(self.directory / "results.jsonl")
        self.rng = random.Random(self.seed)

    # ------------------------------------------------------------------ the pool
    def set_current(self, name: str, policy) -> None:
        """The live, still-learning version of a bot (replaces its previous current entry)."""
        self.members = [m for m in self.members if not (m.name == name and m.kind == "current")]
        self.members.append(Member(name, self.version(name) + 1, policy, "current"))

    def save_version(self, name: str, learner) -> Member:
        """Freeze the bot as it is now into the pool, and write it to disk."""
        v = self.version(name) + 1
        self.directory.mkdir(parents=True, exist_ok=True)
        torch.save(learner.state(), self.directory / f"{name}-v{v:04d}.pt")
        m = Member(name, v, learner.policy(), "past")
        self.members.append(m)
        return m

    def add_partner(self, name: str, policy) -> None:
        self.members.append(Member(name, 0, policy, "partner"))

    def version(self, name: str) -> int:
        return max((m.version for m in self.members if m.name == name and m.kind == "past"), default=0)

    # ------------------------------------------------------------------ matchmaking
    def opponent_for(self, name: str) -> Member:
        """Pick who `name` fights next: its rival's current version, a past version (of anyone,
        itself included), or a partner, by `shares`; kinds with nobody in them are skipped."""
        pools = {"current": [m for m in self.members if m.kind == "current" and m.name != name],
                 "past": [m for m in self.members if m.kind == "past"],
                 "partner": [m for m in self.members if m.kind == "partner"]}
        kinds = [k for k in pools if pools[k] and self.shares.get(k, 0) > 0]
        if not kinds:
            raise LookupError("nobody to fight: add a current rival, a past version or a partner")
        kind = self.rng.choices(kinds, weights=[self.shares[k] for k in kinds])[0]
        return self.rng.choice(pools[kind])

    def record(self, name: str, opponent: Member, won: bool | None, **tags) -> None:
        self.results.add(name, f"{opponent.name}@{opponent.version}" if opponent.kind == "past" else opponent.name,
                         won, opponent_kind=opponent.kind, **tags)
