"""Sparring partners that aren't the rival: scripted ones, and wrappers that make a policy human-like.

Why they matter (docs/DESIGN.md): two bots alone learn each other's quirks, and a bot that reads the
state every frame with no reaction delay doesn't fall for the things people fall for. So the pool of
opponents also holds partners that see late (a human reaction time on top of the network delay), and
- once the recordings are converted - partners cloned from real players.
"""
from __future__ import annotations

import random

from . import actions as A
from .env import STEP_MS
from .latency import DelayLine

HUMAN_REACTION_MS = 200.0


def reaction_delayed(policy, reaction_ms: float = HUMAN_REACTION_MS):
    """The same policy, but acting on what it saw reaction_ms ago."""
    def act(observation, mask, memory):
        inner, line, clock = memory if memory is not None else (None, DelayLine(reaction_ms), 0.0)
        old = line.push(clock, observation)
        action, inner = policy(old, mask, inner)
        if not mask[action]:
            action = A.INDEX["stand"]
        return action, (inner, line, clock + STEP_MS)
    return act


def random_policy(seed: int = 0):
    rng = random.Random(seed)

    def act(observation, mask, memory):
        return rng.choice([i for i, ok in enumerate(mask) if ok]), memory
    return act


def scripted(sequence, repeat_each: int = 1):
    """Cycle through action names, each for repeat_each frames (falls back to standing when masked)."""
    idx = [A.INDEX[n] for n in sequence]

    def act(observation, mask, memory):
        k = memory or 0
        a = idx[(k // repeat_each) % len(idx)]
        return (a if mask[a] else A.INDEX["stand"]), k + 1
    return act


def r1_spammer():
    """Walks in and mashes R1: the trap two fresh bots fall into, kept around as a partner so that
    whatever beats it stays learned."""
    return scripted(["move_toward"] * 6 + ["r1"] * 2)
