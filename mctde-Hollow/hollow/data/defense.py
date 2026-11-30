"""Damage after defense.

Each damage type (physical, magic, fire, lightning) is reduced by its own defense and the results
are added, so split damage loses to two defenses (user 2026-11-30: "split damage is bad because
it's two numbers that have to get calculated against defense independently"). The attack's motion
value is applied before defense.

The curve is Treehead's community approximation for DS1 ("Dark Souls Stats I: Damage Formula and
Analysis", TL.net), written from memory on 2026-11-30 because the page could not be fetched; its two
branches agree where they meet (0.397 A vs 0.41 A at A = D). UNVERIFIED: confirm against the article
or in game before trusting absolute numbers. Slash / strike / thrust modifiers are not modelled.
"""
from __future__ import annotations

import math


def after_defense(attack: float, defense: float) -> float:
    if attack <= 0:
        return 0.0
    if defense <= 0:
        return attack
    if attack >= defense:
        return attack - 0.79 * defense * math.exp(-0.27 * defense / attack)
    return 0.4 * attack ** 3 / defense ** 2 - 0.09 * attack ** 2 / defense + 0.1 * attack


def hit_damage(parts, defenses, multiplier: float = 1.0) -> float:
    """parts and defenses are (physical, magic, fire, lightning)."""
    return sum(after_defense(p * multiplier, d) for p, d in zip(parts, defenses))


# Reference opponents (physical, magic, fire, lightning). ESTIMATES, not measured: replace with the
# defenses of builds actually met in the arena.
OPPONENTS = {"light": (160, 140, 140, 130), "medium": (280, 190, 210, 170), "heavy": (400, 230, 260, 180)}


def average_hit(parts, multiplier: float = 1.0, opponents=None) -> float:
    opponents = opponents or OPPONENTS
    return sum(hit_damage(parts, d, multiplier) for d in opponents.values()) / len(opponents)
