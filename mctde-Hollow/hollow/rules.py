"""The few rules that stay: what the bot IS, not how to fight.

King had 185 rules, most of them a playbook for one build (56 mention kicks, 23 poise or tanking),
written by an assistant from the user's descriptions and corrected one at a time. Here the fighting
is learned. What stays as a rule is only what experience can't teach because it is a preference, not
a fact about the game - staying in the arena, the bow, when healing is allowed - and round wins
would argue against some of them.

A rule narrows the action mask: it can forbid, never choose. The list is the user's.
docs/KING_RULES.md is King's full rule file, kept as a checklist of situations the learner has to
handle and as the source for this list: each row there needs marking "always" or "Havel Great Club
only" (docs/ROADMAP.md). Until that pass is done, only the mechanical rule below is defined, and
nothing is switched on by default.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from . import actions as A

Rule = Callable[[dict, list], list]          # (context, mask) -> mask; context holds "me", "foe" (obs.Char) etc.


def stay_inside(centre: tuple[float, float], radius: float, margin: float = 1.0) -> Rule:
    """Near the edge of a round area, moves that lead further out are not allowed."""
    def rule(ctx: dict, mask: list) -> list:
        me, foe = ctx["me"], ctx["foe"]
        dx, dy = me.x - centre[0], me.y - centre[1]
        if math.hypot(dx, dy) < radius - margin:
            return mask
        outward = math.atan2(dx, dy)
        to_foe = math.atan2(foe.x - me.x, foe.y - me.y)
        out = list(mask)
        for i, a in enumerate(A.ACTIONS):
            if a.move is not None:
                heading = to_foe + math.radians(a.move)
                if math.cos(heading - outward) > 0.3:
                    out[i] = False
        return out
    return rule


@dataclass
class Rules:
    rules: list = field(default_factory=list)

    def apply(self, ctx: dict, mask: list) -> list:
        for rule in self.rules:
            narrowed = rule(ctx, mask)
            if any(narrowed):                # a rule may never leave nothing to do
                mask = narrowed
        return mask
