"""Dismiss disconnect messages (user 2026-11-26: "He should always dismiss messages about disconnects").

There's no flag for an open message box in memory that we know of (none in the user's PTDE Cheat
Engine tables), and no screenshots (user 2026-11-24), so the box isn't detected - its causes are:
being sent home from a summon (host left / connection lost), a player leaving the world while we're
summoned, and a use-item that didn't register at home (a box blocks items). Each one schedules A
presses DELAYS_MS later. A press with no box up is harmless (nothing to interact with) - and a box left
up blocks every item, the sign included, until the next periodic sign check.
"""
from __future__ import annotations

from .gamepad import CIRCLE, CROSS

ACK_MS = 120
DELAYS_MS = (1500, 3000)
B_AFTER_MS = 600      # at home: B this long after each A (user 2026-11-28: the A read a message off the ground
                      # instead - a read message isn't a disconnect box, eats START and can't be walked out of;
                      # B closes it, and with nothing open a B at home is only a backstep)


class Dismisser:
    def __init__(self):
        self.at: list[float] = []
        self.b_at: list[float] = []
        self.home = False             # set by the caller each tick: B follow-ups only at home (B is a roll mid-fight)

    def schedule(self, now: float, why: str) -> str:
        self.at = [now + d for d in DELAYS_MS]
        # (not after a blocked use item: live 2026-11-28 each failed sign press got A+B, the B backstepped
        # him 3 m off the centre every retry - the menu check already presses B for that case)
        self.b_at = [] if "use item" in why else [now + d + B_AFTER_MS for d in DELAYS_MS]
        return f"dismissing any disconnect message ({why}): A in {DELAYS_MS[0] / 1000:.1f} s and {DELAYS_MS[1] / 1000:.1f} s"

    def pending(self, now: float) -> bool:
        """A presses still to come: menu routines (the ring swap) wait - live 2026-11-28 the 3 s A landed
        inside the equipment menu, the ring sequence slipped a step and equipped a shield."""
        return any(now < t + ACK_MS for t in self.at + (self.b_at if self.home else []))

    def apply(self, now: float, pad) -> None:
        """Call right before each pad.send(): holds A during a scheduled press."""
        self.at = [t for t in self.at if now < t + ACK_MS]
        if any(t <= now for t in self.at):
            pad.buttons |= CROSS
        self.b_at = [t for t in self.b_at if now < t + ACK_MS]
        if self.home and any(t <= now for t in self.b_at):
            pad.buttons |= CIRCLE
