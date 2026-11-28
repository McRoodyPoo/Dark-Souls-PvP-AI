"""Dismiss the "received item" prompt for the Traversal Trinket after an invasion (user 2026-11-28:
"After an invasion, his traversal trinket is re-added to his inventory. Upon returning home, he
should press A to dismiss the received item prompt before returning to his normal home routine").

The arena mod takes the trinket away while we're summoned (quick slot 2 reads -1) and gives it back
once we're home, with a received-item box. No screenshots (RULES.md), so the box is told by the
trinket coming back into the quick slots. Back home after a visit where it was gone, the home
routines (ring swap, Dragon Blood, the sign) wait while this presses A; if the trinket hasn't come
back within WAIT_MS they go ahead anyway.
"""
from __future__ import annotations

from .gamepad import CROSS

TRAVERSAL_TRINKET = 276
WAIT_MS = 15000          # back home: longest wait for the trinket to come back before giving up
PRESSES_MS = (600, 1600) # A presses after the trinket shows up again (the second is a backup)
DONE_MS = 2200           # after the trinket shows up: home routines go ahead
HOLD_MS = 120
READ_MS = 250            # quick-slot reads while waiting


class ItemAck:
    def __init__(self):
        self.saw_gone = False         # the trinket was missing from the quick slots this visit
        self.waiting_since: float | None = None
        self.back_at: float | None = None
        self.read_at = 0.0

    @property
    def active(self) -> bool:
        return self.waiting_since is not None

    def summoned(self) -> None:
        self.saw_gone = False
        self.waiting_since = self.back_at = None

    def note(self, quick: list[int]) -> None:
        """While summoned: remember whether the trinket was taken away."""
        if TRAVERSAL_TRINKET not in quick:
            self.saw_gone = True

    def home(self, now: float, quick: list[int]) -> str | None:
        """Back in our world. Starts waiting for the trinket's prompt if it was taken away."""
        if TRAVERSAL_TRINKET not in quick:
            self.saw_gone = True
        if not self.saw_gone:
            return None
        self.waiting_since, self.back_at = now, None
        if TRAVERSAL_TRINKET in quick:
            self.back_at = now
            return "item prompt: the Traversal Trinket is back - pressing A before the home routine"
        return "item prompt: waiting for the Traversal Trinket to come back, then A before the home routine"

    def update(self, now: float, pad, read_quick) -> str | None:
        """Drive the pad (caller resets and sends). read_quick() -> quick slot ids."""
        if self.waiting_since is None:
            return None
        if self.back_at is None:
            if now - self.read_at >= READ_MS:
                self.read_at = now
                if TRAVERSAL_TRINKET in read_quick():
                    self.back_at = now
                    return "item prompt: the Traversal Trinket is back - pressing A"
            if now - self.waiting_since >= WAIT_MS:
                self.waiting_since, self.saw_gone = None, False
                return f"item prompt: no Traversal Trinket after {WAIT_MS // 1000} s - going on with the home routine"
            return None
        t = now - self.back_at
        if any(d <= t < d + HOLD_MS for d in PRESSES_MS):
            pad.buttons |= CROSS
        if t >= DONE_MS:
            self.waiting_since = self.back_at = None
            self.saw_gone = False
            return "item prompt dismissed: back to the home routine"
        return None
