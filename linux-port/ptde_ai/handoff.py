"""Who's driving: you or the bot.

  * Starts with you in control (your controller is passed straight through).
  * Click both sticks (L3 + R3) - together, or one then the other within 0.4 s, no need
    to hold: the bot takes over. (It used to need both held a full 0.5 s with no flicker,
    which the user found too tight, 2026-11-23.)
  * Touch anything while the bot drives (button, d-pad, stick past 35%): you're back in
    control instantly - except for a short grace period after the handover, so the stick
    nudge from clicking them doesn't snatch it straight back.
"""
from __future__ import annotations

from .gamepad import L3, R3
from .realpad import PadState

MANUAL, BOT = "you", "bot"
COMBO = L3 | R3
PAIR_WINDOW_MS = 400      # L3 and R3 clicked within this of each other
GRACE_MS = 700            # after the handover, ignore input this long (and until released)
# Live 2026-11-25 ("The bot seems to be broken"): the user's Xbox Wireless Controller reconnected
# over Bluetooth on its own (15:50:57) and the bot handed control to "you" the same second, then
# stood idle for 13 minutes. Whatever the pad reports as it (re)connects isn't someone playing:
# after a (re)connect, ignore it until it has sat fully idle, then RECONNECT_GRACE_MS more.
RECONNECT_GRACE_MS = 1000


class Handoff:
    def __init__(self, start_as_bot: bool = False):
        self.mode = BOT if start_as_bot else MANUAL
        self._l3_t = self._r3_t = -1e9
        self._quiet_until = -1e9
        self._wait_release = False     # ignore input until both sticks are let go
        self._connects = None          # RealPad.connects seen last
        self._wait_idle = False        # just (re)connected: ignore it until it's idle
        self.why = ""                  # what took control back (for the log)

    def update(self, s: PadState, now_ms: float, connects: int | None = None) -> str | None:
        """Feed the latest controller state; returns the new mode when it changes. connects:
        the controller's (re)connect count - a change starts the reconnect quiet period."""
        if connects is not None and connects != self._connects:
            first = self._connects is None
            self._connects = connects
            if not first or connects > 0:
                self._wait_idle = True
        if self._wait_idle:
            if s.active():
                return None
            self._wait_idle = False
            self._quiet_until = max(self._quiet_until, now_ms + RECONNECT_GRACE_MS)
        b = s.buttons()
        if b & L3:
            self._l3_t = now_ms
        if b & R3:
            self._r3_t = now_ms
        if self._wait_release:
            if not (b & COMBO):
                self._wait_release = False
            return None
        if now_ms < self._quiet_until:
            return None
        if (self.mode == MANUAL and now_ms - self._l3_t <= PAIR_WINDOW_MS
                and now_ms - self._r3_t <= PAIR_WINDOW_MS):
            self.mode = BOT
            self._wait_release = True
            self._quiet_until = now_ms + GRACE_MS
            self._l3_t = self._r3_t = -1e9
            return BOT
        if self.mode == BOT and s.active():
            self.mode = MANUAL
            self.why = describe(s)
            return MANUAL
        return None


def describe(s: PadState) -> str:
    """What's being pressed / pushed, for the log."""
    from .realpad import STICK_ACTIVE
    out = []
    if s.buttons():
        out.append(f"buttons {s.buttons():#x}")
    if s.hat_x or s.hat_y:
        out.append(f"d-pad {s.hat_x},{s.hat_y}")
    for name in ("lx", "ly", "rx", "ry"):
        v = getattr(s, name)
        if abs(v) > STICK_ACTIVE:
            out.append(f"{name} {v:+.2f}")
    return ", ".join(out) or "?"
