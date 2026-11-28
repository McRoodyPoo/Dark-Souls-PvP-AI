"""Dragon Blood, the arena's 1 HP mode item (user, 2026-11-25):

  "If the host has Dragon Blood active, use the dragon blood item when arriving in his world and
  before bowing. If there are already two people in the arena when summoned, immediately teleport
  to the dugout and use it there instead. When returning home, turn off dragon blood by using the
  item again before placing a red sign."

Using the item (goods 217) applies SpEffect 3044, which the arena's script turns into 3042
(permanent, saved, icon 2033 = the icon under the stamina bar). Using it again removes 3042.
Verified live 2026-11-25 by toggling it on the bot's own character and reading its effect list
(state.StateReader.effects). So "on" = 3042 in a character's active effects.

The selected quick item can't be read from memory, so this shares the dugout escape's d-pad
count (escape.DugoutEscape.cycles; 0 = soapstone): cycle to Dragon Blood, press use, wait for
3042 to appear / disappear, then cycle back to the soapstone. Use is only ever pressed with the
count on Dragon Blood, and the d-pad only while idle (a press mid-animation can be lost).
"""
from __future__ import annotations

from .character import Sub
from .gamepad import DDOWN, SQUARE

DRAGON_BLOOD_ITEM = 217
DRAGON_BLOOD_ON = 3042           # SpEffect while it's on

PRESS_MS = 120
CONFIRM_MS = 3500                # 3042 must show up / go within this after the press
MAX_TRIES = 3

IDLE, SELECT, USE, CONFIRM, BACK, DONE = "idle", "select", "use", "confirm", "back", "done"


def has_dragon_blood(effects) -> bool:
    return DRAGON_BLOOD_ON in (effects or ())


class DragonBlood:
    def __init__(self, dragon_at: int):
        self.dragon_at = dragon_at   # d-pad presses from the soapstone to Dragon Blood
        self.state = IDLE
        self.want_on = True
        self.t = 0.0
        self.press_until = 0.0
        self.tries = 0

    @property
    def active(self) -> bool:
        return self.state in (SELECT, USE, CONFIRM, BACK)

    def start(self, want_on: bool, now: float, why: str) -> str | None:
        if self.active:
            return None
        self.want_on, self.state, self.t, self.tries = want_on, SELECT, now, 0
        return f"Dragon Blood: {why} - turning it {'on' if want_on else 'off'}"

    @staticmethod
    def _idle(p) -> bool:
        return p is not None and p.sub in (Sub.NEUTRAL, Sub.RECOVER) and p.animation_type == 0

    def update(self, now: float, pad, escape, p, have_on: bool) -> str | None:
        """Drive the pad while active (escape owns the item count). Returns a log line on changes."""
        if not self.active:
            return None
        escape.want_item = None                           # (this drives the item count itself)
        # finish a d-pad tap / settle started through the escape's counter
        if now < escape.cycle_until:
            pad.hat = DDOWN
            return None
        if now < escape.wait_until:
            return None
        if now < self.press_until:
            pad.buttons |= SQUARE
            return None
        n = escape.n_items
        if self.state == SELECT:
            if have_on == self.want_on:              # already how we want it
                self.state, self.t = BACK, now
                return None
            if escape.cycles % n != self.dragon_at % n:
                if self._idle(p):
                    escape._cycle(now, pad)
                return None
            self.state, self.t = USE, now
            return None
        if self.state == USE:
            if not self._idle(p):
                return None
            self.press_until = now + PRESS_MS
            pad.buttons |= SQUARE
            self.state, self.t = CONFIRM, now
            return None
        if self.state == CONFIRM:
            if have_on == self.want_on:
                self.state, self.t = BACK, now
                return f"Dragon Blood is {'on' if have_on else 'off'}"
            if now - self.t > CONFIRM_MS:
                self.tries += 1
                if self.tries >= MAX_TRIES:
                    self.state, self.t = BACK, now
                    return f"Dragon Blood didn't turn {'on' if self.want_on else 'off'} after {MAX_TRIES} tries: giving up"
                self.state, self.t = USE, now
                return f"Dragon Blood: use didn't take, pressing again ({self.tries}/{MAX_TRIES})"
            return None
        if self.state == BACK:
            if escape.cycles % n != 0:
                if self._idle(p):
                    escape._cycle(now, pad)
                return None
            self.state = DONE
            return "soapstone selected again"
        return None
