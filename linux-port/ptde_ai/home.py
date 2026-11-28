"""What he does at home, one step at a time (user 2026-11-28, "Yes, build it"):

  "If at home without cat ring, swap to cat ring before proceeding with anything else.
   If at home in the dugout and traversal trinket is not selected, switch items to traversal trinket.
   If at home in the dugout with traversal trinket selected, use traversal trinket.
   If at home in the arena and red sign is not selected, switch items to red sign.
   If at home in the arena, walk to the center.
   If at home in the arena with red sign selected and in the center, use red sign."

...with the additions agreed the same day: dismiss any message box first (presses go into it otherwise), Dragon
Blood off after the ring, the dugout queue (the trip waits its turn), the sign selected while walking to the
centre, and once the sign is down only the periodic refresh. Before this every part (ring swap, Dragon Blood,
dugout trip, soapstone restore, red sign, the brain's own restore) started on its own conditions and they
collided - most of all items pressed mid-switch: Humanity used over and over at home.

home_step() is pure: run_bot gathers the facts each tick at home and lets only the returned step act.
"Selected" is the bot's own item count (escape.cycles, corrected from use animations) with the switch press
and its after-wait finished - the game doesn't expose the selected quick item.
"""
from __future__ import annotations

from dataclasses import dataclass

DISMISS, MENU, RING, DRAGON, DUGOUT, ARENA, SIGN, DONE = (
    "dismiss", "menu", "ring", "dragon", "dugout", "arena", "sign", "done")

# Menu left open (live 2026-11-28: a ring swap that didn't take left the equipment menu up; every ring retry
# toggled it, items "didn't register", and he stood in the dugout with the menu open). After a ring swap at
# home, and after items keep not registering, MenuCheck nudges the stick: he didn't move -> a menu's open ->
# Start, and check again.
DISMISS_SETTLE_MS = 1000     # after the last message-box A: let the box close before the next step (live the
                             # ring swap began 0.1 s after the A, slipped a step and left the menu open)
PROBE_MS = 500
PROBE_SKIP_MS = 120       # (the first part of the nudge is ignored: leftover momentum read as "he can move" -
MOVED_M = 0.25            # live 2026-11-28 a 0.35 s check passed with the menu open, every time)
MAX_CLOSES = 3


class MenuCheck:
    def __init__(self):
        self.pending = False
        self.t0, self.xy0, self.closes, self.press_until = 0.0, None, 0, 0.0

    def request(self, close_first: bool = False) -> None:
        """close_first: there's already good reason to think something's open (items keep not registering) -
        press B first, then check."""
        if not self.pending:
            self.pending, self.xy0, self.closes = True, None, 0
            self.t_done = getattr(self, "t_done", -1e12)
            self._close_first = close_first
        elif close_first:
            self._close_first = True

    def update(self, now: float, pad, p, steer, cam_yaw) -> str | None:
        """Drive the pad while pending (caller resets and sends). Returns a log line on a decision."""
        from .gamepad import CIRCLE
        if getattr(self, "_close_first", False):
            self._close_first = False
            self.closes += 1
            self.press_until, self.xy0, self.t0 = now + 120, None, now + 700
            return "menu check: items keep not registering - B first (a menu or message is likely open)"
        if now < self.press_until:
            pad.buttons |= CIRCLE              # B: backs out of a menu, closes a message read off the ground (at
            return None                        # home a stray B is only a backstep) - Start didn't close messages
        if now < self.t0:
            return None                         # (after a B: the menu closing)
        if self.xy0 is None:
            self.t0, self.xy0, self.xy1 = now, (p.loc_x, p.loc_y), None
        if now - self.t0 < PROBE_MS:
            pad.ly = 1                          # stick forward (camera-relative: any way is fine)
            if self.xy1 is None and now - self.t0 >= PROBE_SKIP_MS:
                self.xy1 = (p.loc_x, p.loc_y)
            return None
        if self.xy1 is not None:
            self.xy0 = self.xy1
        moved = ((p.loc_x - self.xy0[0]) ** 2 + (p.loc_y - self.xy0[1]) ** 2) ** 0.5
        if moved >= MOVED_M:
            self.pending, self.t_done = False, now
            return None
        if self.closes >= MAX_CLOSES:
            self.pending, self.t_done = False, now
            return f"menu check: still not moving after {MAX_CLOSES} B presses - carrying on"
        self.closes += 1
        self.press_until, self.xy0 = now + 120, None
        self.t0 = now + 700                     # (the menu closing, then probe again)
        return f"menu check: he didn't move ({moved:.2f} m) - a menu or message is open: B"


@dataclass
class HomeFacts:
    menu_check: bool             # a menu-open check is pending (MenuCheck)
    message_pending: bool        # a message box is being dismissed (dismisser)
    ring_needed: bool            # not wearing the Cat Covenant Ring (rings.needed at home)
    ring_busy: bool              # the ring swap is in its menu
    dragon_on: bool              # our Dragon Blood is on
    dragon_busy: bool            # the Dragon Blood toggle is running
    in_dugout: bool
    trip_active: bool            # the dugout trip (escape) is running: select / wait turn / use / walk out
    trip_midpress: bool          # ...and in a press / use / leaving step (don't cut in with the ring)
    sign_selected: bool          # count at the soapstone, no switch press or after-wait in progress
    at_centre: bool
    sign_down: bool              # our red sign is down (redsign.sign_down)
    sign_busy: bool              # the sign code is mid-press / confirming / checking


def home_step(f: HomeFacts) -> str:
    """The one thing allowed to act at home this tick."""
    if f.message_pending:
        return DISMISS
    if f.menu_check and not f.ring_busy:
        return MENU                              # a menu might be open: check (and close) it first
    if f.ring_busy or (f.ring_needed and not f.trip_midpress and not f.sign_busy and not f.dragon_busy):
        return RING                              # Cat ring before anything else
    if f.dragon_busy or (f.dragon_on and not f.in_dugout and not f.trip_active and not f.sign_busy):
        return DRAGON                            # (in the dugout the trip goes first; off once out)
    if f.in_dugout or f.trip_active:
        return DUGOUT                            # select the trinket, wait our turn, use it, walk out
    if f.sign_busy:
        return SIGN                              # (a sign press in progress finishes)
    if f.sign_down:
        return DONE                              # only the periodic refresh from here
    if not f.sign_selected or not f.at_centre:
        return ARENA                             # select the red sign while walking to the centre
    return SIGN
