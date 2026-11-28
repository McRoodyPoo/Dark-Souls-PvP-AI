"""Auto red-sign: keep a Red Sign Soapstone sign down while the bot waits at home.

Port of metal-crow's AutoRedSign loop (Handler.c), with each blind sleep replaced by
a memory check:
  * home vs summoned comes from our own character type (0/8 = home, 2 = red phantom);
  * the soapstone must be the ONLY quick item, so "use item" can't use anything else
    (metal-crow assumed it was selected; his item-cycling code was disabled);
  * a press counts only if the use-item animation actually starts, else it retries;
    but if a sign is already down, the game ignores the press (no animation), so
    "nothing happened" then means "sign still there", not a failure;
  * coming home from a duel clears any earlier give-up (the sign was consumed);
  * A is pressed only as part of the periodic sign check (to clear a "Failed to join
    session" box), standing at the arena centre where there's nothing to talk to.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import offsets as O
from .character import Sub
from .escape import USE_ANIMS
from .gamepad import CIRCLE, CROSS, SQUARE, XLEFT, XRIGHT

PRESS_MS = 120            # how long to hold "use item"
CONFIRM_MS = 1500         # use-item animation must start within this
RETRY_MS = 5000           # wait after an unconfirmed press
RETRY_AFTER_WRONG_MS = 2500   # wrong item used: retry once its animation's over
RESIGN_MS = 240_000       # re-place the sign this often while waiting
AFTER_DUEL_MS = 13000     # settle time after returning home (after a death the reload into
                          # the dugout came ~9.5 s later: an 8 s wait signed just before it)
# With a sign down: check it's really still there this often (A, then the soapstone). On the arena
# mod the soapstone just puts it down again - no "Cancel summon sign?" box - so the check can't tell,
# and every 2 min it was re-placing a sign that was there (user 2026-11-25: "He keeps placing his
# sign even though it's actually there"). Then (user 2026-11-25): "He should replace his sign every 5
# minutes if nobody has summoned him."
CHECK_MS = 300_000
ACK_MS = 120              # A press that clears a message box ("Failed to join session")
AFTER_ACK_MS = 800
# Replacing a sign that's still down (live 2026-11-26 screenshot of a check: A shows our own sign's
# banner, the soapstone opens "Cancel summon sign?" with CANCEL highlighted, and the B closed it -
# so the sign was never replaced). Now: stick left to OK, A to cancel the sign, then place a fresh
# one through the normal placement (confirmed by its use animation).
REPLACE_LEFT_MS = 150     # stick left: CANCEL -> OK
REPLACE_A_AT_MS = 300     # then A on OK...
REPLACE_A_MS = 120
REPLACE_DONE_MS = 1500    # ...and the box is gone by now: sign removed, place a new one
# The stick-left that picks OK also walks him a step that way whenever the box takes it late, and always
# the same way (user 2026-11-26: "he keeps drifting in the corner because when he moves to replace his
# sign, he's moving in the same direction all the time"). So once the box is gone he walks back: stick
# right until he's back where he stood (to REPLACE_BACK_M), giving up after REPLACE_BACK_MS or if the
# gap stops closing.
REPLACE_BACK_M = 0.08
REPLACE_BACK_MS = 700
MAX_FAILS = 3


TRAVERSAL_TRINKET = 276          # arena mod: leaves the dugout (see escape.py)
POISON_KNIFE = 291               # thrown at corner campers (brain.Atk.KNIVES)
HUMANITY = 500                   # healing while invading (user 2026-11-28)
DRAGON_BLOOD = 217               # the arena's 1 HP mode item (user, 2026-11-25: 4th quick slot)
HUMANITY = 500                   # heals to full while invading (user 2026-11-28: 5th quick slot)


def soapstone_ready(quick_items: list[int]) -> tuple[bool, str]:
    equipped = [i for i in quick_items if i > 0]
    if HUMANITY in equipped and equipped.count(HUMANITY) == 1:
        ok, why = soapstone_ready([i for i in quick_items if i != HUMANITY])
        return ok, (why.replace(" equipped", " + Humanity equipped", 1) if ok else why)
    if equipped == [O.RED_SIGN_SOAPSTONE]:
        return True, "Red Sign Soapstone is the only quick item"
    if sorted(equipped) == sorted([O.RED_SIGN_SOAPSTONE, TRAVERSAL_TRINKET]):
        return True, ("Red Sign Soapstone + Traversal Trinket equipped "
                      "(have the SOAPSTONE selected when the bot starts)")
    if sorted(equipped) == sorted([O.RED_SIGN_SOAPSTONE, TRAVERSAL_TRINKET, POISON_KNIFE]):
        return True, ("Red Sign Soapstone + Traversal Trinket + Poison Throwing Knives equipped "
                      "(have the SOAPSTONE selected when the bot starts)")
    if sorted(equipped) == sorted([O.RED_SIGN_SOAPSTONE, TRAVERSAL_TRINKET, POISON_KNIFE, DRAGON_BLOOD]):
        return True, ("Red Sign Soapstone + Traversal Trinket + Poison Throwing Knives + Dragon Blood "
                      "equipped (have the SOAPSTONE selected when the bot starts)")
    if sorted(equipped) == sorted([O.RED_SIGN_SOAPSTONE, TRAVERSAL_TRINKET, POISON_KNIFE, DRAGON_BLOOD, HUMANITY]):
        return True, ("Red Sign Soapstone + Traversal Trinket + Poison Throwing Knives + Dragon Blood + Humanity "
                      "equipped (have the SOAPSTONE selected when the bot starts)")
    if O.RED_SIGN_SOAPSTONE not in equipped:
        return False, "equip the Red Sign Soapstone in a quick-item slot"
    return False, ("quick items must be just the soapstone (plus the Traversal Trinket), so "
                   f"use item can't use anything else (quick slots: {quick_items})")


@dataclass
class RedSign:
    last_sign_ms: float = -1e12
    press_until: float = 0.0
    confirm_until: float = 0.0
    retry_at: float = 0.0
    returned_at: float | None = None
    fails: int = 0
    was_away: bool = False
    gave_up: bool = False
    sign_down: bool = False   # a sign we placed is (probably) still on the ground
    dismiss_until: float = 0.0
    ack_until: float = 0.0    # holding A to clear a message box
    ack_wait_until: float = 0.0
    checking: bool = False    # this press is a check on a sign we think is down
    sign_visible: object = None   # () -> True/False/None: look at the screen for our sign
    replace_t: float | None = None    # cancelling the old sign (OK on "Cancel summon sign?") since
    replacing: bool = False   # the next placement is a periodic replacement

    def busy(self, now: float) -> bool:
        """Mid press / check / dialog dismissal: a restart now could leave a dialog open
        (live 2026-11-24 a hot reload between the soapstone press and its B left "Cancel summon
        sign?" up, which blocks every item)."""
        return bool(now < self.press_until + 300 or self.confirm_until or now < self.dismiss_until + 300
                    or now < self.ack_until or self.ack_wait_until or self.replace_t is not None)

    def update_location(self, self_chr_type: int | None, now: float) -> str | None:
        """Track home/summoned transitions; returns a message when one happens."""
        if self_chr_type == 2 and not self.was_away:
            self.was_away = True
            self.sign_down = False           # being summoned consumes the sign
            self.replace_t, self.replacing = None, False
            return "summoned as a red phantom: fighting"
        if self_chr_type in O.HOME_CHR_TYPES and self.was_away:
            self.was_away = False
            self.returned_at = now
            self.last_sign_ms = -1e12        # sign was consumed: place a new one
            self.sign_down = False
            self.fails, self.gave_up, self.confirm_until = 0, False, 0.0
            return "back in our world: re-signing shortly"
        return None

    def tick(self, p, now: float, pad) -> str | None:
        """Call while home with no opponent. Drives the pad; returns a log line or None."""
        if self.gave_up:
            return None
        if self.replace_t is not None:
            k = now - self.replace_t
            if getattr(self, "replace_from", None) is None and p is not None:
                self.replace_from = (p.loc_x, p.loc_y)        # where he stood as the replace began
                self.replace_gap = None
            if k < REPLACE_LEFT_MS:
                pad.lx = XLEFT                    # CANCEL -> OK
            elif REPLACE_A_AT_MS <= k < REPLACE_A_AT_MS + REPLACE_A_MS:
                pad.buttons |= CROSS              # OK: the old sign goes
            elif k >= REPLACE_DONE_MS:
                fr = getattr(self, "replace_from", None)
                if fr is not None and p is not None:
                    gap = ((p.loc_x - fr[0]) ** 2 + (p.loc_y - fr[1]) ** 2) ** 0.5
                    best = getattr(self, "replace_gap", None)
                    closing = best is None or gap <= best + 0.02
                    self.replace_gap = gap if best is None else min(best, gap)
                    if gap > REPLACE_BACK_M and closing and k < REPLACE_DONE_MS + REPLACE_BACK_MS:
                        pad.lx = XRIGHT               # back to where he stood
                        return None
                self.replace_from = self.replace_gap = None
                self.replace_t = None
                self.sign_down, self.last_sign_ms, self.returned_at = False, -1e12, None
                self.retry_at, self.fails = 0.0, 0
            return None
        if now < self.dismiss_until:
            pad.buttons |= CIRCLE                 # close a "Cancel summon sign?" box
            return None
        if now < self.ack_until:
            pad.buttons |= CROSS                  # close a "Failed to join session" box
            return None
        if now < self.ack_wait_until:
            return None
        if self.ack_wait_until:                   # message cleared: now try the soapstone
            self.ack_wait_until = 0.0
            self.press_until = now + PRESS_MS
            self.confirm_until = now + PRESS_MS + CONFIRM_MS
            pad.buttons |= SQUARE
            return None
        if self.sign_down and not self.confirm_until and now >= self.press_until:
            # A failed summon ("Failed to join session", live 2026-11-23) removes the sign
            # without us being summoned, and its message box blocks items. So every
            # CHECK_MS: A to clear any message, then the soapstone. If the sign is gone the
            # soapstone places a new one; if it's still there it opens "Cancel summon
            # sign?", which B closes (dismiss_until below).
            if (now - self.last_sign_ms >= CHECK_MS and now >= self.retry_at
                    and p.sub in (Sub.NEUTRAL, Sub.RECOVER) and p.animation_type == 0):
                # Look first (2026-11-24, reports of failed summons): standing on our own sign,
                # A opens "Check your Summon Sign" and the soapstone "Cancel summon sign?", and
                # a summon arriving while one is open may fail. The prompt on screen shows
                # the sign is down, so then press nothing.
                if self.sign_visible is not None and self.sign_visible():
                    self.last_sign_ms = now
                    return None
                self.checking = True
                self.ack_until = now + ACK_MS
                self.ack_wait_until = now + ACK_MS + AFTER_ACK_MS
                pad.buttons |= CROSS
                return f"periodic sign check ({CHECK_MS // 60000} min, nobody summoned us): A, then the soapstone"
            return None
        if now < self.press_until:
            pad.buttons |= SQUARE
            return None
        if self.confirm_until:
            other = USE_ANIMS.get(p.anim_id)
            if other is not None and other != "soapstone":
                # another item's use animation (live 2026-11-25 a knife throw was taken for the
                # sign going down): no sign. The count's fixed from the animation; the soapstone
                # gets selected again before the retry.
                self.confirm_until = 0.0
                self.retry_at = now + RETRY_AFTER_WRONG_MS
                return f"that was the {other}, not the soapstone: no sign yet, retrying"
            if p.animation_type != 0:                     # use-item animation started
                self.confirm_until, self.fails = 0.0, 0
                self.last_sign_ms = now
                self.sign_down = True
                if self.checking:
                    self.checking = False
                    return "red sign refreshed (periodic check)"
                if self.replacing:
                    self.replacing = False
                    return f"red sign replaced (nobody summoned us in {CHECK_MS // 60000} min)"
                return "red sign placed"
            if now > self.confirm_until:
                self.confirm_until = 0.0
                self.dismiss_until = now + 120            # in case a dialog opened instead
                if self.sign_down:                        # the "Cancel summon sign?" box opened
                    self.last_sign_ms = now
                    if self.checking:
                        # user 2026-11-25: "He should replace his sign every 5 minutes if nobody has
                        # summoned him" - OK on the box (not B), then a fresh sign
                        self.checking, self.replacing = False, True
                        self.dismiss_until, self.replace_t = 0.0, now
                        return ("periodic sign check: our sign's still down (Cancel summon sign?): "
                                "OK to take it up, then a fresh one")
                    return "sign still down (use item did nothing), checking again later"
                self.fails += 1
                self.retry_at = now + RETRY_MS
                if self.fails >= MAX_FAILS:
                    # Usually a sign is already down (placed by hand, or before a restart).
                    # Back off instead of giving up for good.
                    self.fails = 0
                    self.retry_at = now + RESIGN_MS
                    return (f"use item didn't register {MAX_FAILS}x: a sign is probably already "
                            f"down (or a menu is open); trying again in {RESIGN_MS // 60000} min")
                return f"use item didn't register, retrying ({self.fails}/{MAX_FAILS})"
            return None
        if now < self.retry_at:
            return None
        if self.returned_at is not None and now - self.returned_at < AFTER_DUEL_MS:
            return None
        if now - self.last_sign_ms < RESIGN_MS:
            return None
        if p.sub not in (Sub.NEUTRAL, Sub.RECOVER) or p.animation_type != 0:
            return None                                   # busy; wait until idle
        self.press_until = now + PRESS_MS
        self.confirm_until = now + PRESS_MS + CONFIRM_MS
        pad.buttons |= SQUARE
        return "placing red sign"
