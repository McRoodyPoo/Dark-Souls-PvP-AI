"""Heal between fights with a Divine Blessing (user, 2026-11-24: "he should know to heal between
fights even when other players are doing 1HP fights. Press start > spam A to use divine
blessing").

Sequence: Start (opens the menu), then A every PRESS_GAP_MS until the item-use animation
starts or our HP goes up (so a second Blessing is never used), then B x3 to back out of the
menu (B rather than Start: if using the item already closed the menu, Start would reopen it
and leave the bot stuck in it; a stray B outside the menu is only a backstep).
If nothing heals after MAX_A presses: close the menu and back off (out of Blessings?).
The caller decides when it's safe (no fight on); this only drives the buttons.
"""
from __future__ import annotations

from .gamepad import CIRCLE, CROSS, START

TAP_MS = 100
# Faster (user, 2026-11-25: "he should be able to execute these inputs faster"). Live the whole
# Blessing took ~4 s, and the third B backed out past the menu into a BACKSTEP (a00_0680) every
# time: after the item's used the menu is two levels deep (item list, main menu), so two Bs.
MENU_OPEN_MS = 400          # after Start, before the first A
PRESS_GAP_MS = 300          # between A presses (the use animation shows ~70 ms after the A)
MAX_A = 6
SETTLE_MS = 200             # drinking (a00_7500): close the menu now - Bs go to the menu, and the
                            # drink can't be cancelled before 1800 ms anyway (TAE)
CLOSE_PRESSES = 2           # item list -> main menu -> closed (a third B was a backstep)
CLOSE_GAP_MS = 200
FAIL_BACKOFF_MS = 300_000   # nothing healed: don't try again for a while
ABORT_BACKOFF_MS = 8000     # a fight cut it short: not again straight away
FAR_M = 15.0                # an opponent further than this isn't a fight in progress


ROUND_BREAK_MS = 12000      # after a round ends (someone at 1 HP): heal in this break
NO_FOE_MS = 8000            # no fightable player within FAR_M this long = no fight on
HIT_HP = 5                  # our HP dropping more than this = they're fighting us


class RoundWatch:
    """Between fights or not, with memory (user 2026-11-24: "He's healing mid fight again and
    not healing between rounds").

    Live: every mid-fight heal came the tick the opponent's slot briefly read as an NPC ("not
    engaging: chr type 5") - "no opponent" counted as between fights, and one got the bot killed
    (813 -> 0). And between rounds the 1 HP moment lasts a second or two (they drink straight
    away) while we're still in our backstab animation, so it was over before we were idle.

    Now: a round ending (us or them at 1 HP) opens a ROUND_BREAK_MS break, closed early only
    when they hit us or swing at us; "no opponent" needs NO_FOE_MS without a player near; and
    waiting our turn in the dugout always counts."""

    def __init__(self):
        self.last_foe = -1e9
        self.break_until = -1e9
        self.prev_hp = None

    def update(self, now: float, waiting_turn: bool, my_hp: int, foe_near: bool, their_hp,
               swung_at: bool) -> bool:
        hit = self.prev_hp is not None and my_hp < self.prev_hp - HIT_HP
        self.prev_hp = my_hp
        if foe_near:
            self.last_foe = now
        if (hit and my_hp > 1) or swung_at:
            self.break_until = -1e9                # they're fighting us: the break's over
        if my_hp <= 1 or (foe_near and their_hp is not None and their_hp <= 1):
            self.break_until = now + ROUND_BREAK_MS   # a round just ended
        return waiting_turn or now < self.break_until or now - self.last_foe > NO_FOE_MS


MIN_MISSING_FRAC = 0.10     # heal when this much HP is missing
SETTLE_BEFORE_MS = 500      # between fights AND standing idle this long before opening the menu


class Gate:
    """Don't heal too early (user 2026-11-24: "it's using divine blessings too early ... he's
    not using them even though he's opening the menu"). Live: it opened the menu during its own
    backstab animation and on a misread "round over" - the A presses went nowhere. Only once
    it's been between fights and standing idle (no animation of our own) for SETTLE_BEFORE_MS."""

    def __init__(self):
        self.since: float | None = None

    def ready(self, now: float, between: bool, idle: bool) -> bool:
        if not (between and idle):
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= SETTLE_BEFORE_MS

IDLE, OPENING, PRESSING, DRINKING, CLOSING = "idle", "opening", "pressing", "drinking", "closing"


class Healer:
    def __init__(self):
        self.state = IDLE
        self.t = 0.0
        self.presses = 0
        self.hp0 = 0
        self.tap_until = 0.0
        self.tap_btn = 0
        self.retry_at = 0.0
        self.worked = False
        self.closes = 0

    @property
    def active(self) -> bool:
        return self.state != IDLE

    @staticmethod
    def wants(hp: int, max_hp: int) -> bool:
        return max_hp > 0 and 0 < hp and (max_hp - hp) >= MIN_MISSING_FRAC * max_hp

    def _tap(self, btn: int, now: float) -> None:
        self.tap_btn, self.tap_until = btn, now + TAP_MS

    def start(self, hp: int, now: float) -> str | None:
        if self.active or now < self.retry_at:
            return None
        self.state, self.t, self.presses, self.hp0, self.worked = OPENING, now, 0, hp, False
        self._tap(START, now)
        return "healing between fights: Start > A (Divine Blessing)"

    def _close(self, now: float) -> None:
        self.state, self.t, self.closes = CLOSING, now, 1
        self._tap(CIRCLE, now)

    def abort(self, now: float, pad) -> str | None:
        """Someone swings at us mid-heal: back out of the menu and give up for now. (Not just
        because the opponent drank too - in 1 HP rounds both sides heal before the next one.)"""
        if self.state in (OPENING, PRESSING, DRINKING):
            was = self.state
            self._close(now)
            self.retry_at = max(self.retry_at, now + ABORT_BACKOFF_MS)
            return f"heal: cut short ({was}): they're swinging at us"
        return None

    def update(self, hp: int, anim: int, now: float, pad) -> str | None:
        """Call every tick while active; drives the pad. Returns a log line on outcomes."""
        if now < self.tap_until:
            pad.buttons |= self.tap_btn
            return None
        healed = hp > self.hp0 + 20 or anim != 0
        if self.state == OPENING:
            if now - self.t >= MENU_OPEN_MS:
                self.state, self.t = PRESSING, now
                self._tap(CROSS, now)
                self.presses = 1
            return None
        if self.state == PRESSING:
            if healed:
                self.state, self.t, self.worked = DRINKING, now, True
                return None
            if now - self.t >= PRESS_GAP_MS:
                if self.presses >= MAX_A:
                    self._close(now)
                    self.retry_at = now + FAIL_BACKOFF_MS
                    return f"heal: {MAX_A} A presses and no heal (out of Divine Blessings?): closing the menu"
                self.t = now
                self._tap(CROSS, now)
                self.presses += 1
            return None
        if self.state == DRINKING:
            if now - self.t >= SETTLE_MS:
                self._close(now)
                return f"healed: drinking a Divine Blessing (was {self.hp0} HP)"
            return None
        if self.state == CLOSING:
            if now - self.t >= CLOSE_GAP_MS:
                if self.closes >= CLOSE_PRESSES:
                    self.state = IDLE
                else:
                    self.closes += 1
                    self.t = now
                    self._tap(CIRCLE, now)
            return None
        return None
