"""Humanity: the bot's heal while invading (user 2026-11-28):

  "Only use humanity while invading, never in the arena. Never use divine blessing while invading
  (only use divine blessing in the arena when summoned). Humanity will be the bot's way of healing
  himself back up to full HP. Switch to it after switching rings at the start of an invasion. If the
  bot is more than 10m from any phantom/host and is not at full hp, use humanity."

Humanity (goods 500) is the 5th quick slot. Invading = summoned (red phantom) and not in the arena
or its dugout. The selected quick item can't be read from memory, so this shares the escape's d-pad
count (escape.cycles, which skips the slot the arena mod empties during an invasion): pre-select it
once the Hornet Ring is on, then use it (use = Square) whenever nobody is within FAR_M and HP isn't
full. Used = HP went up within CONFIRM_MS. It stays selected afterwards: at home the soapstone comes
back on its own (Brain / the sign code restore it).

Mirror heal (user 2026-11-28): "if it's a 1v1 during a cat covenant invasion, heal with a humanity the
very instant you see the host use estus, humanity, or a divine blessing" - and "don't mirror heal if a
third/fourth phantom is within 15m" (MIRROR_CLEAR_M; one coming close drops a mirror heal). host_healing() reads the
host's animation (ids/types mined from the recordings: Divine Blessing a00_7500 type 1, Humanity
a00_7501 type 15, estus a00_7585-7587 types 16/18/19; a frozen id of -1 counts by type alone);
start(mirror=True) skips the 10 m rule and isn't aborted by the host being close.

Backstab window (user 2026-11-28): "In a world with three players including bot king, if the other two players
are in a backstab animation and bot king is not at full hp, heal with a humanity." Exactly two other players,
one backstabbing (animation type 225) and the other being backstabbed (anim_id3 > 0, a00_9420) - neither can
touch him: start(bs_window=True), which no closeness aborts. (Still only while invading, like every Humanity.)
"""
from __future__ import annotations

from .character import Sub
from .gamepad import DDOWN, SQUARE

HUMANITY_ITEM = 500
FAR_M = 10.0                 # nobody (host or phantom) closer than this
MIRROR_CLEAR_M = 15.0        # mirror heal: no other phantom (besides the host) this close to us
PRESS_MS = 120
CONFIRM_MS = 3500            # HP must go up within this after the press
# A mirror heal is "at the same time" or not at all (user 2026-11-28: "he did it after the host healed instead of
# what you could practically call 'at the same time'. He should abort this idea if he is stuck in an animation"):
# live he saw the host's Humanity while still lying in their backstab, got up and pressed 2.2 s later. Now it
# only starts when he's free to act (the caller checks _idle), and a press that hasn't gone in within
# MIRROR_LATE_MS of seeing their heal is dropped.
MIRROR_LATE_MS = 500
MAX_TRIES = 3
FAIL_BACKOFF_MS = 60_000     # nothing healed after MAX_TRIES (out of Humanity?): not again for a while
MIN_MISSING_HP = 1           # "not at full hp"

# host heal animations (anim_id -1 = frozen data: judged by the type alone). a00_7510 type 21 is "couldn't use".
HOST_HEAL_IDS = {7500, 7501, 7585, 7586, 7587}
HOST_HEAL_TYPES = {1, 15, 16, 18, 19}

# "Couldn't use" (a00_7510, type 21): the game refused the selected item. As a red phantom the only
# quick item it refuses is the Red Sign Soapstone (EquipParamGoods enable_black 0; Humanity's is 1) -
# the trinket's slot is empty mid-invasion. Live 2026-11-28 three Humanity presses all played 7510:
# the pre-select's d-pad presses (sent mid-fight) hadn't all registered. So a refusal = the soapstone.
COULDNT_USE_ANIM = 7510
COULDNT_USE_TYPE = 21

IDLE, SELECT, USE, CONFIRM = "idle", "select", "use", "confirm"
BACKSTAB_ANIM = 225          # the backstabber's animation type


def backstab_window(slots, player_types) -> bool:
    """Exactly two other living players, and they're in a backstab with each other."""
    others = [sl for sl in slots if sl["chr_type"] in player_types and sl["hp"] > 0]
    if len(others) != 2:
        return False
    stabbing = [sl for sl in others if sl.get("anim") == BACKSTAB_ANIM]
    stabbed = [sl for sl in others if 0 < sl.get("anim3", 0) < 1_000_000]   # (garbage reads: character.backstab_anim)
    return bool(stabbing) and bool(stabbed) and stabbing[0] is not stabbed[0]


class Humanity:
    def __init__(self, humanity_at: int):
        self.humanity_at = humanity_at   # d-pad presses from the soapstone to Humanity (home layout)
        self.state = IDLE
        self.t = 0.0
        self.press_until = 0.0
        self.tries = 0
        self.hp0 = 0
        self.backoff_until = -1e12
        self.preselected = False         # this invasion's pre-select (after the ring swap) is done
        self.mirror = False              # this heal answers the host's heal (not aborted when close)
        self.bs_window = False           # this heal is in the others' backstab (no closeness aborts it)

    @property
    def active(self) -> bool:
        return self.state != IDLE

    def new_visit(self) -> None:
        self.state, self.preselected, self.tries = IDLE, False, 0
        self.mirror = self.bs_window = False

    @staticmethod
    def wants(hp: int, max_hp: int | None, nearest_m: float | None) -> bool:
        return (max_hp is not None and max_hp > 0 and 0 < hp <= max_hp - MIN_MISSING_HP
                and (nearest_m is None or nearest_m > FAR_M))

    @staticmethod
    def host_healing(e) -> bool:
        """The host is drinking estus / a Divine Blessing or crushing a Humanity right now."""
        return (e is not None and e.animation_type in HOST_HEAL_TYPES
                and (e.anim_id in HOST_HEAL_IDS or e.anim_id == -1))

    def start(self, hp: int, max_hp: int, now: float, mirror: bool = False, bs_window: bool = False) -> str | None:
        if now < self.backoff_until:
            return None
        if self.active and bs_window and not self.bs_window:
            self.mirror = self.bs_window = True   # (already on the way: keep going whoever's close)
            return "Humanity: the other two are in a backstab - healing now (already selecting)"
        if self.active:
            if mirror and not self.mirror:
                self.mirror = True       # (already on the way: keep going even if they're close)
                return "Humanity: the host is healing - healing too (already selecting)"
            return None
        self.state, self.t, self.tries, self.hp0 = SELECT, now, 0, hp
        self.t0 = now
        self.mirror, self.bs_window = mirror or bs_window, bs_window
        if bs_window:
            return f"Humanity: the other two are in a backstab - healing at {hp}/{max_hp} HP"
        if mirror:
            return f"Humanity: the host is healing (1v1) - healing too at {hp}/{max_hp} HP"
        return f"Humanity: nobody within {FAR_M:.0f} m and {hp}/{max_hp} HP - healing"

    def abort(self) -> str | None:
        if not self.active:
            return None
        self.state, self.mirror, self.bs_window = IDLE, False, False
        return "Humanity: someone came close - not now"

    @staticmethod
    def _idle(p) -> bool:
        return p is not None and p.sub in (Sub.NEUTRAL, Sub.RECOVER) and p.animation_type == 0

    def update(self, now: float, pad, escape, p, hp: int, max_hp: int | None) -> str | None:
        """Drive the pad while active (escape owns the item count). Returns a log line on changes."""
        if not self.active:
            return None
        escape.want_item = None                           # (this drives the item count itself)
        if (self.mirror and not self.bs_window and self.state in (SELECT, USE)
                and now - getattr(self, "t0", now) > MIRROR_LATE_MS):
            self.state, self.mirror = IDLE, False
            return (f"Humanity: couldn't press within {MIRROR_LATE_MS} ms of the host's heal "
                    f"({'in an animation' if not self._idle(p) else 'still selecting it'}) - not healing late")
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
            if escape.cycles % n != self.humanity_at % n:
                if escape.settled(self._idle(p), now):
                    escape._cycle(now, pad)
                return None
            self.state, self.t = USE, now
            return None
        if self.state == USE:
            if not self._idle(p):
                return None
            self.hp0 = hp
            escape.used_item = None
            self.press_until = now + PRESS_MS
            pad.buttons |= SQUARE
            self.state, self.t = CONFIRM, now
            return None
        if self.state == CONFIRM:
            if hp > self.hp0:
                self.state, self.mirror, self.bs_window = IDLE, False, False
                return f"Humanity used: {self.hp0} -> {hp} HP"
            if p is not None and (p.anim_id == COULDNT_USE_ANIM or p.animation_type == COULDNT_USE_TYPE):
                # the game refused the item: the soapstone is selected, not Humanity
                was = escape.cycles % n
                escape.cycles = 0
                self.tries += 1
                if self.tries >= MAX_TRIES:
                    self.state, self.backoff_until, self.mirror, self.bs_window = IDLE, now + FAIL_BACKOFF_MS, False, False
                    return (f"Humanity: the game refused the item {MAX_TRIES} times (Humanity blocked here?): "
                            f"not again for {FAIL_BACKOFF_MS // 1000} s")
                self.state, self.t = SELECT, now
                return (f"Humanity: the game refused it (couldn't use) - that was the soapstone, count said {was}: "
                        f"selecting Humanity ({self.tries}/{MAX_TRIES})")
            if escape.used_item == "humanity":
                escape.used_item = None      # (Humanity's own animation: the heal lands ~1.9 s in - wait for it)
            if escape.used_item is not None:
                # another quick item's use animation: the count was off (saw_use_anim fixed it)
                item, escape.used_item = escape.used_item, None
                self.tries += 1
                if self.tries >= MAX_TRIES:
                    self.state, self.backoff_until, self.mirror, self.bs_window = IDLE, now + FAIL_BACKOFF_MS, False, False
                    return f"Humanity: used the {item} instead, {MAX_TRIES} times - giving up for now"
                self.state, self.t = SELECT, now
                return f"Humanity: that was the {item} - selecting Humanity ({self.tries}/{MAX_TRIES})"
            if now - self.t > CONFIRM_MS:
                self.tries += 1
                if self.tries >= MAX_TRIES:
                    self.state, self.backoff_until, self.mirror, self.bs_window = IDLE, now + FAIL_BACKOFF_MS, False, False
                    return (f"Humanity didn't heal after {MAX_TRIES} tries (out of it?): "
                            f"not again for {FAIL_BACKOFF_MS // 1000} s")
                self.state, self.t = USE, now
                return f"Humanity: use didn't take, pressing again ({self.tries}/{MAX_TRIES})"
        return None
