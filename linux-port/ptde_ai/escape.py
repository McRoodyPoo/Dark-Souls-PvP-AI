"""Dugout escape for the arena mod (home side).

When the bot dies it reloads into a "dugout" in its own world. Then it should:
  1. switch to the Traversal Trinket (quick item 276) and use it,
  2. walk to the centre of the arena,
  3. switch back to the Red Sign Soapstone, and place a sign (redsign.py does that).
Positions come from arena.json ("dugout" and "center", recorded in game).

Which quick item is selected can't be read from memory on this build, so the bot keeps
count of its own d-pad-down presses (`cycles`, 0 = soapstone) and corrects the count
from what "use item" does (live 2026-11-22 a lost press threw the count off):
  * we teleported out of the dugout   -> the trinket is selected
  * we teleported back INTO the dugout right after signing -> the trinket was selected
  * an item animation but no teleport -> the soapstone was selected: cycle and retry
  * nothing happened                  -> the press was lost: retry without cycling
Before every "use item" it also LOOKS at the quick-item slot on screen (hud.py) and fixes
the count from that. In the home dugout it never presses "use" unless the screen shows the
trinket: a soapstone press there would put the bot's sign in the dugout (user, 2026-11-24:
"it needs to not put its sign in the dugout"). Elsewhere an unreadable screen falls back
to the count. The user's own d-pad presses are counted too.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .character import Sub
from .gamepad import DCENTER, DDOWN, SQUARE
from .hud import KNIVES, SOAPSTONE, TRINKET
from .steer import heading

TRAVERSAL_TRINKET = 276
ARENA_PATH = Path(__file__).resolve().parent.parent / "arena.json"

DUGOUT_RADIUS = 10.0         # metres, horizontal (6 m: live 2026-11-28 he stood at 7.0 m, still in the dugout, and the arena walk began; the arena floor is 20+ m away and 4.5 m lower)
DUGOUT_HEIGHT_TOL = 2.0
SETTLE_MS = 2500             # after reloading, before pressing anything
PRESS_MS = 120
CYCLE_MS = 34                # d-pad down tap: one game frame (user 2026-11-26: "He can switch items as fast as 30 inputs per second")
AFTER_CYCLE_MS = 34          # (was 700: "he does not need to be that slow with his inputs")
LEAVE_MS = 8000              # trinket used: should be out of the dugout by then
NO_ANIM_RETRY_MS = 1200      # no item animation at all by then: the press was lost, press again
                             # (live 2026-11-24 a press right after a summon was ignored and the
                             # bot waited the full 8 s before retrying: 13 s to reach the dugout)
WRONG_ITEM_MS = 2000         # an item was used and we haven't teleported by now: not the trinket
                             # (it teleports ~1.5 s after the press; user 2026-11-25: "do not wait")
ARRIVE_RADIUS = 1.0
WALK_TIMEOUT_MS = 40000
# At home, waiting with his sign: if he's ended up away from the arena centre (user 2026-11-26: "he keeps
# drifting in the corner"; "Yes, recentre him"), walk back to it before anything else is pressed. Only
# out in the arena, never from the dugout, and not while a sign press / dialog is in progress.
HOME_DRIFT_M = 2.0               # this far from the centre: go back
HOME_ARRIVE_M = 0.6              # ...to within this
HOME_WALK_MS = 15000             # give up after this (something's in the way): sign where he is
MAX_TRIES = 3
VERIFY_TRIES = 3             # unreadable screenshots before falling back to the count
VERIFY_RETRY_MS = 3000       # dugout, count not trusted, screen unreadable: look again this often

IDLE, SETTLE, SELECT_TRINKET, USE, LEAVING, WALK, SELECT_SOAP, DONE = (
    "idle", "settle", "select-trinket", "use", "leaving", "walk", "select-soapstone", "done")
# Arena etiquette (user, 2026-11-23): lost the round (1 HP) -> trinket out to the dugout; in the
# dugout, wait while two are fighting in the arena and go back in when one of them leaves.
OUT_SETTLE, OUT_SELECT, OUT_USE, OUT_LEAVING, WAIT_TURN = (
    "out-settle", "out-select", "out-use", "out-leaving", "wait-turn")
VERIFY = "verify"             # looking at the quick-item slot before pressing "use"
OUT_SETTLE_MS = 800          # at 1 HP: let the hit / knockdown play out first
# Dugout queue (user, 2026-11-25): "If there is only one player in the arena at least ten seconds
# after bot king returns to the dugout, return to the arena, bow, and fight again. Do not enter the
# arena if there are two players in it already." (3-4 player fight club; one-on-one never queues.)
DUGOUT_MIN_MS = 10000        # in a fight club, wait at least this long in the dugout
TURN_CLEAR_MS = 4000         # <= 1 player in the arena this long (not one stale read) before we go
                             # (was 1000; user 2026-11-26: "he's also teleporting to the arena prematurely" -
                             # the count dips when someone dies / steps over the wall line for a moment)
# Landed in the arena and two players are in it after all (someone else took the turn at the same
# moment): straight back out (user 2026-11-26: "he should never be in the arena when there are
# already two players in it").
# Queue order (user 2026-11-26: "He's still disrupting the fights" - 10:04 a player left the world, the
# count dropped, he and the player who'd been waiting longer both went in, and he bowed and left again).
# Whoever is already waiting outside the arena when he gets to the dugout is ahead of him: each time the
# arena fills back up to two, one of them has gone in. He goes only when nobody's ahead - or when the
# arena has stayed short for AHEAD_WAIT_MS (the one ahead isn't coming).
AHEAD_WAIT_MS = 15000
# A player's character can drop out of the game's character table for several seconds while they are
# still fighting (live 2026-11-26 10:04 and 10:11: "a player left the world", the arena count read one
# for 4 s, he went in, and a second later there were two again - player_632911 had been gone from the table
# for 7 s and was back; user: "he once again disrupted a fight"). After any drop in the number of
# players in the world, the count isn't trusted for this long: no going in.
WORLD_DROP_HOLD_MS = 15000
CROWD_WATCH_MS = 20000       # this long after landing / arriving... (was 8000: also covers a trip out that gave up)
CROWD_STABLE_MS = 1000       # ...two others in the arena for this long: back to the dugout
ARRIVAL_LOOK_MS = 1500       # summoned: look at who's in the arena this long after arriving
ARRIVAL_QUEUE_MS = 30000     # (never later than this)


ARRIVAL_STABLE_MS = 1000    # ...and the count must hold at 2+ this long (not one stale read)
ARRIVAL_DECIDE_MS = 3500    # no steady 2+ by now: stay and fight (only ever on arrival)


class ArrivalWatch:
    """Summoned and two players are already in the arena: straight to the dugout to wait our
    turn, no bow (user 2026-11-24: "if there are already two players in the arena, teleport to
    the dugout. Do not bow first. Just get out"). Only on arrival: never leave mid-round.

    Live 2026-11-24 the count read 2 once, 1.5 s in (stale slots while the summon loaded); the
    bot went to the dugout, saw 1 two seconds later, and the summon fell apart. Now the 2+ has to
    hold for ARRIVAL_STABLE_MS after the first ARRIVAL_LOOK_MS."""

    def __init__(self):
        self.two_since = None

    def decide(self, summoned: bool, since_arrival_ms: float, others_in_arena, hp: int,
               now: float) -> str | None:
        """'queue', 'stay', or None (still looking)."""
        if not summoned or hp <= 1:
            return "stay"
        if since_arrival_ms < ARRIVAL_LOOK_MS:
            self.two_since = None
            return None
        if (others_in_arena or 0) >= 2:
            self.two_since = self.two_since if self.two_since is not None else now
            if now - self.two_since >= ARRIVAL_STABLE_MS:
                return "queue"
        else:
            self.two_since = None
        return "stay" if since_arrival_ms >= ARRIVAL_DECIDE_MS else None


def should_queue_on_arrival(summoned: bool, since_arrival_ms: float,
                            others_in_arena: int | None, hp: int) -> bool:
    """One-shot form (kept for the tests): 2+ players at the look time."""
    return (summoned and ARRIVAL_LOOK_MS <= since_arrival_ms < ARRIVAL_QUEUE_MS
            and (others_in_arena or 0) >= 2 and hp > 1)


def load_arena() -> dict:
    try:
        return json.loads(ARENA_PATH.read_text())
    except (OSError, ValueError):
        return {}


# Each quick item has its own use animation (seen live 2026-11-25), so whatever plays after a
# "use" press says which item is really selected - the count fixes itself after one press instead
# of looping on the wrong item (live: "Dragon Blood" presses that used the trinket / threw knives,
# and a knife throw taken for the sign going down).
# A d-pad press only after he's been idle this long (2026-11-28: the tail of Humanity's use animation reads
# animation type 0 while the game still drops d-pad presses - the count moved, the item didn't, and the next
# "use" healed again: at home, every 4 s, with the soapstone and the trinket both)
IDLE_SETTLE_MS = 300
RESTORE_AFTER_MS = 250       # putting the soapstone back isn't urgent: this long after the press before a "use"

USE_ANIMS = {7570: "soapstone", 7581: "trinket", 7582: "trinket", 7540: "knives",
             7595: "dragon", 7596: "dragon", 7597: "dragon",
             7501: "humanity"}       # (2026-11-28: Humanity left selected after an invasion wasn't in here, so
                                     # each use at home read as "the soapstone" - he used Humanity over and over
                                     # trying to reach the trinket)


@dataclass
class DugoutEscape:
    arena: dict = field(default_factory=load_arena)
    n_items: int = 2
    cycles: int = 0                  # d-pad downs since the soapstone was selected
    trinket_at: int = 1              # presses from the soapstone to the trinket (quick-slot order)
    knife_at: int | None = None      # ...to the poison throwing knives, if equipped
    dragon_at: int | None = None     # ...to Dragon Blood, if equipped
    humanity_at: int | None = None   # ...to Humanity, if equipped
    # The quick items from the soapstone on (the home layout), and the ones in the slots right now:
    # the arena mod takes the trinket away during an invasion, and the d-pad skips an empty slot.
    order: list = field(default_factory=list)
    present: set | None = None
    state: str = IDLE
    t_state: float = 0.0
    tries: int = 0
    press_until: float = 0.0
    cycle_until: float = 0.0
    wait_until: float = 0.0
    anim_seen: bool = False
    used_item: str | None = None     # the quick item whose use animation played since the last "use" press
    want_item: int | None = None     # the quick item asked for: drive_items gets there on its own
    keep_tries: bool = False         # the trip out is re-selecting the trinket mid-trip: tries carry on
    done_at: float | None = None
    seen_two: bool = False
    said_wait: bool = False
    clear_since: float | None = None
    hud: object = None               # hud.HudReader, or None (no screen check)
    known: bool = True               # False: the count may be off (the user pressed d-pad down)
    want: str = TRINKET              # VERIFY: the item we're about to use
    after_verify: str = IDLE         # VERIFY: the state that presses "use" next
    verify_fails: int = 0
    verify_cycles: int = 0
    strict: bool = False             # in our own world's dugout: never press on a guess
    said_unsure: bool = False
    verified: bool = False           # VERIFY passed (or fell back): go ahead and press
    summoned_now: bool = False       # in someone else's world (no sign possible, HUD item greyed)
    dugout_since: float | None = None  # when we got to the dugout this time
    landed: tuple | None = None        # where the trinket last put us in the arena (the teleport point)
    ahead: int = 0                     # players who were waiting outside the arena before us
    world_prev: int | None = None      # players in the world last tick
    # Who's who for the queue (run_bot fills it in while we wait): (Steam IDs still connected,
    # {id: name} of players outside the arena, {id: name} inside it). User 2026-11-26: "maybe the issue
    # is knowing when a player has left and knowing to drop them off your list of people you're waiting on".
    queue_view: tuple | None = None
    ahead_ids: dict | None = None      # {Steam ID: name} of the players waiting before us (None: count only)
    drop_conn: set | None = None       # who was connected when the world count last dropped
    conn_prev: set | None = None
    world_drop_t: float = -1e12        # when that number last went down
    said_drop: bool = False
    said_ahead: bool = False
    landed_at: float = -1e12

    def leave_round(self, now: float, people_in_world: int) -> str | None:
        """Round over (after the Blessing and the bow): in a 3-4 player fight club, trinket out to
        the dugout to wait our turn, won or lost (user, 2026-11-25). One-on-one: stay."""
        if self.state not in (IDLE, DONE) or people_in_world < 3:
            return None
        self.tries = 0
        self._go(OUT_SETTLE, now)
        return f"round over, {people_in_world} in the world: to the dugout to wait my turn"

    def queue(self, now: float) -> str | None:
        """Go to the dugout and wait our turn (the same trip as the 1 HP exit)."""
        if self.state not in (IDLE, DONE):
            return None
        self.tries = 0
        self._go(OUT_SETTLE, now)
        return "two players already in the arena: straight to the dugout to wait my turn"

    # ---------------------------------------------------------------- helpers
    @property
    def ready(self) -> bool:
        return "dugout" in self.arena and "center" in self.arena

    @property
    def active(self) -> bool:
        return self.state not in (IDLE, DONE)

    def at_centre(self, p) -> bool:
        """At home: within HOME_DRIFT_M of the arena centre (no centre known: as good as there)."""
        c = self.arena.get("center") if isinstance(self.arena, dict) else None
        return c is None or math.hypot(c["x"] - p.loc_x, c["y"] - p.loc_y) <= HOME_DRIFT_M

    def home_recentre(self, p, now: float, pad, steer, cam_yaw) -> str | None:
        """At home with nothing going on: drifted off the centre -> walk back. Returns "" while
        walking (the caller presses nothing else), a log line when it starts / ends, None when idle."""
        if "center" not in self.arena or self.active or cam_yaw is None or self.in_dugout(p):
            self._recentre_t = None
            return None
        c = self.arena["center"]
        dx, dy = c["x"] - p.loc_x, c["y"] - p.loc_y
        gap = math.hypot(dx, dy)
        t0 = getattr(self, "_recentre_t", None)
        if t0 is None:
            if gap <= HOME_DRIFT_M or now < getattr(self, "_recentre_next", -1e12):
                return None
            self._recentre_t = now
            pad.lx, pad.ly = steer.stick_for_heading(heading(dx, dy), cam_yaw)
            return f"{gap:.1f} m off the arena centre: walking back to it"
        if gap <= HOME_ARRIVE_M:
            self._recentre_t = None
            return "back at the arena centre"
        if now - t0 > HOME_WALK_MS:
            self._recentre_t, self._recentre_next = None, now + 60000.0
            return f"couldn't get back to the arena centre ({gap:.1f} m off): staying here"
        pad.lx, pad.ly = steer.stick_for_heading(heading(dx, dy), cam_yaw)
        return ""

    def in_dugout(self, p) -> bool:
        if p is None or not self.ready:
            return False
        d = self.arena["dugout"]
        h = p.raw.get("loc_h")
        return (math.hypot(p.loc_x - d["x"], p.loc_y - d["y"]) < DUGOUT_RADIUS
                and h is not None and abs(h - d["h"]) < DUGOUT_HEIGHT_TOL)

    def _go(self, state: str, now: float) -> None:
        self.state, self.t_state = state, now

    def settled(self, idle: bool, now: float) -> bool:
        """Idle for IDLE_SETTLE_MS straight (see IDLE_SETTLE_MS): a d-pad press now won't be lost."""
        if not idle:
            self._idle_since = None
            return False
        if getattr(self, "_idle_since", None) is None:
            self._idle_since = now
        return now - self._idle_since >= IDLE_SETTLE_MS

    def _cycle(self, now: float, pad, after_ms: float = AFTER_CYCLE_MS) -> None:
        self.cycles = self.next_index(self.cycles)
        self.cycle_until = now + CYCLE_MS
        self.wait_until = now + CYCLE_MS + after_ms
        pad.hat = DDOWN

    def next_index(self, i: int) -> int:
        """Where one d-pad press goes from index i: the next quick item that's in its slot now."""
        n = self.n_items
        for step in range(1, n + 1):
            j = (i + step) % n
            if self.present is None or not self.order or j >= len(self.order) or self.order[j] in self.present:
                return j
        return (i + 1) % n

    def drive_items(self, now: float, pad, can_press: bool, gap_ms: float = AFTER_CYCLE_MS) -> bool:
        """Item switching as its own action (user 2026-11-26: "He should be able to switch items at the
        same time he performs any other input ... manage items as an independent action without any
        conflicts. His problem is he stops to scroll through his items when he does throwing knives").
        Whoever needs an item sets `want_item`; this presses the d-pad toward it on top of whatever the pad
        is doing that tick - the d-pad is its own input - one press per gap_ms. True while not there
        yet. can_press: a press can go out now (not mid-animation, where one can be lost)."""
        if self.want_item is None or self.n_items <= 0:
            return False
        if self.active:                          # a trip in / out is choosing its own item
            self.want_item = None
            return False
        if now < self.cycle_until:
            if pad.hat == DCENTER:
                pad.hat = DDOWN
            return True
        if now < self.wait_until:
            return True
        if self.cycles % self.n_items == self.want_item % self.n_items:
            self.want_item = None
            return False
        if self.settled(can_press, now) and pad.hat == DCENTER:
            self._cycle(now, pad, gap_ms)
        return True

    def restore_soapstone(self, now: float, pad, idle: bool = True) -> bool:
        """Something left another item selected (the knives): one press toward the soapstone.
        True while still switching (the caller drives nothing else that tick). idle: we're not
        in an animation - a d-pad press mid-animation can be lost and the count goes wrong."""
        if now < self.cycle_until:
            pad.hat = DDOWN
            return True
        if now < self.wait_until:
            return True
        if self.cycles % self.n_items != 0 and self.settled(idle, now):
            self._cycle(now, pad, after_ms=RESTORE_AFTER_MS)
            return True
        if self.cycles % self.n_items != 0:
            return True                          # (waiting for him to settle before the press)
        return False

    def saw_use_anim(self, anim_id: int) -> str | None:
        """A quick item's use animation started: that item is the selected one. Fixes the count
        (returns a log line when it was wrong)."""
        item = USE_ANIMS.get(anim_id)
        if item is not None:
            self.used_item = item
        idx = {"soapstone": 0, "trinket": self.trinket_at, "knives": self.knife_at,
               "dragon": self.dragon_at, "humanity": self.humanity_at}.get(item)
        if idx is None:
            return None
        idx %= self.n_items
        if self.cycles % self.n_items == idx:
            return None
        was, self.cycles = self.cycles % self.n_items, idx
        return f"quick item count was off: that was the {item} (count said {was}, now {idx})"

    def _no_teleport(self, now: float, pad, select_state: str, use_state: str) -> str:
        """"Use" played an animation and we didn't teleport. Which item it was comes from its use
        animation (saw_use_anim), never from a guess once one has been seen: live 2026-11-26, a trinket
        use that didn't take was taken for the soapstone - one press on, "use": a knife thrown; taken
        for the soapstone again - one press on, "use": Dragon Blood, switched off (twice in 15 min; user:
        "Why does he keep turning off dragon blood?")."""
        item, self.used_item = self.used_item, None
        if item == "trinket":
            # the trinket itself, cut short (hit during it) or slow: the same item again, no d-pad
            self._verify(TRINKET, use_state, now)
            return f"the trinket was used but didn't take us: using it again ({self.tries}/{MAX_TRIES})"
        if item is not None:
            # another item, and the count now says which: select the trinket from there
            self.keep_tries = True
            self._go(select_state, now)
            return f"used the {item}, not the trinket: switching ({self.tries}/{MAX_TRIES})"
        # an animation that isn't one of our items' (the sign can't go down in their world): the soapstone
        self.cycles = 0
        self._cycle(now, pad)
        self._verify(TRINKET, use_state, now + CYCLE_MS + AFTER_CYCLE_MS)
        return f"used the soapstone, not the trinket: switching ({self.tries}/{MAX_TRIES})"

    def user_pressed_ddown(self) -> None:
        """The user (or a test hook) cycled quick items: count it, but stop trusting the count."""
        self.cycles = (self.cycles + 1) % self.n_items
        self.known = False

    def _verify(self, want: str, then: str, now: float) -> None:
        """Look at the screen before pressing "use" (falls through to `then` without a hud)."""
        if self.hud is None or self.summoned_now:
            # summoned: the item icon is greyed out (unreadable) and a soapstone press can't
            # place a sign in their world, so don't spend a second looking
            self.verified = True
            self._go(then, now)
            return
        self.want, self.after_verify = want, then
        self.verify_fails = self.verify_cycles = 0
        self.said_unsure, self.verified = False, False
        self.hud.request()
        self._go(VERIFY, now)

    def _verify_step(self, now: float, pad) -> str | None:
        r = self.hud.poll()
        if r is None:
            if not self.hud.busy:              # nothing pending (e.g. after a cycle): look again
                self.hud.request()
            return None
        item, taken = r
        if taken < self.t_state:               # a screenshot from before the last d-pad press
            self.hud.request()
            return None
        if item is not None:
            self.known = True
            self.cycles = {TRINKET: self.trinket_at, KNIVES: self.knife_at or 0}.get(item, 0) % self.n_items
            if item == self.want:
                self.verified = True
                self._go(self.after_verify, now)
                return None
            self.verify_cycles += 1
            if self.verify_cycles > 4:
                self._go(IDLE, now)
                return f"screen keeps showing the {item}, not the {self.want}: giving up"
            self._cycle(now, pad)
            self.t_state = now + CYCLE_MS + AFTER_CYCLE_MS
            return f"screen shows the {item} selected, not the {self.want}: switching"
        self.verify_fails += 1
        if self.verify_fails < VERIFY_TRIES:
            self.hud.request()
            return None
        if not self.strict:                    # elsewhere a wrong press costs nothing much
            self.verified = True
            self._go(self.after_verify, now)
            return None
        # our own dugout and the screen is unreadable: don't risk a sign in here, ever
        self.wait_until = now + VERIFY_RETRY_MS
        self.t_state = self.wait_until
        if not self.said_unsure:
            self.said_unsure = True
            return ("can't see which quick item is selected (is the game on screen?): not "
                    "pressing use in the dugout until I can")
        return None

    @staticmethod
    def _idle(p) -> bool:
        return p.sub in (Sub.NEUTRAL, Sub.RECOVER) and p.animation_type == 0

    # ------------------------------------------------------------------ main
    def update(self, p, at_home: bool, now: float, pad, steer, cam_yaw,
               others_in_arena: int | None = None, others_in_world: int | None = None,
               summoned: bool = False) -> str | None:
        """Call every tick the bot drives. Presses buttons only while active.
        at_home: allowed to run (home, or summoned into an arena world with the same dugout).
        Returns a log line on state changes. state == DONE means: place a sign now (at home)."""
        self.summoned_now = summoned
        if others_in_world is not None:
            if self.world_prev is not None and others_in_world < self.world_prev:
                self.world_drop_t, self.said_drop = now, False
                self.drop_conn = set(self.conn_prev) if self.conn_prev is not None else None
            self.world_prev = others_in_world
        if self.queue_view is not None:
            self.conn_prev = set(self.queue_view[0])
        if not at_home or p is None or not self.ready:
            if self.active:
                self._go(IDLE, now)
            return None
        if self.state in (IDLE, DONE):
            # (The round-end trip out is no longer started here at 1 HP: the round-end ritual -
            # stop, Blessing, bow - runs first and then calls leave_round; user, 2026-11-25.)
            if self.in_dugout(p):
                msg = "reloaded in the dugout: heading back to the arena"
                if self.state == DONE and self.done_at is not None and now - self.done_at < 8000:
                    # "placing a sign" sent us back here: that was the trinket, not the soapstone
                    self.cycles = self.trinket_at % self.n_items
                    msg = "the sign press used the trinket (teleported back): fixing the item count"
                self.tries = 0
                self.dugout_since = now
                self._go(SETTLE, now)
                return msg
            return None

        # finish any button press in progress
        if now < self.cycle_until:
            pad.hat = DDOWN
            return None
        if now < self.press_until:
            pad.buttons |= SQUARE
            return None
        if now < self.wait_until:
            return None

        if self.state == VERIFY:
            self.strict = not summoned and self.in_dugout(p)
            return self._verify_step(now, pad)

        if self.state == SETTLE:
            if p.hp > 0 and now - self.t_state > SETTLE_MS and self._idle(p):
                self.seen_two, self.said_wait, self.clear_since = False, False, None
                self.ahead = max(0, (others_in_world or 0) - (others_in_arena or 0))
                self.ahead_ids = dict(self.queue_view[1]) if self.queue_view is not None else None
                if self.ahead_ids is not None:
                    self.ahead = len(self.ahead_ids)
                self.said_ahead = False
                self._go(WAIT_TURN, now)
                if self.ahead:
                    who = ", ".join(self.ahead_ids.values()) if self.ahead_ids else f"{self.ahead} player(s)"
                    return f"in the queue: {who} already waiting outside the arena, they go before me"
            return None

        if self.state == WAIT_TURN:
            n = others_in_arena or 0
            notes = []
            if self.ahead_ids is not None and self.queue_view is not None:
                # the list of people we're waiting on, by name: off it when they go in, or leave
                conn, _waiting, inside_ids = self.queue_view
                for sid in list(self.ahead_ids):
                    if sid in inside_ids:
                        notes.append(f"{self.ahead_ids.pop(sid)} went in")
                    elif conn and sid not in conn:
                        notes.append(f"{self.ahead_ids.pop(sid)} left the game: not waiting on them any more")
                self.ahead = len(self.ahead_ids)
                if notes:
                    self.said_ahead = False
                    left = ", ".join(self.ahead_ids.values()) or "nobody"
                    return "; ".join(notes) + f" (still before me: {left})"
            if n >= 2:
                # two in the arena already: never go in (user, 2026-11-25)
                went_in = (self.ahead_ids is None and self.ahead > 0 and self.clear_since is not None
                           and now - self.clear_since >= 1000)
                self.seen_two = True
                self.clear_since = None
                self.said_ahead = False
                if went_in:
                    self.ahead -= 1
                    self.said_wait = True
                    return f"someone ahead of me went in ({self.ahead} still ahead): waiting my turn"
                if not self.said_wait:
                    self.said_wait = True
                    return "two in the arena: waiting my turn"
                return None
            # one or nobody: make sure it holds (not a blip in the count)...
            self.clear_since = self.clear_since if self.clear_since is not None else now
            if now - self.clear_since < TURN_CLEAR_MS:
                return None
            # ...and in a fight club (3+ people in the world) give it 10 s in the dugout first.
            # One-on-one there's nobody to queue for: straight back in.
            since = self.dugout_since if self.dugout_since is not None else self.t_state
            if (others_in_world or 0) >= 2 and now - since < DUGOUT_MIN_MS:
                return None
            really_left = (self.queue_view is not None and self.drop_conn is not None
                           and bool(self.drop_conn - set(self.queue_view[0])))
            if now - self.world_drop_t < WORLD_DROP_HOLD_MS and not really_left:
                # (someone who was connected then isn't now = they really left: no need to hold)
                if not self.said_drop:
                    self.said_drop = True
                    return ("a player dropped out of the world list: not trusting the arena count for "
                            f"{WORLD_DROP_HOLD_MS / 1000:.0f} s, staying put")
                return None
            if self.ahead > 0 and now - self.clear_since < AHEAD_WAIT_MS:
                if not self.said_ahead:
                    self.said_ahead = True
                    who = ", ".join(self.ahead_ids.values()) if self.ahead_ids else f"{self.ahead} player(s)"
                    return f"a place is free but {who} waiting before me: letting them go first"
                return None
            why = ("one of them left: my turn" if self.seen_two else
                   "arena's empty: going in" if n == 0 else "one in the arena: my turn")
            self.tries = 0                       # a fresh trip: the trip in's retries don't count
            self._go(SELECT_TRINKET, now)
            return why

        # ---- arena -> dugout at 1 HP
        if self.state == OUT_SETTLE:
            if self.in_dugout(p):
                self.dugout_since = now
                self._go(SETTLE, now)
                return None
            if now - self.t_state > OUT_SETTLE_MS and self._idle(p):
                self._go(OUT_SELECT, now)
            return None
        if self.state == OUT_SELECT:
            if self.cycles != self.trinket_at % self.n_items:
                if not self.settled(self._idle(p), now):
                    return None                    # (no d-pad press mid-animation: it's lost)
                self._cycle(now, pad)
                return None
            if not self.keep_tries:
                self.tries = 0
            self.keep_tries = False
            self._verify(TRINKET, OUT_USE, now)
            return None
        if self.state == OUT_USE:
            if self.in_dugout(p):                  # (the last press got us there after all)
                self.cycles = self.trinket_at % self.n_items
                self.dugout_since = now
                self._go(SETTLE, now)
                return "in the dugout"
            if not self._idle(p):
                return None
            self.press_until = now + PRESS_MS
            self.anim_seen = False
            self.used_item = None
            pad.buttons |= SQUARE
            self._go(OUT_LEAVING, now)
            return None
        if self.state == OUT_LEAVING:
            if p.animation_type != 0:
                self.anim_seen = True
            if not self.anim_seen and not self.in_dugout(p) and now - self.t_state > NO_ANIM_RETRY_MS:
                self.tries += 1
                if self.tries >= MAX_TRIES + 2:
                    self._go(IDLE, now)
                    return "use item keeps not registering: giving up on the dugout"
                self._go(OUT_USE, now)
                return f"use item didn't register: pressing again ({self.tries})"
            if self.in_dugout(p):
                self.cycles = self.trinket_at % self.n_items     # it worked: the trinket is selected
                self.known = True
                self.dugout_since = now
                self._go(SETTLE, now)
                return "in the dugout"
            if now - self.t_state > LEAVE_MS or (self.anim_seen and now - self.t_state > WRONG_ITEM_MS):
                self.tries += 1
                if self.tries >= MAX_TRIES:
                    self._go(IDLE, now)
                    return f"trinket didn't take us to the dugout after {MAX_TRIES} tries: giving up"
                if self.anim_seen:
                    return self._no_teleport(now, pad, OUT_SELECT, OUT_USE)
                self._verify(TRINKET, OUT_USE, now)
                return f"use item didn't register: retrying ({self.tries}/{MAX_TRIES})"
            return None

        if self.state == SELECT_TRINKET:
            if self.cycles != self.trinket_at % self.n_items:
                if not self.settled(self._idle(p), now):
                    return None                    # (a d-pad press mid-animation is lost: live 2026-11-28 he
                                                   # cycled during Humanity's use animation, the count said
                                                   # "trinket" and every "use" healed again)
                self._cycle(now, pad)
                return None
            self._verify(TRINKET, USE, now)
            return "Traversal Trinket selected (checking the screen)" if self.hud else "Traversal Trinket selected"

        if self.state == USE:
            if not self._idle(p):
                return None
            self.press_until = now + PRESS_MS
            self.anim_seen = False
            self.used_item = None
            pad.buttons |= SQUARE
            self._go(LEAVING, now)
            return "using the Traversal Trinket"

        if self.state == LEAVING:
            if p.animation_type != 0:
                self.anim_seen = True
            if not self.anim_seen and self.in_dugout(p) and now - self.t_state > NO_ANIM_RETRY_MS:
                self.tries += 1
                if self.tries >= MAX_TRIES + 2:
                    self._go(IDLE, now)
                    return f"use item keeps not registering: giving up"
                self._go(USE, now)
                return f"use item didn't register: retrying ({self.tries}/{MAX_TRIES})"
            if not self.in_dugout(p):
                self.cycles = self.trinket_at % self.n_items       # it teleported: the trinket is selected
                self.known = True
                self.landed, self.landed_at = (p.loc_x, p.loc_y), now
                if summoned:
                    # in a fight club: bow right where we land, no walk to the centre (user,
                    # 2026-11-25: "when entering the arena, gesture in the corner"). The soapstone
                    # switch waits too: it's only needed at home, where restore_soapstone does it.
                    self._go(DONE, now)
                    return "back in the arena: my turn (bowing where I landed)"
                self._go(WALK, now)
                return "out of the dugout: walking to the arena centre"
            if now - self.t_state > LEAVE_MS or (self.anim_seen and now - self.t_state > WRONG_ITEM_MS):
                self.tries += 1
                if self.tries >= MAX_TRIES:
                    self._go(IDLE, now)
                    return f"trinket didn't get us out after {MAX_TRIES} tries: giving up"
                if self.anim_seen:
                    return self._no_teleport(now, pad, SELECT_TRINKET, USE)
                self._verify(TRINKET, USE, now)
                return f"use item didn't register: retrying ({self.tries}/{MAX_TRIES})"
            return None

        if self.state == WALK:
            c = self.arena["center"]
            dx, dy = c["x"] - p.loc_x, c["y"] - p.loc_y
            if math.hypot(dx, dy) < ARRIVE_RADIUS:
                self._go(SELECT_SOAP, now)
                return "at the arena centre"
            if now - self.t_state > WALK_TIMEOUT_MS:
                self._go(SELECT_SOAP, now)
                return "couldn't reach the arena centre in time: signing here"
            if cam_yaw is not None:
                pad.lx, pad.ly = steer.stick_for_heading(heading(dx, dy), cam_yaw)
            return None

        if self.state == SELECT_SOAP:
            if self.cycles != 0:
                self._cycle(now, pad)
                return None
            if self.hud is not None and not self.verified:
                self._verify(SOAPSTONE, SELECT_SOAP, now)   # look first: a trinket press would undo the walk
                return None
            self.verified = False
            self._go(DONE, now)
            self.done_at = now
            return "back in the arena: my turn" if summoned else "soapstone selected: placing a sign"
        return None
