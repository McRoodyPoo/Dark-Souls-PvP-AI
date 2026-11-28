"""Round end in the arena (user, 2026-11-25):

  "If someone's HP hits 1 (excluding anybody in the dugout), stop fighting, use a divine
  blessing, then bow towards the opponent. Do not do this in the dugout."

and after the match:

  1v1 (two people in the world counting the bot): stay in the arena.
  3 or 4 people (fight club): retreat to the dugout (escape.DugoutEscape.leave_round).

RoundEnd decides when a round ends and what step comes next; run_bot drives the buttons with
the existing Healer (Divine Blessing through the menu) and Greeter (face them, then bow).
Someone swinging at the bot (or hitting it) cuts the ritual short: the fight's still on.
"""
from __future__ import annotations

IDLE, STOP, WALK, HEAL, BOW, DONE = "idle", "stop", "walk", "heal", "bow", "done"
# Won the round: first to the far corner of the arena - the one furthest from where the trinket lands
# people - then the Blessing and the bow (user 2026-11-26: "He should always go to the far corner of
# the arena (the one furthest from the teleport point) when he wins a round and before bowing").
CORNER_INSET_M = 1.2         # stand this far in from the corner itself
CORNER_ARRIVE_M = 0.8
CORNER_MAX_MS = 9000         # not there by now: carry on from where he is


def far_corner(polygon, origin):
    """The spot just inside the polygon vertex furthest from origin (x, y)."""
    import math
    cx = sum(x for x, _ in polygon) / len(polygon)
    cy = sum(y for _, y in polygon) / len(polygon)
    vx, vy = max(polygon, key=lambda v: math.hypot(v[0] - origin[0], v[1] - origin[1]))
    d = math.hypot(cx - vx, cy - vy) or 1.0
    return vx + (cx - vx) / d * CORNER_INSET_M, vy + (cy - vy) / d * CORNER_INSET_M
STOP_SETTLE_MS = 200         # idle this long before opening the menu (faster, user 2026-11-25)
STOP_MAX_MS = 6000           # never idle for a menu: skip the Blessing, just bow
HEAL_MAX_MS = 9000           # the Blessing (menu, drink, back out) can't take longer
BOW_NO_TARGET_MS = 3000      # nobody to bow to this long: skip the bow
# The swing that ended the round is still playing when the ritual starts: live 2026-11-25 every
# ritual in a 3-player fight club was 'cut short (stop): they're swinging at us' the same tick,
# so the bot never went to the dugout (user: "He's not going to the dugout in between rounds").
SWING_GRACE_MS = 1500        # ignore their swing this long after the round ends


class RoundEnd:
    def __init__(self):
        self.state = IDLE
        self.t = 0.0
        self.idle_since: float | None = None
        self.prev: dict = {}
        self.who = ""
        self.no_target_since: float | None = None
        self.started = -1e9

    @property
    def lost(self) -> bool:
        """This round ended with US at 1 HP (in a fight club the loser leaves; user 2026-11-25)."""
        return self.who == "we're"

    def in_grace(self, now: float) -> bool:
        return now - self.started < SWING_GRACE_MS

    @property
    def active(self) -> bool:
        return self.state in (STOP, WALK, HEAL, BOW)

    def watch(self, now: float, my_hp: int, me_in_arena: bool, people: dict) -> str | None:
        """Call every tick. people: {key: (hp, inside the arena walls)} for the other fighters
        (anyone in the dugout is outside the walls, so never counts). Starts the ritual when
        someone's HP drops to 1 (from above 1) while we're in the arena (not the dugout)."""
        hit = None
        if 0 < my_hp <= 1 and self.prev.get("me", 0) > 1:
            hit = "we're"
        for k, (hp, inside) in people.items():
            before = self.prev.get(k)
            if inside and 0 < hp <= 1 and before is not None and before > 1:
                hit = hit or "they're"
        self.prev = {"me": my_hp, **{k: hp for k, (hp, _) in people.items()}}
        if hit and me_in_arena and not self.active:
            self.state, self.t, self.idle_since, self.who = STOP, now, None, hit
            self.started = now
            return f"{hit} at 1 HP: round over - stop, Divine Blessing, then bow"
        return None

    def abort(self, now: float, why: str) -> str | None:
        if not self.active:
            return None
        was = self.state
        self.state = IDLE
        return f"round-end ritual cut short ({was}): {why}"

    def stop_step(self, now: float, idle: bool) -> bool:
        """STOP: True when it's time to open the menu (or give up on the Blessing)."""
        if idle:
            self.idle_since = self.idle_since if self.idle_since is not None else now
        else:
            self.idle_since = None
        settled = self.idle_since is not None and now - self.idle_since >= STOP_SETTLE_MS
        return settled or now - self.t > STOP_MAX_MS

    def go(self, state: str, now: float) -> None:
        self.state, self.t = state, now
        self.no_target_since = None

    def bow_target_lost(self, now: float, have_target: bool) -> bool:
        if have_target:
            self.no_target_since = None
            return False
        self.no_target_since = self.no_target_since if self.no_target_since is not None else now
        return now - self.no_target_since > BOW_NO_TARGET_MS
