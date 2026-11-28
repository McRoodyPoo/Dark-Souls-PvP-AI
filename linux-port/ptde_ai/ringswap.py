"""Ring swap (user 2026-11-27): Cat Covenant Ring at home, Hornet Ring in a session (ring slot 2).

Menu sequences are the user's own:
  Cat (home):        Start, R1, A, Up, Left, A, Down, A, Start
  Hornet (summoned): Start, R1, A, Up, Left, A, Up,   A, Start
(Start opens on the Items tab, R1 = Equipment, A enters with the cursor on Right Hand 1,
Up+Left wraps to ring slot 2, A opens the ring list on the equipped ring; Cat sits right
under Hornet in that list.)

The equipped rings are read from memory ([[CHAR_DATA2_BASE]+8]+0x280 / +0x284), so the swap
runs only while slot 2 is wrong and is checked afterwards. No screenshots (RULES.md): whether
the menu really opened is told by the left-hand weapon - if Start got lost, the d-pad Left
switches it in the world. Then the routine stops before Down (which would cycle the quick
item and throw off the bot's count), switches the shield back and tries again later.
"""
from __future__ import annotations

from ptde_ai import gamepad as gp

CAT, HORNET = 103, 117
NAMES = {CAT: "Cat Covenant Ring", HORNET: "Hornet Ring"}

HOLD_MS = 50            # faster (user 2026-11-28: "his ring swaps should be faster")
GAP_MS = 100           # menus drop presses that come too fast (2026-11-27: 1 of 4 d-pad taps at 280 ms;
                       # 2026-11-28 at 50: 6 of 13 Cat swaps failed and left the menu open - user: "Yes, 100 ms")
OPEN_MS = 200           # after a press that opens a menu / list
CHECK_MS = 100          # after the closing Start, before reading the ring
RETRY_MS = 20000
MAX_TRIES = 3

_B, _H, _C = "b", "h", "c"      # button, d-pad, check the left weapon didn't change


def _seq(last_dir: int) -> list[tuple[str, int, int]]:
    """(kind, value, wait after release ms)"""
    return [(_B, gp.START, OPEN_MS), (_B, gp.R1, GAP_MS), (_B, gp.CROSS, OPEN_MS),
            (_H, gp.DUP, GAP_MS), (_H, gp.DLEFT, GAP_MS), (_B, gp.CROSS, OPEN_MS),
            (_C, 0, 0), (_H, last_dir, GAP_MS), (_B, gp.CROSS, OPEN_MS), (_B, gp.START, CHECK_MS)]


SEQ = {CAT: _seq(gp.DDOWN), HORNET: _seq(gp.DUP)}
UNDO = [(_H, gp.DLEFT, 1500)]   # menu never opened: the shield got switched - switch it back
STALL_MS = 150          # a gap this long between ticks mid-sequence: the bot loop stalled (live 2026-11-28 in
                        # Darkroot, 0.5-3 s stalls stretched 50 ms taps into held presses - the menu auto-repeats
                        # held d-pad, so the cursor ran off and he equipped the wrong things)
BACK_OUT = [(_B, gp.CIRCLE, OPEN_MS)] * 3 + [(_H, gp.DCENTER, 1000)]   # B out of ring list, equipment, menu; then settle


class RingSwap:
    def __init__(self):
        self.want: int | None = None
        self.steps: list = []
        self.phase_until = 0.0
        self.pressing = False
        self.undoing = False
        self.l_weapon0: int | None = None
        self.tries = {CAT: 0, HORNET: 0}
        self.retry_at = 0.0
        self.last_ms: float | None = None
        self.stalled = False

    @property
    def active(self) -> bool:
        return self.want is not None

    def needed(self, home: bool, ring2: int | None, now_ms: float) -> int | None:
        """The ring to put on now, or None (already on, or given up / waiting to retry)."""
        if ring2 is None or ring2 < 0:
            return None
        want = CAT if home else HORNET
        if ring2 == want:
            self.tries[want] = 0
            return None
        if self.tries[want] >= MAX_TRIES or now_ms < self.retry_at:
            return None
        return want

    def start(self, want: int, now_ms: float, why: str, l_weapon: int | None) -> str:
        self.want = want
        self.steps = list(SEQ[want])
        self.phase_until = now_ms
        self.pressing = self.undoing = self.stalled = False
        self.last_ms = None
        self.l_weapon0 = l_weapon
        self.tries[want] += 1
        return f"ring swap: putting on the {NAMES[want]} ({why}, try {self.tries[want]})"

    def _hold(self, pad) -> None:
        kind, val, _ = self.steps[0]
        if kind == _B:
            pad.buttons = val
        else:
            pad.hat = val

    def update(self, now_ms: float, pad, ring2: int | None, l_weapon: int | None) -> str | None:
        """Drive the pad (caller resets and sends). Returns a log line when something happens."""
        if self.want is None:
            return None
        gap = 0.0 if self.last_ms is None else now_ms - self.last_ms
        self.last_ms = now_ms
        if gap > STALL_MS and not self.stalled and not self.undoing:
            self.stalled, self.pressing = True, False
            self.steps, self.phase_until = list(BACK_OUT), now_ms
            return f"ring swap: the loop stalled {gap / 1000:.1f} s mid-menu - backing out (B x3), retrying later"
        if now_ms < self.phase_until:
            if self.pressing:
                self._hold(pad)
            return None
        if self.pressing:                      # release, then wait
            _, _, wait = self.steps.pop(0)
            self.pressing = False
            self.phase_until = now_ms + wait
            return None
        if self.steps and self.steps[0][0] == _C:
            self.steps.pop(0)
            if self.l_weapon0 is not None and l_weapon is not None and l_weapon != self.l_weapon0:
                self.steps, self.undoing = list(UNDO), True
                return (f"ring swap: the menu didn't open (left weapon {self.l_weapon0} -> {l_weapon}):"
                        " switching it back")
            return None
        if self.steps:
            self.pressing = True
            self.phase_until = now_ms + HOLD_MS
            self._hold(pad)
            return None
        want, self.want = self.want, None
        if not self.undoing and not self.stalled and ring2 == want:
            self.tries[want] = 0
            return f"ring swap: {NAMES[want]} on"
        self.retry_at = now_ms + RETRY_MS
        left = MAX_TRIES - self.tries[want]
        what = ("backed out after a stall" if self.stalled else "menu didn't open") if (self.undoing or self.stalled) else f"ring 2 is {ring2}, not the {NAMES[want]}"
        return (f"ring swap: {what}"
                + (f" - trying again in {RETRY_MS // 1000} s" if left > 0 else " - giving up for this visit"))

    def reset_tries(self) -> None:
        """New world: fresh tries."""
        self.tries = {CAT: 0, HORNET: 0}
        self.retry_at = 0.0
