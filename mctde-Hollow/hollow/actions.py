"""The action set: every input a player has, as a fixed list of discrete choices.

The bots are told their options (user 2026-11-30: "Why not just tell the bot about its options?").
The list is the game's own inputs, not a hand-picked menu of tactics: movement in eight directions
relative to the opponent, sprinting, rolls in four directions and the backstep, both right-hand
attacks, guard, the left-hand special (parry), kick and jumping attack, the two-hand toggle, both
d-pad weapon swaps, the item, and lock-on. Movement is here because it is not in the game's state
machine at all (docs/DESIGN.md).

Nothing is hidden because "it isn't available yet": pressing during an animation buffers the input,
and buffering is itself an option (a stored R1 during a roll is the rolling attack). The only mask is
stamina, from the state machine's own conditions (a roll or backstep needs stamina above 10, anything
else that costs stamina needs some). When each window opens is given to the bot as an observation.

Equipment changes through the menu (move swaps, mid-fight armour) are deliberately not in the set
yet: builds change between rounds first (docs/DESIGN.md, "Builds").

PadDriver turns one action per game frame into pad states: taps are held long enough to register
(2 game frames) and released before the same button can be pressed again.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# pad bits and axis range (the same values as hollow/game/gamepad.py, which needs evdev to import)
SQUARE, TRIANGLE, CROSS, CIRCLE = 0x1, 0x2, 0x4, 0x8
L1, R1, L2, R2 = 0x10, 0x20, 0x40, 0x80
L3, R3 = 0x100, 0x200
DUP, DRIGHT, DDOWN, DLEFT, DCENTER = 0, 1, 2, 3, -1
MIDDLE = 16384

DIRS = {"toward": 0.0, "toward_right": 45.0, "right": 90.0, "away_right": 135.0, "away": 180.0,
        "away_left": -135.0, "left": -90.0, "toward_left": -45.0}
ROLL_STAMINA_MIN = 10.0            # c0000.esd: every roll / backstep transition checks stamina > 10


@dataclass(frozen=True)
class Action:
    name: str
    move: float | None = None      # degrees clockwise from "toward the opponent"; None = stick centred
    hold: int = 0                  # buttons held for as long as the action is chosen (guard, sprint)
    tap: int = 0                   # buttons pressed once
    hat: int = DCENTER             # d-pad tap
    needs_stamina: float = -1.0    # the action is masked at or below this much stamina (-1: never)


def _build() -> tuple:
    acts = [Action("stand")]
    acts += [Action(f"move_{d}", move=a) for d, a in DIRS.items()]
    acts += [Action(f"sprint_{d}", move=DIRS[d], hold=CIRCLE, needs_stamina=0.0) for d in ("toward", "right", "away", "left")]
    acts += [Action(f"roll_{d}", move=DIRS[d], tap=CIRCLE, needs_stamina=ROLL_STAMINA_MIN) for d in ("toward", "right", "away", "left")]
    acts += [Action("backstep", tap=CIRCLE, needs_stamina=ROLL_STAMINA_MIN),
             Action("r1", tap=R1, needs_stamina=0.0), Action("r2", tap=R2, needs_stamina=0.0),
             Action("kick", move=0.0, tap=R1, needs_stamina=0.0),            # forward + R1 on the same frame
             Action("jump_attack", move=0.0, tap=R2, needs_stamina=0.0),     # forward + R2 on the same frame
             Action("guard", hold=L1)]
    acts += [Action(f"guard_{d}", move=DIRS[d], hold=L1) for d in ("toward", "right", "away", "left")]
    acts += [Action("left_special", tap=L2, needs_stamina=0.0),              # parry, or the left weapon's L2
             Action("two_hand", tap=TRIANGLE), Action("swap_left", hat=DLEFT), Action("swap_right", hat=DRIGHT),
             Action("item", tap=SQUARE), Action("lock", tap=R3)]
    return tuple(acts)


ACTIONS = _build()
N = len(ACTIONS)
INDEX = {a.name: i for i, a in enumerate(ACTIONS)}


def mask(stamina: float | None) -> list[bool]:
    """Which actions can do anything right now. Unknown stamina: everything."""
    if stamina is None:
        return [True] * N
    return [a.needs_stamina < 0 or stamina > a.needs_stamina for a in ACTIONS]


def stick(move_deg: float | None, bearing_to_opponent: float, cam_yaw: float = 0.0, offset: float = 0.0,
          sign: float = 1.0) -> tuple[int, int]:
    """Pad (lx, ly) for a move direction. bearing_to_opponent and cam_yaw are world headings in
    radians (atan2(dx, dy)); offset / sign are the steering calibration (hollow/game/steer.py)."""
    if move_deg is None:
        return MIDDLE, MIDDLE
    world = bearing_to_opponent + math.radians(move_deg)
    rel = sign * ((world - cam_yaw - offset + math.pi) % (2 * math.pi) - math.pi)
    return int(MIDDLE + math.sin(rel) * (MIDDLE - 1)), int(MIDDLE - math.cos(rel) * (MIDDLE - 1))


@dataclass
class PadState:
    lx: int = MIDDLE
    ly: int = MIDDLE
    buttons: int = 0
    hat: int = DCENTER


class PadDriver:
    """One action per game frame in, one pad state out.

    A tap is held TAP_FRAMES frames (King's notes: a press needs >= 2 game frames to register), then
    released for at least one frame before that button goes down again, so repeating an action
    re-presses instead of holding. Held buttons (guard, sprint) follow the action directly.
    """
    TAP_FRAMES = 2

    def __init__(self):
        self._down: dict = {}       # tap button or ("hat", n) -> frames left held
        self._rest: set = set()     # released on this frame: can't go down again until the next one

    def step(self, action: Action, bearing_to_opponent: float = 0.0, cam_yaw: float = 0.0, offset: float = 0.0,
             sign: float = 1.0) -> PadState:
        self._rest = set()
        for key in list(self._down):
            self._down[key] -= 1
            if self._down[key] <= 0:
                del self._down[key]
                self._rest.add(key)
        wanted = [b for b in (SQUARE, TRIANGLE, CROSS, CIRCLE, L1, R1, L2, R2, L3, R3) if action.tap & b]
        if action.hat != DCENTER:
            wanted.append(("hat", action.hat))
        for key in wanted:
            if key not in self._down and key not in self._rest:
                self._down[key] = self.TAP_FRAMES
        lx, ly = stick(action.move, bearing_to_opponent, cam_yaw, offset, sign)
        buttons = action.hold
        hat = DCENTER
        for key in self._down:
            if isinstance(key, tuple):
                hat = key[1]
            else:
                buttons |= key
        return PadState(lx, ly, buttons, hat)
