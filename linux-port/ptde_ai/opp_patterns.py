"""Openers copied from opponents (user 2026-11-26: "is he unable to pickup strategies from his opponents?").

tools/mine_opponent_patterns.py cuts the recordings into the opponent's actions and finds which runs of
them were followed by their backstab on the bot (models/opp_patterns.json). Of the ones he can play with
his own moves, two stood out against a 1.0% average after any 3-action run:

  still > roll_in > still     (mid range)  15.0% backstab   - pause, roll straight in, pause, take the back
  still > roll_side > still   (near)       11.5% backstab   - pause, roll past their side, pause, take the back

Each opener is a timed script: OPENERS[name] = list of (phase, min_ms, max_ms); the brain plays it
(Brain._opener) and then races for the back (the after-a-kick race). The outcome learner picks
openers against footsies / the race in neutral and scores them like any other choice, so ones that
don't work against an opponent stop being picked against that opponent.
"""
from __future__ import annotations

import json
from pathlib import Path

PATTERNS_PATH = Path(__file__).resolve().parent.parent / "models" / "opp_patterns.json"

# phase: "still" (locked on, stick neutral), "roll_in" (roll at them), "roll_side" (roll past their side)
OPENERS: dict[str, list[tuple[str, int, int]]] = {
    "opener_roll_in": [("still", 250, 550), ("roll_in", 0, 0), ("still", 150, 350)],
    "opener_roll_side": [("still", 250, 550), ("roll_side", 0, 0), ("still", 150, 350)],
}
# the mined pattern each opener copies, and the distance band it worked from
SOURCE = {"opener_roll_in": ("mid", "still>roll_in>still"),
          "opener_roll_side": ("near", "still>roll_side>still")}
BANDS = {"near": (0.0, 2.0), "mid": (2.0, 4.5)}
OPENER_MAX_MS = 2500
BASE_PRIOR = 0.05            # learner prior for an opener with no data (footsie is 0.10)


def band_ok(name: str, dist: float) -> bool:
    lo, hi = BANDS[SOURCE[name][0]]
    return lo <= dist <= hi + 0.5


def priors(path: Path = PATTERNS_PATH) -> dict[str, float]:
    """Learner priors from the mined rates, kept under footsies' 0.10: they worked for opponents,
    not yet for him, so he tries them by exploration and they take over only once they score."""
    try:
        data = json.loads(Path(path).read_text())["global"]
    except (OSError, ValueError, KeyError):
        data = {}
    out = {}
    for name, (band, seq) in SOURCE.items():
        n, bs, _ = data.get(f"{band}:{seq}", (0, 0, 0))
        rate = bs / n if n else 0.0
        out[name] = round(min(0.095, BASE_PRIOR + 0.25 * rate), 3)
    return out
