"""Killed before he could heal? (user 2026-11-28: "Make a way to record whether or not bot king gets
killed before he has a chance to heal after round end" / "player_f289ef is just killing him over and over
without giving him a chance to heal").

Every round end in the arena (roundend.RoundEnd.watch firing) opens a window. It closes on the first of:

  healed  - our HP went up (the Divine Blessing, or any heal) by more than HEAL_HP
  killed  - our HP hit 0
  gone    - we vanished (p None: loading screen, sent home) for GONE_MS; last HP is in the row
  timeout - none of those in TIMEOUT_MS (e.g. lost in a fight club and never got to drink)

One row per window to records/postround.jsonl:

  {"time", "round": "won"|"lost", "outcome", "secs", "hp_at_end", "hp_min", "hits", "killer",
   "phase": the ritual step when it closed (stop/walk/heal/bow/...), "aborted": the ritual was cut
   short (they swung / hit us), "heal_started": the menu was opened, "exp"/"arm": A/B test if any}

`python tools/postround_report.py` tallies it, per killer.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "records" / "postround.jsonl"
HEAL_HP = 20            # a rise bigger than this is a heal (no HP regen otherwise)
HIT_HP = 5              # a drop bigger than this is a hit
TIMEOUT_MS = 60_000
GONE_MS = 3000


class PostRoundWatch:
    def __init__(self, path: Path | None = PATH):
        self.path = path
        self.open = False
        self.last_row: dict | None = None

    def start(self, now: float, round_result: str, hp: int, killer: str | None,
              exp: str | None = None, arm: str | None = None) -> str | None:
        """A round just ended. A window still open (round ended again before a heal) is closed first."""
        line = self._close(now, "timeout", None) if self.open else None
        self.open, self.t0, self.round = True, now, round_result
        self.hp0 = self.hp_last = self.hp_min = hp
        self.hits, self.killer, self.exp, self.arm = 0, killer, exp, arm
        self.aborted = self.heal_started = False
        self.phase, self.gone_since = None, None
        return line

    def note(self, phase: str | None = None, aborted: bool = False, heal_started: bool = False,
             killer: str | None = None) -> None:
        if not self.open:
            return
        if phase:
            self.phase = phase
        self.aborted |= aborted
        self.heal_started |= heal_started
        if killer:
            self.killer = killer

    def tick(self, now: float, hp: int | None) -> str | None:
        """Every tick (hp None = no player read). A log line when the window closes."""
        if not self.open:
            return None
        if hp is None:
            self.gone_since = self.gone_since if self.gone_since is not None else now
            if now - self.gone_since >= GONE_MS:
                return self._close(now, "gone", None)
            return None
        self.gone_since = None
        if hp <= 0:
            return self._close(now, "killed", 0)
        if hp > self.hp_min + HEAL_HP:
            return self._close(now, "healed", hp)
        if hp < self.hp_last - HIT_HP:
            self.hits += 1
        self.hp_last, self.hp_min = hp, min(self.hp_min, hp)
        if now - self.t0 > TIMEOUT_MS:
            return self._close(now, "timeout", hp)
        return None

    def _close(self, now: float, outcome: str, hp: int | None) -> str:
        self.open = False
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "round": self.round, "outcome": outcome,
               "secs": round((now - self.t0) / 1000, 1), "hp_at_end": self.hp0, "hp_min": self.hp_min,
               "hp_last": hp if hp is not None else self.hp_last, "hits": self.hits,
               "killer": self.killer, "phase": self.phase, "aborted": self.aborted,
               "heal_started": self.heal_started}
        if self.exp:
            row["exp"], row["arm"] = self.exp, self.arm
        self.last_row = row
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        who = f" by {self.killer}" if outcome == "killed" and self.killer else ""
        return (f"after the round ({self.round}): {outcome.upper()}{who} {row['secs']} s after it ended"
                f" (HP {self.hp0} at round end, {self.hits} hits, ritual step {self.phase or '-'}"
                f"{', cut short' if self.aborted else ''}) (records/postround.jsonl)")
