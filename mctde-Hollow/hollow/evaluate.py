"""Judging by round results: how sure a win rate is, and comparing arms round by round.

Everything is judged by rounds won (docs/DESIGN.md): a new version, a build, a setting. A win rate
from few rounds says little, so every number here comes with its interval. Roughly, to know a win
rate within 10 points takes about 100 rounds, within 5 points about 400.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

Z95 = 1.96


def wilson(wins: int, rounds: int, z: float = Z95) -> tuple[float, float]:
    """95% interval for the true win rate after `wins` of `rounds`."""
    if rounds <= 0:
        return 0.0, 1.0
    p = wins / rounds
    denom = 1 + z * z / rounds
    centre = (p + z * z / (2 * rounds)) / denom
    half = z * math.sqrt(p * (1 - p) / rounds + z * z / (4 * rounds * rounds)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rounds_needed(margin: float, z: float = Z95) -> int:
    """Rounds to know a win rate within +-margin (worst case, a 50% win rate)."""
    return math.ceil((z / (2 * margin)) ** 2)


def better(wins_a: int, rounds_a: int, wins_b: int, rounds_b: int) -> str | None:
    """"a" or "b" if one arm's interval lies wholly above the other's, else None (keep playing)."""
    lo_a, hi_a = wilson(wins_a, rounds_a)
    lo_b, hi_b = wilson(wins_b, rounds_b)
    return "a" if lo_a > hi_b else "b" if lo_b > hi_a else None


class Results:
    """Round results on disk, one JSON line each: who, against whom, with which build / arm, the
    latency bucket, and whether it was won. Timeouts and double KOs count as rounds not won."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.rows: list[dict] = []
        if self.path.exists():
            self.rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def add(self, who: str, opponent: str, won: bool | None, **tags) -> None:
        row = {"who": who, "opponent": opponent, "won": won, **tags}
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def table(self, by: str = "who", **where) -> dict:
        """{value of `by`: (wins, rounds, low, high)} over the rows matching `where`."""
        tally = defaultdict(lambda: [0, 0])
        for r in self.rows:
            if all(r.get(k) == v for k, v in where.items()):
                tally[r.get(by)][1] += 1
                tally[r.get(by)][0] += 1 if r["won"] else 0
        return {k: (w, n, *wilson(w, n)) for k, (w, n) in tally.items()}
