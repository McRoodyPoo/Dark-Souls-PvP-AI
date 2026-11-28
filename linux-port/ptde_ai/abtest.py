"""Round-by-round A/B tests of knob values (user 2026-11-27: "Yes, build it").

Before this, a change was judged on a few minutes of fights against one opponent who adapts, by
feel - on 2026-11-27 ten behaviour changes went in that way and the record that day was 6-136.
Across 940 recorded fights the backstab rate never moved off ~1 per minute; nobody could tell.

ab_test.txt names one experiment and two or more arms, each a few `KNOB = value` lines (any knob
or switch from rules.txt):

    name = hold_block
    [A]
    BAIT_HOLD_BLOCK = True
    [B]
    BAIT_HOLD_BLOCK = False

The bot plays one arm per round, always the arm this opponent has seen least in this experiment
(so the arms stay balanced per opponent and alternate), switches when the round ends, and writes
every round to records/ab.jsonl: experiment, arm, opponent, result, both HP at the end, length.
`python tools/ab_report.py` says which arm is ahead and whether there are enough rounds to believe it.

Knobs an arm doesn't mention keep their rules.txt / code value. Edit ab_test.txt while the bot runs:
it's re-read within a second, applied from the next round. Empty file, or no file: no experiment,
every knob back where rules.txt has it. Knobs that only apply at startup can't be tested.
"""
from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path

from .rulefile import MODULES, SWITCHES, _coerce, _literal

ROOT = Path(__file__).resolve().parent.parent
AB_PATH = ROOT / "ab_test.txt"
AB_LOG = ROOT / "records" / "ab.jsonl"
ARM = re.compile(r"^\[(\w+)\]\s*$")
LINE = re.compile(r"^([A-Za-z_]\w*)\s*=\s*(.+)$")


def parse(text: str) -> tuple[str | None, dict[str, dict[str, str]], list[str]]:
    """(experiment name, {arm: {knob: source text}}, errors)."""
    name, arms, errs, arm = None, {}, [], None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = ARM.match(line)
        if m:
            arm = m.group(1)
            arms.setdefault(arm, {})
            continue
        m = LINE.match(line)
        if not m:
            errs.append(f"line {n}: can't read {line!r}")
            continue
        val = re.split(r"\s+#", m.group(2), maxsplit=1)[0].strip()
        if arm is None:
            if m.group(1) == "name":
                name = val.strip("\"'")
            else:
                errs.append(f"line {n}: {m.group(1)} is outside an arm ([A], [B], ...)")
            continue
        arms[arm][m.group(1)] = val
    return name, arms, errs


class ABTest:
    def __init__(self, rulefile, path: Path = AB_PATH, log_path: Path | None = AB_LOG):
        self.rf, self.path, self.log_path = rulefile, path, log_path
        self.mtime = None
        self.name: str | None = None
        self.arms: dict[str, dict[tuple[str, str], object]] = {}
        self.arm: str | None = None
        self.base: dict[tuple[str, str], object] = {}      # values with no experiment (rules.txt / code)
        self.counts: dict[tuple[str, str], int] = {}       # (opponent, arm) -> rounds played

    # -------------------------------------------------------------- the file
    def _find(self, knob: str):
        """(section, name) of a knob: a Config switch, or a constant in one of the rule modules."""
        import importlib
        if hasattr(self.rf.cfg, knob) and not knob.isupper():
            return (SWITCHES, knob)
        for mod in MODULES:
            if hasattr(importlib.import_module(f"ptde_ai.{mod}"), knob):
                return (mod, knob)
        return None

    def poll(self) -> list[str]:
        """Re-read ab_test.txt if it changed; returns lines to print."""
        try:
            m = self.path.stat().st_mtime
        except OSError:
            m = None
        if m == self.mtime:
            return []
        self.mtime = m
        msgs = self._restore()
        self.name, self.arms, self.arm = None, {}, None
        if m is None:
            return msgs + (["A/B test: ab_test.txt is gone - no experiment"] if msgs else [])
        try:
            name, arms, errs = parse(self.path.read_text())
        except OSError as e:
            return msgs + [f"A/B test: can't read ab_test.txt ({e})"]
        msgs += [f"A/B test: {e}" for e in errs]
        good: dict[str, dict] = {}
        for arm, knobs in arms.items():
            good[arm] = {}
            for knob, src in knobs.items():
                key = self._find(knob)
                if key is None:
                    msgs.append(f"A/B test: no knob called {knob} (arm {arm}) - skipped")
                    continue
                if key in self.rf.restart_only:
                    msgs.append(f"A/B test: {knob} only applies at startup - it can't be tested per round, skipped")
                    continue
                try:
                    good[arm][key] = _coerce(_literal(ast.parse(src, mode="eval").body), self.rf._get(*key))
                except (ValueError, SyntaxError) as e:
                    msgs.append(f"A/B test: {knob} = {src} not used ({e})")
        good = {a: k for a, k in good.items()}
        if not name or len(good) < 2 or not any(good.values()):
            if name or arms:
                msgs.append("A/B test: needs a name and at least two arms - no experiment running")
            return msgs
        self.name, self.arms = name, good
        self.counts = self._load_counts()
        desc = "; ".join(f"{a}: " + (", ".join(f"{k[1]} = {v!r}" for k, v in kn.items()) or "as rules.txt")
                         for a, kn in good.items())
        msgs.append(f"A/B test '{name}': {desc} - one arm per round, switching at each round end")
        return msgs

    def _load_counts(self) -> dict:
        counts: dict[tuple[str, str], int] = {}
        if self.log_path is None or not self.log_path.exists():
            return counts
        for line in self.log_path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("exp") == self.name and r.get("arm") in self.arms:
                key = (r.get("opponent") or "?", r["arm"])
                counts[key] = counts.get(key, 0) + 1
        return counts

    # ------------------------------------------------------------ the knobs
    def _restore(self) -> list[str]:
        for key, v in self.base.items():
            self.rf._set(*key, v)
        out = [f"A/B test '{self.name}' off: knobs back to rules.txt"] if self.base and self.name else []
        self.base = {}
        return out

    def reapply(self) -> None:
        """After rules.txt was re-read (it sets its own values): put the current arm back on top."""
        if self.arm is None:
            return
        for key in {k for kn in self.arms.values() for k in kn}:
            self.base[key] = self.rf._get(*key)        # (what rules.txt just put there)
        self._set_arm(self.arm)

    def _set_arm(self, arm: str) -> None:
        keys = {k for kn in self.arms.values() for k in kn}
        for key in keys:
            if key not in self.base:
                self.base[key] = self.rf._get(*key)
            self.rf._set(*key, self.arms[arm].get(key, self.base[key]))
        self.arm = arm

    # ----------------------------------------------------------- the rounds
    def next_round(self, opponent: str | None) -> str | None:
        """Pick and apply the arm for the coming round: the one this opponent has seen least."""
        if not self.name:
            return None
        opp = opponent or "?"
        order = sorted(self.arms)
        arm = min(order, key=lambda a: (self.counts.get((opp, a), 0), a == self.arm, order.index(a)))
        self._set_arm(arm)
        return (f"A/B test '{self.name}': this round is arm {arm} "
                f"({', '.join(f'{k[1]} = {v!r}' for k, v in self.arms[arm].items()) or 'as rules.txt'}); "
                f"vs {opp} so far " + ", ".join(f"{a} x{self.counts.get((opp, a), 0)}" for a in order))

    def record(self, result: str, opponent: str | None, bot_hp: int, their_hp: int, secs: float) -> str | None:
        """A round ended under the current arm: write it down."""
        if not self.name or self.arm is None:
            return None
        opp = opponent or "?"
        self.counts[(opp, self.arm)] = self.counts.get((opp, self.arm), 0) + 1
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "exp": self.name, "arm": self.arm,
               "knobs": {k[1]: v for k, v in self.arms[self.arm].items()},
               "opponent": opp, "result": result, "bot_hp": bot_hp, "their_hp": their_hp, "secs": secs}
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        return f"A/B test '{self.name}': arm {self.arm} {result} vs {opp} (records/ab.jsonl)"
