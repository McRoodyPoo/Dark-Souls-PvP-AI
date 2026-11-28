"""Kick-backstab self-tuning (user 2026-11-25: "will he eventually become extremely good at kick bs?").

Every kick attempt is a labelled example: where we were (distance, angle off their back, our
facing), what they were doing (turn rate, speed, rolling / recovering / winding up) and whether
the backstab came out. A small logistic model turns that into "chance this kick lands", learned
across all opponents and then per opponent (pulled toward the shared one until there's data).

Offline (tools/train_kick.py over every recording, 2026-11-25: 1393 attempts, 55% landed):
  angle off their back <20 deg 67%, 35-50 deg 34%, >50 deg 7%; distance <0.8 m 83%,
  1.0-1.15 m 36%, 1.15-1.3 m 30%; fast turners (>300 deg/s) 38%. Held-out AUC 0.70.

The bot uses it to HOLD a bad kick for a moment and keep lining up, never to stop going for
backstabs: a low chance only waits while the chance is still getting better, and never longer
than HOLD_MAX_MS (the user: he must keep taking the backstab when they volunteer their back).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

FEATURES = ("bias", "dist", "dist2", "ang", "ang2", "facing", "turn", "speed",
            "rolling", "recovering", "windup")
PRESS_P = 0.35          # press at or above this chance
FLOOR_P = 0.15          # below this, hold while it's improving (still capped by HOLD_MAX_MS)
HOLD_MAX_MS = 300       # never hold a kick longer than this
LANDED_WITHIN_MS = 300  # the backstab animation shows up within this after the press
BS_ANIM_TYPE = 225      # our animation_type while backstabbing
OPP_PRIOR = 25.0        # per-opponent weights: pull toward the shared ones (in examples)
L2 = 1.0
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "kick_tune.json"
EXAMPLES_PATH = MODEL_PATH.with_name("kick_examples.json")      # [who, features, landed] rows
LIVE_PATH = MODEL_PATH.with_name("kick_live.jsonl")             # this run's attempts, one per line,
                                                                # so a crash/restart loses nothing
ONLINE_LR_FOE = 0.05    # after every kick: nudge that opponent's model toward what just happened
ONLINE_LR_SHARED = 0.01 # ... and the shared one, a little


def features(dist: float, ang_deg: float, facing_deg: float, turn_dps: float, speed: float,
             e_sub: int) -> list[float]:
    """dist m, angle off their back (deg), our facing vs theirs (deg), their turn rate (deg/s),
    their speed (m/s), their Sub value."""
    a = ang_deg / 45.0
    return [1.0, dist, dist * dist, a, a * a, facing_deg / 45.0, min(abs(turn_dps), 600.0) / 300.0,
            min(speed, 6.0) / 3.0, float(e_sub == 12), float(e_sub == 13), float(e_sub <= 2)]


def _sig(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def fit(rows: list[list[float]], ys: list[float], prior: list[float] | None = None,
        l2: float = L2, iters: int = 2000, lr: float = 0.5) -> list[float]:
    """Logistic regression by gradient descent, L2-pulled toward `prior` (zeros if None)."""
    X, y = np.asarray(rows, float), np.asarray(ys, float)
    pr = np.asarray(prior, float) if prior else np.zeros(len(FEATURES))
    w, n = pr.copy(), max(1, len(y))
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        w -= lr * (X.T @ (p - y) + l2 * (w - pr)) / n
    return [float(v) for v in w]


class KickTuner:
    def __init__(self, path: Path | None = MODEL_PATH):
        self.path = path
        self.shared: list[float] | None = None
        self.per: dict[str, list[float]] = {}
        self.data: dict[str, list[tuple[list[float], float]]] = {}   # new examples this run
        self.pending: tuple[float, str, list[float]] | None = None
        self.hold_since: float | None = None
        self.last_p: float | None = None
        self.last_call = -1e12
        if path is not None and path.exists():
            d = json.loads(path.read_text())
            self.shared, self.per = d.get("shared"), d.get("per", {})

    # ------------------------------------------------------------- estimate
    def prob(self, x: list[float], who: str | None) -> float | None:
        w = self.per.get(who or "") or self.shared
        return None if w is None else _sig(sum(wi * xi for wi, xi in zip(w, x)))

    def should_press(self, x: list[float], who: str | None, now: float) -> bool:
        """Geometry already says a backstab is possible: press now, or hold a moment for a
        better one? No model yet = always press."""
        if now - self.last_call > 50:            # a new chance, not the same one continuing
            self.reset_hold()
        self.last_call = now
        p = self.prob(x, who)
        improving = self.last_p is not None and p is not None and p > self.last_p + 0.01
        self.last_p = p
        if p is None or p >= PRESS_P:
            self.hold_since = None
            return True
        if self.hold_since is None:
            self.hold_since = now
        if now - self.hold_since >= HOLD_MAX_MS:
            self.hold_since = None
            return True                          # waited long enough: take it
        if p >= FLOOR_P and not improving:
            self.hold_since = None
            return True                          # it's not getting better: take it
        return False

    def reset_hold(self) -> None:
        self.hold_since, self.last_p = None, None

    # ---------------------------------------------------------------- learn
    def pressed(self, x: list[float], who: str | None, now: float) -> None:
        self.pending = (now, who or "", x)
        self.reset_hold()

    def update(self, now: float, my_anim_type: int) -> bool | None:
        """Call every tick; returns True/False once a pending kick resolves."""
        if self.pending is None:
            return None
        t0, who, x = self.pending
        landed = my_anim_type == BS_ANIM_TYPE
        if not landed and now - t0 < LANDED_WITHIN_MS:
            return None
        self.pending = None
        y = 1.0 if landed else 0.0
        self.data.setdefault(who, []).append((x, y))
        self._online_step(who, x, y)
        if self.path is not None:
            try:
                with open(self.path.with_name(LIVE_PATH.name), "a") as f:
                    f.write(json.dumps([who, x, y]) + "\n")
            except OSError:
                pass
        return landed

    def _online_step(self, who: str, x: list[float], y: float) -> None:
        """Learn from this one kick right away (user 2026-11-25: "constantly learning and
        evolving"): one small gradient step, microseconds, no refit, no restart."""
        if self.shared is None:
            return
        if who and who not in self.per:
            self.per[who] = list(self.shared)
        for w, lr in ((self.per.get(who), ONLINE_LR_FOE), (self.shared, ONLINE_LR_SHARED)):
            if w is None:
                continue
            err = y - _sig(sum(wi * xi for wi, xi in zip(w, x)))
            for j in range(len(w)):
                w[j] += lr * err * x[j]

    def refit(self, history: dict[str, list[tuple[list[float], float]]] | None = None) -> None:
        """Refit from `history` (all past examples by opponent) plus this run's; save."""
        allx: dict[str, list[tuple[list[float], float]]] = {}
        for src in (history or {}, self.data):
            for who, ex in src.items():
                allx.setdefault(who, []).extend(ex)
        rows = [x for ex in allx.values() for x, _ in ex]
        ys = [y for ex in allx.values() for _, y in ex]
        if len(rows) < 30:
            return
        self.shared = fit(rows, ys, prior=self.shared)
        self.per = {who: fit([x for x, _ in ex], [y for _, y in ex], prior=self.shared, l2=OPP_PRIOR)
                    for who, ex in allx.items() if who and len(ex) >= 10}
        self.save()

    def learn_at_home(self, examples_path: Path = EXAMPLES_PATH) -> int:
        """Fold this run's attempts into the saved examples and refit (fast: numpy). Returns how
        many new attempts were learned from."""
        new = sum(len(v) for v in self.data.values())
        live = examples_path.with_name(LIVE_PATH.name)
        if not new and not (self.path is not None and live.exists()):
            return 0
        rows = json.loads(examples_path.read_text()) if examples_path.exists() else []
        live = examples_path.with_name(LIVE_PATH.name)
        if self.path is not None and live.exists():          # includes this run's attempts
            rows += [json.loads(l) for l in live.read_text().splitlines() if l.strip()]
        else:
            rows += [[who, x, y] for who, ex in self.data.items() for x, y in ex]
        examples_path.write_text(json.dumps(rows))
        if live.exists() and self.path is not None:
            live.unlink()
        self.data = {}
        hist: dict[str, list[tuple[list[float], float]]] = {}
        for who, x, y in rows:
            hist.setdefault(who, []).append((x, y))
        self.refit(hist)
        return new

    def save(self) -> None:
        if self.path is not None and self.shared is not None:
            self.path.write_text(json.dumps({"features": FEATURES, "shared": self.shared, "per": self.per}))
