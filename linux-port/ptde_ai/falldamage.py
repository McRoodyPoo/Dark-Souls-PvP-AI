"""Every bit of fall damage he's taken, and what a drop would cost him now (user 2026-11-28: "He should log
every bit of fall damage he's ever taken and know to avoid the ledge if the damage exceeds his current HP").

watch() follows his height each tick: off his standing height by FALL_MIN_M and then standing again is a fall -
logged to records/fall_damage.jsonl with where it began, how far it was, the HP it cost and his max HP (a fall
he died from is logged as costing at least the HP he had). predict() turns the log into "a drop of d metres
costs this much HP": damage never gets smaller with height, so the falls he's taken bound it from both
sides; where the log says nothing yet, a cautious guess (nothing under PRIOR_FREE_M, everything at
PRIOR_DEAD_M - the game kills outright from about 20 m). fatal_drop() is the smallest drop that would cost
his current HP or more: the ledge guard won't step down anything that deep (ledges.safe).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

LOG_FILE = Path(__file__).resolve().parent.parent / "records" / "fall_damage.jsonl"
FALL_MIN_M = 1.5          # down this far from where he stood: a fall (stairs and slopes go down slower, see RATE)
FALL_RATE_MPS = 3.0       # ...at this speed or faster at some point (a sprint down the steepest stairs: ~2.5 m/s)
STILL_M = 0.15            # height steady within this...
STILL_MS = 300            # ...for this long: standing
SETTLE_MS = 500           # after landing: the HP has dropped by now
PRIOR_FREE_M = 4.0        # the guess before there's data: no damage up to this drop...
PRIOR_DEAD_M = 18.0       # ...all of his HP from this (the game's own death height is ~20 m)
BUCKET_M = 0.5            # falls are grouped by this much height
MAX_SAFE_M = 9.0          # never step down more than this whatever the log says (the grid's fatal line is 10 m)


class FallDamage:
    def __init__(self, path: Path | None = LOG_FILE):
        self.path = path
        self.falls: list[dict] = []           # {drop, frac (damage / max HP), died}
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.falls.append({"drop": float(r["drop"]), "dmg": float(r["damage"]),
                                       "died": bool(r.get("died"))})
                except (ValueError, KeyError, TypeError):
                    continue
        self.max_hp_fn = None                 # () -> his max HP (run_bot sets it)
        self._max_hp, self._max_hp_t = None, -1e12
        self._stand = None                    # (height, hp, x, z) where he last stood
        self._hist: list[tuple[float, float]] = []      # (t, height) for the last STILL_MS
        self._fall = None                     # {"from": (x, up, z), "hp": hp before, "fast": bool}
        self._landed = None                   # (t, height) once standing again

    # ------------------------------------------------------------------ logging
    def max_hp(self, now: float, hp: float) -> float:
        if self.max_hp_fn is not None and now - self._max_hp_t > 2000:
            self._max_hp_t = now
            try:
                v = self.max_hp_fn()
                if v:
                    self._max_hp = float(v)
            except Exception:
                pass
        return max(self._max_hp or 0.0, float(hp), 1.0)

    def watch(self, x, z, up, hp, now) -> str | None:
        """Call every tick with his position and HP. Returns a log line when a fall has been measured."""
        prev = self._hist[-1] if self._hist else None
        self._hist = [h for h in self._hist if now - h[0] <= STILL_MS] + [(now, up)]
        hs = [h[1] for h in self._hist]
        still = now - self._hist[0][0] >= STILL_MS * 0.8 and max(hs) - min(hs) <= STILL_M
        if self._fall is None:
            if still or self._stand is None or up > self._stand[0]:
                self._stand = (up, hp, x, z)                      # standing (or climbing): the height to fall from
            elif self._stand[0] - up >= FALL_MIN_M:
                self._fall = {"from": (self._stand[2], self._stand[0], self._stand[3]), "hp": self._stand[1],
                              "fast": False}
            return None
        if prev is not None and now > prev[0] and (prev[1] - up) / ((now - prev[0]) / 1000.0) >= FALL_RATE_MPS:
            self._fall["fast"] = True
        if hp <= 0:
            return self._done(up, 0.0, now, died=True)
        if self._landed is None:
            if still:
                self._landed = (now, up)
            return None
        if now - self._landed[0] < SETTLE_MS:
            return None
        return self._done(self._landed[1], hp, now, died=False)

    def _done(self, up, hp, now, died) -> str | None:
        f, self._fall, self._landed = self._fall, None, None
        self._stand = None
        drop = f["from"][1] - up
        if not f["fast"] or drop < FALL_MIN_M:
            return None                                           # (walked down something steep: not a fall)
        mx = self.max_hp(now, f["hp"])
        dmg = max(0.0, f["hp"] - hp)
        rec = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "from": [round(v, 2) for v in f["from"]],
               "drop": round(drop, 2), "damage": round(dmg), "hp_before": round(f["hp"]), "max_hp": round(mx),
               "died": died}
        self.falls.append({"drop": rec["drop"], "dmg": dmg, "died": died})
        if self.path is not None:
            try:
                with self.path.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            except OSError:
                pass
        return (f"fall: {drop:.1f} m from ({f['from'][0]:.1f}, {f['from'][2]:.1f}) cost {dmg:.0f} HP"
                + (" - it killed him" if died else "") + f" (logged, {len(self.falls)} falls known)")

    # ------------------------------------------------------------------ what a drop costs
    def _levels(self) -> list[tuple[float, float, bool]]:
        """(drop, typical HP cost, all died) per half-metre of height: the MEDIAN of the falls logged there - a
        hit taken in the air on the way down is logged as fall damage too (3 of the first 96), and one of those
        mustn't make every 2 m step "cost 370 HP"."""
        key = len(self.falls)
        if getattr(self, "_lv_key", None) != key:
            b: dict[int, list] = {}
            for f in self.falls:
                b.setdefault(int(f["drop"] / BUCKET_M), []).append(f)
            lv = []
            for k, fs in sorted(b.items()):
                d = sorted(f["dmg"] for f in fs)
                lv.append(((k + 0.5) * BUCKET_M, d[len(d) // 2], all(f["died"] for f in fs)))
            self._lv, self._lv_key = lv, key
        return self._lv

    def predict(self, drop: float, max_hp: float) -> float:
        """The HP a drop this far costs. Damage never gets smaller with height: the falls logged bound it from
        both sides; past everything logged, a cautious guess as a share of max HP."""
        est = max_hp * min(1.0, max(0.0, (drop - PRIOR_FREE_M) / (PRIOR_DEAD_M - PRIOR_FREE_M)))
        lv = self._levels()
        upper = min((c for d, c, died in lv if d >= drop - BUCKET_M / 2 and not died), default=None)
        lower = max((c for d, c, died in lv if d <= drop + BUCKET_M / 2), default=None)
        if upper is not None:
            est = min(est, upper)                # (a longer fall cost only this much: this one costs no more)
        if lower is not None:
            est = max(est, lower)                # (a shorter fall already cost this much)
        return est

    def fatal_drop(self, hp: float, now: float) -> float:
        """The smallest drop (m) that would cost his current HP or more; never more than MAX_SAFE_M."""
        mx = self.max_hp(now, hp)
        d = FALL_MIN_M
        while d < MAX_SAFE_M:
            if self.predict(d, mx) >= hp:
                return d
            d += 0.5
        return MAX_SAFE_M
