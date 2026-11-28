"""Train the kick-backstab chance model (ptde_ai/kicktune.py) from every recording.

  python tools/train_kick.py          # train on everything, write models/kick_tune.json
  python tools/train_kick.py --eval   # also: train on the oldest 75%, score the newest 25%

Each kick press (attack BACKSTAB + R1 down, first tick) is one example: features at the press,
label = our backstab animation (type 225) within 300 ms. The opponent is the latest "vs NAME"
event line before it. Examples go to models/kick_examples.json so the bot can refit live.
"""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ptde_ai import geometry as G                     # noqa: E402
from ptde_ai import kicktune as K                     # noqa: E402
from ptde_ai.recorder import REC_DIR, load            # noqa: E402

EXAMPLES = ROOT / "models" / "kick_examples.json"
VS = re.compile(r" vs (\S+?):")


class _C:
    def __init__(self, d):
        self.loc_x, self.loc_y = d["loc_x"], d["loc_y"]
        self.rotation_raw = d["rotation"]
        self.rotation_deg = math.degrees(d["rotation"] + math.pi)


def press_features(prev: dict, r: dict) -> list[float]:
    p, e = _C(r["p"]), _C(r["e"])
    fx, fy = G.facing_vector(e)
    rx, ry = p.loc_x - e.loc_x, p.loc_y - e.loc_y
    ang = math.degrees(math.atan2(abs(rx * fy - ry * fx), -(rx * fx + ry * fy)))
    dt = max(1e-3, (r["t"] - prev["t"]) / 1000.0)
    turn = ((math.degrees(r["e"]["rotation"] - prev["e"]["rotation"]) + 180) % 360 - 180) / dt
    spd = math.hypot(r["e"]["loc_x"] - prev["e"]["loc_x"], r["e"]["loc_y"] - prev["e"]["loc_y"]) / dt
    return K.features(G.distance(p, e), ang, G.angle_diff_deg(e.rotation_deg, p.rotation_deg), turn, spd,
                      r["e_sub"])


def examples() -> list[tuple[str, list[float], float]]:
    out = []
    for f in sorted(glob.glob(str(REC_DIR / "*.jsonl.gz"))):
        who, ticks = "", []
        for r in load(f):
            if "event" in r:
                m = VS.search(r["event"])
                who = m.group(1) if m else who
            elif "mode" in r and r.get("e"):
                ticks.append((who, r))
        for i, (w, r) in enumerate(ticks):
            if not (r.get("attack") == "BACKSTAB" and r["pad"][4] & 0x20):
                continue
            if i and ticks[i - 1][1].get("attack") == "BACKSTAB" and ticks[i - 1][1]["pad"][4] & 0x20:
                continue
            prev = next((ticks[k][1] for k in range(i, max(0, i - 40), -1) if r["t"] - ticks[k][1]["t"] >= 100), r)
            landed = any(q["p"]["animation_type"] == K.BS_ANIM_TYPE for _, q in ticks[i:i + 40]
                         if q["t"] - r["t"] <= K.LANDED_WITHIN_MS)
            out.append((w, press_features(prev, r), 1.0 if landed else 0.0))
    return out


def by_who(ex):
    d: dict[str, list] = {}
    for w, x, y in ex:
        d.setdefault(w, []).append((x, y))
    return d


def auc(ps, ys):
    pairs = sorted(zip(ps, ys))
    pos = sum(ys); neg = len(ys) - pos
    rank_sum = sum(i for i, (_, y) in enumerate(pairs) if y == 1)
    return (rank_sum - pos * (pos - 1) / 2) / max(1, pos * neg)


if __name__ == "__main__":
    ex = examples()
    print(f"{len(ex)} kick attempts, {sum(y for *_, y in ex) / max(1, len(ex)):.0%} landed")
    if "--eval" in sys.argv:
        cut = int(len(ex) * 0.75)
        t = K.KickTuner(path=None); t.refit(by_who(ex[:cut]))
        ps = [t.prob(x, w) for w, x, _ in ex[cut:]]; ys = [y for *_, y in ex[cut:]]
        print(f"held-out newest {len(ys)}: base {sum(ys) / len(ys):.0%}, AUC {auc(ps, ys):.2f}")
        for th in (0.2, K.PRESS_P, 0.5):
            keep = [y for p, y in zip(ps, ys) if p >= th]; skip = [y for p, y in zip(ps, ys) if p < th]
            print(f"  P>={th:.2f}: keep {len(keep)} ({sum(keep) / max(1, len(keep)):.0%} land), "
                  f"hold {len(skip)} ({1 - sum(skip) / max(1, len(skip)):.0%} of those missed)")
    t = K.KickTuner(path=K.MODEL_PATH); t.shared, t.per = None, {}
    t.refit(by_who(ex))
    EXAMPLES.write_text(json.dumps([[w, x, y] for w, x, y in ex]))
    print(f"wrote {K.MODEL_PATH.name} (per-opponent: {', '.join(sorted(t.per)) or 'none'}) and {EXAMPLES.name}")
