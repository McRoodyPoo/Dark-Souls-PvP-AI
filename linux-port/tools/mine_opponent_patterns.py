"""Mine what opponents did right before they hurt the bot (user 2026-11-26: learn strategies from opponents).

  python tools/mine_opponent_patterns.py         # -> models/opp_patterns.json + a printed table

Each recording is cut into the opponent's actions, one token per change (see tokens()):
  approach / retreat / circle / still          - walking or running relative to us
  roll_in / roll_side / roll_away / backstep   - dodges, by where they went relative to us
  atk / bs                                     - an attack / their backstab animation
For every point where a run of SEQ_LEN tokens completes, we check whether it paid off for them within
PAYOFF_MS: their backstab on us (the big one) or a hit on us of HIT_MIN+ HP. That gives, per pattern
(and per opponent + pattern), how often it was used and how often it worked.

Patterns made only of movement and dodges and ending in a backstab are ones the bot can play himself
(ptde_ai/opp_patterns.py turns them into openers for the outcome learner).
"""
import collections, glob, json, math, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ptde_ai import tables as T                       # noqa: E402
from ptde_ai.recorder import REC_DIR, load            # noqa: E402

OUT = ROOT / "models" / "opp_patterns.json"
SEQ_LEN = 3
PAYOFF_MS = 1200
HIT_MIN = 100
BACKSTAB_ANIM = 225
MOVE_MIN_MPS = 1.0          # slower than this: still
MIN_TOKEN_MS = 150          # a movement token must last this long to count
PLAYABLE = {"approach", "retreat", "circle", "still", "roll_in", "roll_side", "roll_away", "backstep"}


def rel(p, e):
    dx, dy = e["loc_x"] - p["loc_x"], e["loc_y"] - p["loc_y"]
    d = math.hypot(dx, dy) or 1e-6
    return d, dx / d, dy / d


def move_token(prev, cur, dt):
    """Opponent movement relative to us between two rows."""
    if dt <= 0:
        return None
    d0, _, _ = rel(prev["p"], prev["e"])
    d1, ux, uy = rel(cur["p"], cur["e"])
    vx = (cur["e"]["loc_x"] - prev["e"]["loc_x"]) / dt
    vy = (cur["e"]["loc_y"] - prev["e"]["loc_y"]) / dt
    speed = math.hypot(vx, vy)
    if speed < MOVE_MIN_MPS:
        return "still"
    radial = vx * ux + vy * uy                 # + = away from us
    if abs(radial) < 0.5 * speed:
        return "circle"
    return "retreat" if radial > 0 else "approach"


def dodge_token(start, end):
    d0, ux, uy = rel(start["p"], start["e"])
    mx, my = end["e"]["loc_x"] - start["e"]["loc_x"], end["e"]["loc_y"] - start["e"]["loc_y"]
    m = math.hypot(mx, my)
    if m < 0.4:
        return "backstep"
    radial = (mx * ux + my * uy) / m
    if radial < -0.5:
        return "roll_in"
    if radial > 0.5:
        return "roll_away" if m > 1.5 else "backstep"
    return "roll_side"


def tokens(rows):
    """[(t, token, dist, row_index)] for one fight."""
    out, i, n = [], 1, len(rows)
    mv, mv_t = None, None
    while i < n:
        r, q = rows[i], rows[i - 1]
        at = r["e"]["animation_type"]
        if at == BACKSTAB_ANIM and q["e"]["animation_type"] != BACKSTAB_ANIM:
            out.append((r["t"], "bs", rel(r["p"], r["e"])[0], i)); mv = None; i += 1; continue
        if T.ATTACK_ANIM.get(at, 0) > 0 and T.ATTACK_ANIM.get(q["e"]["animation_type"], 0) == 0:
            out.append((r["t"], "atk", rel(r["p"], r["e"])[0], i)); mv = None; i += 1; continue
        if at in T.DODGE_ANIM and q["e"]["animation_type"] not in T.DODGE_ANIM:
            j = i
            while j + 1 < n and rows[j + 1]["e"]["animation_type"] in T.DODGE_ANIM and rows[j + 1]["t"] - r["t"] < 1200:
                j += 1
            out.append((r["t"], dodge_token(q, rows[j]), rel(q["p"], q["e"])[0], i)); mv = None
            i = j + 1; continue
        if at == 0:
            tk = move_token(q, r, (r["t"] - q["t"]) / 1000.0)
            if tk != mv:
                mv, mv_t = tk, r["t"]
            elif tk and r["t"] - mv_t >= MIN_TOKEN_MS and (not out or out[-1][1] != tk or out[-1][0] < mv_t):
                if not out or out[-1][1] != tk:
                    out.append((mv_t, tk, rel(r["p"], r["e"])[0], i))
        i += 1
    return out


def band(d):
    return "near" if d <= 2.0 else "mid" if d <= 4.5 else "far"


def mine():
    glob_s = collections.defaultdict(lambda: [0, 0, 0])     # pattern -> [used, backstabs, hits]
    foe_s = collections.defaultdict(lambda: [0, 0, 0])
    fights = 0
    for f in sorted(glob.glob(str(REC_DIR / "*.jsonl.gz"))):
        try:
            raw = load(f)
        except Exception:                                    # noqa: BLE001
            continue
        foe, rows, segs = None, [], []
        for r in raw:
            if "event" in r:
                m = re.match(r"opponent: (.+?) \(character", r["event"])
                if m:
                    if rows:
                        segs.append((foe, rows))
                    foe, rows = m.group(1), []
                if "summoned as a red phantom" in r["event"] or "back in our world" in r["event"]:
                    if rows:
                        segs.append((foe, rows))
                    foe, rows = None, []
                continue
            if r.get("e") and r.get("p"):
                rows.append(r)
        if rows:
            segs.append((foe, rows))
        for foe, rows in segs:
            if len(rows) < 50:
                continue
            fights += 1
            tk = tokens(rows)
            for k in range(SEQ_LEN - 1, len(tk)):
                seq = tk[k - SEQ_LEN + 1:k + 1]
                if any(s[1] == "bs" for s in seq):
                    continue                          # (their backstab is the outcome, not the setup)
                t_end, idx = seq[-1][0], seq[-1][3]
                bs = False
                hit = False
                hp0 = rows[idx]["p"]["hp"]
                for x in rows[idx:idx + 200]:
                    if x["t"] - t_end > PAYOFF_MS:
                        break
                    if x["e"]["animation_type"] == BACKSTAB_ANIM:
                        bs = True
                    if hp0 - x["p"]["hp"] >= HIT_MIN:
                        hit = True
                key = f"{band(seq[0][2])}:" + ">".join(s[1] for s in seq)
                for st in (glob_s[key], foe_s[f"{foe}|{key}"] if foe else [0, 0, 0]):
                    st[0] += 1; st[1] += bs; st[2] += hit and not bs
    return fights, glob_s, foe_s


def main():
    fights, g, fs = mine()
    data = {"global": {k: v for k, v in g.items() if v[0] >= 5},
            "foe": {k: v for k, v in fs.items() if v[0] >= 3}}
    OUT.write_text(json.dumps(data, indent=0, sort_keys=True))
    print(f"{fights} fights, {len(data['global'])} patterns (5+ uses) -> {OUT.relative_to(ROOT)}\n")
    print("Best opponent patterns (backstab rate, then hit rate), used 15+ times:")
    rows = [(k, *v) for k, v in g.items() if v[0] >= 15]
    rows.sort(key=lambda r: -(r[2] + 0.3 * r[3]) / r[1])
    base = sum(v[1] for v in g.values()) / max(1, sum(v[0] for v in g.values()))
    print(f"  (average: bs {base:.1%} after any {SEQ_LEN}-action run)")
    for k, n, b, h in rows[:30]:
        play = "playable" if all(t in PLAYABLE for t in k.split(":", 1)[1].split(">")) else ""
        print(f"  {k:48s} {n:5d}x  bs {b / n:5.1%}  hit {h / n:5.1%}  {play}")


if __name__ == "__main__":
    main()
