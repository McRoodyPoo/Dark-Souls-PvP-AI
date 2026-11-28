"""Seed the outcome learner (ptde_ai/outcomes.py) from the recordings.

  python tools/seed_outcomes.py        # -> models/outcome_seed.json

For every incoming hit in the recordings (their attack reaching WINDUP_CLOSING within 3.5 m, once per
swing), what the bot did about it in the next 0.4 s (rolled / blocked / backed out / strafed / pivoted)
and how the next WINDOW_MS went (same reward as live). Saved per situation level, like live, with the
example count capped at SEED_N_MAX so live results take over quickly.
"""
import collections, glob, json, math, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ptde_ai.character import Sub                                         # noqa: E402
from ptde_ai.outcomes import BS_BONUS, REWARD_CLIP, ROUND_LOST, SEED_PATH, WINDOW_MS, DAMAGE_WEIGHT  # noqa: E402
from ptde_ai.recorder import REC_DIR, load                                 # noqa: E402

SEED_N_MAX = 10
ROLLS = {"STANDARD_ROLL", "REVERSE_ROLL_BS", "OMNISTEP_BACKWARDS", "BACKSTEP"}
BLOCKS = {"HOLD_BLOCK", "PERFECT_BLOCK"}
ATTACKS = {"SPACE": "outspace", "STRAFE_BS": "strafe", "PIVOT_BS": "pivot"}
BACKSTAB_ANIM = 225


def response(rows, i):
    t0 = rows[i]["t"]
    for r in rows[i:i + 60]:
        if r["t"] - t0 > 400:
            break
        if r.get("dodge") in ROLLS:
            return "roll"
        if r.get("dodge") in BLOCKS:
            return "block"
        if r.get("attack") in ATTACKS:
            return ATTACKS[r["attack"]]
    return None


stats = collections.defaultdict(lambda: [0, 0.0])        # (ctx, resp) -> [n, sum]
seen = 0
for f in sorted(glob.glob(str(REC_DIR / "*.jsonl.gz"))):
    try:
        raw = load(f)
    except Exception:                                     # noqa: BLE001
        continue
    foe, rows = None, []
    for r in raw:
        if "event" in r:
            m = re.match(r"opponent: (.+?) \(character", r["event"])
            if m:
                foe = m.group(1)
            if "summoned as a red phantom" in r["event"] or "back in our world" in r["event"]:
                foe = None
            continue
        if r.get("mode") == "bot" and r.get("e") and r.get("p"):
            r["_foe"] = foe
            rows.append(r)
    last_swing = None
    for i in range(1, len(rows)):
        r, q = rows[i], rows[i - 1]
        if r["t"] - q["t"] > 200:
            continue
        e, p = r["e"], r["p"]
        swing = (e["anim_id"], e["animation_type"])
        if r.get("e_sub") != int(Sub.WINDUP_CLOSING) or q.get("e_sub") == int(Sub.WINDUP_CLOSING):
            continue
        if swing == last_swing:
            continue
        dist = math.hypot(p["loc_x"] - e["loc_x"], p["loc_y"] - e["loc_y"])
        if dist > 3.5:
            continue
        last_swing = swing
        resp = response(rows, i)
        if resp is None:
            continue
        lost = dealt = 0.0
        bs_us = bs_them = round_lost = False
        lm, lt = p["hp"], e["hp"]
        for x in rows[i + 1:i + 400]:
            if x["t"] - r["t"] > WINDOW_MS:
                break
            if 0 < lm - x["p"]["hp"] < 1500:
                lost += lm - x["p"]["hp"]
            if 0 < lt - x["e"]["hp"] < 1500:
                dealt += lt - x["e"]["hp"]
            round_lost |= (lm > 1 >= x["p"]["hp"]) or (lm > 0 >= x["p"]["hp"])
            lm, lt = x["p"]["hp"], x["e"]["hp"]
            bs_us |= x["p"]["animation_type"] == BACKSTAB_ANIM
            bs_them |= x["e"]["animation_type"] == BACKSTAB_ANIM
        rew = DAMAGE_WEIGHT * (dealt - lost) / 1000.0 + BS_BONUS * bs_us - BS_BONUS * bs_them   # (as live)
        rew = max(-REWARD_CLIP, min(REWARD_CLIP, rew)) - ROUND_LOST * round_lost
        band = "near" if dist <= 1.5 else "mid" if dist <= 2.5 else "far"
        atype, foe = e["animation_type"], r["_foe"]
        ctxs = ([f"hit:{foe}:{atype}:{band}", f"hit:{foe}:{atype}"] if foe else []) + [f"hit:*:{atype}:{band}", "hit:*"]
        for c in ctxs:
            stats[(c, resp)][0] += 1
            stats[(c, resp)][1] += rew
        seen += 1

seed = {}
for (c, resp), (n, tot) in stats.items():
    seed[f"oc:n:{c}|{resp}"] = float(min(n, SEED_N_MAX))
    seed[f"oc:m:{c}|{resp}"] = round(tot / n, 4)
SEED_PATH.write_text(json.dumps(seed, indent=1, sort_keys=True))
print(f"{seen} incoming hits with a response; {len(seed) // 2} situation/response scores -> "
      f"{SEED_PATH.relative_to(ROOT)}")
for resp in ("outspace", "strafe", "roll", "block", "pivot"):
    n, tot = stats.get(("hit:*", resp), (0, 0.0))
    if n:
        print(f"  overall {resp:9s} {n:5d}x  mean {tot / n:+.3f}")
