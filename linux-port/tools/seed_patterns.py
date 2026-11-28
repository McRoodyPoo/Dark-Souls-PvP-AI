"""Seed the per-opponent attack-pattern rates (brain.follow_rate / advance_rate) from the recordings.

  python tools/seed_patterns.py        # -> models/pattern_seed.json

Same rules as Brain._watch_patterns (user 2026-11-26: "use his opponent's attack patterns to predict
safe opportunities to run/pivot bs"): per opponent and attack, how often another attack starts within
FOLLOW_MS of it ending (or straight out of it); per opponent, how often walking at us turns into an
attack within ADVANCE_MS. The bot keeps learning live (hit memory); these are only its starting point.
"""
import glob, json, math, re, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ptde_ai import tables as T                                    # noqa: E402
from ptde_ai.brain import (FOLLOW_MS, ADVANCE_MS, ADVANCE_MPS, CAST_ANIMS, RUN_BS_MAX_M,   # noqa: E402
                           PATTERN_SEED_PATH, PATTERN_MIN_N)
from ptde_ai.character import Sub                                  # noqa: E402
from ptde_ai.recorder import REC_DIR, load                          # noqa: E402

follow = collections.defaultdict(lambda: [0, 0])      # key -> [followed, seen]
advance = collections.defaultdict(lambda: [0, 0])


def attacking(e):
    return T.ATTACK_ANIM.get(e["animation_type"], 0) > 0 or e["animation_type"] in CAST_ANIMS


for f in sorted(glob.glob(str(REC_DIR / "*.jsonl.gz"))):
    try:
        rows = load(f)
    except Exception:                                  # noqa: BLE001
        continue
    foe, cur, pending, adv_t, adv_prev, track = None, None, None, None, False, collections.deque()
    for r in rows:
        if "event" in r:
            m = re.match(r"opponent: (.+?) \(character", r["event"])
            if m:
                foe = m.group(1)
            if "summoned as a red phantom" in r["event"] or "back in our world" in r["event"]:
                foe, cur, pending, adv_t = None, None, None, None
            continue
        if r.get("mode") != "bot" or not r.get("e") or not r.get("p") or not foe:
            continue
        e, p, now = r["e"], r["p"], r["t"]
        aid = e["anim_id"] if attacking(e) else None
        if aid is not None and aid != cur:
            if cur is not None:
                follow[(foe, cur)][0] += 1; follow[(foe, cur)][1] += 1
            elif pending is not None and now - pending[1] <= FOLLOW_MS:
                follow[(foe, pending[0])][0] += 1; follow[(foe, pending[0])][1] += 1
            pending, cur = None, aid
            if adv_t is not None and now - adv_t <= ADVANCE_MS:
                advance[foe][0] += 1; advance[foe][1] += 1
                adv_t = None
        elif aid is None and cur is not None:
            pending, cur = (cur, now), None
        if pending is not None and now - pending[1] > FOLLOW_MS:
            follow[(foe, pending[0])][1] += 1
            pending = None
        track.append((now, e["loc_x"], e["loc_y"]))
        while track and now - track[0][0] > 150:
            track.popleft()
        closing = 0.0
        if len(track) >= 2 and track[-1][0] - track[0][0] >= 60:
            dt = (track[-1][0] - track[0][0]) / 1000.0
            vx, vy = (track[-1][1] - track[0][1]) / dt, (track[-1][2] - track[0][2]) / dt
            ux, uy = p["loc_x"] - e["loc_x"], p["loc_y"] - e["loc_y"]
            n = math.hypot(ux, uy) or 1e-6
            closing = (vx * ux + vy * uy) / n
        dist = math.hypot(p["loc_x"] - e["loc_x"], p["loc_y"] - e["loc_y"])
        adv = (r.get("e_sub") == int(Sub.NEUTRAL) and aid is None and dist <= RUN_BS_MAX_M + 1.0
               and closing > ADVANCE_MPS)
        if adv and not adv_prev and adv_t is None:
            adv_t = now
        adv_prev = adv
        if adv_t is not None and now - adv_t > ADVANCE_MS:
            advance[foe][1] += 1
            adv_t = None

seed = {}
per_foe = collections.defaultdict(lambda: [0, 0])
for (foe, anim), (k, n) in follow.items():
    per_foe[foe][0] += k; per_foe[foe][1] += n
    if n >= PATTERN_MIN_N:
        seed[f"follow:{foe}:{anim}"] = round(k / n, 3)
for foe, (k, n) in per_foe.items():
    if n >= PATTERN_MIN_N:
        seed[f"follow:{foe}"] = round(k / n, 3)
for foe, (k, n) in advance.items():
    if n >= PATTERN_MIN_N:
        seed[f"advance:{foe}"] = round(k / n, 3)
PATTERN_SEED_PATH.write_text(json.dumps(seed, indent=1, sort_keys=True))
for foe, (k, n) in sorted(per_foe.items(), key=lambda kv: -kv[1][1]):
    a = advance.get(foe, [0, 0])
    print(f"{foe:18s} attacks followed up {k}/{n} ({100 * k / max(1, n):.0f}%)   walk-ins into attacks "
          f"{a[0]}/{a[1]} ({100 * a[0] / max(1, a[1]):.0f}%)")
print(f"{len(seed)} rates -> {PATTERN_SEED_PATH.relative_to(ROOT)}")
