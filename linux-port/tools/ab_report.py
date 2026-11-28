"""Which arm of an A/B test is ahead, and whether there are enough rounds to believe it.

    python tools/ab_report.py                 # every experiment in records/ab.jsonl
    python tools/ab_report.py hold_block      # one experiment
    python tools/ab_report.py --opponent McRoodyPoo

Two measures per arm: rounds won, and the HP margin at the end of the round (his HP left minus
theirs, as a share of 2000 - so a close loss counts as better than a wipe-out; at a 5% win rate
wins alone would need hundreds of rounds to tell two arms apart). The verdict uses the margin.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ptde_ai.abtest import AB_LOG          # noqa: E402

FULL_HP = 2000.0
MIN_ROUNDS = 30        # per arm, before any verdict


def margin(r) -> float:
    return ((r.get("bot_hp") or 0) - (r.get("their_hp") or 0)) / FULL_HP


def wilson(w: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    z, p = 1.96, w / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def stats(xs):
    n = len(xs)
    m = sum(xs) / n if n else 0.0
    v = sum((x - m) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
    return n, m, v


def report(rows, out=print) -> dict:
    """Prints one experiment; returns {"arms": {...}, "verdict": str, "best": arm | None}."""
    arms = defaultdict(list)
    for r in rows:
        arms[r["arm"]].append(r)
    res = {}
    for a in sorted(arms):
        rs = arms[a]
        n, m, v = stats([margin(r) for r in rs])
        w = sum(r["result"] == "won" for r in rs)
        lo, hi = wilson(w, n)
        res[a] = {"n": n, "won": w, "margin": m, "var": v}
        knobs = ", ".join(f"{k} = {val!r}" for k, val in (rs[-1].get("knobs") or {}).items()) or "as rules.txt"
        out(f"  arm {a} ({knobs})")
        out(f"      {n} rounds, {w}-{n - w} ({w / n:.0%}, 95% range {lo:.0%}-{hi:.0%}); "
            f"HP margin at the end {m:+.2f} (his HP left minus theirs, share of full); "
            f"{sum(r.get('secs') or 0 for r in rs) / n:.0f} s a round")
    names = sorted(res, key=lambda a: -res[a]["margin"])
    verdict, best = "one arm only so far", None
    if len(names) >= 2:
        a, b = names[0], names[1]
        na, nb = res[a]["n"], res[b]["n"]
        if min(na, nb) < MIN_ROUNDS:
            verdict = (f"not enough rounds yet: {a} is ahead by {res[a]['margin'] - res[b]['margin']:+.2f} margin, but "
                       f"each arm needs {MIN_ROUNDS}+ rounds ({', '.join(f'{x} has {res[x]['n']}' for x in names)})")
        else:
            se = math.sqrt(res[a]["var"] / na + res[b]["var"] / nb) or 1e-9
            z = (res[a]["margin"] - res[b]["margin"]) / se
            if z >= 2.0:
                verdict, best = f"arm {a} is better (margin {res[a]['margin'] - res[b]['margin']:+.2f}, {z:.1f} standard errors)", a
            else:
                verdict = (f"no real difference yet: {a} ahead by {res[a]['margin'] - res[b]['margin']:+.2f} margin "
                           f"({z:.1f} standard errors; 2.0 needed)")
    out(f"  -> {verdict}")
    return {"arms": res, "verdict": verdict, "best": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", nargs="?")
    ap.add_argument("--opponent")
    ap.add_argument("--log", default=str(AB_LOG))
    a = ap.parse_args()
    path = Path(a.log)
    if not path.exists():
        print(f"no A/B rounds recorded yet ({path})")
        return
    exps = defaultdict(list)
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if a.opponent and r.get("opponent") != a.opponent:
            continue
        if a.experiment and r.get("exp") != a.experiment:
            continue
        exps[r["exp"]].append(r)
    if not exps:
        print("no rounds match")
    for name, rows in exps.items():
        opps = defaultdict(int)
        for r in rows:
            opps[r.get("opponent")] += 1
        print(f"{name}: {len(rows)} rounds vs " + ", ".join(f"{o} ({n})" for o, n in sorted(opps.items(), key=lambda kv: -kv[1])))
        report(rows)


if __name__ == "__main__":
    main()
