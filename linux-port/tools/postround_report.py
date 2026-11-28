"""Tally records/postround.jsonl: after each round end, did bot king heal or get killed first?

    python tools/postround_report.py            # everything
    python tools/postround_report.py --since 2026-11-28
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "records" / "postround.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="YYYY-MM-DD[ HH:MM:SS]: only rows from then on")
    ap.add_argument("--path", type=Path, default=PATH)
    a = ap.parse_args()
    if not a.path.exists():
        print(f"no {a.path} yet")
        return
    rows = [json.loads(l) for l in a.path.read_text().splitlines() if l.strip()]
    if a.since:
        rows = [r for r in rows if r["time"] >= a.since]
    if not rows:
        print("no rows")
        return

    def line(label, rs):
        c = Counter(r["outcome"] for r in rs)
        n = len(rs)
        k = c["killed"]
        parts = ", ".join(f"{o} {c[o]}" for o in ("healed", "killed", "gone", "timeout") if c[o])
        print(f"  {label:<28} {n:>4} rounds   killed before healing {k}/{n} ({100 * k / n:.0f}%)   [{parts}]")

    print(f"{len(rows)} round ends, {rows[0]['time']} .. {rows[-1]['time']}")
    line("all", rows)
    for res in ("won", "lost"):
        rs = [r for r in rows if r["round"] == res]
        if rs:
            line(f"rounds he {res}", rs)
    print("by opponent:")
    by = defaultdict(list)
    for r in rows:
        by[r.get("killer") or "unidentified"].append(r)
    for who, rs in sorted(by.items(), key=lambda kv: -sum(r["outcome"] == "killed" for r in kv[1])):
        line(who, rs)
    killed = [r for r in rows if r["outcome"] == "killed"]
    if killed:
        print("killed: ritual step at death:", dict(Counter(r.get("phase") or "-" for r in killed)),
              " ritual cut short:", sum(r.get("aborted", False) for r in killed),
              " heal menu opened:", sum(r.get("heal_started", False) for r in killed),
              f" median secs after round end: {sorted(r['secs'] for r in killed)[len(killed) // 2]}")


if __name__ == "__main__":
    main()
