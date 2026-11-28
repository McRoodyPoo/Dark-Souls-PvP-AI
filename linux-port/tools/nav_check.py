"""Check the Darkroot collision grid against how players really moved (user 2026-11-28: "We will make him at least
as good at navigating as a player").

Every recording has both players' positions each tick. Each real move from one grid cell to the next is ground
truth: the grid must allow it. This prints (1) how big the height change of real cell-to-cell moves is - what
the step-up limit has to cover, and no more - and (2) the share of real moves the grid's own neighbour rule
allows. Run it after any change to the grid's build / neighbour rules.

  .venv/bin/python tools/nav_check.py            # all recordings
"""
from __future__ import annotations

import glob
import gzip
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ptde_ai.collgrid import CollGrid       # noqa: E402

CACHE = ROOT / "records" / "nav_check_moves.pkl"


def real_moves(g, files):
    """[(node_a, node_b)] for every recorded step between adjacent cells, standing on the grid's floor both ends."""
    out = {}
    for f in files:
        last = {}
        try:
            with gzip.open(f, "rt") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        break
                    for who in ("p", "e"):
                        c = r.get(who)
                        if not isinstance(c, dict) or "loc_h" not in c:
                            last.pop(who, None)
                            continue
                        n = g.node(c["loc_x"], c["loc_h"], c["loc_y"], tol=0.35)
                        if n is None:
                            last.pop(who, None)
                            continue
                        a = last.get(who)
                        if a is not None and a[:2] != n[:2] and abs(a[0] - n[0]) <= 1 and abs(a[1] - n[1]) <= 1:
                            out[(a, n)] = out.get((a, n), 0) + 1
                        last[who] = n
        except (OSError, EOFError):
            pass
    return out


def main():
    g = CollGrid.load()
    files = sorted(glob.glob(str(ROOT / "recordings" / "*.jsonl.gz")))
    key = (len(files), g.layers.shape)
    moves = None
    if CACHE.exists():
        try:
            k, moves = pickle.loads(CACHE.read_bytes())
            if k != key:
                moves = None
        except Exception:
            moves = None
    if moves is None:
        moves = real_moves(g, files)
        CACHE.write_bytes(pickle.dumps((key, moves)))
    dh = np.array([float(g.layers[b]) - float(g.layers[a]) for a, b in moves])
    print(f"{len(moves)} distinct real cell-to-cell moves")
    for q in (50, 90, 99, 99.5, 99.9, 100):
        print(f"  step up, {q:5.1f}th percentile: {np.percentile(dh, q):+.2f} m    "
              f"step down: {np.percentile(-dh, q):+.2f} m")
    for lim in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
        print(f"  real moves stepping up more than {lim:.2f} m: {int((dh > lim).sum())}")
    g.mem_ok, g.mem_bad = {}, {}
    allowed = 0
    bad = []
    for a, b in moves:
        if any(m == b for m, _c in g._neighbours(a)):
            allowed += 1
        else:
            bad.append((a, b))
    print(f"grid allows {allowed}/{len(moves)} real moves ({100 * allowed / max(1, len(moves)):.2f}%)")
    why = {"blocked end": 0, "blocked start": 0, "step": 0, "diagonal": 0, "other": 0}
    for a, b in bad:
        if g.blocked[b]:
            why["blocked end"] += 1
        elif g.blocked[a]:
            why["blocked start"] += 1
        elif not (-2.5 <= float(g.layers[b]) - float(g.layers[a]) <= 0.3):
            why["step"] += 1
        elif a[0] != b[0] and a[1] != b[1]:
            why["diagonal"] += 1
        else:
            why["other"] += 1
    print("  refused because:", why)
    return moves, bad


if __name__ == "__main__":
    main()
