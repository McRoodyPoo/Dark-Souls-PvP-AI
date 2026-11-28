"""Train the Darkroot map's memory on every recording (user 2026-11-28: "can we make it so he also remembers the
paths of other players and trains his routes based on that data?").

Every saved fight's ticks carry his position and his opponent's; wherever they're on Darkroot ground (the
collision grid has floor there), each step from one cell to the next is a proven move in the map's memory
(collgrid.note_walk -> records/darkroot_memory.json). The bot then prefers the ways people really go. Live, the
bot adds every player's steps as it plays (forest.observe_players); this fills in everything recorded before.

  .venv/bin/python tools/train_darkroot_memory.py            # all recordings
  .venv/bin/python tools/train_darkroot_memory.py FILE ...   # some
  .venv/bin/python tools/train_darkroot_memory.py --reset    # walks and jumps from scratch (failed moves kept)
"""
from __future__ import annotations

import glob
import gzip
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ptde_ai.collgrid import CollGrid       # noqa: E402

STEP_M = 0.25           # a new point once someone has moved this far
JUMP_M = 6.0            # further than this between ticks: a respawn / teleport, not a walk
UP_M = 1.5              # more height than this between points: a fall / drop, not a walk


def ticks(path):
    try:
        with gzip.open(path, "rt") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    break
                if "mode" in r and isinstance(r.get("p"), dict) and isinstance(r.get("e"), dict):
                    yield r
    except (OSError, EOFError):
        return


def main(files, reset=False):
    g = CollGrid.load()
    g.load_memory()
    if reset:
        g.mem_ok, g.jumps, g.mem_h = {}, {}, {}   # (failed moves - learned live - are kept)
        g._index_jumps()
    before, jumps0 = sum(g.mem_ok.values()), len(g.jumps)
    n_files = 0
    for f in files:
        g._track = {}
        used = False
        for r in ticks(f):
            for who in ("p", "e"):
                c = r[who]
                if "loc_h" not in c:
                    continue
                q = (c["loc_x"], c["loc_h"], c["loc_y"])
                if not g.in_map(*q):
                    g._track.pop(who, None)
                    continue
                g.track(who, q, r["t"])          # walks -> proven moves, take-off + landing over a gap -> jumps
                used = True
        n_files += used
    g.mem_dirty = True
    import os
    if os.environ.get("MEM_OUT"):                # (the live bot rewrites the real file every 20 s: train beside it)
        g.mem_file = Path(os.environ["MEM_OUT"])
    g.save_memory()
    print(f"{len(files)} recordings, {n_files} with Darkroot movement: {len(g.mem_ok)} proven moves "
          f"({sum(g.mem_ok.values()) - before:+d} walks), {len(g.jumps)} jump links ({len(g.jumps) - jumps0:+d}), "
          f"{len(g.mem_bad)} failed moves -> {g.mem_file}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--reset"]
    main(args or sorted(glob.glob(str(ROOT / "recordings" / "*.jsonl.gz"))), reset="--reset" in sys.argv)
