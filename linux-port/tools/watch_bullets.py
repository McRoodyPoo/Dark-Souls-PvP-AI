"""Print the live projectiles (ptde_ai/bullets.py) while someone casts. Read-only.

  .venv/bin/python tools/watch_bullets.py              # print every bullet at ~20 Hz
  .venv/bin/python tools/watch_bullets.py --raw        # also the candidate owner words (+0x80..+0x8C)
  .venv/bin/python tools/watch_bullets.py --log b.jsonl.gz   # also save raw bytes for offline study

Columns: pool index, state, BulletParam id, position x/y/h, velocity (memory) and the speed measured
from position changes between reads (the two should agree if +0x30 is a velocity in m/s), age in
the current state, owner (character slot; 0 = the bot), distance to the bot, and the straight-line
closest approach to the bot (seconds, miss distance in m).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ptde_ai import offsets as O                      # noqa: E402
from ptde_ai.bullets import KNOWN, BulletReader, approach   # noqa: E402
from ptde_ai.memory import ProcMem                    # noqa: E402
from ptde_ai.process import find_game_pid             # noqa: E402


def self_pos(mem):
    try:
        p = mem.chain(O.ENEMY_BASE, [0x4, 0x0, 0x28, 0x1C, 0x10])
        x, h, y = (mem.f32(p), mem.f32(p + 4), mem.f32(p + 8))
        return x, y, h
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--log")
    a = ap.parse_args()

    mem = ProcMem(find_game_pid())
    rd = BulletReader(mem)
    log = gzip.open(a.log, "wt") if a.log else None
    prev: dict[int, tuple[float, float, float, float]] = {}   # handle -> (t, x, y, h)
    t0 = time.perf_counter()
    idle_note = -100.0
    print("watching bullets (ctrl-c to stop)", flush=True)
    try:
        while True:
            t = time.perf_counter() - t0
            raws = rd.raw_list() if log else None
            bl = rd.read()
            me = self_pos(mem)
            if log and raws:
                log.write(json.dumps({"t": round(t, 4), "me": me,
                                      "b": [(addr, raw.hex()) for addr, raw in raws]}) + "\n")
            if not bl:
                if t - idle_note > 10:
                    print(f"{t:8.2f}  (no bullets)", flush=True)
                    idle_note = t
                prev.clear()
            else:
                idle_note = t
                seen = {}
                for b in bl:
                    meas = ""
                    p = prev.get(b.handle)
                    if p and t > p[0]:
                        dt = t - p[0]
                        meas = f"{math.hypot(b.x - p[1], b.y - p[2]) / dt:5.1f}"
                    seen[b.handle] = (t, b.x, b.y, b.h)
                    owner = "?" if b.owner_slot is None else str(b.owner_slot)
                    pid = "?" if b.param_id is None else str(b.param_id)
                    line = (f"{t:8.2f} #{b.handle & 0xFF:<3} {b.state_name:7} id {pid:>6} "
                            f"{KNOWN.get(b.param_id, ''):9} pos ({b.x:7.2f},{b.y:7.2f},{b.h:6.2f}) "
                            f"vel ({b.vx:6.2f},{b.vy:6.2f},{b.vh:6.2f}) |v| {b.speed:5.1f} "
                            f"meas {meas:>5} age {b.age:5.2f} owner {owner}")
                    if me:
                        d = math.hypot(b.x - me[0], b.y - me[1])
                        tc, miss = approach(b, me[0], me[1])
                        line += f" dist {d:5.1f} closest {tc:5.2f}s {miss:4.1f}m"
                    if a.raw:
                        raw = dict(rd.raw_list()).get(b.addr)
                        if raw:
                            words = [int.from_bytes(raw[o:o + 4], "little") for o in (0x80, 0x84, 0x88, 0x8C)]
                            line += " +80.." + " ".join(f"{w:08x}" for w in words)
                    print(line, flush=True)
                prev = seen
            time.sleep(max(0.0, 1.0 / a.hz - (time.perf_counter() - t0 - t)))
    except KeyboardInterrupt:
        pass
    finally:
        if log:
            log.close()


if __name__ == "__main__":
    main()
