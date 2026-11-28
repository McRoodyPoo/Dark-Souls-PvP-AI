"""Fill records/fall_damage.jsonl from every recording (user 2026-11-28: "He should log every bit of fall damage
he's ever taken"): his position and HP each tick, replayed through falldamage.FallDamage.watch. Max HP isn't in
the recordings: the most HP he had in that file stands in for it.

  .venv/bin/python tools/mine_fall_damage.py            # all recordings (starts the log afresh)
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ptde_ai.falldamage import FallDamage, LOG_FILE       # noqa: E402


def rows(path):
    try:
        with gzip.open(path, "rt") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    break
                p = r.get("p")
                if isinstance(p, dict) and "loc_h" in p and "hp" in p and "t" in r:
                    yield r["t"], p["loc_x"], p["loc_y"], p["loc_h"], p["hp"]
    except (OSError, EOFError):
        return


def main():
    LOG_FILE.unlink(missing_ok=True)
    fd = FallDamage()
    for f in sorted(glob.glob(str(ROOT / "recordings" / "*.jsonl.gz"))):
        data = list(rows(f))
        if not data:
            continue
        mx = max(d[4] for d in data)
        fd.max_hp_fn = lambda mx=mx: mx
        fd._max_hp_t = -1e12
        fd._stand = fd._fall = fd._landed = None
        fd._hist = []
        last_t = None
        for t, x, z, up, hp in data:
            if last_t is not None and (t - last_t > 1000 or t < last_t):
                fd._stand = fd._fall = fd._landed = None          # (a gap: another fight / a reload)
                fd._hist = []
            last_t = t
            msg = fd.watch(x, z, up, hp, t)
            if msg:
                print(Path(f).name, msg)
    print(f"{len(fd.falls)} falls -> {LOG_FILE}")
    for d in (2, 3, 4, 5, 6, 8, 10, 12):
        print(f"  a {d} m drop: {fd.predict(d, 1980):.0f} HP (of 1980)")
    for hp in (1980, 1000, 500, 200, 100):
        print(f"  at {hp} HP: no drop of {fd.fatal_drop(hp, 0):.1f} m or more")


if __name__ == "__main__":
    main()
