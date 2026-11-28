"""Learn the ways up off the Darkroot navmesh from every recorded fight (user 2026-11-28: "Look at all
the times I came up here and have him learn from it").

Goes through recordings/*.jsonl.gz, follows the opponent's position on every tick the bot was summoned
in Darkroot, and keeps each stretch where they left the mesh's floor (a rock, the little path up) with
the approach before it - the same thing the live chase keeps (ForestChase.ascents / learn_trail). Writes
records/forest_trails.json, which the chase walks when they're up where the mesh has no floor.

  .venv/bin/python tools/mine_forest_trails.py            # all recordings
  .venv/bin/python tools/mine_forest_trails.py --dry-run  # just count
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ptde_ai import forest as F          # noqa: E402
from ptde_ai.navmesh import NavMesh      # noqa: E402


def main() -> None:
    dry = "--dry-run" in sys.argv
    mesh = NavMesh.load()
    mesh.obstacle_file = None
    ch = F.ForestChase(mesh)
    before = len(ch.saved)
    files = sorted((ROOT / "recordings").glob("*.jsonl.gz"))
    n_up, n_files = 0, 0
    for f in files:
        pts: list = []
        try:
            lines = gzip.open(f, "rt").readlines()
        except (OSError, EOFError):
            continue
        in_forest = False
        for line in lines:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            e = d.get("e")
            if not e or d.get("self_type") != 2 or e.get("loc_h") is None:
                continue
            ee = (e["loc_x"], e["loc_h"], e["loc_y"])
            if mesh.nearest(ee[0], ee[2], ee[1], radius=12.0) is None:
                continue                         # (the arena platform, or another map)
            in_forest = True
            if pts and math.dist(ee, pts[-1][:3]) < F.TRAIL_STEP_M:
                continue
            if pts and math.dist(ee, pts[-1][:3]) > 6.0:
                for a in ch.ascents(pts):
                    n_up += ch.learn_trail(a)
                pts = []
            pts.append((ee[0], ee[1], ee[2], ch.on_floor(ee)))
        for a in ch.ascents(pts):
            n_up += ch.learn_trail(a)
        n_files += in_forest
    print(f"{n_files} recordings in Darkroot, {n_up} ways up found; "
          f"{len(ch.saved)} kept (was {before}) after merging the same entry and top")
    if not dry:
        ch.trail_file.write_text(json.dumps(ch.saved))
        print(f"wrote {ch.trail_file}")


if __name__ == "__main__":
    main()
