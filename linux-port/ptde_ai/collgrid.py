"""Darkroot walkability from the game's own collision (user 2026-11-28: "his navigation just seems terrible in
general. He keeps getting caught on trees, rocks, and ledges trying to take the shortest path to me" ->
"Yes, rebuild it"). The navmesh is the enemies': no trees, no rocks, no floor on half the ground players
use, nothing about how far a ledge drops. The map collision (map/m12_00_00_00/h*.hkx, ptde_ai/hkx.py) is
what his body actually hits, so this grid is built from it:

- every collision triangle is sampled densely; points on gentle slopes (normal within WALK_DEG of up) are
  floor, steeper ones are walls / trunks / rock faces;
- the ground is cut into CELL_M cells; each cell keeps its floor LAYERS (heights, bridges above ground);
- a floor is blocked when a wall point or another floor sits at body height above it (BODY_LO_M..BODY_HI_M);
- moving to a neighbour cell is a step up to STEP_UP_M or a step down to DROP_SAFE_M; beyond that it's a drop,
  and a drop of FATAL_DROP_M or more (or onto nothing) is a fatal ledge;
- clearance: every floor knows how many cells it is from the nearest blocked / missing / fatal neighbour,
  and paths pay for coming close (CLEAR_CELLS), so they go round trees instead of grazing them.

Built once (~1 min) and cached in records/darkroot_grid.npz (rebuilt when hkx.py / this file change).
Objects with their own collision (some rocks) aren't in the map collision: recorded trails stand in for them.
"""
from __future__ import annotations

import hashlib
import heapq
import math
import struct
from pathlib import Path

import numpy as np

from .hkx import read_meshes

MAP_DIR = Path("/home/mcroodypoo/Games/Dark Souls Prepare to Die Edition/DATA/map/m12_00_00_00")
MSB_FILE = MAP_DIR.parent / "MapStudio" / "m12_00_00_01.msb"    # (the map as the game loads it with the DLC in)
CACHE = Path(__file__).resolve().parent.parent / "records" / "darkroot_grid.npz"
LEARNED_FILE = Path(__file__).resolve().parent.parent / "records" / "darkroot_blocked.json"
# The map's memory, kept over time (user 2026-11-28: "he should really have a memory for this map saved over time"):
# every step from one cell to the next that anyone actually walked (him, or the opponent) is a proven move, and
# a step he pushed at and didn't make (stuck, nobody near) a failed one. A move that's failed MEM_BLOCK_FAILS
# times and never been made is blocked; proven moves cost MEM_PROVEN_COST of normal, so paths follow the ways
# people really go (the collision misses railings, objects' own collision, odd geometry). records/darkroot_memory.json.
MEMORY_FILE = Path(__file__).resolve().parent.parent / "records" / "darkroot_memory.json"
MEM_BLOCK_FAILS = 2
MEM_PROVEN_COST = 0.7
MEM_UNWALKED_COST = 10.0  # ...and a step nobody's walked costs this much (user 2026-11-28: "He's got the recordings he
                          # should know exactly the path most likely to get himself to me" - at 1x the collision's
                          # shortcut over a railing beat the walked way round every time)
GENERAL_MAX_NODES = 150000   # the untested-ground search after the walked-ways one found nothing: this many cells
GOAL_NEAR_CELLS = 16      # a goal on floor he can't stand on: the nearest he can, within this many cells (4 m)...
GOAL_NEAR_UP_M = 3.0      # ...and this much height
PROVEN_FREE_CELLS = 8     # the walked-ways-only search: any ground within this of the start / goal (2 m) is allowed
PROVEN_DROP_M = 0.6       # ...and no step down bigger than this (the general search takes drops, if it comes to it)
WALKED_STEP_M = 0.8       # a step up someone has actually made (that exact cell-to-cell move) may be this high
WALKED_FLOOR_M = 0.45     # they stood within this of a floor in the grid: that floor (else a new one, at their height)
WALKED_UP_M = 0.75        # "walked at this height": within this of a height someone walked the cell at
MEM_SPAN_M = 1.0          # a failed step counts for the cells this far either side across it too
# Jump links (user 2026-11-28: "He's allowed to jump in chase mode" -> "Yes, add jumps"): where someone left the floor
# and landed on floor JUMP_MIN_M..JUMP_MAX_M away with a real gap between (no floor at all at those heights), that's
# a jump from take-off to landing - learnt from every player's movement, live and from the recordings, kept in the
# memory file. A landing more than JUMP_DOWN_MAX_M below is a fall, more than JUMP_UP_MAX_M above isn't a jump.
GROUND_TOL_M = 0.35       # a sample this close to a floor's height is on the ground
JUMP_MIN_M, JUMP_MAX_M = 1.2, 4.5
JUMP_UP_MAX_M, JUMP_DOWN_MAX_M = 0.5, 2.5
JUMP_AIR_MAX_MS = 1500    # in the air longer than this: not a jump
JUMP_COST = 1.3           # a jump's cost per cell of distance (a little dearer than walking it)

CELL_M = 0.25             # (was 0.5: user 2026-11-28 "maybe we need to increase the resolution of the grid" - at
                          # 0.5 a cell held two stair risers, the body band had to start at 0.75 and thin railings
                          # vanished; at 0.25 a cell holds about one riser)
SAMPLE_M = 0.1            # triangle sampling spacing
WALK_DEG = 50.0           # floor: normal within this of straight up
LAYER_MERGE_M = 0.25      # floor points within this of each other in a cell are one layer
MAX_LAYERS = 6
BODY_LO_M, BODY_HI_M = 0.45, 1.8   # a wall / ceiling in this band above a floor blocks it (from 0.75:
                                   # stair risers a cell or two up stood in a 0.45 band and blocked every step)
STEP_UP_M = 0.3           # walkable step up between neighbour cells (0.4 per 0.25 m cell = 58 deg: the path went straight
                          # up the rock's face; stairs rise ~0.2-0.25 a cell) (0.55 let the path climb a 0.5 m step onto the
                          # stairs from the side; the real way on is the 0.3 m step at the end)
DROP_SAFE_M = 2.5         # walkable step down (no fall damage worth avoiding)
NARROW_MIN = 4            # a floor with fewer same-height neighbours (of 8) than this is a perch: blocked
NARROW_UP_M = 0.45        # (same height: within this - stairs climb ~0.3-0.4 a cell)
RISE_M = 2.0              # a neighbour's floor up to this far above him: a step / wall that way, never a drop
FATAL_DROP_M = 10.0       # a drop this big (or onto nothing) kills
CLEAR_CELLS = 5           # paths pay extra within this many cells of a blocked / missing / fatal cell
CLEAR_COST = (6.0, 4.0, 2.5, 1.5, 0.7)   # extra cost per step at 1..5 cells (0.25-1.25 m) of clearance
HOLE_MAX_CELLS = 480      # a gap in the floor enclosed within this many cells is an object's hole (a rock,
                          # rubble with its own collision), not a cliff: an obstacle, not a fatal ledge
NONE = np.float32(np.nan)
HEUR_W = 3.0              # weighted A*: a little longer than shortest, far fewer cells looked at (1.5: 0.8 s worst on a 25 m hop)


GRID_VERSION = 9          # bump when the build / derive logic changes (constants below are in the key already)


def _source_hash() -> str:
    """The cache key: GRID_VERSION, the build constants and the hkx reader - not this whole file, so editing the
    memory / path code doesn't force a one-minute, 6 GB rebuild."""
    h = hashlib.sha1()
    h.update(repr((GRID_VERSION, CELL_M, SAMPLE_M, WALK_DEG, LAYER_MERGE_M, MAX_LAYERS, BODY_LO_M, BODY_HI_M,
                   STEP_UP_M, DROP_SAFE_M, FATAL_DROP_M, RISE_M, CLEAR_CELLS, CLEAR_COST,
                   HOLE_MAX_CELLS)).encode())
    h.update(Path(__file__).with_name("hkx.py").read_bytes())
    h.update(Path(__file__).with_name("msb.py").read_bytes())
    return h.hexdigest()[:12]


def _sample_points(V: np.ndarray, T: np.ndarray):
    """Dense points on every triangle: (x, up, z, is_floor)."""
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(B - A, C - A)
    nl = np.linalg.norm(n, axis=1)
    ok = nl > 1e-9
    A, B, C, n, nl = A[ok], B[ok], C[ok], n[ok], nl[ok]
    up = np.abs(n[:, 1]) / nl
    floor = (up >= math.cos(math.radians(WALK_DEG))) & (n[:, 1] > 0) | (up >= math.cos(math.radians(WALK_DEG))) & (n[:, 1] <= 0)
    # (collision winding isn't reliable: a near-horizontal triangle is floor either way)
    area = nl / 2
    pts, flags = [], []
    k = np.maximum(1, np.ceil(np.sqrt(area) / SAMPLE_M * 1.5)).astype(int)
    for kk in np.unique(k):
        sel = k == kk
        a, b, c, fl = A[sel], B[sel], C[sel], floor[sel]
        g = np.array([(i / kk, j / kk) for i in range(kk + 1) for j in range(kk + 1 - i)], dtype=np.float32)
        u, v = g[:, 0][None, :, None], g[:, 1][None, :, None]
        p = a[:, None, :] + u * (b - a)[:, None, :] + v * (c - a)[:, None, :]
        pts.append(p.reshape(-1, 3))
        flags.append(np.repeat(fl, len(g)))
    return np.concatenate(pts), np.concatenate(flags)


class CollGrid:
    def __init__(self, x0, z0, nx, nz, layers, blocked, clear, drops):
        self.x0, self.z0, self.nx, self.nz = x0, z0, nx, nz
        self.layers = layers          # (nx, nz, MAX_LAYERS) floor heights, nan = none
        self.blocked = blocked        # (nx, nz, MAX_LAYERS) bool
        self.clear = clear            # (nx, nz, MAX_LAYERS) int8: cells to the nearest bad cell (0 = bad)
        self.drops = drops            # (nx, nz, MAX_LAYERS) float32: worst drop to a neighbour (m), 99 = to nothing
        self.extra_floor: set = set() # (ix, iz) cells with walked ground the collision doesn't have
        self.learned_file: Path | None = None
        self.mem_ok: dict = {}        # ((ix, iz), (jx, jz)) -> times walked
        self.mem_bad: dict = {}       # ((ix, iz), (jx, jz)) -> times failed (stuck pushing that way)
        self.mem_file: Path | None = None
        self.mem_dirty = False
        self.jumps: dict = {}         # ((ix, iz), (jx, jz)) -> [count, take-off height, landing height]
        self._jump_from: dict = {}    # (ix, iz) -> [((jx, jz), ...)] for the path search
        self._track: dict = {}        # who -> (last sample, last grounded sample, airborne since)
        self.learned: list = []       # [[x, up, z], ...] spots he couldn't get onto (no progress toward them)
        self._nb: dict = {}           # neighbour lists, built on first use (cleared when the grid changes)
        self.mem_h = {}

    # ------------------------------------------------------------------ build / load
    @classmethod
    def load(cls, map_dir: Path = MAP_DIR, cache: Path | None = CACHE) -> "CollGrid":
        key = _source_hash()
        if cache is not None and cache.exists():
            try:
                z = np.load(cache)
                if str(z["key"]) == key:
                    return cls(float(z["x0"]), float(z["z0"]), int(z["nx"]), int(z["nz"]),
                               z["layers"], z["blocked"], z["clear"], z["drops"])
            except Exception:
                pass
        g = cls.build(map_dir)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, key=key, x0=g.x0, z0=g.z0, nx=g.nx, nz=g.nz, layers=g.layers,
                                blocked=g.blocked, clear=g.clear, drops=g.drops)
        return g

    @classmethod
    def build(cls, map_dir: Path = MAP_DIR) -> "CollGrid":
        V, T = [], []
        for f in cls._player_files(map_dir):
            for v, t in read_meshes(f):
                base = len(V)
                V += v
                T += [(a + base, b + base, c + base) for a, b, c in t]
        V = np.asarray(V, dtype=np.float32)
        T = np.asarray(T, dtype=np.int64)
        P, F = _sample_points(V, T)
        x0, z0 = float(P[:, 0].min()) - 1, float(P[:, 2].min()) - 1
        nx = int((P[:, 0].max() - x0) / CELL_M) + 2
        nz = int((P[:, 2].max() - z0) / CELL_M) + 2
        ix = ((P[:, 0] - x0) / CELL_M).astype(np.int64)
        iz = ((P[:, 2] - z0) / CELL_M).astype(np.int64)
        cell = ix * nz + iz
        layers = np.full((nx, nz, MAX_LAYERS), NONE, dtype=np.float32)
        # floor layers per cell: sort floor points by (cell, height), merge runs within LAYER_MERGE_M, keep
        # the top of each run (where he'd stand)
        fsel = F
        fc, fh = cell[fsel], P[fsel, 1]
        order = np.lexsort((fh, fc))
        fc, fh = fc[order], fh[order]
        new_run = np.ones(len(fc), dtype=bool)
        new_run[1:] = (fc[1:] != fc[:-1]) | (fh[1:] - fh[:-1] > LAYER_MERGE_M)
        run_id = np.cumsum(new_run) - 1
        run_cell = fc[new_run]
        # each run's height: its MEDIAN sample - where he stands on most of the cell - not its top (live 2026-11-28:
        # the next stair tread overlapped a cell by 2 cm and the cell read 0.4 m high; every cell on uneven ground
        # read high like that, so a 0.5 m curb beside the stairs looked like a 0.13 m step and the path went over it)
        starts = np.flatnonzero(new_run)
        lens = np.diff(np.append(starts, len(fc)))
        run_top = fh[starts + lens // 2].astype(np.float32)
        # per cell, keep the highest MAX_LAYERS runs (sorted ascending in storage)
        cnt = {}
        for rc, top in sorted(zip(run_cell.tolist(), run_top.tolist()), key=lambda t: (t[0], -t[1])):
            k = cnt.get(rc, 0)
            if k < MAX_LAYERS:
                layers[rc // nz, rc % nz, k] = top
                cnt[rc] = k + 1
        layers = np.sort(layers, axis=2)            # nan sorts last
        # blocked: a wall point, or another floor, in the body band above a floor
        blocked = np.zeros(layers.shape, dtype=bool)
        wc, wh = cell[~F], P[~F, 1]
        allc, allh = cell, P[:, 1]
        for L in range(MAX_LAYERS):
            fl = layers[:, :, L].reshape(-1)
            for cc, hh in ((wc, wh), (allc[F], allh[F])):
                base = fl[cc]
                hit = (hh > base + BODY_LO_M) & (hh < base + BODY_HI_M)
                bad = np.zeros(nx * nz, dtype=bool)
                bad[cc[hit]] = True
                blocked[:, :, L] |= bad.reshape(nx, nz)
        blocked &= ~np.isnan(layers)
        g = cls(x0, z0, nx, nz, layers, blocked, None, None)
        g._derive()
        g._fill_holes()
        g._derive()
        return g

    @staticmethod
    def _player_files(map_dir: Path) -> list[Path]:
        """The collision files solid for a player, per the map's part list (see msb.py); every h*.hkx if the
        list can't be read."""
        from . import msb
        try:
            names = msb.player_collision_models(MSB_FILE)
        except (OSError, ValueError, KeyError, struct.error):
            names = []
        area = Path(map_dir).name[1:3]                       # m12_00_00_00 -> "12"
        files = [Path(map_dir) / f"{n}A{area}.hkx" for n in names]
        files = sorted(f for f in files if f.exists())
        return files or sorted(Path(map_dir).glob("h*.hkx"))

    def _mark_narrow(self) -> None:
        """Perches too narrow for his body - a railing's top, a wall's top - are blocked: a floor needs at least
        NARROW_MIN of its 8 neighbours to be floor at about its height (NARROW_UP_M). Live 2026-11-28 the stairs'
        side railing (one cell wide, the stairs' height) was the path's way up; he slid along its outer face
        for a minute while the real stairs were the next strip over."""
        L, B = self.layers, self.blocked
        nx, nz = self.nx, self.nz
        count = np.zeros(L.shape, dtype=np.int8)
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dz == 0:
                    continue
                nb = np.full(L.shape, np.nan, dtype=np.float32)
                nbb = np.ones(L.shape, dtype=bool)
                xs = slice(max(dx, 0), nx + min(dx, 0)); xd = slice(max(-dx, 0), nx + min(-dx, 0))
                zs = slice(max(dz, 0), nz + min(dz, 0)); zd = slice(max(-dz, 0), nz + min(-dz, 0))
                nb[xd, zd] = L[xs, zs]
                nbb[xd, zd] = B[xs, zs]
                for k in range(MAX_LAYERS):
                    h = L[:, :, k][..., None]
                    near = (np.abs(nb - h) <= NARROW_UP_M) & ~nbb
                    count[:, :, k] += near.any(axis=2)
        narrow = (count < NARROW_MIN) & ~np.isnan(L)
        self.blocked |= narrow

    def _fill_holes(self) -> None:
        """Small enclosed gaps next to fatal-looking cells: objects' holes - floor them over, blocked."""
        done = set()
        fat = np.argwhere(self.drops >= FATAL_DROP_M)
        for ix, iz, k in fat.tolist():
            h = float(self.layers[ix, iz, k])
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                sx, sz = ix + dx, iz + dz
                if not (0 <= sx < self.nx and 0 <= sz < self.nz) or (sx, sz, round(h)) in done:
                    continue
                if self._has_floor_near(sx, sz, h):
                    continue
                comp, stack, closed = {(sx, sz)}, [(sx, sz)], True
                while stack:
                    cx, cz = stack.pop()
                    for ex, ez in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        q = (cx + ex, cz + ez)
                        if q in comp:
                            continue
                        if not (0 <= q[0] < self.nx and 0 <= q[1] < self.nz):
                            closed = False
                            continue
                        if self._has_floor_near(q[0], q[1], h):
                            continue
                        comp.add(q)
                        stack.append(q)
                        if len(comp) > HOLE_MAX_CELLS:
                            closed = False
                            stack = []
                            break
                for q in comp:
                    done.add((q[0], q[1], round(h)))
                if not closed:
                    continue
                for qx, qz in comp:
                    slot = np.where(np.isnan(self.layers[qx, qz]))[0]
                    if not len(slot):
                        continue
                    self.layers[qx, qz, slot[0]] = h
                    self.blocked[qx, qz, slot[0]] = True
                    self._resort(qx, qz)

    def _resort(self, ix, iz) -> None:
        """Layers ascending (nan last), blocked flags moved with them."""
        col = self.layers[ix, iz]
        o = np.argsort(np.where(np.isnan(col), np.inf, col), kind="stable")
        self.layers[ix, iz] = col[o]
        self.blocked[ix, iz] = self.blocked[ix, iz][o]

    def _has_floor_near(self, ix, iz, h) -> bool:
        col = self.layers[ix, iz]
        return bool(np.any((col >= h - FATAL_DROP_M) & (col <= h + STEP_UP_M)))

    def load_learned(self, path: Path = LEARNED_FILE) -> None:
        """Spots he couldn't get onto in earlier visits: blocked again."""
        import json
        self.learned_file = path
        try:
            self.learned = json.loads(path.read_text()) if path.exists() else []
        except (OSError, ValueError):
            self.learned = []
        cells = []
        for x, up, z in self.learned:
            c = self._block_at(x, up, z)
            if c:
                cells.append(c)
        self.rederive_around(cells)

    def _block_at(self, x, up, z):
        n = self.node(x, up, z, tol=0.6)
        if n is None or self.blocked[n]:
            return None
        self.blocked[n] = True
        self._nb.clear()
        return (n[0], n[1])

    def learn_blocked(self, x, up, z) -> bool:
        """No progress toward this spot (a step / ledge the collision says is walkable but isn't): blocked from now
        on, and kept in records/darkroot_blocked.json."""
        import json
        c = self._block_at(x, up, z)
        if c is None:
            return False
        self.rederive_around([c])
        self.learned.append([round(x, 2), round(up, 2), round(z, 2)])
        if self.learned_file is not None:
            try:
                self.learned_file.write_text(json.dumps(self.learned[-500:]))
            except OSError:
                pass
        return True

    # ------------------------------------------------------------------ memory (MEMORY_FILE)
    def load_memory(self, path: Path = MEMORY_FILE) -> int:
        import json
        self.mem_file = path
        try:
            d = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError):
            d = {}
        if d.get("cell") != CELL_M or d.get("x0") != round(self.x0, 3) or d.get("z0") != round(self.z0, 3):
            d = {}                                  # (another grid: the cells don't line up)
        self.mem_ok = {((a, b), (c, e)): n for a, b, c, e, n in d.get("ok", [])}
        # the heights people walked each cell at (half-metre steps): a switchback's flights lie beside / over each
        # other - "walked" has to mean walked on THIS floor (live 2026-11-28: the upper flight's steps vouched
        # for the ground under it and for 2.4 m drops off its side; his route dropped off it twice)
        self.mem_h = {}
        for a, b, hb in d.get("h4", []):         # (quarter-metre steps)
            self.mem_h.setdefault((a, b), set()).add(hb)
        self.mem_bad = {((a, b), (c, e)): n for a, b, c, e, n in d.get("bad", [])}
        self.jumps = {((a, b), (c, e)): [n, ha, hb] for a, b, c, e, n, ha, hb in d.get("jumps", [])}
        self._index_jumps()
        self._nb.clear()
        if self._unblock_walked():
            self._derive()
        return len(self.mem_ok) + len(self.mem_bad)

    def _unblock_walked(self) -> int:
        """Where people have stood is somewhere he can stand, whatever the grid's own rules made of it (user
        2026-11-28: "He's got the recordings he should know exactly the path"; live they stood on the rock and
        two cells of the walked way up it read "blocked" - too narrow, too near the rock's face - so there was
        no route and he stood at his spawn working that out, 14 s a try)."""
        # ...and where they stood with no floor in the grid at all - on a rock, a fallen pillar: placed objects,
        # whose collision isn't in the map's own - there's a floor now, at the height they stood (the rock they
        # stood on that day read 1 m lower than their feet: the rubble round it)
        n = 0
        for (ix, iz), hs in self.mem_h.items():
            if not (0 <= ix < self.nx and 0 <= iz < self.nz):
                continue
            for hb in hs:
                h = hb / 4
                col = self.layers[ix, iz]
                near = np.where(np.abs(col - h) <= WALKED_FLOOR_M)[0]
                if len(near):
                    for k in near:
                        if self.blocked[ix, iz, k]:
                            self.blocked[ix, iz, k] = False
                            n += 1
                    continue
                slot = np.where(np.isnan(col))[0]
                if len(slot):
                    col[slot[0]] = h
                    self.blocked[ix, iz, slot[0]] = False
                    self._resort(ix, iz)
                    self.extra_floor.add((ix, iz))
                    n += 1
        return n

    def save_memory(self) -> None:
        import json
        if self.mem_file is None or not self.mem_dirty:
            return
        self.mem_dirty = False
        try:
            self.mem_file.write_text(json.dumps({
                "cell": CELL_M, "x0": round(self.x0, 3), "z0": round(self.z0, 3),
                "ok": [[a[0], a[1], b[0], b[1], n] for (a, b), n in self.mem_ok.items()],
                "h4": [[c[0], c[1], hb] for c, hs in self.mem_h.items() for hb in sorted(hs)],
                "bad": [[a[0], a[1], b[0], b[1], n] for (a, b), n in self.mem_bad.items()],
                "jumps": [[a[0], a[1], b[0], b[1], v[0], round(v[1], 2), round(v[2], 2)]
                          for (a, b), v in self.jumps.items()]}))
        except OSError:
            pass

    def edge_blocked(self, a, b) -> bool:
        return self.mem_bad.get((a, b), 0) >= MEM_BLOCK_FAILS and self.mem_ok.get((a, b), 0) == 0

    def note_walk(self, p, q) -> None:
        """Someone walked from p to q ((x, up, z)): every cell-to-cell step on the way is a proven move."""
        a, b = self.cell(p[0], p[2]), self.cell(q[0], q[2])
        if a is None or b is None or a == b:
            return
        n = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        if n > 12:
            return                                  # (a teleport / respawn, not a walk)
        prev = a
        self.mem_h.setdefault(a, set()).add(round(p[1] * 4))
        for i in range(1, n + 1):
            c = (round(a[0] + (b[0] - a[0]) * i / n), round(a[1] + (b[1] - a[1]) * i / n))
            hc = p[1] + (q[1] - p[1]) * i / n
            self.mem_h.setdefault(c, set()).add(round(hc * 4))
            if 0 <= c[0] < self.nx and 0 <= c[1] < self.nz:
                kc = self.layer(c[0], c[1], hc, 0.5)
                if kc is not None and self.blocked[c[0], c[1], kc]:
                    self.blocked[c[0], c[1], kc] = False          # (someone's standing on it: not blocked)
                    self._nb.clear()
            if c != prev:
                key = (prev, c)
                if self.mem_ok.get(key, 0) == 0:
                    self._nb.clear()                # (a new proven move: neighbour costs change)
                    w = getattr(self, "_walked", None)
                    if w is not None:
                        w.add(prev); w.add(c)
                self.mem_ok[key] = min(self.mem_ok.get(key, 0) + 1, 1000)
                self.mem_dirty = True
                prev = c

    def _index_jumps(self) -> None:
        self._jump_from = {}
        for (a, b), v in self.jumps.items():
            self._jump_from.setdefault(a, []).append((b, v[1], v[2]))

    def grounded(self, q) -> bool:
        return self.floor_height(q[0], q[2], q[1], tol=GROUND_TOL_M) is not None

    def track(self, who, q, now) -> None:
        """One player's position sample (x, up, z): walks become proven moves (note_walk), a take-off and landing
        over a gap a jump link (see JUMP_*)."""
        st = self._track.get(who)
        on = self.grounded(q)
        if st is None:
            self._track[who] = (q, q if on else None, None if on else now)
            return
        last, ground, air_t = st
        if math.hypot(q[0] - last[0], q[2] - last[2]) < 0.25 and on == (air_t is None):
            return
        if on:
            if air_t is not None and ground is not None and now - air_t <= JUMP_AIR_MAX_MS:
                self._maybe_jump(ground, q)
            elif air_t is None and abs(q[1] - last[1]) < 1.5:
                self.note_walk(last, q)
            self._track[who] = (q, q, None)
        else:
            self._track[who] = (q, ground, air_t if air_t is not None else now)

    def _maybe_jump(self, a_xyz, b_xyz) -> bool:
        d = math.hypot(b_xyz[0] - a_xyz[0], b_xyz[2] - a_xyz[2])
        dh = b_xyz[1] - a_xyz[1]
        if not (JUMP_MIN_M <= d <= JUMP_MAX_M) or dh > JUMP_UP_MAX_M or dh < -JUMP_DOWN_MAX_M:
            return False
        a, b = self.cell(a_xyz[0], a_xyz[2]), self.cell(b_xyz[0], b_xyz[2])
        if a is None or b is None:
            return False
        lo, hi = min(a_xyz[1], b_xyz[1]) - DROP_SAFE_M, max(a_xyz[1], b_xyz[1]) + 0.5
        n = int(d / CELL_M)
        gap = False
        for i in range(1, n):
            t = i / n
            c = self.cell(a_xyz[0] + (b_xyz[0] - a_xyz[0]) * t, a_xyz[2] + (b_xyz[2] - a_xyz[2]) * t)
            if c is None:
                continue
            col = self.layers[c[0], c[1]]
            if not np.any((col >= lo) & (col <= hi)):
                gap = True                          # no floor anywhere near these heights: they flew over it
                break
        if not gap:
            return False
        v = self.jumps.get((a, b))
        if v is None:
            self.jumps[(a, b)] = [1, a_xyz[1], b_xyz[1]]
            self._index_jumps()
            self._nb.clear()
        else:
            v[0] += 1
        self.mem_dirty = True
        return True

    def note_fail(self, p, toward) -> bool:
        """Stuck at p pushing toward `toward` ((x, up, z) each): the step into the next cell that way failed.
        True when that move is now blocked."""
        a = self.cell(p[0], p[2])
        if a is None:
            return False
        dx, dz = toward[0] - p[0], toward[2] - p[2]
        ln = math.hypot(dx, dz)
        if ln < 1e-6:
            return False
        b = None
        for r in (CELL_M, CELL_M * 1.5, CELL_M * 2):
            c = self.cell(p[0] + dx / ln * r, p[2] + dz / ln * r)
            if c is not None and c != a:
                b = c
                break
        if b is None:
            return False
        # the same step, for the cells within MEM_SPAN_M either side across the push: what stopped him (a
        # railing, a wall) runs along there - live 2026-11-28 one railing took a stuck per 0.25 m cell
        sx, sz = b[0] - a[0], b[1] - a[1]
        px, pz = -sz, sx                         # across the push
        blocked = False
        span = int(round(MEM_SPAN_M / CELL_M))
        for k in range(-span, span + 1):
            ca, cb = (a[0] + px * k, a[1] + pz * k), (b[0] + px * k, b[1] + pz * k)
            key = (ca, cb)
            self.mem_bad[key] = self.mem_bad.get(key, 0) + 1
            if self.edge_blocked(ca, cb):
                blocked = True
        self.mem_dirty = True
        if blocked:
            self._nb.clear()
        return self.edge_blocked(a, b)

    def add_floor(self, x, up, z) -> bool:
        """Walked ground the collision doesn't have (an object's top): a floor here from now on."""
        c = self.cell(x, z)
        if c is None:
            return False
        k = self.layer(c[0], c[1], up, tol=0.6)
        if k is not None:
            if self.blocked[c[0], c[1], k]:
                self.blocked[c[0], c[1], k] = False     # someone stood here: not blocked
                self.extra_floor.add(c)
                return True
            return False
        col = self.layers[c[0], c[1]]
        slot = np.where(np.isnan(col))[0]
        if not len(slot):
            return False
        col[slot[0]] = up
        self.blocked[c[0], c[1], slot[0]] = False
        self._resort(c[0], c[1])
        self.extra_floor.add(c)
        self._nb.clear()
        return True

    def block_at(self, x, up, z, r_m: float = 0.5) -> list:
        """Something solid the collision doesn't have (an object): block the floors within r_m. Returns the
        cells changed (call rederive_around with them)."""
        c = self.cell(x, z)
        if c is None:
            return []
        r = int(math.ceil(r_m / CELL_M))
        out = []
        for ix in range(max(0, c[0] - r), min(self.nx, c[0] + r + 1)):
            for iz in range(max(0, c[1] - r), min(self.nz, c[1] + r + 1)):
                cx, cz = self.centre(ix, iz)
                if math.hypot(cx - x, cz - z) > r_m + CELL_M * 0.5 or (ix, iz) in self.extra_floor:
                    continue
                k = self.layer(ix, iz, up, tol=1.0)
                if k is not None and not self.blocked[ix, iz, k]:
                    self.blocked[ix, iz, k] = True
                    out.append((ix, iz))
        if out:
            self._nb.clear()
        return out

    def rederive_around(self, cells, r: int = CLEAR_CELLS + 2) -> None:
        """Redo drops / clearance in a window round these cells (after add_floor)."""
        if not cells:
            return
        xs = [c[0] for c in cells]; zs = [c[1] for c in cells]
        a0, a1 = max(0, min(xs) - 2 * r), min(self.nx, max(xs) + 2 * r + 1)
        b0, b1 = max(0, min(zs) - 2 * r), min(self.nz, max(zs) + 2 * r + 1)
        sub = CollGrid(0.0, 0.0, a1 - a0, b1 - b0, self.layers[a0:a1, b0:b1].copy(),
                       self.blocked[a0:a1, b0:b1].copy(), None, None)
        sub._derive()
        i0, i1 = (r if a0 > 0 else 0), (a1 - a0) - (r if a1 < self.nx else 0)
        j0, j1 = (r if b0 > 0 else 0), (b1 - b0) - (r if b1 < self.nz else 0)
        self._nb.clear()
        self.drops[a0 + i0:a0 + i1, b0 + j0:b0 + j1] = sub.drops[i0:i1, j0:j1]
        self.clear[a0 + i0:a0 + i1, b0 + j0:b0 + j1] = sub.clear[i0:i1, j0:j1]

    def _derive(self) -> None:
        """drops (worst drop to a neighbour) and clearance, per floor layer."""
        nx, nz = self.nx, self.nz
        L = self.layers
        drops = np.zeros(L.shape, dtype=np.float32)
        bad = np.isnan(L) | self.blocked
        beside_step = np.zeros(L.shape, dtype=bool)        # a floor too high to step onto right beside him: a wall
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = np.full(L.shape, np.nan, dtype=np.float32)
            xs = slice(max(dx, 0), nx + min(dx, 0)); xd = slice(max(-dx, 0), nx + min(-dx, 0))
            zs = slice(max(dz, 0), nz + min(dz, 0)); zd = slice(max(-dz, 0), nz + min(-dz, 0))
            nb[xd, zd] = L[xs, zs]
            for k in range(MAX_LAYERS):
                h = L[:, :, k][..., None]
                below = np.where(nb <= h + STEP_UP_M, nb, np.nan)      # floors he could step / fall to
                top = np.nanmax(np.where(np.isnan(below), -np.inf, below), axis=2)
                d = np.where(np.isinf(top), 99.0, h[..., 0] - top)
                # a floor rising above him there (stairs going up, a raised ledge): he can't fall that way - it's
                # a step or a wall, not a drop (live 2026-11-28 the foot of the stairs read as a fatal ledge -
                # the step up skipped, the basin 30 m below counted - and the guard pushed him off the stairs)
                rises = np.any((nb > h + STEP_UP_M) & (nb <= h + RISE_M), axis=2)
                d = np.where(rises, 0.0, d)
                # ...and unless he can also just walk that way at his own level, it's a wall beside him
                level = np.any((nb >= h - STEP_UP_M) & (nb <= h + STEP_UP_M), axis=2)
                beside_step[:, :, k] |= rises & ~level & ~np.isnan(h[..., 0])
                # nothing below him there but something above (a wall, a tower, an overhang): a wall, not the void -
                # only an empty column (or real floor far below, like the basin) is a drop (live 2026-11-28 the
                # foot of the tower read as a fatal ledge and the guard shoved him off the stairs' bottom)
                above_only = np.isinf(top) & np.any(nb > h + STEP_UP_M, axis=2)
                d = np.where(above_only, 0.0, d)
                drops[:, :, k] = np.maximum(drops[:, :, k], np.where(np.isnan(h[..., 0]), 0, d))
        self.drops = drops
        fatal = drops >= FATAL_DROP_M
        badc = bad | fatal
        clear = np.where(badc, 0, CLEAR_CELLS + 1).astype(np.int8)
        for r in range(1, CLEAR_CELLS + 1):
            # a cell r away from a bad one (any layer) - dilate the bad mask
            m = badc.any(axis=2)
            grown = m.copy()
            for _ in range(r):
                g2 = grown.copy()
                g2[1:, :] |= grown[:-1, :]; g2[:-1, :] |= grown[1:, :]
                g2[:, 1:] |= grown[:, :-1]; g2[:, :-1] |= grown[:, 1:]
                grown = g2
            for k in range(MAX_LAYERS):
                c = clear[:, :, k]
                c[(c > r) & grown] = r
        # beside a step too high to take (a curb, a low wall, a rock's foot): clearance 1, like beside any wall -
        # paths keep off it and straight legs don't graze it (live 2026-11-28 the stairs' 0.5 m side curb wasn't
        # "blocked", so nothing kept him off it and he ran along pushing into it)
        clear[beside_step & (clear > 1)] = 1
        m = beside_step.any(axis=2)
        g2 = m.copy()
        g2[1:, :] |= m[:-1, :]; g2[:-1, :] |= m[1:, :]
        g2[:, 1:] |= m[:, :-1]; g2[:, :-1] |= m[:, 1:]
        for k in range(MAX_LAYERS):
            c = clear[:, :, k]
            c[(c > 2) & g2] = 2
        self.clear = clear

    # ------------------------------------------------------------------ queries
    def cell(self, x: float, z: float):
        ix, iz = int((x - self.x0) / CELL_M), int((z - self.z0) / CELL_M)
        if 0 <= ix < self.nx and 0 <= iz < self.nz:
            return ix, iz
        return None

    def centre(self, ix, iz):
        return self.x0 + (ix + 0.5) * CELL_M, self.z0 + (iz + 0.5) * CELL_M

    def layer(self, ix, iz, up, tol=1.0):
        """The floor layer in this cell nearest `up` within tol, or None."""
        best, bd = None, tol
        for k in range(MAX_LAYERS):
            h = self.layers[ix, iz, k]
            if not np.isnan(h) and abs(h - up) <= bd:
                best, bd = k, abs(h - up)
        return best

    def node(self, x, up, z, tol=1.0):
        c = self.cell(x, z)
        if c is None:
            return None
        k = self.layer(c[0], c[1], up, tol)
        return None if k is None else (c[0], c[1], k)

    def floor_height(self, x, z, up, tol=1.0):
        n = self.node(x, up, z, tol)
        return None if n is None else float(self.layers[n])

    def walkable(self, n) -> bool:
        return n is not None and not self.blocked[n] and self.drops[n] < FATAL_DROP_M

    def fatal_near(self, x, up, z, r_m: float):
        """Distance (m) to the nearest fatal-ledge floor cell within r_m at about this height, or None."""
        c = self.cell(x, z)
        if c is None:
            return None
        r = int(math.ceil(r_m / CELL_M))
        best = None
        for ix in range(max(0, c[0] - r), min(self.nx, c[0] + r + 1)):
            for iz in range(max(0, c[1] - r), min(self.nz, c[1] + r + 1)):
                k = self.layer(ix, iz, up, tol=2.0)
                if k is None or self.drops[ix, iz, k] < FATAL_DROP_M:
                    continue
                cx, cz = self.centre(ix, iz)
                d = math.hypot(cx - x, cz - z)
                if d <= r_m and (best is None or d < best):
                    best = d
        return best

    def fatal_nearest(self, x, up, z, r_m: float):
        """(distance, (lx, lz)) to the nearest fatal-ledge cell within r_m at about this height, or None."""
        c = self.cell(x, z)
        if c is None:
            return None
        r = int(math.ceil(r_m / CELL_M))
        a0, a1 = max(0, c[0] - r), min(self.nx, c[0] + r + 1)
        b0, b1 = max(0, c[1] - r), min(self.nz, c[1] + r + 1)
        L, D = self.layers[a0:a1, b0:b1], self.drops[a0:a1, b0:b1]
        m = ((np.abs(L - up) <= 2.0) & (D >= FATAL_DROP_M)).any(axis=2)
        if not m.any():
            return None
        ii, jj = np.nonzero(m)
        xs = self.x0 + (ii + a0 + 0.5) * CELL_M
        zs = self.z0 + (jj + b0 + 0.5) * CELL_M
        d = np.hypot(xs - x, zs - z)
        k = int(np.argmin(d))
        return (float(d[k]), (float(xs[k]), float(zs[k]))) if d[k] <= r_m else None

    def in_map(self, x, up, z) -> bool:
        """Any floor within 3 m of this height here (this is Darkroot's ground, not the arena above it)."""
        c = self.cell(x, z)
        return c is not None and bool(np.any(np.abs(self.layers[c[0], c[1]] - up) <= 3.0))

    def was_walked(self, ix, iz, h) -> bool:
        """Someone has walked this cell at about this height (the map's memory)."""
        hs = self.mem_h.get((ix, iz))
        return bool(hs) and any(abs(hb / 4 - h) <= WALKED_UP_M for hb in hs)

    def walked_cells(self) -> set:
        """Every cell someone has walked through (the map's memory: recordings + live)."""
        w = getattr(self, "_walked", None)
        if w is None or getattr(self, "_walked_of", None) is not self.mem_ok:
            w = set()
            for a, b in self.mem_ok:
                w.add(a); w.add(b)
            self._walked, self._walked_of = w, self.mem_ok
        return w

    def neighbours(self, n):
        nb = self._nb.get(n)
        if nb is None:
            nb = self._nb[n] = list(self._neighbours(n))
        return nb

    def _neighbours(self, n, proven=None):
        """proven = (walked cells, start cell, goal cell): only moves between cells people have walked through
        (and a drop only where someone dropped), except within PROVEN_FREE_CELLS of the start or the goal."""
        ix, iz, k = n
        h = self.layers[n]
        if proven is not None:
            walked, sc, gc = proven
            free_a = (max(abs(ix - sc[0]), abs(iz - sc[1])) <= PROVEN_FREE_CELLS
                      or max(abs(ix - gc[0]), abs(iz - gc[1])) <= PROVEN_FREE_CELLS)
        for b, ha, hb in self._jump_from.get((ix, iz), ()):
            if abs(ha - h) > 0.6:
                continue
            kb = self.layer(b[0], b[1], hb, tol=0.6)
            if kb is None:
                continue
            m = (b[0], b[1], kb)
            if self.blocked[m] or self.drops[m] >= FATAL_DROP_M:
                continue
            yield m, math.hypot(b[0] - ix, b[1] - iz) * JUMP_COST
        for dx, dz, cost in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                             (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)):
            jx, jz = ix + dx, iz + dz
            if not (0 <= jx < self.nx and 0 <= jz < self.nz):
                continue
            best = None
            for j in range(MAX_LAYERS):
                hj = self.layers[jx, jz, j]
                if np.isnan(hj) or self.blocked[jx, jz, j]:
                    continue
                # (a step someone has made - this exact move, in the map's memory - is a step, up to WALKED_STEP_M)
                up_ok = WALKED_STEP_M if self.mem_ok.get(((ix, iz), (jx, jz)), 0) else STEP_UP_M
                if -DROP_SAFE_M <= hj - h <= up_ok and (best is None or abs(hj - h) < abs(self.layers[jx, jz, best] - h)):
                    best = j
            if best is None:
                continue
            m = (jx, jz, best)
            if self.drops[m] >= FATAL_DROP_M:
                continue                            # never step onto a fatal ledge's lip
            if dx and dz and not self.mem_ok.get(((ix, iz), (jx, jz)), 0):
                # no cutting corners: a diagonal step only where both straight steps beside it are steps he can
                # take too, and lead on to the same floor (live 2026-11-28: "any floor within 1 m there" let the
                # path step diagonally over the stairs' 0.4 m side curb - he pushed at it for minutes)
                hj = self.layers[m]
                if not (self._side_ok(ix + dx, iz, h, hj) and self._side_ok(ix, iz + dz, h, hj)):
                    continue
            if self.edge_blocked((ix, iz), (jx, jz)):
                continue                            # (the map's memory: tried, never made)
            if proven is not None:
                if h - self.layers[m] > PROVEN_DROP_M:
                    continue                        # (no drops on the walked ways: stairs and slopes down)
                if not free_a and not (self.was_walked(ix, iz, h) and self.was_walked(jx, jz, self.layers[m])):
                    continue
            c = self.clear[m]
            extra = CLEAR_COST[c - 1] if 1 <= c <= len(CLEAR_COST) else 0.0
            w = cost * (1.0 + extra)
            if self.mem_ok.get(((ix, iz), (jx, jz)), 0):
                w *= MEM_PROVEN_COST                # (walked before: the way people really go)
            elif self.mem_ok:
                w *= MEM_UNWALKED_COST              # (nobody's walked it: only when no walked way will do)
            yield m, w

    def _side_ok(self, jx, jz, h, hj) -> bool:
        """A floor in cell (jx, jz) he can step to from height h and on from to height hj (see _neighbours)."""
        for j in range(MAX_LAYERS):
            hs = self.layers[jx, jz, j]
            if np.isnan(hs) or self.blocked[jx, jz, j]:
                continue
            if -DROP_SAFE_M <= hs - h <= STEP_UP_M and -DROP_SAFE_M <= hj - hs <= STEP_UP_M:
                return True
        return False

    def path(self, start, goal, max_nodes: int = 40000, general: bool = False):
        """Cell-centre waypoints [(x, up, z)] from start to goal ((x, up, z) each), smoothed; None: no way."""
        s = self.node(*start, tol=1.5)
        g = self.node(*goal, tol=1.5)
        if s is None or g is None:
            return None
        # them on something he can't stand on by the grid (a wall's top, a rock, a narrow perch - live 2026-11-28
        # they stood on one and, with no route TO a blocked cell, he planned nothing and stood at his spawn for
        # 35 s): the nearest ground he can reach beside it. The same for where he stands himself.
        if self.blocked[g] or self.drops[g] >= FATAL_DROP_M:
            g = self._nearest_usable(g) or g
        if self.blocked[s]:
            s = self._nearest_usable(s, r=4) or s
        # the way players go first (user 2026-11-28: "We will make him at least as good at navigating as a player";
        # live he took the grid's own shortcuts - over a stairs' side curb, off a 2 m drop - and stuck on each):
        # only cells people have walked through; untested ground only when there's no such way
        if self.mem_h and not general:
            r = self._astar(s, g, max_nodes, (self.walked_cells(), s[:2], g[:2]))
            if r is not None:
                return r
            max_nodes = min(max_nodes, GENERAL_MAX_NODES)     # (no walked way: don't spend 7 s more on "no way")
        return self._astar(s, g, max_nodes, None)

    def _nearest_usable(self, n, r: int = GOAL_NEAR_CELLS):
        """The closest floor to node n he can stand on (not blocked, not a fatal lip), within r cells; walked
        ground first."""
        ix, iz, k = n
        h = float(self.layers[n])
        best = None
        for jx in range(max(0, ix - r), min(self.nx, ix + r + 1)):
            for jz in range(max(0, iz - r), min(self.nz, iz + r + 1)):
                for j in range(MAX_LAYERS):
                    hj = self.layers[jx, jz, j]
                    if np.isnan(hj) or self.blocked[jx, jz, j] or self.drops[jx, jz, j] >= FATAL_DROP_M:
                        continue
                    dh = abs(float(hj) - h)
                    if dh > GOAL_NEAR_UP_M:
                        continue
                    d = math.hypot(jx - ix, jz - iz) * CELL_M + dh + (0.0 if self.was_walked(jx, jz, hj) else 1.0)
                    if best is None or d < best[0]:
                        best = (d, (jx, jz, j))
        return best[1] if best else None

    def _astar(self, s, g, max_nodes, proven):
        gx, gz, _ = g
        hfun = lambda n: math.hypot(n[0] - gx, n[1] - gz)
        best = {s: 0.0}
        came = {}
        heap = [(hfun(s), 0.0, s)]
        seen = 0
        while heap:
            _f, cost, u = heapq.heappop(heap)
            if u == g:
                out = [u]
                while u in came:
                    u = came[u]
                    out.append(u)
                return self._smooth(out[::-1], proven[0] if proven is not None else None)
            if cost > best.get(u, math.inf):
                continue
            seen += 1
            if seen > max_nodes:
                return None
            for w, c in (self.neighbours(u) if proven is None else self._neighbours(u, proven)):
                nc = cost + c
                if nc < best.get(w, math.inf):
                    best[w], came[w] = nc, u
                    heapq.heappush(heap, (nc + hfun(w) * HEUR_W, nc, w))
        return None

    def _line_ok(self, a, b, walked=None) -> bool:
        """Every cell on the straight line a -> b (nodes) is walkable at clearance >= 2, heights flowing."""
        (ax, az, ak), (bx, bz, _bk) = a, b
        n = max(abs(bx - ax), abs(bz - az)) * 2
        h = self.layers[a]
        prevc = (ax, az)
        if n == 0:
            return abs(float(self.layers[b]) - float(h)) <= STEP_UP_M   # (same cell: same floor only)
        for i in range(1, n + 1):
            t = i / n
            cx, cz = round(ax + (bx - ax) * t), round(az + (bz - az) * t)
            k = self.layer(cx, cz, h, tol=STEP_UP_M + 0.05)
            if k is None:
                return False
            if walked is not None and not self.was_walked(cx, cz, self.layers[cx, cz, k]):
                return False                        # (a walked-ways path: straight legs stay on walked ground)
            if (cx, cz) != prevc and self.edge_blocked(prevc, (cx, cz)):
                return False
            prevc = (cx, cz)
            m = (cx, cz, k)
            if self.blocked[m] or self.drops[m] >= FATAL_DROP_M or self.clear[m] < 2:
                return False
            h = self.layers[m]
        return abs(float(self.layers[b]) - float(h)) <= STEP_UP_M + 0.05     # (ends on b's floor)

    def _smooth(self, nodes, walked=None):
        """String-pull the cell path, keeping only straight legs that stay walkable with clearance."""
        out, i = [nodes[0]], 0
        while i < len(nodes) - 1:
            j = len(nodes) - 1
            while j > i + 1 and not self._line_ok(nodes[i], nodes[j], walked):
                j -= 1
            out.append(nodes[j])
            i = j
        pts = []
        prev = out[0]
        for n in out[1:]:
            x, z = self.centre(n[0], n[1])
            if ((prev[0], prev[1]), (n[0], n[1])) in self.jumps:
                pts.append((x, float(self.layers[n]), z, "jump"))   # (a jump link: land here)
            else:
                pts.append((x, float(self.layers[n]), z))
            prev = n
        return pts

    def visible(self, a, b) -> bool:
        """A straight walk a -> b ((x, up, z) each) stays walkable with clearance."""
        na, nb = self.node(*a, tol=1.5), self.node(*b, tol=1.5)
        return na is not None and nb is not None and self._line_ok(na, nb)
