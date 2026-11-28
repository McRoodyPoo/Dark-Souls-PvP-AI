"""Darkroot navigation (user 2026-11-27: "Since he is a forest hunter, he will need to learn the
layout of Darkroot Forest" - "Dont turn trees into walls though. Just things to remember to run
around when chasing the host").

The layout comes from the game's own navmesh, the one enemy AI walks on:
DATA/map/m12_00_00_00/m12_00_00_00.nvmbnd (a BND3 of 44 .nvm pieces). Read-only.

  .nvm (DS1): header ints [1, vertex count, vertex offset, triangle count, triangle offset, ...];
  vertices are 3 floats (x, up, z); triangles are 28 bytes: 3 vertex indices, 3 neighbour triangle
  indices (-1 = border), flags. Coordinates are map coordinates and equal the game's memory
  coordinates (verified 2026-11-27: entity 1200090 at (97.78, -5.13, 34.95) in both the MSB and
  live memory). Memory loc_x = x, loc_h = up, loc_y = z.

Pieces don't share vertices at their borders (T-junctions), so border edges of different pieces
that lie on one line and overlap are stitched together.

Trees and rocks are holes in the mesh, so paths go round them. Anything the mesh misses (he got
stuck pushing at it) is remembered as an obstacle (records/forest_obstacles.json): triangles near
it cost more, so later paths swing round it. Obstacles are only for chasing; the fighting code
never sees them as walls.
"""
from __future__ import annotations

import heapq
import json
import math
import struct
from pathlib import Path

DARKROOT = "m12_00_00_00"
GAME_MAP_DIR = Path.home() / "Games/Dark Souls Prepare to Die Edition/DATA/map"
OBSTACLE_FILE = Path(__file__).resolve().parent.parent / "records" / "forest_obstacles.json"

CELL = 4.0                 # spatial hash cell for point lookup (m)
STITCH_GAP = 0.25          # border edges this close (perpendicular) and...
STITCH_OVERLAP = 0.3       # ...overlapping this much get linked
STITCH_UP = 1.0            # ...at heights this close
LOCATE_UP = 3.0            # a point belongs to a triangle within this height of it
OBSTACLE_R = 1.2           # remembered obstacle: triangles within this get...
OBSTACLE_COST = 8.0        # ...this much extra cost per metre walked through them
AGENT_R = 0.4              # keep this far off mesh edges (trees, drops) at corners
STEEP = 1.2                # rise per metre: steeper triangles are drops - walk off them, never up
LADDER = 2.0               # steeper still: ladders / walls - he doesn't use ladders, never through
DROP_COST = 2.0            # going down a drop costs this much more per metre (fall damage)


def _read_bnd3(b: bytes) -> list[tuple[str, bytes]]:
    assert b[:4] == b"BND3", "not a BND3"
    fmt = b[0x0C]
    count = struct.unpack_from("<i", b, 0x10)[0]
    has_id, has_name, has_unc = fmt & 0x40, fmt & 0x20, fmt & 0x04
    hdr = 12 + (4 if has_id else 0) + (4 if has_name else 0) + (4 if has_unc else 0)
    out = []
    for i in range(count):
        o = 0x20 + i * hdr
        _f, size, off = struct.unpack_from("<iii", b, o)
        p = o + 12 + (4 if has_id else 0)
        name = ""
        if has_name:
            no = struct.unpack_from("<i", b, p)[0]
            name = b[no:b.index(b"\0", no)].decode("shift_jis", "replace")
        out.append((name, b[off:off + size]))
    return out


def _cross(ax, az, bx, bz):
    return ax * bz - az * bx


class NavMesh:
    def __init__(self, verts: list[tuple[float, float, float]], tris: list[tuple[int, int, int]],
                 nbrs: list[list[int]], flags: list[int], piece: list[int]):
        self.v, self.t, self.n, self.flags, self.piece = verts, tris, nbrs, flags, piece
        self.c = [tuple(sum(verts[i][k] for i in t) / 3 for k in range(3)) for t in tris]
        self.grid: dict[tuple[int, int], list[int]] = {}
        for ti, t in enumerate(tris):
            xs = [verts[i][0] for i in t]
            zs = [verts[i][2] for i in t]
            for gx in range(math.floor(min(xs) / CELL), math.floor(max(xs) / CELL) + 1):
                for gz in range(math.floor(min(zs) / CELL), math.floor(max(zs) / CELL) + 1):
                    self.grid.setdefault((gx, gz), []).append(ti)
        self.obstacles: list[tuple[float, float, float]] = []
        self.obstacle_file: Path | None = OBSTACLE_FILE       # None: remember in memory only (tests)
        self.extra = [0.0] * len(tris)
        self.links: dict[int, set[int]] = {}
        self._portals: dict = {}
        self.slope = []
        for t in tris:
            hs = [verts[i][1] for i in t]
            ps = [(verts[i][0], verts[i][2]) for i in t]
            span = max(math.dist(a, b) for a in ps for b in ps)
            self.slope.append((max(hs) - min(hs)) / max(span, 0.05))

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, map_name: str = DARKROOT, map_dir: Path = GAME_MAP_DIR) -> "NavMesh":
        raw = (map_dir / map_name / f"{map_name}.nvmbnd").read_bytes()
        verts, tris, nbrs, flags, piece = [], [], [], [], []
        for pi, (_name, d) in enumerate(_read_bnd3(raw)):
            _ver, nv, vo, nt, to = struct.unpack_from("<5i", d, 0)
            base_v, base_t = len(verts), len(tris)
            verts += [struct.unpack_from("<3f", d, vo + 12 * i) for i in range(nv)]
            for i in range(nt):
                a, b, c, n1, n2, n3, fl = struct.unpack_from("<6iI", d, to + 28 * i)
                tris.append((a + base_v, b + base_v, c + base_v))
                nbrs.append([x + base_t if x >= 0 else -1 for x in (n1, n2, n3)])
                flags.append(fl)
                piece.append(pi)
        mesh = cls(verts, tris, nbrs, flags, piece)
        mesh._stitch()
        return mesh

    def _edge(self, ti: int, k: int):
        t = self.t[ti]
        return self.v[t[k]], self.v[t[(k + 1) % 3]]

    def _stitch(self) -> None:
        """Link border edges of different pieces that lie on one line and overlap."""
        border = []
        cells: dict[tuple[int, int], list[int]] = {}
        for ti in range(len(self.t)):
            for k in range(3):
                if self.n[ti][k] == -1:
                    a, b = self._edge(ti, k)
                    idx = len(border)
                    border.append((ti, k, a, b))
                    mx, mz = (a[0] + b[0]) / 2, (a[2] + b[2]) / 2
                    cells.setdefault((math.floor(mx / CELL), math.floor(mz / CELL)), []).append(idx)
        for i, (ti, _k, a, b) in enumerate(border):
            dx, dz = b[0] - a[0], b[2] - a[2]
            ln = math.hypot(dx, dz)
            if ln < 1e-3:
                continue
            ux, uz = dx / ln, dz / ln
            mx, mz = (a[0] + b[0]) / 2, (a[2] + b[2]) / 2
            gx, gz = math.floor(mx / CELL), math.floor(mz / CELL)
            for cx in (gx - 1, gx, gx + 1):
                for cz in (gz - 1, gz, gz + 1):
                    for j in cells.get((cx, cz), ()):
                        if j <= i:
                            continue
                        tj, _kj, c, d = border[j]
                        if self.piece[tj] == self.piece[ti]:
                            continue
                        # perpendicular distance of c, d from line a-b, and heights
                        pc = abs(_cross(ux, uz, c[0] - a[0], c[2] - a[2]))
                        pd = abs(_cross(ux, uz, d[0] - a[0], d[2] - a[2]))
                        if pc > STITCH_GAP or pd > STITCH_GAP:
                            continue
                        sc = ux * (c[0] - a[0]) + uz * (c[2] - a[2])
                        sd = ux * (d[0] - a[0]) + uz * (d[2] - a[2])
                        lo, hi = max(0.0, min(sc, sd)), min(ln, max(sc, sd))
                        if hi - lo < STITCH_OVERLAP:
                            continue
                        if abs((a[1] + b[1]) / 2 - (c[1] + d[1]) / 2) > STITCH_UP:
                            continue
                        # the shared stretch is the portal between the two triangles
                        p0 = (a[0] + ux * lo, (a[1] + b[1]) / 2, a[2] + uz * lo)
                        p1 = (a[0] + ux * hi, (a[1] + b[1]) / 2, a[2] + uz * hi)
                        self.links.setdefault(ti, set()).add(tj)
                        self.links.setdefault(tj, set()).add(ti)
                        self._portals[(ti, tj)] = (p0, p1)
                        self._portals[(tj, ti)] = (p1, p0)

    def neighbours(self, ti: int):
        for k, nj in enumerate(self.n[ti]):
            if nj >= 0:
                yield nj
        yield from self.links.get(ti, ())

    def portal(self, ti: int, tj: int):
        """The shared edge (left, right as seen walking from ti into tj)."""
        for k, nj in enumerate(self.n[ti]):
            if nj == tj:
                a, b = self._edge(ti, k)
                return a, b
        return self._portals[(ti, tj)]

    # ------------------------------------------------------------------ queries
    def locate(self, x: float, z: float, up: float | None = None) -> int | None:
        """The triangle under (x, z) closest in height to `up` (None: any), or None (off the mesh)."""
        best, best_d = None, None
        for ti in self.grid.get((math.floor(x / CELL), math.floor(z / CELL)), ()):
            a, b, c = (self.v[i] for i in self.t[ti])
            d1 = _cross(b[0] - a[0], b[2] - a[2], x - a[0], z - a[2])
            d2 = _cross(c[0] - b[0], c[2] - b[2], x - b[0], z - b[2])
            d3 = _cross(a[0] - c[0], a[2] - c[2], x - c[0], z - c[2])
            if (d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0):
                continue
            h = self.height_at(ti, x, z)
            if up is not None and abs(h - up) > LOCATE_UP:
                continue
            dist = abs(h - up) if up is not None else 0.0
            if best is None or dist < best_d:
                best, best_d = ti, dist
        return best

    def height_at(self, ti: int, x: float, z: float) -> float:
        """Height of triangle ti's plane at (x, z) (its centre height if it's vertical)."""
        a, b, c = (self.v[i] for i in self.t[ti])
        det = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2])
        if abs(det) < 1e-9:
            return self.c[ti][1]
        l1 = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / det
        l2 = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / det
        return l1 * a[1] + l2 * b[1] + (1 - l1 - l2) * c[1]

    def nearest(self, x: float, z: float, up: float | None = None, radius: float = 6.0) -> int | None:
        """locate(), or else the triangle whose edge is closest (plan view) within `radius` (stood just
        off it, or in a hairline gap between pieces)."""
        ti = self.locate(x, z, up)
        if ti is not None:
            return ti
        best, best_d = None, radius
        r = math.ceil(radius / CELL)
        gx, gz = math.floor(x / CELL), math.floor(z / CELL)
        seen = set()
        for cx in range(gx - r, gx + r + 1):
            for cz in range(gz - r, gz + r + 1):
                for tj in self.grid.get((cx, cz), ()):
                    if tj in seen:
                        continue
                    seen.add(tj)
                    if up is not None and abs(self.c[tj][1] - up) > LOCATE_UP + 2.0:
                        continue
                    d = self._edge_dist(tj, x, z)
                    if d < best_d:
                        if up is not None:
                            # height at the closest point of the triangle (clamped plane height)
                            if abs(self.height_at(tj, x, z) - up) > LOCATE_UP and abs(self.c[tj][1] - up) > LOCATE_UP:
                                continue
                        best, best_d = tj, d
        return best

    def _edge_dist(self, ti: int, x: float, z: float) -> float:
        """Plan-view distance from (x, z) to triangle ti (0 inside)."""
        if self._in_tri(ti, x, z):
            return 0.0
        a, b, c = (self.v[i] for i in self.t[ti])
        best = math.inf
        for p, q in ((a, b), (b, c), (c, a)):
            ex, ez = q[0] - p[0], q[2] - p[2]
            ln2 = ex * ex + ez * ez
            f = 0.0 if ln2 < 1e-12 else max(0.0, min(1.0, ((x - p[0]) * ex + (z - p[2]) * ez) / ln2))
            best = min(best, math.hypot(x - (p[0] + ex * f), z - (p[2] + ez * f)))
        return best

    def components(self) -> list[int]:
        """Connected-component label per triangle."""
        lab = [-1] * len(self.t)
        k = 0
        for s in range(len(self.t)):
            if lab[s] >= 0:
                continue
            stack = [s]
            lab[s] = k
            while stack:
                u = stack.pop()
                for w in self.neighbours(u):
                    if lab[w] < 0:
                        lab[w] = k
                        stack.append(w)
            k += 1
        return lab

    # ------------------------------------------------------------------ obstacles (learned)
    def load_obstacles(self) -> None:
        try:
            pts = json.loads(self.obstacle_file.read_text())
        except (OSError, ValueError, AttributeError):
            pts = []
        for p in pts:
            self._mark(tuple(p))

    def remember_obstacle(self, x: float, z: float, up: float) -> bool:
        """Got stuck here: remember it. False if one is already remembered within OBSTACLE_R / 2."""
        if any(math.hypot(x - ox, z - oz) < OBSTACLE_R / 2 and abs(up - oup) < 3 for ox, oup, oz in self.obstacles):
            return False
        self._mark((x, up, z))
        path = self.obstacle_file
        if path is None:
            return True
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps([[round(a, 2) for a in o] for o in self.obstacles]))
            tmp.replace(path)
        except OSError:
            pass
        return True

    def _mark(self, o: tuple[float, float, float]) -> None:
        ox, oup, oz = o
        self.obstacles.append((ox, oup, oz))
        r = math.ceil((OBSTACLE_R + CELL) / CELL)
        gx, gz = math.floor(ox / CELL), math.floor(oz / CELL)
        seen = set()
        for cx in range(gx - r, gx + r + 1):
            for cz in range(gz - r, gz + r + 1):
                for tj in self.grid.get((cx, cz), ()):
                    if tj in seen:
                        continue
                    seen.add(tj)
                    cxx, cup, czz = self.c[tj]
                    if abs(cup - oup) < 3 and math.hypot(cxx - ox, czz - oz) < OBSTACLE_R:
                        self.extra[tj] = OBSTACLE_COST

    # ------------------------------------------------------------------ paths
    def _astar(self, s: int, g: int) -> list[int] | None:
        gc = self.c[g]
        h = lambda ti: math.dist(self.c[ti], gc)
        best = {s: 0.0}
        came = {}
        heap = [(h(s), 0.0, s)]
        while heap:
            _f, cost, u = heapq.heappop(heap)
            if u == g:
                out = [u]
                while u in came:
                    u = came[u]
                    out.append(u)
                return out[::-1]
            if cost > best.get(u, math.inf):
                continue
            for w in self.neighbours(u):
                sl = self.slope[w]
                if sl > LADDER or (sl > STEEP and self.c[w][1] > self.c[u][1] + 0.05):
                    continue                     # a ladder, or up a drop: not walkable
                step = math.dist(self.c[u], self.c[w])
                nc = cost + step * (1.0 + self.extra[w] + (DROP_COST if sl > STEEP else 0.0))
                if nc < best.get(w, math.inf):
                    best[w], came[w] = nc, u
                    heapq.heappush(heap, (nc + h(w), nc, w))
        return None

    def path(self, start: tuple[float, float, float], goal: tuple[float, float, float]):
        """Waypoints [(x, up, z), ...] from start to goal (both (x, up, z)), or None (no route /
        off the mesh). Corners are pulled tight (funnel algorithm on the corridor)."""
        s = self.nearest(start[0], start[2], start[1])
        g = self.nearest(goal[0], goal[2], goal[1])
        if s is None or g is None:
            return None
        if s == g:
            return [goal]
        corridor = self._astar(s, g)
        if corridor is None:
            return None
        portals = [(start, start)]
        for u, w in zip(corridor, corridor[1:]):
            a, b = self.portal(u, w)
            portals.append(self._shrink(*self._oriented(u, a, b)))
        portals.append((goal, goal))
        pts = self._funnel(portals)
        if all(self.visible(a, b) for a, b in zip(pts, pts[1:])):
            return pts[1:]
        # the funnel cut a corner somewhere (it can, with portals pulled in by AGENT_R): string-pull
        # the corridor's portal midpoints instead, keeping only straight legs that stay on the mesh
        chain = [start] + [tuple((l[k] + r[k]) / 2 for k in range(3)) for l, r in portals[1:-1]] + [goal]
        out, i = [start], 0
        while i < len(chain) - 1:
            j = i + 1
            while j + 1 < len(chain) and self.visible(chain[i], chain[j + 1]):
                j += 1
            out.append(chain[j])
            i = j
        return out[1:]

    def visible(self, a, b) -> bool:
        """Does the straight line a -> b (x, up, z) stay on the mesh? (walks the triangles it crosses)"""
        ax, az, dx, dz = a[0], a[2], b[0] - a[0], b[2] - a[2]
        ln = math.hypot(dx, dz)
        if ln < 1e-6:
            return True
        # legs start and end on portal edges: take the triangles a millimetre inside the leg, so the
        # start is the one the leg heads into (not the one behind that edge)
        e = 1e-3 / ln
        ti = self.nearest(ax + dx * e, az + dz * e, a[1], radius=1.0)
        goal = self.nearest(b[0] - dx * e, b[2] - dz * e, b[1], radius=1.0)
        if ti is None or goal is None:
            return False
        t_cur, prev = -1e-9, None
        for _ in range(4000):
            if ti == goal:
                return True
            best_t, best_k = None, None
            tv = self.t[ti]
            for k in range(3):
                p, q = self.v[tv[k]], self.v[tv[(k + 1) % 3]]
                ex, ez = q[0] - p[0], q[2] - p[2]
                den = _cross(dx, dz, ex, ez)
                if abs(den) < 1e-12:
                    continue
                t = _cross(p[0] - ax, p[2] - az, ex, ez) / den          # along a -> b
                u = _cross(p[0] - ax, p[2] - az, dx, dz) / den          # along the edge
                if (t > t_cur + 1e-7 and -1e-6 <= u <= 1 + 1e-6 and self.n[ti][k] != prev
                        and (best_t is None or t < best_t)):
                    best_t, best_k = t, k
            if best_t is None or best_t >= 1.0:
                # b lies in this triangle in plan view (maybe on another level): fine if goal is near
                return math.dist(self.c[ti], self.c[goal]) < 3.0
            nxt = self.n[ti][best_k]
            if nxt < 0:
                # a piece border: carry on through a stitched neighbour whose portal holds the crossing
                cx, cz = ax + dx * best_t, az + dz * best_t
                nxt = None
                for tj in self.links.get(ti, ()):
                    if tj != prev and self._in_tri(tj, cx, cz, slack=STITCH_GAP + 0.05):
                        nxt = tj
                        break
                if nxt is None:
                    # a hairline seam between pieces (no stitched link at this exact spot): the ground
                    # carries on just past it - look a little further along the line, same height
                    ln = math.hypot(dx, dz) or 1e-9
                    h = self.height_at(ti, cx, cz)
                    for step in (0.1, 0.2, 0.3):
                        qx, qz = cx + dx / ln * step, cz + dz / ln * step
                        tj = self.locate(qx, qz, h)
                        if tj is not None and tj != ti and abs(self.height_at(tj, qx, qz) - h) < 0.6:
                            nxt = tj
                            break
                if nxt is None:
                    return False
            prev, ti, t_cur = ti, nxt, best_t
        return False

    def _in_tri(self, ti: int, x: float, z: float, slack: float = 0.0) -> bool:
        a, b, c = (self.v[i] for i in self.t[ti])
        sign = 1.0 if _cross(b[0] - a[0], b[2] - a[2], c[0] - a[0], c[2] - a[2]) >= 0 else -1.0
        for p, q in ((a, b), (b, c), (c, a)):
            ex, ez = q[0] - p[0], q[2] - p[2]
            ln = math.hypot(ex, ez) or 1e-9
            if sign * _cross(ex, ez, x - p[0], z - p[2]) / ln < -slack:
                return False
        return True

    def _oriented(self, u: int, a, b):
        """(left, right) of a portal, walking out of triangle u."""
        cx, _cy, cz = self.c[u]
        mx, mz = (a[0] + b[0]) / 2, (a[2] + b[2]) / 2
        # walking direction centre -> portal midpoint; a is "left" if it's to the left of that
        if _cross(mx - cx, mz - cz, a[0] - cx, a[2] - cz) > 0:
            return a, b
        return b, a

    @staticmethod
    def _shrink(left, right):
        """Pull both ends of a portal in by AGENT_R (to its midpoint if it's narrower than that)."""
        dx, du, dz = (right[k] - left[k] for k in range(3))
        ln = math.hypot(dx, dz)
        if ln <= 2 * AGENT_R:
            mid = tuple((left[k] + right[k]) / 2 for k in range(3))
            return mid, mid
        f = AGENT_R / ln
        return ((left[0] + dx * f, left[1] + du * f, left[2] + dz * f),
                (right[0] - dx * f, right[1] - du * f, right[2] - dz * f))

    @staticmethod
    def _funnel(portals):
        """Simple stupid funnel algorithm (x/z plane). portals: [(left, right)], first and last are
        (start, start) and (goal, goal)."""
        def tri2(a, b, c):
            return _cross(b[0] - a[0], b[2] - a[2], c[0] - a[0], c[2] - a[2])

        pts = [portals[0][0]]
        apex, left, right = portals[0][0], portals[0][0], portals[0][1]
        ai = li = ri = 0
        i = 1
        while i < len(portals):
            pl, pr = portals[i]
            # tighten right side
            if tri2(apex, right, pr) >= 0:
                if apex == right or tri2(apex, left, pr) < 0:
                    right, ri = pr, i
                else:
                    pts.append(left)
                    apex, ai = left, li
                    left, right, li, ri = apex, apex, ai, ai
                    i = ai + 1
                    continue
            # tighten left side
            if tri2(apex, left, pl) <= 0:
                if apex == left or tri2(apex, right, pl) > 0:
                    left, li = pl, i
                else:
                    pts.append(right)
                    apex, ai = right, ri
                    left, right, li, ri = apex, apex, ai, ai
                    i = ai + 1
                    continue
            i += 1
        if pts[-1] != portals[-1][0]:
            pts.append(portals[-1][0])
        return pts
