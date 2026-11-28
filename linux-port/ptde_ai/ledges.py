"""Fatal ledges in Darkroot (user 2026-11-28: "He died from walking off a ledge. The ledges are fatal and he
should always be careful with ledges. In fact, he should do whatever it takes to ensure he does not get too
close to ledges, and if he does, he should make deadly sure he isn't between the ledge and the opponent").

Live that day the opponent slot flipped to a player 190 m away on the arena platform, the chase had no
route and headed straight at them, and he walked off the drop at (287, -110): -3 m to below -20 in 1.5 s.

The ledges come from the navmesh: its border edges (no neighbour, not stitched to another piece) where
there's no floor just past them - minus the small holes round trees and rocks, which have floor all round
a little further out. On top of those, every fall he takes is remembered (records/forest_falls.json).

The navmesh doesn't cover all the ground a player can stand on (the fall above started 6 m off it, on
ground it has no floor for at all, like the rock in the trail fix), so off the mesh the only ground he
trusts is where someone has walked: within TRAIL_SAFE_M of a recorded trail (forest.py: the opponent's
this visit, and the saved ones). Off the mesh anywhere else, he heads straight back onto known ground.

guard() is the last thing to touch his inputs in Darkroot, whoever drove that tick (the forest chase or the
brain):
  1. a step / sprint / roll that ends off the floor or within LEDGE_MIN_M of a ledge is turned along it or
     away from it (a roll with nowhere safe to go isn't pressed);
  2. within LEDGE_SAFE_M of a ledge, any push toward it is taken out and he's pushed back inland;
  3. a ledge within LEDGE_BETWEEN_M behind him with the opponent on the inland side: he circles round
     them to the side away from the ledge (only an attack pressed that tick keeps its stick);
  4. an "opponent" that can't be the one in Darkroot with him (OPP_FAR_UP_M up / down, or OPP_FAR_M away
     and not on Darkroot ground): he stands still. (believable(): user 2026-11-28 "Bot king can't find me
     if I'm not near him" - live he stood still with the user 73 m off, 9 m up, in the forest; the 190 m
     "opponent" this was for was on the arena platform, 254 m up.)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .gamepad import CIRCLE, MIDDLE, R1, R2

FALL_FILE = Path(__file__).resolve().parent.parent / "records" / "forest_falls.json"

OUT_M = 0.7               # past a border edge: floor here (within EDGE_UP_M) = a seam, not a ledge
EDGE_UP_M = 1.0
FATAL_DROP_M = 5.0        # floor this little below past the edge (or any above it): not a fatal ledge
                          # (user 2026-11-28: "We just need to worry about fatal ledges, not every single ledge")
HOLE_MAX_M = 8.0          # ...floor within this on the far side and both sides = a hole (tree / rock)
TRAIL_SAFE_M = 0.9        # off the mesh: this close to a recorded trail point (and TRAIL_UP_M) is safe
TRAIL_UP_M = 1.5
CELL = 4.0
NEAR_UP_M = 3.0           # a ledge counts for him within this height
LEDGE_MIN_M = 0.6         # never end a roll closer than this (a step only needs floor where it lands)
CORRIDOR_M = 4.0          # mesh borders on both sides within this (stairs, bridges): no push / get-round -
                          # live the first build froze him on the stairs (both railings read as ledges)
LEDGE_SAFE_M = 2.0        # inside this: no push toward it, pushed back inland
LEDGE_BETWEEN_M = 4.0     # a ledge this close behind him, opponent inland: get round them
LOOK_WALK_M = 1.5         # where this tick's push takes him, looked at this far ahead...
LOOK_SPRINT_M = 3.0       # ...at a sprint
ROLL_M = 3.2              # a roll's length
OPP_FAR_M = 60.0
OPP_FAR_UP_M = 25.0
SAFE_BELOW_M = 9.0        # (with the collision grid) floor this far below counts as somewhere to step: not fatal
FALL_DROP_M = 8.0         # his height falling this much in FALL_MS: a fall - remember where it started
                          # (was 4: a hop down to a lower floor isn't a fatal ledge; the grid knows real drops)
FALL_MS = 1500


def _seg_point(px, pz, ax, az, bx, bz):
    dx, dz = bx - ax, bz - az
    L2 = dx * dx + dz * dz
    t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((px - ax) * dx + (pz - az) * dz) / L2))
    return ax + t * dx, az + t * dz


class Ledges:
    def __init__(self, mesh, fall_file: Path | None = FALL_FILE, grid=None):
        self.mesh = mesh
        self.grid = grid              # collgrid.CollGrid: the game's collision - real floors and real drops
                                      # (fatal ledges only); without it, the navmesh guesses below
        from .navmesh import CELL as _MCELL
        self._mcell = _MCELL
        self.edges: list[tuple[float, float, float, float, float]] = []    # ax, az, bx, bz, up
        linked = set()
        for ti, others in getattr(mesh, "links", {}).items():
            linked.add(ti)
        for ti in (range(len(mesh.t)) if grid is None else ()):
            for k in range(3):
                if mesh.n[ti][k] != -1:
                    continue
                a, b = mesh._edge(ti, k)
                if self._is_ledge(ti, a, b):
                    self.edges.append((a[0], a[2], b[0], b[2], (a[1] + b[1]) / 2))
        self.fall_file = fall_file
        self.falls: list[tuple[float, float, float]] = []
        try:
            if fall_file is not None and fall_file.exists():
                self.falls = [tuple(f) for f in json.loads(fall_file.read_text())]
        except (OSError, ValueError):
            self.falls = []
        for x, up, z in self.falls:
            self._add_fall_edge(x, up, z)
        self._index()
        self.h_hist: list[tuple[float, float, float, float]] = []
        self.said: dict[str, float] = {}
        self.trail_src = None                       # callable -> [(x, up, z), ...] (forest.py trails)
        self._tgrid: dict[tuple[int, int], list] = {}
        self._tcount = -1

    # ------------------------------------------------------------------ walked ground
    def _trails(self) -> None:
        pts = list(self.trail_src()) if self.trail_src is not None else []
        if len(pts) == self._tcount:
            return
        self._tcount, self._tgrid = len(pts), {}
        for q in pts:
            self._tgrid.setdefault((math.floor(q[0] / 2.0), math.floor(q[2] / 2.0)), []).append(q)

    def believable(self, p, e) -> bool:
        """Can e be the one in Darkroot with him? Not OPP_FAR_UP_M above / below him (the arena platform is
        254 m up); further than OPP_FAR_M only when they're on Darkroot ground (the mesh, or a trail)."""
        if e is None or p is None:
            return False
        up, eu = p.raw.get("loc_h"), e.raw.get("loc_h")
        if up is None or eu is None:
            return True
        if abs(eu - up) > OPP_FAR_UP_M:
            return False
        if math.hypot(e.loc_x - p.loc_x, e.loc_y - p.loc_y) <= OPP_FAR_M:
            return True
        return (self.mesh.nearest(e.loc_x, e.loc_y, eu, radius=8.0) is not None
                or self.walked(e.loc_x, e.loc_y, eu, r=3.0))

    def walked(self, x, z, up, r=TRAIL_SAFE_M) -> bool:
        """Someone walked here (a recorded trail point within r, at about this height)."""
        self._trails()
        gx, gz = math.floor(x / 2.0), math.floor(z / 2.0)
        for cx in (gx - 1, gx, gx + 1):
            for cz in (gz - 1, gz, gz + 1):
                for q in self._tgrid.get((cx, cz), ()):
                    if abs(q[1] - up) <= TRAIL_UP_M and math.hypot(q[0] - x, q[2] - z) <= r:
                        return True
        return False

    def _back_heading(self, x, z, up):
        """Toward the nearest known ground: the mesh's floor, or a trail point."""
        best = None
        ti = self.mesh.nearest(x, z, up, radius=10.0)
        if ti is not None:
            cx, cz = self.mesh.c[ti][0], self.mesh.c[ti][2]
            best = (math.hypot(cx - x, cz - z), cx, cz)
        self._trails()
        gx, gz = math.floor(x / 2.0), math.floor(z / 2.0)
        for cx in range(gx - 3, gx + 4):
            for cz in range(gz - 3, gz + 4):
                for q in self._tgrid.get((cx, cz), ()):
                    if abs(q[1] - up) <= TRAIL_UP_M:
                        d = math.hypot(q[0] - x, q[2] - z)
                        if best is None or d < best[0]:
                            best = (d, q[0], q[2])
        return None if best is None else math.atan2(best[1] - x, best[2] - z)

    # ------------------------------------------------------------------ the map
    def _floor(self, x, z, up, tol=EDGE_UP_M) -> bool:
        if self.grid is not None:
            return self.grid.floor_height(x, z, up, tol=tol) is not None
        m = self.mesh
        ti = m.locate(x, z, up)
        if ti is None:
            ti = m.nearest(x, z, up, radius=0.3)
        return ti is not None and abs(m.height_at(ti, x, z) - up) <= tol

    def _is_ledge(self, ti, a, b) -> bool:
        cx, cz = self.mesh.c[ti][0], self.mesh.c[ti][2]
        mx, mz, up = (a[0] + b[0]) / 2, (a[2] + b[2]) / 2, (a[1] + b[1]) / 2
        ex, ez = b[0] - a[0], b[2] - a[2]
        L = math.hypot(ex, ez)
        if L < 1e-6:
            return False
        nx, nz = ez / L, -ex / L                    # a normal; point it away from the triangle
        if nx * (mx - cx) + nz * (mz - cz) < 0:
            nx, nz = -nx, -nz
        ox, oz = mx + nx * OUT_M, mz + nz * OUT_M
        if self._floor(ox, oz, up):
            return False                            # floor just past it: a seam between pieces
        for qx, qz in ((ox, oz), (mx + nx * 2.0, mz + nz * 2.0)):
            for h in self._column(qx, qz):
                if h > up - FATAL_DROP_M:
                    return False                    # a step down, a bank, or higher ground (a wall): survivable
        # a hole (tree, rock): floor again beyond it - on the far side and to both sides
        for dx, dz in ((nx, nz), (-nz, nx), (nz, -nx)):
            if not any(self._floor(ox + dx * r, oz + dz * r, up, tol=2.0)
                       for r in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, HOLE_MAX_M)):
                return True
        return False

    def _column(self, x, z):
        """Heights of every floor the mesh has at (x, z), any level."""
        m = self.mesh
        out = []
        for ti in m.grid.get((math.floor(x / self._mcell), math.floor(z / self._mcell)), ()):
            if m._in_tri(ti, x, z):
                out.append(m.height_at(ti, x, z))
        return out

    def _add_fall_edge(self, x, up, z) -> None:
        self.edges.append((x - 0.5, z, x + 0.5, z, up))
        self.edges.append((x, z - 0.5, x, z + 0.5, up))

    def _index(self) -> None:
        self.egrid: dict[tuple[int, int], list[int]] = {}
        for i, (ax, az, bx, bz, _u) in enumerate(self.edges):
            for gx in range(math.floor(min(ax, bx) / CELL), math.floor(max(ax, bx) / CELL) + 1):
                for gz in range(math.floor(min(az, bz) / CELL), math.floor(max(az, bz) / CELL) + 1):
                    self.egrid.setdefault((gx, gz), []).append(i)

    def nearest(self, x, z, up, radius=8.0):
        """(distance, (lx, lz)) to the nearest ledge within radius (and NEAR_UP_M in height), or None."""
        best = None
        if self.grid is not None:
            best = self.grid.fatal_nearest(x, up, z, radius)       # (remembered falls: the edges below)
        r = math.ceil(radius / CELL)
        gx, gz = math.floor(x / CELL), math.floor(z / CELL)
        seen = set()
        for cx in range(gx - r, gx + r + 1):
            for cz in range(gz - r, gz + r + 1):
                for i in self.egrid.get((cx, cz), ()):
                    if i in seen:
                        continue
                    seen.add(i)
                    ax, az, bx, bz, u = self.edges[i]
                    if abs(u - up) > NEAR_UP_M:
                        continue
                    lx, lz = _seg_point(x, z, ax, az, bx, bz)
                    d = math.hypot(x - lx, z - lz)
                    if d <= radius and (best is None or d < best[0]):
                        best = (d, (lx, lz))
        return best

    def safe(self, x, z, up, margin=LEDGE_MIN_M) -> bool:
        """Walked ground (a trail), or floor here with no ledge within margin."""
        if self.walked(x, z, up):
            return True
        if self.grid is not None:
            # only fatal drops count (user 2026-11-28): floor up to SAFE_BELOW_M below is fine to step down to
            # (live 2026-11-28 a 2.2 m drop between stair flights read as "no floor": "turned along the ledge"
            # every second, pinned at the top for a minute with the grid's route going right down it)
            # ...and "fatal" is for the HP he has now: no drop the fall-damage log says would cost that much or
            # more (user 2026-11-28; falldamage.py) - at full HP up to SAFE_BELOW_M, hurt a lot less
            below = min(SAFE_BELOW_M, getattr(self, "safe_below", SAFE_BELOW_M))
            if self.grid.floor_height(x, z, up - (below - 1.0) / 2, tol=(below + 1.0) / 2) is None:
                return False
        elif not self._floor(x, z, up, tol=2.0):
            return False
        n = self.nearest(x, z, up, radius=margin + 0.5)
        return n is None or n[0] >= margin

    # ------------------------------------------------------------------ falls
    def watch_fall(self, x, z, up, now) -> str | None:
        self.h_hist = [h for h in self.h_hist if now - h[0] <= FALL_MS] + [(now, x, z, up)]
        top = max(self.h_hist, key=lambda h: h[3])
        if top[3] - up >= FALL_DROP_M:
            self.h_hist = []
            fx, fz, fu = top[1], top[2], top[3]
            if any(math.hypot(fx - a, fz - c) < 1.0 for a, _b, c in self.falls):
                return None
            self.falls.append((round(fx, 2), round(fu, 2), round(fz, 2)))
            self._add_fall_edge(fx, fu, fz)
            self._index()
            try:
                if self.fall_file is not None:
                    self.fall_file.parent.mkdir(parents=True, exist_ok=True)
                    self.fall_file.write_text(json.dumps(self.falls))
            except OSError:
                pass
            return f"fell from ({fx:.1f}, {fz:.1f}) at height {fu:.1f}: remembered as a fatal ledge"
        return None

    # ------------------------------------------------------------------ the guard
    def _say(self, key, msg, now, every=3000):
        if now - self.said.get(key, -1e12) >= every:
            self.said[key] = now
            return msg
        return None

    def guard(self, p, e, pad, steer, cam_yaw, now, on_trail=False) -> str | None:
        """Make this tick's pad safe from ledges (see the module doc). Returns a log line."""
        held = getattr(self, "_b_prev", False)
        try:
            return self._guard(p, e, pad, steer, cam_yaw, now, on_trail, held)
        finally:
            # B held into this tick (a sprint) stays held: letting it go is a roll tap - live 2026-11-28 the
            # guard dropped B mid-sprint and he forward-rolled in neutral. Only a fresh press is a roll.
            if held and not pad.buttons & CIRCLE and getattr(self, "_b_want", False):
                pad.buttons |= CIRCLE
            self._b_prev = bool(pad.buttons & CIRCLE)

    def _guard(self, p, e, pad, steer, cam_yaw, now, on_trail, held) -> str | None:
        self._b_want = bool(pad.buttons & CIRCLE)
        fresh_b = self._b_want and not held
        x, z = p.loc_x, p.loc_y
        up = p.raw.get("loc_h")
        if up is None:
            return None
        fd = getattr(self, "falldmg", None)
        m2 = None
        if fd is not None:
            m2 = fd.watch(x, z, up, p.hp, now)      # (everywhere - a fall off the map's edge is the one that counts)
            # (a step down has to leave him standing: 0.5 m short of the drop that would cost all he has)
            self.safe_below = max(1.0, fd.fatal_drop(p.hp, now) - 0.5)
        in_map = (self.grid.in_map(x, up, z) if self.grid is not None
                  else self.mesh.nearest(x, z, up, radius=12.0) is not None)
        if not in_map and not self.walked(x, z, up, r=3.0):
            return m2                               # (not in Darkroot: nothing here is this map)
        msg = self.watch_fall(x, z, up, now) or m2
        if on_trail:
            return msg                              # (walking their trail: their footsteps are the ground)
        if not self._floor(x, z, up, tol=2.0) and not self.walked(x, z, up, r=2.0):
            # off the mesh where nobody's walked: straight back onto known ground, nothing else
            h = self._back_heading(x, z, up)
            if h is not None:
                pad.lx, pad.ly = steer.stick_for_heading(h, cam_yaw)
            pad.buttons &= ~(CIRCLE | R1 | R2)
            return msg or self._say("off", "off the navmesh where nobody's walked: back onto known ground", now)
        if e is not None:
            eu = e.raw.get("loc_h", up)
            if not self.believable(p, e):
                pad.lx = pad.ly = MIDDLE
                pad.buttons &= ~CIRCLE
                return msg or self._say("far", f"our opponent reads {math.hypot(e.loc_x - x, e.loc_y - z):.0f} m "
                                        f"away ({eu - up:+.0f} m up): not walking off after them - standing still", now)
        sx, sy = (pad.lx - MIDDLE) / (MIDDLE - 1), (MIDDLE - pad.ly) / (MIDDLE - 1)
        mag = min(1.0, math.hypot(sx, sy))
        attacking = bool(pad.buttons & (R1 | R2))
        near = self.nearest(x, z, up, radius=LEDGE_BETWEEN_M + 1.0)
        if near is not None and self.walked(x, z, up, r=1.5):
            near = None                             # (on walked ground by the mesh's edge: not a ledge here)
        if near is not None and self._corridor(x, z, up, near):
            near = None                             # (stairs / a bridge: the floor check below keeps him on)
        # 3. between the ledge and them: get round them, away from it
        if near is not None and near[0] < LEDGE_BETWEEN_M and e is not None and not attacking:
            lx, lz = near[1]
            nx, nz = x - lx, z - lz
            nL = math.hypot(nx, nz) or 1e-6
            nx, nz = nx / nL, nz / nL                # away from the ledge
            ox, oz = e.loc_x - x, e.loc_y - z
            oL = math.hypot(ox, oz)
            if (oL < 10.0 and (ox * nx + oz * nz) / max(oL, 1e-6) > 0.3
                    and abs(e.raw.get("loc_h", up) - up) <= 2.0):     # (on his level: not one below him)
                best = None
                for sgn in (1.0, -1.0):
                    a = sgn * math.radians(70.0)
                    rx, rz = x - e.loc_x, z - e.loc_y
                    tx = e.loc_x + rx * math.cos(a) - rz * math.sin(a)
                    tz = e.loc_y + rx * math.sin(a) + rz * math.cos(a)
                    if not self._floor(tx, tz, up, tol=2.0):
                        continue
                    n2 = self.nearest(tx, tz, up, radius=8.0)
                    score = n2[0] if n2 else 8.0
                    if best is None or score > best[0]:
                        best = (score, tx, tz)
                if best is not None:
                    hx, hz = best[1] - x + nx * 1.5, best[2] - z + nz * 1.5
                else:
                    hx, hz = nx, nz
                pad.lx, pad.ly = steer.stick_for_heading(math.atan2(hx, hz), cam_yaw)
                if fresh_b and not self._roll_safe(x, z, up, math.atan2(hx, hz)):
                    pad.buttons &= ~CIRCLE
                return msg or self._say("between", f"ledge {near[0]:.1f} m behind him with them inland: "
                                        "getting round them, away from it", now)
        if mag < 0.2:
            if fresh_b and near is not None and near[0] < 2.0:
                pad.buttons &= ~CIRCLE              # (a backstep: straight back, maybe toward it)
                return msg or self._say("backstep", "no backstep this close to a ledge", now)
            return msg
        # the heading this tick's stick sends him (inverse of steer.stick_for_heading)
        rel = math.atan2(sx, sy)
        h = cam_yaw + steer.offset + rel / steer.sign
        ux, uz = math.sin(h), math.cos(h)
        changed = None
        # 1. a roll: its end has to be safe, else the nearest safe direction, else no roll
        if fresh_b and not self._roll_safe(x, z, up, h):
            alt = self._safe_heading(x, z, up, h, ROLL_M)
            if alt is None:
                pad.buttons &= ~CIRCLE
                changed = "no roll: nowhere safe to roll to (ledge)"
            else:
                h = alt
                ux, uz = math.sin(h), math.cos(h)
                changed = "roll turned away from the ledge"
        # 1. a step / sprint: where it takes him has to be safe
        look = LOOK_SPRINT_M if pad.buttons & CIRCLE else LOOK_WALK_M
        if not self.safe(x + ux * look, z + uz * look, up, margin=0.0):
            alt = self._safe_heading(x, z, up, h, look, margin=0.0)
            if alt is None:
                if self.safe(x + ux * 0.6, z + uz * 0.6, up, margin=0.0):
                    pad.buttons &= ~CIRCLE          # (floor right ahead, none further: walk, don't sprint)
                    return msg or self._say("walk", "floor only just ahead: walking, not sprinting", now)
                pad.lx = pad.ly = MIDDLE
                pad.buttons &= ~CIRCLE
                return msg or self._say("stop", "no floor ahead in any direction: stopping", now)
            h = alt
            ux, uz = math.sin(h), math.cos(h)
            changed = changed or "turned along the ledge, not off it"
        # 2. too close: nothing toward it, pushed back inland
        if near is not None and near[0] < LEDGE_SAFE_M - 0.8:
            lx, lz = near[1]
            nx, nz = x - lx, z - lz
            nL = math.hypot(nx, nz) or 1e-6
            nx, nz = nx / nL, nz / nL
            toward = ux * nx + uz * nz
            if toward < 0:
                ux, uz = ux - toward * nx, uz - toward * nz
            push = (LEDGE_SAFE_M - 0.8 - near[0]) / (LEDGE_SAFE_M - 0.8) * 1.5
            ux, uz = ux + nx * push, uz + nz * push
            h = math.atan2(ux, uz)
            changed = changed or f"{near[0]:.1f} m from a ledge: pushed back inland"
        if changed:
            pad.lx, pad.ly = steer.stick_for_heading(h, cam_yaw, magnitude=max(mag, 0.6))
            return msg or self._say(changed[:12], changed, now)
        return msg

    def back_blocked(self, p, e) -> bool:
        """No way round to their back: behind them and both sides of them aren't safe ground (narrow
        stairs, a ledge path) - see brain.BLOCKED_*."""
        up = p.raw.get("loc_h")
        eu = e.raw.get("loc_h", up)
        if up is None or math.hypot(e.loc_x - p.loc_x, e.loc_y - p.loc_y) > 8.0:
            return False
        if (self.grid.in_map(p.loc_x, up, p.loc_y) if self.grid is not None
                else self.mesh.nearest(p.loc_x, p.loc_y, up, radius=12.0) is not None) is False:
            return False                            # (not in Darkroot)
        r = e.rotation_raw if hasattr(e, "rotation_raw") else e.raw.get("rotation", 0.0)
        fx, fz = -math.sin(r), -math.cos(r)         # their facing
        rx, rz = fz, -fx
        spots = [(-fx * 1.3, -fz * 1.3), (rx * 1.3, rz * 1.3), (-rx * 1.3, -rz * 1.3)]
        return not any(self.safe(e.loc_x + dx, e.loc_y + dz, eu, margin=0.3) for dx, dz in spots)

    def roll_ok(self, p, h) -> bool:
        up = p.raw.get("loc_h")
        return up is None or self._roll_safe(p.loc_x, p.loc_y, up, h)

    def _roll_safe(self, x, z, up, h) -> bool:
        for f in (0.5, 1.0):
            if not self.safe(x + math.sin(h) * ROLL_M * f, z + math.cos(h) * ROLL_M * f, up):
                return False
        return True

    def _corridor(self, x, z, up, near) -> bool:
        """Mesh borders on both sides of him within CORRIDOR_M (stairs, a bridge, a path)."""
        if self.grid is not None:
            return False                         # (the collision's ledges are real drops: no guessing)
        lx, lz = near[1]
        ax, az = lx - x, lz - z
        aL = math.hypot(ax, az) or 1e-6
        ax, az = ax / aL, az / aL
        for r in (1.0, 2.0, 3.0, CORRIDOR_M):
            px, pz = x - ax * r, z - az * r      # straight across from the nearest one
            if not self._floor(px, pz, up, tol=2.0):
                return True                      # (no floor on the other side: a border there too)
        return False

    def _safe_heading(self, x, z, up, h, dist, margin=LEDGE_MIN_M):
        for off in (20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            a = h + math.radians(off)
            ok = all(self.safe(x + math.sin(a) * dist * f, z + math.cos(a) * dist * f, up, margin)
                     for f in (0.5, 1.0))
            if ok:
                return a
        return None
