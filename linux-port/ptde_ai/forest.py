"""Chasing the host through Darkroot (user 2026-11-27: he's a Forest Hunter now - "he will need to
learn the layout of Darkroot Forest" / "Dont turn trees into walls though. Just things to remember to
run around when chasing the host").

When he's on the Darkroot navmesh (not on the arena platform) and the target is far, or close but
round a tree / over a drop, this drives the pad along a navmesh path (ptde_ai/navmesh.py) instead of
the fighting brain. Close with a straight run to them, it hands back to the brain.

Running into something the mesh doesn't know (pushing the stick, not moving) gets it remembered as
an obstacle a step ahead of him; the path is replanned round it, now and on every later visit.

Every forest visit is logged to records/forest_visits.jsonl (where he spawned, his own type/team,
how long the chase took, where he got stuck, where the fights were) so we learn where people fight.
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

from .gamepad import CIRCLE, R3
from .steer import heading

VISIT_LOG = Path(__file__).resolve().parent.parent / "records" / "forest_visits.jsonl"

HANDOFF_M = 6.0           # within this, with a straight run to them on the mesh: the brain fights
REACH_M = 1.0             # a waypoint this close (plan view) is reached
WP_PROGRESS_M = 0.3       # closer to the next grid waypoint by this...
WP_NO_PROGRESS_MS = 3000  # ...within this, or that waypoint is marked impassable (for this run only)
WP_NOT_THEM_M = 3.0       # never with them this close to him or to the waypoint (their body blocks, not a wall)
GRID_REACH_M = 0.35       # ...on a collision-grid path (cell by cell: a step up only works from the right cell -
                          # live 2026-11-28 the cell before the stairs' first step counted as reached 1 m out, he
                          # went for the step from the wrong spot (0.75 m up), and paced along the stairs' side)
REPLAN_MS = 1000          # replan at least this often...
GRID_REPLAN_MS = 3000     # ...on a collision-grid route (re-planned every second it flipped between two near-equal
                          # routes and he skidded back and forth - live 2026-11-28 from the spawn)
JUMP_TAKEOFF_M = 0.45     # leave the ground this close before the take-off point (on the way to the landing)
JUMP_RELEASE_MS = 40      # B up this long (a game frame and a bit)...
JUMP_TAP_MS = 120         # ...then down this long: PTDE's running jump
B_MIN_MS = 400            # sprint's B stays down / up at least this long once changed (quick down-up = a roll)
LOOKAHEAD_NEAR_M = 0.6    # ...beyond this only with a straight walkable run to it
LOOKAHEAD_SPRINT_M = 3.0  # ...and this far at a sprint, with a clear straight run to it
TRACK_AHEAD_N = 40        # his place on the route: the nearest of its first this-many waypoints (10 m of cells)
TRACK_UP_M = 1.5          # ...at about his height (not the flight of stairs above / below)
LOOKAHEAD_M = 1.2         # on a grid path, steer at the furthest waypoint this close
SHARP_TURN_DEG = 70.0     # a turn sharper than this: at a walk, not a sprint (a sprint's turn is an arc - SKID_TURN_DPS)
SKID_TURN_DPS = 420.0     # at a sprint the chase's stick turns at most this fast (the brain's own no-skid limit)
TARGET_MOVED_M = 3.0      # ...or when they've moved this far from where the path ends
PLAN_STALE_M = 15.0       # a background plan is still taken unless they've moved this far since it began (3 m:
                          # live 2026-11-28 a 1.3 s plan was always 3+ m stale with them running, every plan was
                          # thrown away and he stayed on their old trail, stuck, for a minute)
SPRINT_M = 9.0            # sprint (hold B) while they're further than this...
SPRINT_STAMINA = 50       # ...and stamina allows (keep some for the fight)
GRID_SPRINT_M = 2.0       # on a collision-grid path (stairs, round rocks): sprint from this close (user 2026-11-28:
GRID_SPRINT_STAMINA = 20  # "he should be sprinting up and down the stairs" - he walked them at ~0.4 m/s)
STUCK_MS = 1200           # pushing this long...
STUCK_MOVE_M = 0.5        # ...and moved less than this = stuck on something
OBSTACLE_AHEAD_M = 0.8    # the obstacle is remembered this far ahead of him
UNLOCK_GAP_MS = 1500      # locked on: tap R3 (unlock) at most this often - chasing runs unlocked
ON_MESH_UP = 3.0          # he's "on the forest mesh" within this height of it
SIDESTEP_MS = 700         # stuck again: step sideways this long (alternating sides), then carry on
BACKSTEP_MS = 400         # stuck on the trail up on a rock: back the way he came this long instead
GIVE_UP_MS = 25000        # no closer to them in this long: let the brain have a go (straight at them)
GIVE_UP_FOR_MS = 8000     # ...for this long
FIGHT_LOG_MS = 2000       # while the brain fights: log where, this often
# Their trail up to where the mesh doesn't go (user 2026-11-28: "he should know how to get up here" - the
# user stood on a rock 2 m above the floor, 1.5 m from him, and he ran into its side for over a minute:
# the navmesh is the enemies' and has no floor there at all, and at 1.5 m the brain had him anyway).
# They walked up, so their trail is the way: during a visit he keeps the opponent's trail (a point every
# TRAIL_STEP_M); when they're OFF_FLOOR_M above / below any floor the mesh has, he takes the mesh to the
# last point of their trail that was on it, then walks the trail on to them. Trails that leave the mesh
# are kept in records/forest_trails.json for the next visit.
TRAIL_STEP_M = 0.5
TRAIL_KEEP = 600          # points of the live trail kept (~300 m)
OFF_FLOOR_M = 1.0         # this far above / below the mesh's floor (or no floor near): off the mesh
UNDER_FLOOR_M = 2.0       # ...but below it, only past this (the mesh floats over the ground on slopes)
TRAIL_NEAR_M = 2.0        # a trail point this close (3D) to them leads to them
TRAIL_BACK = 40           # saved with this many points of the approach before it left the mesh
TRAIL_SAVE_MAX = 200      # saved trails kept
TRAIL_FILE = Path(__file__).resolve().parent.parent / "records" / "forest_trails.json"
# Kicks go through walls (user 2026-11-28: "He should know that kicks go through walls, too"): within
# KICK_THROUGH_M of them (plan view) and KICK_UP_M of their height the brain has him - it kicks
# (brain.KICK_FIRST_*), a rock / tree between or them up on a rock, rather than walking round it.
KICK_THROUGH_M = 3.0
# ...but only about level with them: up on a rock (live 2026-11-28, 1.8 m above him, 1.5 m away) the
# kicks from below never landed and he never went up the little path to them - there, the climb
KICK_UP_M = 1.0
# Up on a rock (off the floor) with them: the chase walks him along the trail until ROCK_KICK_M, then the
# brain kicks from where he stands (brain.ROCK_KICK_*: "he must kick me without falling off").
ROCK_KICK_M = 1.4
# Getting better at climbing (user 2026-11-28: "he should be getting better at it if he has a brain for
# it"): his own way up - his positions from his last step on the mesh's floor to where he reached them
# off it - is kept in records/forest_climbs.json and tried before anyone's trail next time; every spot
# he got stuck on a trail is kept too (forest_stuck.json), and the route with the fewest of those
# along it is the one he takes.
CLIMB_FILE = Path(__file__).resolve().parent.parent / "records" / "forest_climbs.json"
STUCK_FILE = Path(__file__).resolve().parent.parent / "records" / "forest_stuck.json"
CLIMB_REACHED_M = 2.0     # off the floor and this close (3D) to them: he made it up
STUCK_NEAR_M = 0.8        # a remembered stuck spot this close to a route point counts against it
CLIMB_SAVE_MAX = 100
STUCK_SAVE_MAX = 400
# Looking for them (user 2026-11-28: "Bot king can't find me if I'm not near him. He should know to look in
# every place he's ever found a phantom or host if he can't see one"): every place he's fought someone in
# Darkroot is kept in records/forest_spots.json (seeded from forest_visits.jsonl's fights). With nobody he
# can believe in (no opponent, or a reading that can't be someone in the forest with him), he runs to where
# he last saw them this visit, then round the remembered spots - nearest first, the busiest breaking
# ties - and starts the round again once he's been to them all. Seeing them ends the search.
SPOT_FILE = Path(__file__).resolve().parent.parent / "records" / "forest_spots.json"
SPOT_MERGE_M = 5.0        # a fight within this of a kept spot is that spot (count + 1)
SPOT_REACH_M = 3.0        # this close (plan view, about level): been there
SPOT_UP_M = 3.0
SPOT_GIVE_UP_MS = 20000   # no closer to a spot in this long: skip it this round
SPOT_SAVE_MAX = 300
DEATH_WEIGHT = 3          # where he was killed (forest.died) counts as this many fights there


def _xyz(c) -> tuple[float, float, float] | None:
    """(x, up, z) in navmesh terms from a Character (memory loc_x, loc_h, loc_y)."""
    h = c.raw.get("loc_h") if hasattr(c, "raw") else None
    if h is None:
        h = getattr(c, "loc_h", None)
    if h is None:
        return None
    return (c.loc_x, h, c.loc_y)


KICK_LEVEL_M = 0.5        # the close-range kick handoff on his level only (or with a clear walk by the grid)
WANT_HOLD_MS = 500        # chase <-> brain: no switching back within this
SAME_LEVEL_M = 1.2        # they're this far above / below him: path to them, however close
MEM_SAVE_MS = 20000       # the map's memory is written this often (and at the end of a visit)
ROUTE_SWITCH_GAIN = 0.2   # a new route replaces the current one only when this much shorter...
ROUTE_STALE_M = 8.0       # ...or the current one ends this far from where they are now
GRID_FAR_NODES = 300000   # (background plans further than GRID_DIRECT_M: the search's cell budget)
GRID_DIRECT_M = 45.0      # within this, the collision grid plans straight to them (25-45 m: 0.5 s, 0.74 worst)...
GRID_HOP_M = 35.0         # ...further, to the point this far along the navmesh's route


class ForestChase:
    def __init__(self, mesh, log_path: Path = VISIT_LOG, grid=None):
        self.mesh = mesh
        self.grid = grid              # collgrid.CollGrid (the game's collision), when loaded
        # (the grid's map memory - proven / failed moves, records/darkroot_memory.json - replaces the old
        # block-on-every-stuck GRID_BLOCK_FILE, which would have blocked real stairs for good)
        if grid is not None and log_path == VISIT_LOG:
            grid.load_memory()
        self._me_prev = self._them_prev = None
        self._mem_saved = 0.0
        self.log_path = log_path
        self.path: list | None = None
        self.goal = None
        self.planned_at = -1e12
        self.push_since = None
        self.push_from = None
        self.unlock_at = -1e12
        self.engaged = False          # driving the pad this tick
        self.visit: dict | None = None
        self.fight_logged = -1e12
        self.side_until, self.side = -1e12, 1.0
        self.best_d, self.best_t, self.pause_until = None, None, -1e12
        self.trail: list = []         # the opponent's trail this visit [(x, up, z, on_floor)]
        self.off_from = None          # index in the trail where they last left the mesh
        self.trail_file: Path | None = TRAIL_FILE if log_path == VISIT_LOG else None
        self.saved: list = []
        self.following = False        # walking a trail this tick
        try:
            if self.trail_file is not None and self.trail_file.exists():
                self.saved = json.loads(self.trail_file.read_text())
        except (OSError, ValueError):
            self.saved = []
        # his own climbs and the spots he got stuck on (see CLIMB_* / STUCK_*)
        self.climb_file: Path | None = CLIMB_FILE if log_path == VISIT_LOG else None
        self.stuck_file: Path | None = STUCK_FILE if log_path == VISIT_LOG else None
        self.climbs: list = self._load(self.climb_file)
        self.stuck_spots: list = self._load(self.stuck_file)
        self.my_trail: list = []      # his own positions this visit [(x, up, z, on_floor)]
        self.msg: str | None = None   # a line for the log from wants() (see pop_msg)
        # where he's found people (see SPOT_*)
        self.spot_file: Path | None = SPOT_FILE if log_path == VISIT_LOG else None
        self.spots: list = self._load(self.spot_file)      # [[x, up, z, count], ...]
        if not self.spots and self.spot_file is not None:
            self._seed_spots()
        self.last_seen = None         # where they last were (believably) this visit (x, up, z)
        self.searched: set = set()    # spots been to this round (indices into self.spots)
        self.search_goal = None       # (index or "last", (x, up, z))
        self.search_best = None       # (distance, time) toward the search goal
        self.searching = False

    def pop_msg(self) -> str | None:
        m, self.msg = self.msg, None
        return m

    @staticmethod
    def _load(path):
        try:
            if path is not None and path.exists():
                return json.loads(path.read_text())
        except (OSError, ValueError):
            pass
        return []

    @staticmethod
    def _write(path, data) -> None:
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
        except OSError:
            pass

    # ------------------------------------------------------------------ where are we
    def on_mesh(self, c) -> bool:
        xyz = _xyz(c)
        if xyz is None:
            return False
        return self.mesh.nearest(xyz[0], xyz[2], xyz[1], radius=2.0) is not None

    # ------------------------------------------------------------------ visits
    def arrived(self, now: float, p, self_type, team) -> str | None:
        """Start of a summon: a new visit if he landed on the forest mesh."""
        self.end_visit(now)
        self.reset_search()
        # (a fresh "no closer" clock: live 2026-11-28 the last visit's best distance - 1 m, fighting - made him
        # give up on the spawn tick and spend 8 s going straight at someone 48 m off through the trees)
        self.best_d, self.best_t, self.pause_until = None, None, -1e12
        if p is None or not self.on_mesh(p):
            return None
        self.visit = {"start": time.strftime("%Y-%m-%d %H:%M:%S"), "t0": now, "spawn": _xyz(p),
                      "self_type": self_type, "team": team, "stuck": [], "fights": [],
                      "reached_ms": None}
        x, up, z = _xyz(p)
        return (f"in Darkroot (forest hunter? type {self_type}, team {team}), spawned at "
                f"({x:.1f}, {up:.1f}, {z:.1f}): chasing along the navmesh")

    def observe_players(self, slots, player_types) -> None:
        """Every player in the world (not just our opponent): their steps go into the map's memory too (user
        2026-11-28: "can we make it so he also remembers the paths of other players and trains his routes based
        on that data?")."""
        if self.grid is None:
            return
        prev = getattr(self, "_players_prev", {})
        cur = {}
        for sl in slots or ():
            if sl.get("chr_type") not in player_types or sl.get("hp", 0) <= 0 or "h" not in sl:
                continue
            key = sl.get("entity_id") or sl.get("slot")
            q = (sl["x"], sl["h"], sl["y"])
            if not self.grid.in_map(*q):
                continue
            self.grid.track(("player", key), q, getattr(self, "now", 0.0) or 0.0)
            cur[key] = q
        self._players_prev = cur

    def end_visit(self, now: float) -> None:
        if self.grid is not None:
            self.grid.save_memory()
        if self.visit is None:
            return
        v, self.visit = self.visit, None
        if self.off_from is not None and self.trail:
            self._save(self.trail[max(0, self.off_from - TRAIL_BACK):])   # (they stayed up there)
        self.trail, self.off_from, self.following = [], None, False
        self.my_trail = []
        self.reset_search()
        v["ms"] = round(now - v.pop("t0"))
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as f:
                f.write(json.dumps(v) + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------ trails
    def on_rock(self, xyz) -> bool:
        """In Darkroot (the mesh is near) but off its floor: up on a rock / the little path. Not tied to a
        visit (a restart mid-invasion starts none - live 2026-11-28 the rock rules never switched on)."""
        if self.grid is not None:
            c = self.grid.cell(xyz[0], xyz[2])
            if (c is not None and c not in self.grid.extra_floor
                    and self.grid.floor_height(xyz[0], xyz[2], xyz[1], tol=0.8) is not None):
                return False                      # the game's collision has ground right here: not a rock
                                                  # (object tops he's walked are extra_floor: rock rules)
        return (self.mesh.nearest(xyz[0], xyz[2], xyz[1], radius=12.0) is not None
                and not self.on_floor(xyz))

    def on_floor(self, xyz) -> bool:
        """A point on the mesh's floor: up to OFF_FLOOR_M above it, or up to UNDER_FLOOR_M below it (the
        mesh floats over the real ground on slopes - live 2026-11-28 at (226, -60) it was 1.05-1.4 m above
        where both players stood, he took level ground for a rock, and the rock rules had him stand and
        take a whole combo. A rock is always above the floor, never below it)."""
        x, up, z = xyz
        ti = self.mesh.locate(x, z, up)
        if ti is None:
            ti = self.mesh.nearest(x, z, up, radius=0.8)
        return ti is not None and -UNDER_FLOOR_M <= up - self.mesh.height_at(ti, x, z) <= OFF_FLOOR_M

    def observe(self, e) -> None:
        """Add their position to the trail; save the stretch that took them off the mesh."""
        ee = _xyz(e)
        if ee is None:
            return
        if self.trail and math.dist((ee[0], ee[1], ee[2]), self.trail[-1][:3]) < TRAIL_STEP_M:
            return
        if self.trail and math.dist((ee[0], ee[1], ee[2]), self.trail[-1][:3]) > 6.0:
            self.trail, self.off_from = [], None  # (a jump in their position: a new trail)
        on = self.on_floor(ee)
        self.trail.append((ee[0], ee[1], ee[2], on))
        if self.grid is not None and self.grid.add_floor(ee[0], ee[1], ee[2]):
            self.grid.rederive_around([self.grid.cell(ee[0], ee[2])])
        if len(self.trail) > TRAIL_KEEP:
            drop = len(self.trail) - TRAIL_KEEP
            self.trail = self.trail[drop:]
            self.off_from = None if self.off_from is None else max(0, self.off_from - drop)
        if not on and self.off_from is None:
            self.off_from = len(self.trail) - 1
        elif on and self.off_from is not None:
            self._save(self.trail[max(0, self.off_from - TRAIL_BACK):])
            self.off_from = None

    def observe_self(self, pe, ee) -> str | None:
        """Add his position to his own trail; when he's off the floor and reached them, keep the way up."""
        if self.my_trail and math.dist(pe, self.my_trail[-1][:3]) > 6.0:
            self.my_trail = []                    # (a jump in his position: a new trail)
        if not self.my_trail or math.dist(pe, self.my_trail[-1][:3]) >= TRAIL_STEP_M:
            self.my_trail.append((pe[0], pe[1], pe[2], self.on_floor(pe)))
            self.my_trail = self.my_trail[-TRAIL_KEEP:]
        last = self.my_trail[-1]
        if last[3] or math.dist(pe, ee) > CLIMB_REACHED_M:
            return None
        j = len(self.my_trail) - 1
        while j >= 0 and not self.my_trail[j][3]:
            j -= 1
        if j < 0:
            return None
        climb = [[round(q[0], 2), round(q[1], 2), round(q[2], 2), bool(q[3])]
                 for q in self.my_trail[max(0, j - TRAIL_BACK):]]
        self.my_trail = self.my_trail[-1:]      # (one save per climb)
        if len(climb) < 3:
            return None
        top = climb[-1][:3]
        entry = next(q for q in reversed(climb) if q[3])[:3]
        # the same climb again (same way onto the same spot): the newer one replaces it
        self.climbs = [c for c in self.climbs
                       if not (math.dist(c[-1][:3], top) < 1.5
                               and math.dist(next(q for q in reversed(c) if q[3])[:3], entry) < 1.5)]
        self.climbs.append(climb)
        self.climbs = self.climbs[-CLIMB_SAVE_MAX:]
        self._write(self.climb_file, self.climbs)
        return f"made it up to them: remembering this way up ({len(climb)} points)"

    def note_stuck(self, pe) -> None:
        self.stuck_spots.append([round(pe[0], 2), round(pe[1], 2), round(pe[2], 2)])
        self.stuck_spots = self.stuck_spots[-STUCK_SAVE_MAX:]
        self._write(self.stuck_file, self.stuck_spots)

    def _fails(self, pts) -> int:
        return sum(1 for sp in self.stuck_spots if any(math.dist(sp, q[:3]) < STUCK_NEAR_M for q in pts))

    def ascents(self, pts) -> list:
        """Every way off the mesh in a trail [(x, up, z, on_floor)]: from TRAIL_BACK points before the
        last step on the floor to the end of the stretch off it (whether or not they came back down)."""
        out, i, n = [], 0, len(pts)
        while i < n:
            if pts[i][3]:
                i += 1
                continue
            a = i
            while i < n and not pts[i][3]:
                i += 1
            if a > 0 and i - a >= 3:
                out.append(pts[max(0, a - TRAIL_BACK):i])
        return out

    def learn_trail(self, pts) -> bool:
        """Keep one way up (see ascents); the same entry and top as one already kept replaces it."""
        if self.trail_file is None and self.saved is None:
            return False
        tr = [[round(q[0], 2), round(q[1], 2), round(q[2], 2), bool(q[3])] for q in pts]
        if len(tr) < 3:
            return False
        top = tr[-1][:3]
        entry = next((q for q in reversed(tr) if q[3]), None)
        if entry is None:
            return False
        self.saved = [t for t in self.saved
                      if not (math.dist(t[-1][:3], top) < 1.0
                              and (en := next((q for q in reversed(t) if q[3]), None)) is not None
                              and math.dist(en[:3], entry[:3]) < 1.0)]
        self.saved.append(tr)
        self.saved = self.saved[-TRAIL_SAVE_MAX:]
        return True

    def _save(self, pts) -> None:
        if self.trail_file is None or len(pts) < 3 or not any(not q[3] for q in pts):
            return
        self.saved.append([[round(q[0], 2), round(q[1], 2), round(q[2], 2), bool(q[3])] for q in pts])
        self.saved = self.saved[-TRAIL_SAVE_MAX:]
        try:
            self.trail_file.parent.mkdir(parents=True, exist_ok=True)
            self.trail_file.write_text(json.dumps(self.saved))
        except OSError:
            pass

    def trail_route(self, pe, ee):
        """Waypoints to them along a trail (the live one, then saved ones): the mesh path to where the
        trail was last on the floor before reaching them, then the trail. None: no trail leads there."""
        cands = [[tuple(q) for q in c] for c in reversed(self.climbs)]     # his own ways up first
        live = self.trail
        if self.off_from is not None and live:
            cands.append(live)
        cands += [[tuple(q) for q in t] for t in reversed(self.saved)]
        best = None
        for tr in cands:
            k = min(range(len(tr)), key=lambda i: math.dist(tr[i][:3], ee))
            if math.dist(tr[k][:3], ee) > TRAIL_NEAR_M:
                continue
            j = k
            while j >= 0 and not tr[j][3]:
                j -= 1
            if j < 0:
                continue
            entry = tr[j][:3]
            pts = [q[:3] for q in tr[j:k + 1]] + [ee]
            # already on the trail (walking up it): carry on from the nearest point ahead
            near = min(range(len(pts) - 1), key=lambda i: math.dist(pts[i], pe))
            if math.dist(pts[near], pe) < 1.5:
                route = pts[near + 1:]
            else:
                # the way to where their trail starts: on the collision grid (it knows the rock, and the map's
                # memory of what's blocked) - the navmesh's way ran him into the rock's side for minutes
                # (live 2026-11-28); the navmesh only when the grid has none
                head = None
                if self.grid is not None and self.grid.in_map(*pe):
                    head = self.grid.path(pe, entry)
                if head is None:
                    head = self.mesh.path(pe, entry)
                if head is None:
                    continue
                route = list(head) + pts
            if self._mem_blocked(route, pe):
                continue                          # (the map's memory: a step on it he couldn't make - not this one)
            fails = self._fails(pts)
            if fails == 0:
                return route                      # (the first clean one, his own climbs first)
            if best is None or fails < best[0]:
                best = (fails, route)
        return best[1] if best else None

    def _mem_blocked(self, route, pe) -> bool:
        """Does this route step through a move the map's memory has blocked (failed twice, never walked)? Live
        2026-11-28 a trail's first step was over a ledge he can't take: stuck, sidestep, the same trail again,
        for minutes - the memory knew, the trail route didn't ask."""
        g = self.grid
        if g is None or not g.mem_bad:
            return False
        prev = g.cell(pe[0], pe[2])
        for w in route:
            c = g.cell(w[0], w[2])
            if c is None or prev is None:
                prev = c
                continue
            n = max(abs(c[0] - prev[0]), abs(c[1] - prev[1]))
            last = prev
            for i in range(1, n + 1):
                q = (round(prev[0] + (c[0] - prev[0]) * i / n), round(prev[1] + (c[1] - prev[1]) * i / n))
                if q != last:
                    if g.edge_blocked(last, q):
                        return True
                    last = q
            prev = c
        return False

    # ------------------------------------------------------------------ chasing
    def wants(self, p, e) -> bool:
        """Should the chase drive this tick (instead of the brain)? Held WANT_HOLD_MS once it changes: live
        2026-11-28 it flipped 23 times in under 0.3 s by the rock, and the sprint's B going up and down between
        the chase and the brain came out as rolls."""
        w = self._wants(p, e)
        now = getattr(self, "now", None)              # (the bot's clock: set by update / idle every tick)
        if now is None:
            return w
        last, t = getattr(self, "_want_last", None), getattr(self, "_want_t", -1e12)
        if last is not None and w != last and now - t < WANT_HOLD_MS:
            return last
        if w != last:
            self._want_last, self._want_t = w, now
        return w

    def _wants(self, p, e) -> bool:
        """Should the chase drive this tick (instead of the brain)?"""
        pe, ee = _xyz(p), _xyz(e)
        if self.grid is not None:
            # the map's memory: every step he or they actually walk is a proven move (collgrid.note_walk)
            nowm = getattr(self, "now", 0.0) or 0.0
            for who, cur in (("me", pe), ("them", ee)):
                if cur is not None:
                    self.grid.track(who, cur, nowm)       # walks -> proven moves, take-off + landing -> jumps
            if nowm - getattr(self, "_mem_saved", 0.0) > MEM_SAVE_MS:
                self._mem_saved = nowm
                self.grid.save_memory()
        if ee is not None and (self.visit is not None or (pe is not None and self.on_mesh(p))):
            self.observe(e)
            if pe is not None:
                self.msg = self.observe_self(pe, ee) or self.msg
        if pe is None or ee is None:
            return False
        if getattr(self, "now", 0.0) < self.pause_until:
            return False
        d_plan = math.hypot(ee[0] - pe[0], ee[2] - pe[2])
        if self.on_rock(pe):
            # he's up on a rock: kick reach -> the brain (kicks only); further -> along the trail to them
            if d_plan <= ROCK_KICK_M and abs(ee[1] - pe[1]) <= KICK_UP_M:
                return False
            if self.trail_route(pe, ee) is not None:
                return True
        # close enough to kick: kicks go through walls, so the brain has him (see KICK_THROUGH_M) - but only on
        # his level or with a clear walk to them by the collision (user 2026-11-28: "He shouldn't be jumping or
        # rolling at nothing as he tries to get to me in this spot": the user ~1 m up on the rock, 3 m off -
        # the brain kicked at the rock's edge over and over)
        if (d_plan <= KICK_THROUGH_M and abs(ee[1] - pe[1]) <= KICK_UP_M
                and (self.grid is None or abs(ee[1] - pe[1]) <= KICK_LEVEL_M or self.grid.visible(pe, ee))):
            return False
        # up (or down) where the mesh has no floor: walk their trail there, however close (see TRAIL_*)
        if abs(ee[1] - pe[1]) > OFF_FLOOR_M and not self.on_floor(ee):
            if self.trail_route(pe, ee) is not None:
                return True
        d = math.hypot(ee[0] - pe[0], ee[2] - pe[2])
        if self.grid is not None and self.grid.in_map(*pe):
            if d > HANDOFF_M:
                return True
            # close: the brain only with a clear straight walk to them by the collision (trees, rocks,
            # ledges in between: keep pathing round them), and on his level (down / up the stairs to them:
            # path it - live he stood at the top of the stairs while they waited 4 m below)
            if abs(ee[1] - pe[1]) > SAME_LEVEL_M:
                return True
            return d > 2.0 and not self.grid.visible(pe, ee)
        if not self.on_mesh(p):
            return False
        if d > HANDOFF_M:
            return True
        # close: chase only if there's no straight run to them (tree in between, or a drop)
        return d > 2.5 and not self.mesh.visible(pe, ee)

    def update(self, p, e, now: float, pad, steer, cam_yaw, stamina: int | None = None,
               give_up: bool = True) -> str | None:
        """Drive toward e along the mesh (caller reset the pad and sends it). Returns a log line."""
        pe, ee = _xyz(p), _xyz(e)
        msg = None
        self.now = now
        d_target = math.hypot(ee[0] - pe[0], ee[2] - pe[2])
        if not give_up:
            pass                                  # (searching: search() has its own give-up)
        elif self.best_d is None or d_target < self.best_d - 1.0:
            self.best_d, self.best_t = d_target, now
        elif now - self.best_t > GIVE_UP_MS:
            self.best_d, self.best_t, self.pause_until = None, None, now + GIVE_UP_FOR_MS
            return f"no closer to them in {GIVE_UP_MS // 1000} s on the navmesh: letting the brain try straight at them"
        replan_ms = GRID_REPLAN_MS if getattr(self, "on_grid", False) else REPLAN_MS
        res = getattr(self, "_plan_result", None)
        if (self.path is None or now - self.planned_at > replan_ms or self.goal is None or res is not None
                or math.hypot(ee[0] - self.goal[0], ee[2] - self.goal[2]) > TARGET_MOVED_M):
            route, planning = None, False
            was_grid = getattr(self, "on_grid", False)
            self.on_grid = False
            # the game's collision first (it knows stairs and ledges, and learns the spots it was wrong about);
            # walked trails when it has no way (live 2026-11-28 a trail went first on the stairs and he got
            # nowhere for 25 s)
            if self.grid is not None and self.grid.in_map(*pe):
                if not getattr(self, "async_plan", False):
                    route = self._grid_route(pe, ee)
                    self.on_grid = route is not None
                elif (res is not None and res[2] != "err"
                      and math.hypot(res[1][0] - ee[0], res[1][2] - ee[2]) < PLAN_STALE_M):
                    self._plan_result = None       # a background plan for where they still are: take it
                    route = res[2]
                    if route:
                        # planned from where he WAS (he kept going meanwhile): carry on from the nearest point
                        # on it, never back to its start (live 2026-11-28 he went back and forth on the walkway
                        # touching each new plan's first waypoints behind him)
                        k = min(range(len(route)), key=lambda i: math.hypot(route[i][0] - pe[0], route[i][2] - pe[2]))
                        if math.hypot(route[k][0] - pe[0], route[k][2] - pe[2]) < 2.0:
                            route = route[k + 1:] or route[-1:]
                    if route and was_grid and self.path and not self._better_route(pe, ee, route):
                        route = self.path              # (keep going the way he's going: see ROUTE_SWITCH_GAIN)
                    self.on_grid = route is not None
                else:
                    # plan in the background (up to ~0.7 s - it froze his ticks); meanwhile keep the route he has
                    self._plan_result = None
                    self._plan_async(pe, ee)
                    if self.path and was_grid:
                        route, self.on_grid = self.path, True
                    else:
                        planning = True             # (no answer yet: not "the grid has no way" - wait for it)
            if route is None and not planning and ((abs(ee[1] - pe[1]) > OFF_FLOOR_M and not self.on_floor(ee))
                                  or not self.on_floor(pe)):
                route = self.trail_route(pe, ee)
                if route is not None and not self.following:
                    msg = (f"they're {ee[1] - pe[1]:+.1f} m up/down and the collision grid has no way: "
                           f"following the way they went ({len(route)} waypoints)")
            if planning and self.path:
                route = self.path                   # (keep whatever he's on until the plan's in: a fraction of a second)
            else:
                self.following = route is not None and not self.on_grid
            self.path = route if route is not None else self.mesh.path(pe, ee)
            self.goal, self.planned_at = ee, now
            if self.path is None:
                msg = "no route to them on the navmesh: heading straight for them"
        # where he is along the route: everything before the waypoint nearest him is behind him (live 2026-11-28:
        # only the FIRST waypoint could be ticked off, within 0.35 m - half a metre wide of it at a sprint, or past
        # it while the route was being planned, and it sat behind him for good: he turned back to touch it, the
        # 3 s "couldn't get onto it" check blocked a perfectly good cell and replanned - back and forth and round
        # in circles, every few seconds, all the way to them)
        if getattr(self, "on_grid", False) and self.path and len(self.path) > 1:
            lim = min(len(self.path), TRACK_AHEAD_N)
            for i in range(lim):
                if len(self.path[i]) > 3 and self.path[i][3] == "jump":
                    lim = max(1, i - 1)             # (never past a jump's take-off: that one's reached, not skipped)
                    break
            k = min(range(lim), key=lambda i: (math.hypot(self.path[i][0] - pe[0], self.path[i][2] - pe[2])
                                               + (0.0 if abs(self.path[i][1] - pe[1]) < TRACK_UP_M else 1e6)))
            if k > 0 and abs(self.path[k][1] - pe[1]) < TRACK_UP_M:
                del self.path[:k]
                self.wp_best = None
        # next waypoint
        reach = GRID_REACH_M if getattr(self, "on_grid", False) else REACH_M
        while self.path and (math.hypot(self.path[0][0] - pe[0], self.path[0][2] - pe[2]) < reach
                             or self._passed(pe)):
            # (reached, or already past it: closer to the next one than this one is - live 2026-11-28 he orbited
            # waypoints he couldn't quite touch at a sprint)
            w_done = self.path.pop(0)
            self.wp_best = None
            if self.path and len(self.path[0]) > 3 and self.path[0][3] == "jump":
                # the take-off reached: the jump's length from here
                self._jump_len = math.hypot(self.path[0][0] - w_done[0], self.path[0][2] - w_done[2])
        # no progress toward the next grid waypoint (pacing, sliding along a face): it can't be got onto - block it
        # and replan (live 2026-11-28 he paced along the stairs' side for a minute going for a step that wasn't one)
        if getattr(self, "on_grid", False) and self.path:
            w0 = self.path[0]
            dw = math.hypot(w0[0] - pe[0], w0[2] - pe[2])
            best = getattr(self, "wp_best", None)
            if best is None or best[0] is not w0 or dw < best[1] - WP_PROGRESS_M:
                self.wp_best = (w0, dw, now)
            elif (now - best[2] > WP_NO_PROGRESS_MS
                  and math.hypot(ee[0] - pe[0], ee[2] - pe[2]) > WP_NOT_THEM_M
                  and math.hypot(ee[0] - w0[0], ee[2] - w0[2]) > WP_NOT_THEM_M):
                # (not with them close to him or the waypoint: that's their body in the way, not a wall - live
                # 2026-11-28 slow progress down the stairs marked every real step impassable)
                self.wp_best = None
                if self.grid.cell(w0[0], w0[2]) in self.grid.walked_cells():
                    self.path = None               # (people have walked there: not impassable - a fresh route)
                elif self.grid.learn_blocked(w0[0], w0[1], w0[2]):
                    self.path = None
                    msg = (f"couldn't get onto ({w0[0]:.1f}, {w0[2]:.1f}) at height {w0[1]:.1f} in "
                           f"{WP_NO_PROGRESS_MS / 1000:.1f} s: marked impassable, finding another way")
                    self.engaged = True
                    return msg
        wp = self.path[0] if self.path else ee
        aim = wp
        if self.path and getattr(self, "on_grid", False) and not (len(wp) > 3 and wp[3] == "jump"):
            # look ahead: steer at the furthest waypoint within LOOKAHEAD_M (a dense cell path followed point by
            # point had him circling each one); never past a jump's landing or a big height change
            # (further at a sprint - 1.2 m is a quarter of a second ahead there, and he weaved; beyond the walking
            # distance only with a clear straight run to it on the grid)
            sprint_now = bool(getattr(self, "_b_state", False))
            ahead = LOOKAHEAD_SPRINT_M if sprint_now else LOOKAHEAD_M
            for w in self.path[1:TRACK_AHEAD_N]:
                dw_ = math.hypot(w[0] - pe[0], w[2] - pe[2])
                if dw_ > ahead or (len(w) > 3 and w[3] == "jump") or abs(w[1] - wp[1]) > 0.6:
                    break
                if dw_ > LOOKAHEAD_NEAR_M and not self._clear_run(pe, w):
                    break                           # (never aimed across a corner: live + simulated, he stuck on
                                                    #  the stairs' foot aiming 1.2 m ahead round it)
                aim = w
        dx, dz = aim[0] - pe[0], aim[2] - pe[2]
        hd = heading(dx, dz) + (self.side * math.pi / 2 if now < self.side_until else 0.0)
        sprinting = (self.following
                     or (self.grid is not None and d_target > GRID_SPRINT_M
                         and (stamina is None or stamina > GRID_SPRINT_STAMINA))
                     or (d_target > SPRINT_M and (stamina is None or stamina > SPRINT_STAMINA)))
        # (held steady: it flickered with the route kind while a background plan was pending, and B going up and
        # down rolled / skidded him)
        last = getattr(self, "_hd_last", None)
        sharp = last is not None and abs((hd - last[0] + math.pi) % (2 * math.pi) - math.pi) > math.radians(SHARP_TURN_DEG)
        if sprinting and sharp and not (len(wp) > 3 and wp[3] == "jump"):
            sprinting = False                      # a sharp turn: at a walk (no skid there), turned at once
        if sprinting and last is not None:
            # no skids: a sprint's turn is an arc (the skid animation locks him for 0.67 s - the brain limits
            # this too, but the chase drives the pad itself)
            step = math.radians(SKID_TURN_DPS) * max(0.0, now - last[1]) / 1000.0
            diff = (hd - last[0] + math.pi) % (2 * math.pi) - math.pi
            if abs(diff) > step:
                hd = last[0] + math.copysign(step, diff)
        self._hd_last = (hd, now)
        pad.lx, pad.ly = steer.stick_for_heading(hd, cam_yaw)
        # B held / let go for at least B_MIN_MS each way: a B that goes down and up quickly is a roll
        bs, bt = getattr(self, "_b_state", None), getattr(self, "_b_t", -1e12)
        if bs is not None and sprinting != bs and now - bt < B_MIN_MS:
            sprinting = bs
        if sprinting != bs:
            self._b_state, self._b_t = sprinting, now
        if sprinting:
            # held: sprint (a tap would roll); up their trail always (user 2026-11-28: "he should always
            # sprint up that path")
            pad.buttons |= CIRCLE
        # a jump link next (collgrid JUMP_*): sprinting at the take-off, B up for a game frame and tapped again =
        # the running jump (user 2026-11-28: "He's allowed to jump in chase mode" -> "Yes, add jumps")
        if len(wp) > 3 and wp[3] == "jump":
            pad.buttons |= CIRCLE                  # (a sprint into it, however close they are)
            j = getattr(self, "_jump", None)
            if j is None or j["wp"] is not wp:
                land_d = math.hypot(wp[0] - pe[0], wp[2] - pe[2])
                if land_d <= JUMP_TAKEOFF_M + getattr(self, "_jump_len", land_d):
                    self._jump = j = {"wp": wp, "t": now}
                    msg = msg or f"jumping to ({wp[0]:.1f}, {wp[2]:.1f}), {land_d:.1f} m"
            if j is not None and j["wp"] is wp:
                tj = now - j["t"]
                if tj < JUMP_RELEASE_MS:
                    pad.buttons &= ~CIRCLE         # B up a frame...
                elif tj < JUMP_RELEASE_MS + JUMP_TAP_MS:
                    pad.buttons |= CIRCLE          # ...and down again: the jump
        if getattr(p, "locked_on", 0) and now - self.unlock_at > UNLOCK_GAP_MS:
            self.unlock_at = now
            pad.buttons |= R3                     # chase unlocked (stick steering is world-relative)
        # stuck: pushing the stick, not getting anywhere
        if self.push_from is None or math.hypot(pe[0] - self.push_from[0], pe[2] - self.push_from[2]) > STUCK_MOVE_M:
            self.push_from, self.push_since = pe, now
        elif now - self.push_since > STUCK_MS and (self.following or self.grid is not None):
            # stuck on their trail (off the mesh): a step to the side, no obstacle on the floor mesh;
            # the spot counts against every route through it from now on
            self.note_stuck(pe)
            if self.grid is not None and (math.hypot(ee[0] - pe[0], ee[2] - pe[2]) > WP_NOT_THEM_M
                                          or abs(ee[1] - pe[1]) > 1.0):
                # (them close and on his level: their body, not the map - them above / below him: the map)
                # ...and the map remembers it: the step he was pushing at failed (user 2026-11-28: "Is he unable
                # to see that he's stuck?" / "he should really have a memory for this map saved over time");
                # twice failed and never made = blocked, kept over visits (collgrid MEMORY_FILE). Not with them
                # close: that's their body in the way, not the map.
                if self.grid.note_fail(pe, wp):
                    msg_mem = "the map remembers: that step's blocked"
                else:
                    msg_mem = "noted in the map's memory"
            else:
                msg_mem = None
            if self.on_floor(pe) or (self.grid is not None and self.grid.grounded(pe)
                                     and (self.grid.cell(pe[0], pe[2]) not in self.grid.extra_floor)):
                # (on the ground by the collision too - the navmesh misses half of it: not "up on a rock")
                self.side, self.side_until = (-1.0 if self.side > 0 else 1.0), now + SIDESTEP_MS
                how = "a step to the side"
            else:
                # up on the rock a step to the side is a step off it: back down the trail a moment instead
                self.side, self.side_until = 2.0, now + BACKSTEP_MS
                how = "backing up a step (no sidestep up here)"
            self.path, self.push_from, self.push_since = None, pe, now
            msg = f"stuck at ({pe[0]:.1f}, {pe[2]:.1f}): {how}" + (f" ({msg_mem})" if msg_mem else "")
        elif now - self.push_since > STUCK_MS:
            ln = math.hypot(dx, dz) or 1.0
            ox, oz = pe[0] + dx / ln * OBSTACLE_AHEAD_M, pe[2] + dz / ln * OBSTACLE_AHEAD_M
            new = self.mesh.remember_obstacle(ox, oz, pe[1])
            self.path, self.push_from, self.push_since = None, pe, now      # replan round it
            if not new:                           # stuck on it again: a step to the side first
                self.side, self.side_until = (-1.0 if self.side > 0 else 1.0), now + SIDESTEP_MS
            if self.visit is not None:
                self.visit["stuck"].append([round(ox, 2), round(pe[1], 2), round(oz, 2)])
            msg = (f"stuck at ({pe[0]:.1f}, {pe[2]:.1f}): " +
                   ("remembering something in the way, going round it" if new else
                    "already knew about it - going round again"))
        self.engaged = True
        return msg

    def _clear_run(self, pe, w) -> bool:
        """A straight walk from him to waypoint w stays on floor he can walk (no blocked cell, no step too high,
        no fatal lip) - with no clearance asked for: the route itself may run close to things."""
        g = self.grid
        a = g.node(pe[0], pe[1], pe[2], tol=1.0)
        if a is None:
            return False
        h = float(g.layers[a])
        n = max(2, int(math.hypot(w[0] - pe[0], w[2] - pe[2]) / 0.12))
        for i in range(1, n + 1):
            t = i / n
            c = g.cell(pe[0] + (w[0] - pe[0]) * t, pe[2] + (w[2] - pe[2]) * t)
            if c is None:
                return False
            k = g.layer(c[0], c[1], h, tol=0.35)
            if k is None or g.blocked[c[0], c[1], k] or g.drops[c[0], c[1], k] >= 10.0:
                return False
            h = float(g.layers[c[0], c[1], k])
        return True

    @staticmethod
    def _route_len(pe, route, ee) -> float:
        L, prev = 0.0, pe
        for w in route:
            L += math.hypot(w[0] - prev[0], w[2] - prev[2])
            prev = w
        return L + math.hypot(ee[0] - prev[0], ee[2] - prev[2])

    def _better_route(self, pe, ee, new) -> bool:
        """Switch to a new route only when it's clearly better (ROUTE_SWITCH_GAIN shorter), or the current one is
        spent or leads far from them now (live 2026-11-28: round a tree each new plan picked the other side and he
        turned back and forth, 170 deg every half second, 10 m from them)."""
        cur = self.path
        if not cur:
            return True
        if math.hypot(cur[-1][0] - ee[0], cur[-1][2] - ee[2]) > ROUTE_STALE_M:
            return True
        return self._route_len(pe, new, ee) < (1.0 - ROUTE_SWITCH_GAIN) * self._route_len(pe, cur, ee)

    def _passed(self, pe) -> bool:
        """Already past the next waypoint: closer to the one after it than the next one is."""
        p = self.path
        if not p or len(p) < 2 or (len(p[1]) > 3 and p[1][3] == "jump"):
            return False
        return (math.hypot(p[1][0] - pe[0], p[1][2] - pe[2])
                < math.hypot(p[1][0] - p[0][0], p[1][2] - p[0][2]))

    def _plan_async(self, pe, ee) -> None:
        """Plan the grid route in a thread; update() takes the result when it's ready (see async_plan)."""
        th = getattr(self, "_plan_thread", None)
        if th is not None and th.is_alive():
            return

        def work():
            try:
                r = self._grid_route(pe, ee)
            except Exception:                    # (the main loop changed the grid mid-plan: next time - not "no way")
                r = "err"
            self._plan_result = (pe, ee, r)
        self._plan_thread = threading.Thread(target=work, daemon=True)
        self._plan_thread.start()

    def _grid_route(self, pe, ee):
        """Collision-grid waypoints: straight to them within GRID_DIRECT_M, else to GRID_HOP_M along the
        navmesh's route (which knows the long way round); None if the grid finds nothing."""
        g = self.grid
        if math.hypot(ee[0] - pe[0], ee[2] - pe[2]) <= GRID_DIRECT_M:
            return g.path(pe, ee)
        if getattr(self, "async_plan", False):
            # planned in the background: the whole way on the collision grid, however far (45-80 m: 2.5 s at
            # worst - fine off the main loop); the navmesh hop only if that finds nothing (live 2026-11-28 the
            # hop point wasn't on the grid's floor at 65 m and he fell back to a 280-point trail)
            direct = g.path(pe, ee, max_nodes=GRID_FAR_NODES)
            if direct:
                return direct
        far = self.mesh.path(pe, ee)
        if not far:
            return None
        walked, prev = 0.0, pe
        for w in far:
            seg = math.hypot(w[0] - prev[0], w[2] - prev[2])
            if walked + seg >= GRID_HOP_M:
                f = (GRID_HOP_M - walked) / max(seg, 1e-6)
                hop = (prev[0] + (w[0] - prev[0]) * f, prev[1] + (w[1] - prev[1]) * f,
                       prev[2] + (w[2] - prev[2]) * f)
                fh = g.floor_height(hop[0], hop[2], hop[1], tol=1.5)
                local = g.path(pe, (hop[0], fh if fh is not None else hop[1], hop[2]))
                return local + far[far.index(w):] if local else None
            walked, prev = walked + seg, w
        return g.path(pe, ee)

    def idle(self, p, e, now: float) -> None:
        """A tick the brain drives (or nobody): reset the chase, log fights' positions."""
        self.now = now
        if self.engaged:
            self.engaged = False
            self.path, self.push_from, self.push_since = None, None, None
            if self.visit is not None and self.visit["reached_ms"] is None:
                self.visit["reached_ms"] = round(now - self.visit["t0"])
        if self.visit is not None and p is not None and e is not None and now - self.fight_logged > FIGHT_LOG_MS:
            pe, ee = _xyz(p), _xyz(e)
            if pe and ee and math.hypot(ee[0] - pe[0], ee[2] - pe[2]) <= HANDOFF_M:
                self.fight_logged = now
                self.visit["fights"].append([round(pe[0], 1), round(pe[1], 1), round(pe[2], 1)])
                self.add_spot(ee)


    # ------------------------------------------------------------------ looking for them (SPOT_*)
    def _seed_spots(self) -> None:
        try:
            for line in self.log_path.read_text().splitlines():
                for q in json.loads(line).get("fights", []):
                    self.add_spot(q, save=False)
        except (OSError, ValueError):
            pass
        if self.spots:
            self._write(self.spot_file, self.spots)

    def add_spot(self, q, save: bool = True, weight: int = 1) -> None:
        """They were here (x, up, z) in a fight: a new spot, or `weight` more at the kept spot nearby."""
        for sp in self.spots:
            if math.hypot(sp[0] - q[0], sp[2] - q[2]) < SPOT_MERGE_M and abs(sp[1] - q[1]) < SPOT_UP_M:
                sp[3] += weight
                break
        else:
            self.spots.append([round(q[0], 1), round(q[1], 1), round(q[2], 1), weight])
            self.spots = self.spots[-SPOT_SAVE_MAX:]
        if save:
            self._write(self.spot_file, self.spots)

    def died(self, p, e=None) -> str | None:
        """He was killed in Darkroot (user 2026-11-28: "he should also remember where he got killed by
        them"): where they were (or were last seen) and where he fell become search spots, each worth
        DEATH_WEIGHT fights - they won there, so they're likely to wait there again."""
        pe = _xyz(p) if p is not None else None
        ee = _xyz(e) if e is not None else None
        ee = ee or self.last_seen
        if pe is None and ee is None:
            return None
        for q in (ee, pe):
            if q is not None and (q is ee or ee is None or math.dist(q, ee) >= SPOT_MERGE_M):
                self.add_spot(q, save=False, weight=DEATH_WEIGHT)
        self._write(self.spot_file, self.spots)
        if self.visit is not None and pe is not None:
            self.visit.setdefault("deaths", []).append([round(v, 1) for v in pe])
        q = ee or pe
        return (f"killed in Darkroot: remembering where ({q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f}) "
                f"as a place to look for them")

    def saw(self, e) -> None:
        """A believable sighting this tick: remembered as where to look first; the search is over."""
        ee = _xyz(e)
        if ee is not None:
            self.last_seen = ee
        if self.searching:
            self.searching, self.search_goal, self.search_best = False, None, None
            self.path = None

    def reset_search(self) -> None:
        self.last_seen, self.searched = None, set()
        self.search_goal, self.search_best, self.searching = None, None, False

    def _next_spot(self, pe):
        if self.last_seen is not None and "last" not in self.searched:
            return "last", self.last_seen
        left = [i for i in range(len(self.spots)) if i not in self.searched]
        if not left:
            if not self.spots:
                return None
            self.searched = {"last"}              # been everywhere: round again
            left = list(range(len(self.spots)))
        # nearest first; the busier spot when they're about as near (within 10 m)
        i = min(left, key=lambda k: (round(math.hypot(self.spots[k][0] - pe[0], self.spots[k][2] - pe[2]) / 10.0),
                                     -self.spots[k][3]))
        return i, tuple(self.spots[i][:3])

    def search(self, p, now: float, pad, steer, cam_yaw, stamina: int | None = None) -> str | None:
        """Nobody he can believe in: run round the places he's found people (see SPOT_*). Drives the pad
        like update() (caller resets and sends it). Returns a log line."""
        pe = _xyz(p)
        if pe is None:
            return None
        msg = None
        started = not self.searching
        self.searching = True
        for _ in range(len(self.spots) + 2):
            if self.search_goal is None:
                nxt = self._next_spot(pe)
                if nxt is None:
                    return "can't see them and no remembered spots to look in: standing by" if started else None
                self.search_goal, self.search_best, self.path = nxt, None, None
                k, g = nxt
                where = "where they were last seen" if k == "last" else f"spot {k} (found people there {self.spots[k][3]}x)"
                msg = (f"can't see them: looking {where} at ({g[0]:.0f}, {g[1]:.0f}, {g[2]:.0f}), "
                       f"{math.hypot(g[0] - pe[0], g[2] - pe[2]):.0f} m off")
            k, g = self.search_goal
            d = math.hypot(g[0] - pe[0], g[2] - pe[2])
            if self.search_best is None or d < self.search_best[0] - 1.0:
                self.search_best = (d, now)
            reached = d <= SPOT_REACH_M and abs(g[1] - pe[1]) <= SPOT_UP_M
            stale = now - self.search_best[1] > SPOT_GIVE_UP_MS
            if self.mesh.nearest(g[0], g[2], g[1]) is None:
                stale = True                      # (not on the mesh: no way to run there)
            if not (reached or stale):
                break
            self.searched.add(k)
            self.search_goal = None
        else:
            return msg
        spot = _Spot(g)
        line = self.update(p, spot, now, pad, steer, cam_yaw, stamina, give_up=False)
        if line and line.startswith("no route"):
            self.searched.add(k)
            self.search_goal = None
            line = "no route to that spot on the navmesh: the next one"
        return msg or line


class _Spot:
    """A place to run to, shaped like a Character for update()."""
    def __init__(self, g):
        self.loc_x, self.loc_y = g[0], g[2]
        self.raw = {"loc_h": g[1]}
        self.locked_on = 0
