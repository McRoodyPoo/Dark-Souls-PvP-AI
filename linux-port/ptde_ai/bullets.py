"""Live projectiles ("bullets": sorceries, arrows, pyromancies, soulmass orbs) from game memory.

Read-only. Found 2026-11-26 from the exe's RTTI (NS_FRPG::BulletIns, BulletFlyState, ...) and the
code that uses them (addresses are DARKSOULS.exe, base 0x400000, non-ASLR):

Bullet manager  [0x137D6DC] = BulletMan          (the bullet code at 0xDA0000-0xDB0000 loads it)
  +0x00  pool base: 128 BulletIns of 0x2C0 bytes, preallocated, contiguous
  +0x04  head of the ACTIVE list (BulletIns*, next = BulletIns+0x2B8)   <- what we walk
  +0x08  head of the free list (same link)
  +0x0C  number allocated (cap 128; past the pool the game heap-allocates more, still listed)
  handle -> bullet: idx = handle & 0xFF; pool[idx] if pool[idx]+0x4 == handle (fn 0xDA0400)

BulletIns (0x2C0 bytes, vtable 0x11948B4)
  +0x004  handle (0x30000000 | pool index; 0xFE in the low byte for heap-allocated ones)
  +0x010  position x, h, y, w=1 (f32; same axis order as the character position struct)
  +0x020  rotation quaternion (rebuilt from the direction each tick, fn 0xDA6CA0)
  +0x030  velocity / direction x, h, y (f32; also copied to +0x040)
  +0x070  current state: 0 none, 1 wait, 2 fly, 3 explosion (getters at 0x485810-0x4858DC)
  +0x080  launch-info block (initialised by fn 0x4858E0; +0x80..+0x8C start as -1)
  +0x08C  owner handle (matched against a character handle in fn 0xDA0770)    [check live]
  +0x274  BulletWaitState      } each state: +0x0 vtable, +0x4 id, +0x8 BulletParam row*,
  +0x28C  BulletFlyState       }   +0xC timer (starts 1/6 s), +0x10 time spent in this state (s)
  +0x2A4  BulletExplosionState }
  +0x2B8  next bullet in the list
The BulletParam row pointer belongs to the current state (a bullet can change rows, e.g. a soulmass
orb waits as one row and flies as another), so the id is read from the current state.

BulletParam table: [[0x13785B4] + 0x198] + 0x20 is the PARAM file (BULLET_PARAM_ST):
  +0x0A row count (u16), +0x30 rows of (id, data offset, name offset) -- data offsets are relative
  to the file start. Row fields used here: +0x10 life (s), +0x28 initVellocity, +0x34 maxVellocity,
  +0x44 hitRadius, +0x48 hitRadiusMax, +0x9A low 3 bits FollowType (0/4: free flight; others
  follow the caster, as soulmass orbs do before firing).

Character handles are ChrIns+0x4 (us 0x10044000, others 0x1001xxxx), so owner_slot is the
character-table slot whose handle matches the bullet's owner handle.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from . import offsets as O

BULLET_MAN = 0x137D6DC
PARAM_MAN = 0x13785B4             # same global the CE tables call "BaseP"
BULLET_PARAM_RES = 0x198
RES_FILE = 0x20

INS_SIZE = 0x2C0
NEXT = 0x2B8
OWNER = 0x8C
STATE = 0x70
STATE_BASE = {1: 0x274, 2: 0x28C, 3: 0x2A4}
STATE_NAMES = {0: "none", 1: "wait", 2: "fly", 3: "explode"}
MAX_BULLETS = 256                 # list-walk guard (pool is 128, overflow is heap-allocated)

# Known BulletParam ids, for printing only (row names aren't in the PTDE param file).
KNOWN = {3060: "HCSM orb", 3070: "HCSM orb"}


@dataclass
class Bullet:
    addr: int
    handle: int
    state: int                    # 1 wait, 2 fly, 3 explode
    param_id: int | None          # BulletParam row id (None if the row wasn't found)
    x: float
    y: float
    h: float                      # height
    vx: float
    vy: float
    vh: float
    age: float                    # seconds in the current state
    owner_handle: int
    owner_slot: int | None        # character-table slot of the owner (0 = us), None if unknown
    life: float = 0.0             # BulletParam life (s)
    hit_radius: float = 0.0       # BulletParam hitRadius (m)
    hit_radius_max: float = 0.0
    follow_type: int = 0          # BulletParam FollowType (0/4 free flight)

    @property
    def state_name(self) -> str:
        return STATE_NAMES.get(self.state, str(self.state))

    @property
    def speed(self) -> float:
        """Horizontal length of the velocity vector (m/s if +0x30 is a velocity; check live)."""
        return math.hypot(self.vx, self.vy)

    @property
    def heading(self) -> float:
        """World heading of the flight direction, same convention as geometry.heading_to."""
        return math.atan2(self.vx, self.vy)


def approach(b: Bullet, x: float, y: float, vx: float | None = None, vy: float | None = None):
    """(seconds until closest approach, horizontal miss distance) of bullet b to a point at (x, y),
    assuming straight flight at the bullet's velocity. Homing bullets turn, so re-check every tick.
    Pass the point's own velocity (vx, vy) to use relative motion. Returns (0, current distance)
    for a stationary bullet."""
    rx, ry = x - b.x, y - b.y
    wx, wy = b.vx - (vx or 0.0), b.vy - (vy or 0.0)
    w2 = wx * wx + wy * wy
    if w2 < 1e-9:
        return 0.0, math.hypot(rx, ry)
    t = (rx * wx + ry * wy) / w2
    if t < 0:
        return t, math.hypot(rx, ry)
    return t, math.hypot(rx - wx * t, ry - wy * t)


class BulletReader:
    """Reads the live bullet list each call. Caches the BulletParam row -> id map (rebuilt when the
    param file moves, i.e. after a game restart)."""

    def __init__(self, mem):
        self.mem = mem
        self._param_file = None
        self._row_ids: dict[int, int] = {}

    # --- BulletParam -------------------------------------------------------
    def _param_map(self) -> dict[int, int]:
        m = self.mem
        try:
            f = m.u32(m.u32(m.u32(PARAM_MAN) + BULLET_PARAM_RES) + RES_FILE)
        except (OSError, ValueError, struct.error):
            return self._row_ids
        if f != self._param_file:
            ids: dict[int, int] = {}
            try:
                n = m.u16(f + 0x0A)
                raw = m.read(f + 0x30, 12 * n)
                for i in range(n):
                    rid, off, _ = struct.unpack_from("<iii", raw, 12 * i)
                    ids[f + off] = rid
            except (OSError, ValueError, struct.error):
                return self._row_ids
            self._param_file, self._row_ids = f, ids
        return self._row_ids

    # --- characters ----------------------------------------------------------
    def _char_handles(self, n: int = 10) -> dict[int, int]:
        m = self.mem
        out = {}
        try:
            arr = m.u32(m.u32(O.ENEMY_BASE) + 0x4)
            raw = m.read(arr, 4 * n)
        except (OSError, ValueError):
            return out
        for i in range(n):
            c = struct.unpack_from("<I", raw, 4 * i)[0]
            if not c:
                continue
            try:
                out.setdefault(m.u32(c + 0x4), i)
            except OSError:
                pass
        return out

    # --- bullets ------------------------------------------------------------
    def raw_list(self) -> list[tuple[int, bytes]]:
        """(address, 0x2C0 raw bytes) of every active bullet, in list order."""
        m = self.mem
        out = []
        try:
            b = m.u32(m.u32(BULLET_MAN) + 0x4)
            seen = set()
            while b and b not in seen and len(out) < MAX_BULLETS:
                seen.add(b)
                raw = m.read(b, INS_SIZE)
                out.append((b, raw))
                b = struct.unpack_from("<I", raw, NEXT)[0]
        except (OSError, ValueError, struct.error):
            pass
        return out

    def read(self) -> list[Bullet]:
        lst = self.raw_list()
        if not lst:
            return []
        rows = self._param_map()
        chars = self._char_handles()
        out = []
        for addr, raw in lst:
            handle = struct.unpack_from("<I", raw, 0x4)[0]
            x, h, y = struct.unpack_from("<3f", raw, 0x10)
            vx, vh, vy = struct.unpack_from("<3f", raw, 0x30)
            state = struct.unpack_from("<i", raw, STATE)[0]
            owner = struct.unpack_from("<I", raw, OWNER)[0]
            sb = STATE_BASE.get(state)
            row, age = 0, 0.0
            if sb is not None:
                row = struct.unpack_from("<I", raw, sb + 0x8)[0]
                age = struct.unpack_from("<f", raw, sb + 0x10)[0]
            b = Bullet(addr, handle, state, rows.get(row) if row else None,
                       x, y, h, vx, vy, vh, age, owner, chars.get(owner))
            if row:
                try:
                    pr = self.mem.read(row, 0xA0)
                    b.life = struct.unpack_from("<f", pr, 0x10)[0]
                    b.hit_radius, b.hit_radius_max = struct.unpack_from("<2f", pr, 0x44)
                    b.follow_type = pr[0x9A] & 7
                except OSError:
                    pass
            out.append(b)
        return out


def read_bullets(mem) -> list[Bullet]:
    """One-shot convenience; keep a BulletReader around to reuse the param map."""
    return BulletReader(mem).read()
