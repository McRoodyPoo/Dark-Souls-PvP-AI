"""Snapshot both characters (and the camera) from game memory each tick."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import offsets as O
from .memory import ProcMem

_READERS = {"f32": ProcMem.f32, "i32": ProcMem.i32, "u32": ProcMem.u32,
            "u16": ProcMem.u16, "u8": ProcMem.u8}


@dataclass
class Snapshot:
    values: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)

    def __getattr__(self, name):
        try:
            return self.values[name]
        except KeyError:
            raise AttributeError(name) from None


class StateReader:
    """Resolves pointer chains every read.

    metal-crow cached the final addresses and re-resolved after loading screens;
    re-resolving each tick costs ~5 preads per field, cheap enough at 60 Hz and
    immune to pointers moving when a phantom joins or leaves.
    """

    def __init__(self, mem: ProcMem):
        self.mem = mem

    def _read_group(self, base: int, table: dict) -> Snapshot:
        snap = Snapshot()
        for name, (chain, typ) in table.items():
            try:
                addr = self.mem.chain(base, chain)
                snap.values[name] = _READERS[typ](self.mem, addr)
            except (OSError, ValueError, Exception) as e:  # unmapped/null link
                snap.errors[name] = str(e)
        return snap

    def enemy(self, slot: int = 1) -> Snapshot:
        """The character in `slot` of the character table (0 = us). Live 2026-11-23 a host
        had a second red phantom in slot 1 and the bot, reading only slot 1, stood idle next
        to the host (slot 2) or walked into a wall toward the other red."""
        if slot == 1:
            return self._read_group(O.ENEMY_BASE, O.ENEMY)
        table = {k: ([c[0], 4 * slot] + c[2:] if len(c) > 1 and c[1] == 0x4 else c, t)
                 for k, (c, t) in O.ENEMY.items()}
        return self._read_group(O.ENEMY_BASE, table)

    def slots(self, n: int = 10) -> list[dict]:
        """Cheap look at character slots 1..n-1: chr type, team, hp, position."""
        out = []
        m = self.mem
        try:
            arr = m.u32(m.u32(O.ENEMY_BASE) + 0x4)
        except (OSError, ValueError):
            return out
        for i in range(1, n):
            try:
                c = m.u32(arr + 4 * i)
                if not c:
                    continue
                posp = m.u32(m.u32(c + 0x28) + 0x1C)
                motp = m.u32(m.u32(c + 0x28) + 0x54)          # same struct as ENEMY rotation/anim
                try:                                           # same struct as ENEMY r/l_weapon
                    eq = m.u32(m.u32(c + 0x34C) + 0x654)
                    r_w, l_w = m.u32(eq + 0x1F8), m.u32(eq + 0x1B8)
                except (OSError, ValueError):
                    r_w = l_w = 0
                try:                                           # anim_id3: > 0 while being backstabbed (a00_9420)
                    a3 = m.i32(m.u32(m.u32(c + 0x65C) + 0x268) + 0x770)
                except (OSError, ValueError):
                    a3 = 0
                out.append({"slot": i, "addr": c, "chr_type": m.i32(c + 0x70), "team_type": m.i32(c + 0x74),
                            "anim3": a3,
                            "hp": m.u32(c + 0x2D4), "x": m.f32(posp + 0x10), "y": m.f32(posp + 0x18),
                            "h": m.f32(posp + 0x14),
                            "rot": m.f32(motp + 0x34), "anim": m.u16(motp + 0x1EC),
                            "r_weapon": r_w, "l_weapon": l_w,
                            "entity_id": m.u32(c + O.ENTITY_ID_OFFSET)})
            except (OSError, ValueError):
                continue
        return out

    def effects(self, chr_ins: int, limit: int = 48) -> list[int]:
        """Active special effects (SpEffect ids) of a character, from its ChrIns. The list lives at
        [[ChrIns+0x1E0]+0x4], one node per effect: +0x0 time left (float, -1 = permanent),
        +0x28 id, +0x30 next (found 2026-11-25 from DARKSOULS_Ashley.CT's [SpEffect] entry and
        checked live: Dragon Blood on adds 3042, using it again removes it)."""
        out = []
        m = self.mem
        try:
            node = m.u32(m.u32(chr_ins + 0x1E0) + 0x4)
            for _ in range(limit):
                if not node:
                    break
                out.append(m.i32(node + 0x28))
                node = m.u32(node + 0x30)
        except (OSError, ValueError):
            pass
        return out

    def self_effects(self) -> list[int]:
        try:
            return self.effects(self.mem.u32(self.mem.u32(self.mem.u32(O.ENEMY_BASE) + 0x4)))
        except (OSError, ValueError):
            return []

    def player(self) -> Snapshot:
        snap = self._read_group(O.PLAYER_BASE, O.PLAYER)
        # A garbage animation type (live 2026-11-28 in an invasion: 31383, every tick) reads as "busy" forever:
        # no ring swap, so Dragon Blood's arrival check never cleared and the greeter held him still the whole
        # invasion. Real types are small (0..~300; 65535 = none): anything from ANIM_TYPE_MAX up is unknown -
        # taken as idle, so nothing waits on it.
        at = snap.values.get("animation_type")
        if at is not None and at >= ANIM_TYPE_MAX:
            snap.values["animation_type"] = 0
            snap.values["anim_type_bad"] = at
        fast = self._read_group(O.ENEMY_BASE, O.SELF_POS)     # per-frame position
        for k, v in fast.values.items():
            snap.values[k + "_slow"] = snap.values.get(k)
            snap.values[k] = v
        return snap

    def self_types(self) -> Snapshot:
        return self._read_group(O.ENEMY_BASE, O.SELF)

    def max_hp(self) -> int | None:
        """Our max HP (the u32 right after HP; read live 2026-11-28: 1980 / 1980)."""
        snap = self._read_group(O.PLAYER_BASE, {"max_hp": ([0x288, 0xC, 0x330, 0x4, 0x2D8], "u32")})
        return snap.values.get("max_hp")

    def quick_items(self) -> list[int]:
        snap = self._read_group(O.CHAR_DATA2_BASE, O.QUICK_ITEMS)
        return [snap.values.get(f"item{i + 1}", -1) for i in range(5)]

    def rings(self) -> list[int]:
        snap = self._read_group(O.CHAR_DATA2_BASE, O.RINGS)
        return [snap.values.get("ring1", -1), snap.values.get("ring2", -1)]

    def camera(self) -> Snapshot:
        return self._read_group(O.CAMERA_BASE, O.CAMERA)


ANIM_TYPE_MAX = 1000


def distance(a: Snapshot, b: Snapshot) -> float:
    return math.hypot(a.loc_x - b.loc_x, a.loc_y - b.loc_y)
