"""Read a PTDE map's part list (map/MapStudio/mXX_XX_XX_XX.msb), read-only.

The file is a chain of parameter tables (models, events, points, parts): each is (0, name offset, n) + n offsets -
n-1 entries, then the next table (0 = none). A part entry: name offset, type, index, model index, sib offset,
position (3 floats), rotation (3, degrees), scale (3), draw / display groups, then offsets to its entity data and
its type data. For a collision part (type 5) the type data starts with its hit filter: who the collision is
solid for. Live 2026-11-28 the collision grid was built from every h*.hkx in the folder - camera-only, NPC-only
and kill-plane pieces included - and a ramp over some stairs that isn't there for players hid the real steps.
"""
from __future__ import annotations

import struct
from pathlib import Path

PART_COLLISION = 5
# hit filters solid for a player: 0-8 (8 = normal; 0-7 = normal without the detailed mesh) and 17 (normal, switched
# by map events). Not: 9 / 16 (water), 11 / 19 (NPCs only), 13 (death camera), 14 / 15 (lethal fall, kill plane), 20+
PLAYER_SOLID = frozenset(range(0, 9)) | {17}


def _cstr(b: bytes, o: int) -> str:
    return b[o:b.index(b"\0", o)].decode("shift-jis", "replace")


def _tables(b: bytes) -> dict[str, tuple[int, ...]]:
    out, o = {}, 0
    while True:
        _unk, name_off, n = struct.unpack_from("<3i", b, o)
        offs = struct.unpack_from(f"<{n}i", b, o + 12)
        out[_cstr(b, name_off)] = offs[:-1]
        if offs[-1] == 0:
            return out
        o = offs[-1]


def parts(path: Path) -> list[dict]:
    """[{name, type, model, pos, rot, scale, hit_filter (collision parts)}]"""
    b = Path(path).read_bytes()
    t = _tables(b)
    models = [_cstr(b, o + struct.unpack_from("<i", b, o)[0]) for o in t["MODEL_PARAM_ST"]]
    out = []
    for o in t["PARTS_PARAM_ST"]:
        no, typ, _idx, mi, _sib = struct.unpack_from("<5i", b, o)
        d = dict(name=_cstr(b, o + no), type=typ, model=models[mi] if 0 <= mi < len(models) else None,
                 pos=struct.unpack_from("<3f", b, o + 0x14), rot=struct.unpack_from("<3f", b, o + 0x20),
                 scale=struct.unpack_from("<3f", b, o + 0x2C))
        if typ == PART_COLLISION:
            d["hit_filter"] = b[o + struct.unpack_from("<i", b, o + 0x5C)[0]]
        out.append(d)
    return out


def player_collision_models(path: Path) -> list[str]:
    """Model names (h0000B0, ...) of the collision a player stands on and walks into, placed as built (no
    transform: the map's own pieces - a mod's moved pieces, like the arena's, are left out)."""
    out = []
    for p in parts(path):
        if p["type"] != PART_COLLISION or p.get("hit_filter") not in PLAYER_SOLID or not p["model"]:
            continue
        if any(abs(v) > 1e-3 for v in p["pos"] + p["rot"]) or any(abs(v - 1.0) > 1e-3 for v in p["scale"]):
            continue
        if p["model"] not in out:
            out.append(p["model"])
    return out
