"""Read map collision meshes from PTDE's Havok 2010 packfiles (map/mXX_.../h*.hkx), read-only.

A packfile: a 64-byte header, then section headers (48 bytes each: name[20], absolute data start, then
local / global / virtual fixup, exports, imports and end offsets relative to it). The __data__ section's
fixup tables say where its pointers point (local: within the section; global: into another section) and
which class each object is (virtual fixups -> a name in __classnames__). Collision triangles live in
hkpStorageExtendedMeshShapeMeshSubpartStorage objects: an hkArray (ptr, size, capacity) of hkVector4
vertices and one of 16-bit indices, four per triangle (the fourth is padding).
"""
from __future__ import annotations

import struct
from pathlib import Path

SUBPART = b"hkpStorageExtendedMeshShapeMeshSubpartStorage"


def _sections(b: bytes):
    out = []
    n = struct.unpack_from("<i", b, 0x14)[0]
    for i in range(n):
        o = 0x40 + 48 * i
        name = b[o:o + 20].split(b"\0")[0]
        start, loc, glob, virt, exp, imp, end = struct.unpack_from("<7i", b, o + 20)
        out.append(dict(name=name, start=start, local=loc, glob=glob, virt=virt, exports=exp,
                        imports=imp, end=end))
    return out


def _pairs(b, a, z, n):
    out = []
    for o in range(a, z - 4 * n + 1, 4 * n):
        v = struct.unpack_from(f"<{n}i", b, o)
        if v[0] == -1:
            continue
        out.append(v)
    return out


def read_meshes(path: Path) -> list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]]:
    """[(vertices [(x, y, z)], triangles [(i, j, k)]), ...] for each mesh subpart in the file."""
    b = Path(path).read_bytes()
    secs = _sections(b)
    cn = next(s for s in secs if s["name"] == b"__classnames__")
    data = next(s for s in secs if s["name"] == b"__data__")
    d0 = data["start"]
    local = {src: dst for src, dst in _pairs(b, d0 + data["local"], d0 + data["glob"], 2)}
    virt = _pairs(b, d0 + data["virt"], d0 + data["exports"], 3)
    out = []
    for src, _sec, name_off in virt:
        name = b[cn["start"] + name_off:].split(b"\0")[0]
        if name != SUBPART:
            continue
        arrays = []                                 # (field offset, data offset, size) for each array
        for f in range(src + 4, src + 160, 4):
            if f in local:
                size = struct.unpack_from("<i", b, d0 + f + 4)[0]
                arrays.append((f - src, local[f], size))
            if len(arrays) >= 8:
                break
        verts, tris = None, None
        for fo, dst, size in arrays:
            if verts is None and size > 0:
                # the first filled array is the vertices (hkVector4: x, y, z, w)
                verts = [struct.unpack_from("<3f", b, d0 + dst + 16 * i) for i in range(size)]
                continue
            if verts is not None and size >= 4 and size % 4 == 0 and tris is None:
                idx = struct.unpack_from(f"<{size}H", b, d0 + dst)
                cand = [(idx[i], idx[i + 1], idx[i + 2]) for i in range(0, size, 4)]
                if all(max(t) < len(verts) for t in cand):
                    tris = cand
        if verts and tris:
            out.append((verts, tris))
    return out
