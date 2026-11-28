"""Minimal PTDE PARAM + PARAMDEF reader (GameParam.parambnd / paramdef.paramdefbnd). Read-only.

  python tools/souls_param.py SpEffectParam 3057 3063     # non-zero fields of these rows
  python tools/souls_param.py ThrowParam --fields          # list the struct's fields
"""
from __future__ import annotations

import struct
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from souls_bnd import read_bnd3                        # noqa: E402

DATA = Path.home() / "Games/Dark Souls Prepare to Die Edition/DATA"
PDEF = {"SpEffectParam": "SpEffect", "ThrowParam": "Throw", "AtkParam_Pc": "AtkParam",
        "BehaviorParam_PC": "Behavior", "EquipParamWeapon": "EquipParamWeapon"}
SIZES = {"s8": 1, "u8": 1, "s16": 2, "u16": 2, "s32": 4, "u32": 4, "f32": 4, "dummy8": 1}
FMT = {"s8": "b", "u8": "B", "s16": "h", "u16": "H", "s32": "i", "u32": "I", "f32": "f"}


def _cstr(b, enc="shift_jis"):
    return b.split(b"\0", 1)[0].decode(enc, "replace").strip()


@lru_cache(maxsize=None)
def paramdef(name: str):
    files = read_bnd3(DATA / "paramdef/paramdef.paramdefbnd")
    d = next(f["data"] for f in files if f["name"].replace("\\", "/").endswith(f"/{name}.paramdef"))
    count, fsize = struct.unpack_from("<HH", d, 0x08)
    fields = []
    for i in range(count):
        o = 0x30 + i * fsize
        disp = _cstr(d[o:o + 64])
        dtype = _cstr(d[o + 0x40:o + 0x48], "ascii")
        nbytes = struct.unpack_from("<i", d, o + 0x64)[0]
        itype = _cstr(d[o + 0x6C:o + 0x8C], "ascii")
        iname = _cstr(d[o + 0x8C:o + 0xAC], "ascii")
        fields.append({"disp": disp, "type": dtype or itype, "enum": itype, "bytes": nbytes, "name": iname})
    return fields


def layout(fields):
    """[(field, byte offset, bit offset or None, bit width)] handling name:N bitfields."""
    out, off, bit, unit = [], 0, 0, None
    for f in fields:
        n = f["name"]
        if ":" in n and not n.endswith("]"):
            nm, w = n.rsplit(":", 1)
            w = int(w)
            usz = SIZES.get(f["type"], 1)
            if unit is None or unit[1] != usz or bit + w > usz * 8:
                if unit is not None:
                    off += unit[1]
                unit, bit = (off, usz), 0
            out.append((dict(f, name=nm), unit[0], bit, w))
            bit += w
            continue
        if unit is not None:
            off += unit[1]
            unit, bit = None, 0
        size = f["bytes"] if f["bytes"] > 0 else SIZES.get(f["type"], 1)
        out.append((f, off, None, size))
        off += size
    if unit is not None:
        off += unit[1]
    return out, off


@lru_cache(maxsize=None)
def rows(param: str):
    files = read_bnd3(DATA / "param/GameParam/GameParam.parambnd")
    d = next(f["data"] for f in files if f["name"].replace("\\", "/").endswith(f"/{param}.param"))
    count = struct.unpack_from("<H", d, 0x0A)[0]
    lay, size = layout(paramdef(PDEF.get(param, param)))
    out = {}
    for i in range(count):
        rid, doff, _noff = struct.unpack_from("<iii", d, 0x30 + 12 * i)
        vals = {}
        for f, off, bit, w in lay:
            t = f["type"]
            if f["name"].startswith(("pad", "dummy")) or t == "dummy8":
                continue
            if bit is not None:
                usz = SIZES.get(t, 1)
                raw = int.from_bytes(d[doff + off:doff + off + usz], "little")
                vals[f["name"]] = (raw >> bit) & ((1 << w) - 1)
            elif t in FMT:
                vals[f["name"]] = struct.unpack_from("<" + FMT[t], d, doff + off)[0]
        out[rid] = vals
    return out


if __name__ == "__main__":
    param, *ids = sys.argv[1:]
    if ids == ["--fields"]:
        lay, size = layout(paramdef(PDEF.get(param, param)))
        for f, off, bit, w in lay:
            print(f"{off:4} {'' if bit is None else f'bit{bit}:{w}':8} {f['type']:6} {f['name']:32} {f['disp']}")
        print("row size", size)
    else:
        R = rows(param)
        disp = {f["name"].split(":")[0]: f["disp"] for f in paramdef(PDEF.get(param, param))}
        for i in ids:
            r = R.get(int(i))
            print(f"== {param} {i}" + ("" if r else ": not found"))
            for k, v in (r or {}).items():
                if v not in (0, -1, 0.0, 1.0) or k in ("effectEndurance",):
                    print(f"   {k:32} {v!r:>12}   {disp.get(k, '')}")
