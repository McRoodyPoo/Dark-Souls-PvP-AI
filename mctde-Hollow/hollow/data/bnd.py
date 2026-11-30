"""Minimal BND3 reader (PTDE .anibnd / .chrbnd, uncompressed). Read-only."""
from __future__ import annotations
import struct
from pathlib import Path


def read_bnd3(path):
    b = Path(path).read_bytes()
    assert b[:4] == b"BND3", "not a BND3"
    fmt = b[0x0C]
    count = struct.unpack_from("<i", b, 0x10)[0]
    has_id, has_name, has_unc = fmt & 0x40, fmt & 0x20, fmt & 0x04
    hdr = 4 + 4 + 4 + (4 if has_id else 0) + (4 if has_name else 0) + (4 if has_unc else 0)
    out = []
    for i in range(count):
        o = 0x20 + i * hdr
        _flags, size, off = struct.unpack_from("<iii", b, o)
        p = o + 12
        fid = name = None
        if has_id:
            fid = struct.unpack_from("<i", b, p)[0]; p += 4
        if has_name:
            no = struct.unpack_from("<i", b, p)[0]; p += 4
            end = b.index(b"\0", no)
            name = b[no:end].decode("shift_jis", "replace")
        out.append({"id": fid, "name": name, "data": b[off:off + size]})
    return out


def read_fmg(data: bytes) -> dict:
    """DS1 FMG (text table, version 1, little endian): {id: text}."""
    groups, strings, soff = struct.unpack_from("<iii", data, 0x0C)
    offs = struct.unpack_from(f"<{strings}i", data, soff)
    out = {}
    for g in range(groups):
        idx, first, last = struct.unpack_from("<iii", data, 0x1C + 12 * g)
        for n, i in enumerate(range(first, last + 1)):
            o = offs[idx + n]
            if o > 0:
                end = o
                while data[end:end + 2] != b"\0\0":
                    end += 2
                out[i] = data[o:end].decode("utf-16-le", "replace")
    return out
