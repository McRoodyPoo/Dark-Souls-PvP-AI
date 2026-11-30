"""Read PTDE player TimeAct (TAE) event data from chr/c0000.anibnd - read-only.

Every animation's events with start/end times (seconds), event type and, for JumpTable events
(type 0), the jump-table ID with DSAnimStudio's DS1 template names (cancel windows, dodge flags...).
Animation ids are aXX_YYYY = XX * 10000 + YYYY, the same numbers the bot reads as anim_id
(e.g. 354100 = a35_4100 = two-handed Great Club kick, 700 = a00_0700 = roll).

  python tools/tae.py 354100 700            # dump these animations
  python tools/tae.py --find-jt 26          # animations with a given jump-table id
"""
from __future__ import annotations

import struct
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from souls_bnd import read_bnd3                        # noqa: E402

ANIBND = Path.home() / "Games/Dark Souls Prepare to Die Edition/DATA/chr/c0000.anibnd"
TEMPLATE = Path("/mnt/bigboy/Dark Souls/Mods/DSAnimStudio/Res/TAE.Template.DS1.xml")


@lru_cache(maxsize=1)
def names():
    """(event type -> name, jump-table id -> name) from DSAnimStudio's DS1 template."""
    ev, jt = {}, {}
    if TEMPLATE.exists():
        root = ET.parse(TEMPLATE).getroot()
        for e in root.iter("event"):
            ev[int(e.get("id"))] = e.get("name") or f"Event{e.get('id')}"
            if e.get("id") == "0":
                for ent in e.iter("entry"):
                    jt[int(ent.get("value"))] = ent.get("name")
    return ev, jt


def parse_tae(b: bytes, tae_id: int) -> dict:
    assert b[:4] == b"TAE "
    count, aoff = struct.unpack_from("<ii", b, 0x54)
    out = {}
    for i in range(count):
        num, off = struct.unpack_from("<ii", b, aoff + 8 * i)
        ec, eho, _egc, _ego, _tc, _to, _afo = struct.unpack_from("<7i", b, off)
        events = []
        for k in range(ec):
            st, en, body = struct.unpack_from("<3i", b, eho + 12 * k)
            s = struct.unpack_from("<f", b, st)[0]
            e = struct.unpack_from("<f", b, en)[0]
            ty, po = struct.unpack_from("<2i", b, body)
            ev = {"start": round(s, 4), "end": round(e, 4), "type": ty}
            if ty == 0:
                jid, a, bb, c, d, ee = struct.unpack_from("<ifiBBh", b, po)
                ev.update(jt=jid, argA=a, argB=bb, argC=c, argD=d, argE=ee)
            else:
                n = max(0, min(3, (len(b) - po) // 4))
                ev["params"] = list(struct.unpack_from(f"<{n}i", b, po))
            events.append(ev)
        out[tae_id * 10000 + num] = events
    return out


def parse_refs(b: bytes, tae_id: int) -> dict:
    """{animation: the animation it borrows its events from} for this file's reference entries
    (animation-file type 1: e.g. a79_3301 points at a79_3300 and adds only a few events of its own)."""
    count, aoff = struct.unpack_from("<ii", b, 0x54)
    out = {}
    for i in range(count):
        num, off = struct.unpack_from("<ii", b, aoff + 8 * i)
        afo = struct.unpack_from("<7i", b, off)[6]
        kind, _a, _b, ref = struct.unpack_from("<4i", b, afo)
        if kind == 1 and ref > 0:
            out[tae_id * 10000 + num] = ref
    return out


@lru_cache(maxsize=1)
def all_refs() -> dict:
    refs = {}
    for f in read_bnd3(ANIBND):
        if f["name"].endswith(".tae"):
            refs.update(parse_refs(f["data"], int(Path(f["name"].replace("\\", "/")).stem[1:])))
    return refs


def events(aid: int) -> list:
    """An animation's events, with the ones it borrows through reference entries (own events last)."""
    anims, refs, out, seen = all_anims(), all_refs(), [], set()
    while aid in anims and aid not in seen:
        seen.add(aid)
        out = anims[aid] + out
        aid = refs.get(aid, -1)
    return out


@lru_cache(maxsize=1)
def all_anims() -> dict:
    anims = {}
    for f in read_bnd3(ANIBND):
        if f["name"].endswith(".tae"):
            tid = int(Path(f["name"].replace("\\", "/")).stem[1:])
            anims.update(parse_tae(f["data"], tid))
    return anims


def describe(ev) -> str:
    evn, jtn = names()
    if ev["type"] == 0:
        n = jtn.get(ev["jt"], f"{ev['jt']}: ?")
        extra = f" A={ev['argA']:g} B={ev['argB']}" if (ev["argA"] or ev["argB"] not in (0, -1)) else ""
        return f"JumpTable {n}{extra}"
    return f"{evn.get(ev['type'], 'Event' + str(ev['type']))} {ev['params']}"


def dump(aid: int) -> None:
    ev = all_anims().get(aid)
    if ev is None:
        print(f"a{aid // 10000:02d}_{aid % 10000:04d}: not found")
        return
    end = max((e["end"] for e in ev), default=0)
    print(f"a{aid // 10000:02d}_{aid % 10000:04d}  (events up to {end * 1000:.0f} ms)")
    for e in sorted(ev, key=lambda e: (e["start"], e["type"])):
        if e["type"] in (96, 99, 100, 101, 104, 108, 109, 110, 112, 114, 115, 116, 117, 118, 119, 120, 121,
                         128, 129, 130, 144, 145, 229):
            continue                                   # effects / sounds / rumble
        print(f"  {e['start'] * 1000:6.0f} - {e['end'] * 1000:6.0f} ms  {describe(e)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--find-jt"]:
        j = int(args[1])
        for aid, ev in sorted(all_anims().items()):
            hits = [e for e in ev if e["type"] == 0 and e["jt"] == j]
            if hits:
                print(f"a{aid // 10000:02d}_{aid % 10000:04d}: " + ", ".join(f"{h['start']*1000:.0f}-{h['end']*1000:.0f}" for h in hits))
    else:
        for a in args:
            dump(int(a))
