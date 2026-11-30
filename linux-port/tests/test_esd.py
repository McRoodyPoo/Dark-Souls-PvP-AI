"""tools/esd.py: the ESD bytecode decoder and file reader (no game files needed)."""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import esd                                             # noqa: E402


def test_decodes_expressions_from_the_real_file():
    """Byte strings copied from c0000.esd (mctde 0.88) with what they mean."""
    assert esd.decode(bytes.fromhex("823101000082e900000085a1")) == "f305(233)"
    assert esd.decode(bytes.fromhex("821701000084a1")) == "f279()"
    assert esd.decode(bytes.fromhex("82ca00000084aa4895a6a1")) == "((r3 := f202()) == 8)"
    assert esd.decode(bytes.fromhex("822d0100004185a1")) == "f301(1)"
    assert esd.decode(bytes.fromhex("40a1")) == "0" and esd.decode(bytes.fromhex("41a1")) == "1"


def test_decodes_floats_strings_and_survives_garbage():
    assert esd.decode(b"\x80" + struct.pack("<f", 0.2) + b"\xa1") == "0.2"
    assert esd.decode(b"\xa5" + "待機".encode("utf-16-le") + b"\0\0\xa1") == "'待機'"
    assert esd.decode(bytes.fromhex("95a1")).startswith("raw:")          # an operator with nothing to work on


def _tiny_esd() -> bytes:
    """One group, two states: 0 -> 1 if f0(0) (doing command 123), 1 has nothing."""
    D = esd.DATA
    ev = bytes.fromhex("404085a1")                     # f0(0)
    arg = bytes.fromhex("41a1")                        # 1
    lay = {"group": 0x2C, "states": 0x40, "cond": 0x90, "cmd_entry": 0xB0, "cmd_pass": 0xC0,
           "args": 0xD0, "condoffs": 0xD8, "ev": 0xE0, "arg": 0xE8}
    b = bytearray(D + 0x100)
    b[:4] = b"fSSL"
    struct.pack_into("<2i", b, D + 0x14, lay["group"], 1)
    struct.pack_into("<4i", b, D + lay["group"], 7, lay["states"], 2, lay["states"])
    struct.pack_into("<9i", b, D + lay["states"], 0, lay["condoffs"], 1, lay["cmd_entry"], 1, -1, 0, -1, 0)
    struct.pack_into("<9i", b, D + lay["states"] + 0x24, 1, -1, 0, -1, 0, -1, 0, -1, 0)
    struct.pack_into("<7i", b, D + lay["cond"], lay["states"] + 0x24, lay["cmd_pass"], 1, -1, 0, lay["ev"], len(ev))
    struct.pack_into("<4i", b, D + lay["cmd_entry"], 1, 101, lay["args"], 1)
    struct.pack_into("<4i", b, D + lay["cmd_pass"], 1, 123, -1, 0)
    struct.pack_into("<2i", b, D + lay["args"], lay["arg"], len(arg))
    struct.pack_into("<i", b, D + lay["condoffs"], lay["cond"])
    b[D + lay["ev"]: D + lay["ev"] + len(ev)] = ev
    b[D + lay["arg"]: D + lay["arg"] + len(arg)] = arg
    return bytes(b)


def test_reads_states_conditions_and_commands():
    g = esd.parse(_tiny_esd())[7]
    assert g["init"] == 0 and sorted(g["states"]) == [0, 1]
    s0 = g["states"][0]
    assert s0["entry"] == [(1, 101, ["1"])] and s0["exit"] == []
    (c,) = s0["conds"]
    assert c["if"] == "f0(0)" and c["target"] == 1 and c["do"] == [(1, 123, [])]
    assert esd.targets(s0) == [1] and esd.functions(s0) == {0}
    assert g["states"][1]["conds"] == [] and esd.animation(s0) == ""


def test_names_attack_animations_by_the_wikis_schema():
    assert esd.action_name(3000) == "right hand quick attack A"
    assert esd.action_name(4300) == "both hands strong attack A"
    assert esd.action_name(3100) == "right hand kick" and esd.action_name(3600) == "right hand jumping attack"
    assert esd.action_name(3305) == "right hand strong attack A (broken weapon)"


def test_weapon_weight_rate_decides_how_early_a_cancel_opens():
    """a35_3000's numbers: jump table 4 from 1967 ms, its early event (type 300, judged by weapon weight)
    1833-1967 ms. Rate 0 opens it at the event's start, 1 not early at all, 0.7 in between."""
    ev = [{"type": 0, "jt": 4, "start": 0.0, "end": 0.067},
          {"type": 0, "jt": 4, "start": 1.967, "end": 3.0},
          {"type": 300, "start": 1.833, "end": 1.967, "params": [(2 << 16) | 4, 0, 0]},
          {"type": 300, "start": 1.9, "end": 1.967, "params": [(1 << 16) | 4, 0, 0]},     # another judge: ignored
          {"type": 0, "jt": 26, "start": 2.1, "end": 3.0}]
    assert esd.cancel_open_ms(ev, 4, 0.0) == 1833 and esd.cancel_open_ms(ev, 4, 1.0) == 1967
    assert esd.cancel_open_ms(ev, 4, 0.7) == 1927
    assert esd.cancel_open_ms(ev, 26, 0.0) == 2100 and esd.cancel_open_ms(ev, 32, 0.0) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
