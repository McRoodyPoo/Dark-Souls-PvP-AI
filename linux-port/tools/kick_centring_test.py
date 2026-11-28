"""How long must the stick sit centred before a flick + R1 for the game to give a kick? (2026-11-25)
Walks toward the work spot, centres the stick for N ms, then pushes forward + R1, and records
whether the kick (anim 112 two-handed / 52 one-handed) or a plain R1 (107/46...) came out.
Same setup and safety rules as tools/anim_timing.py (bot stopped, at home, nobody around)."""
from __future__ import annotations
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import anim_timing as A                                  # noqa: E402
from ptde_ai.gamepad import MIDDLE, R1                   # noqa: E402
KICKS = {52, 112}

def trial(rig, centre_ms):
    rig.settle()
    hp0 = rig.state()["hp"]
    walk = rig.stick_heading(rig.facing())
    t0 = time.perf_counter(); seen = []
    while True:
        t = (time.perf_counter() - t0) * 1000
        if t < 500:
            rig.send(*walk)                                # walking forward
        elif t < 500 + centre_ms:
            rig.send()                                     # centred
        elif t < 600 + centre_ms:
            rig.send(*rig.stick_heading(rig.facing()), R1)  # flick forward + R1
        else:
            rig.send()
        a = rig.anim()[0]
        if a and (not seen or seen[-1] != a): seen.append(a)
        if t > 1500 + centre_ms: break
        rig.check(hp0)
        time.sleep(0.003)
    got = "KICK" if set(seen) & KICKS else ("R1 " + str(seen) if seen else "nothing")
    return got

rig = A.Rig(); res = {}
try:
    for n in (0, 0, 20, 20, 35, 35, 35, 35, 50, 50, 50, 50, 70, 70):
        g = trial(rig, n); res.setdefault(n, []).append(g); print(f"centred {n:3} ms -> {g}")
except A.Abort as ex:
    print("ABORTED", ex)
finally:
    rig.pad.close(); rig.focus.close()
    print({k: f"{sum(1 for g in v if g == 'KICK')}/{len(v)} kicks" for k, v in res.items()})
