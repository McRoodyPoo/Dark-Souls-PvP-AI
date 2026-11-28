"""Does a kick come out after a stick-cancelled roll? (user, 2026-11-25)

Roll, then (a) hold the stick from 0.25 s so the roll is cancelled into walking (667 ms on Havel/club),
centre the stick 80 ms and kick (stick forward + R1) at a set time; or (b) the same kick timing with
no stick cancel. Records what came out: kick (112/52), rolling attack (103), something else, or nothing.
Same safety rules and setup as tools/anim_timing.py (bot stopped, game focused, nobody around).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import anim_timing as A                                  # noqa: E402
from ptde_ai.gamepad import CIRCLE, MIDDLE, R1           # noqa: E402

KICK = {52, 112}
OUT = Path(__file__).resolve().parent.parent / "records" / "roll_kick_test.json"


def trial(rig, kick_at_ms, cancel):
    rig.settle()
    hp0 = rig.state()["hp"]
    t0 = time.perf_counter()
    started = None
    seq = []
    last = None
    fwd = None
    last_check = 0
    roll_h = rig.stick_heading(rig.to_centre()[0])
    while True:
        now = time.perf_counter()
        t = now - t0
        s = (now - started) * 1000 if started else None
        lx, ly, b = MIDDLE, MIDDLE, 0
        if t < 0.30:
            # roll fires on B's release; keep the stick held past it (as the bot does)
            lx, ly, b = (*roll_h, CIRCLE if t < 0.06 else 0)
        elif s is not None:
            if cancel and s < kick_at_ms - 80:
                lx, ly = rig.stick_heading(rig.to_centre()[0])    # walk: cancels the roll
            elif kick_at_ms <= s < kick_at_ms + 100:
                if fwd is None:
                    fwd = A.fwd_stick(rig)
                lx, ly, b = (*fwd, R1)
        rig.send(lx, ly, b)
        cur = rig.anim()
        if cur != last:
            if started is None and cur[0] != 0:
                started = now
            if started:
                seq.append((round((now - started) * 1000), cur[0], cur[1]))
            last = cur
        if started and (now - started) * 1000 > kick_at_ms + 1200:
            break
        if t > 6:
            break
        if now - last_check > 0.1:
            rig.check(hp0)
            last_check = now
        time.sleep(0.002)
    rig.send()
    after = [(ms, ty) for ms, ty, _ in seq if ms >= kick_at_ms - 40]
    types = {ty for _, ty in after}
    if types & KICK:
        got = "KICK"
    elif 103 in types:
        got = "rolling attack"
    elif types - {0, 94}:
        got = f"other {sorted(types - {0, 94})}"
    else:
        got = "nothing"
    return got, seq


def main():
    rig = A.Rig()
    res = []
    try:
        series = (False,) if "--no-cancel-only" in sys.argv else (True, False)
        for cancel in series:
            for k in (700, 750, 800, 900, 1000, 1200, 1450, 1750):
                for rep in range(2):
                    got, seq = trial(rig, k, cancel)
                    res.append({"cancel": cancel, "kick_at_ms": k, "got": got, "seq": seq})
                    print(f"{'stick-cancelled' if cancel else 'no cancel      '} kick at {k:4} ms -> {got:15} {[(ms, ty) for ms, ty, _ in seq]}")
    except A.Abort as ex:
        print("ABORTED:", ex)
    finally:
        OUT.write_text(json.dumps(res, indent=1))
        rig.pad.close()
        rig.focus.close()


if __name__ == "__main__":
    main()
