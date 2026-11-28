"""Measure the bot's own animation timings live: full length and cancel points (user, 2026-11-25:
"Start an animation, then spam buttons or the control sticks until the animation changes. You can
then figure out the total duration of an animation by allowing it to play fully").

For each base action (kick, roll, backstep, R1, jumping attack):
  * full: do it with no other input and time it from the first changed animation frame until
    the character is idle again (animation_type back to 0);
  * cancel points: do it again and spam one follow-up (roll, R1, kick, stick) from the first
    frame; the cancel point is when the animation first turns into something that isn't part of
    the base action. Repeated with shifted spam phases (the game runs at 30 fps).

Needs the game focused, the character standing in the arena with nobody else around, and the bot
NOT running (this creates its own virtual pad, which must be the only one / XInput slot 0).
Memory is read-only. Aborts if anyone shows up, HP drops, the character teleports (summoned) or
the window loses focus. Results: records/anim_timing.json.

  python tools/anim_timing.py                    # everything, 3 reps
  python tools/anim_timing.py --only kick,roll --reps 2
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ptde_ai import offsets as O                       # noqa: E402
from ptde_ai.focus import FocusWatch                   # noqa: E402
from ptde_ai.gamepad import (CIRCLE, MIDDLE, R1, R2,   # noqa: E402
                             VirtualPad)
from ptde_ai.memory import ProcMem                     # noqa: E402
from ptde_ai.process import find_game_pid              # noqa: E402
from ptde_ai.state import StateReader                  # noqa: E402
from ptde_ai.steer import Steering                     # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "records" / "anim_timing.json"
ARENA = json.loads((Path(__file__).resolve().parent.parent / "arena.json").read_text())
FRAME = 1 / 30
PULSE_ON, PULSE_OFF = 0.070, 0.070       # >= 2 game frames each, so every press registers
MIN_STAMINA = 150
PLAYER_TYPES = {0, 1, 2, 8}              # other humans in our world (NPCs are 5 / 7)


class Abort(Exception):
    pass


class Rig:
    def __init__(self):
        self.mem = ProcMem(find_game_pid())
        self.rd = StateReader(self.mem)
        self.steer = Steering.load()
        self.focus = FocusWatch()
        self.pad = VirtualPad()
        time.sleep(2.0)                   # let Wine pick the pad up
        self.chr0 = self.rd.self_types().values.get("chr_type")
        s = self.state()
        self.last_pos = (s["loc_x"], s["loc_y"], time.perf_counter())
        # Our summon sign is where we start. Standing on it puts "A: Check your Summon Sign" on
        # screen, and then B doesn't roll (live 2026-11-25): work 2.5 m away from it.
        c = ARENA["center"]
        dx, dy = c["x"] - s["loc_x"], c["y"] - s["loc_y"]
        n = math.hypot(dx, dy)
        ux, uy = (dx / n, dy / n) if n > 0.5 else (0.0, 1.0)
        self.home = (s["loc_x"] + 2.5 * ux, s["loc_y"] + 2.5 * uy)

    # ---- reads -------------------------------------------------------------------------
    def _f(self, name):
        chain, typ = O.PLAYER[name]
        addr = self.mem.chain(O.PLAYER_BASE, chain)
        return {"u16": self.mem.u16, "i32": self.mem.i32, "f32": self.mem.f32,
                "u32": self.mem.u32, "u8": self.mem.u8}[typ](addr)

    def anim(self):
        return self._f("animation_type"), self._f("anim_id")

    def state(self):
        return {k: self._f(k) for k in ("loc_x", "loc_y", "rotation", "hp", "stamina", "two_handing")}

    def cam_yaw(self):
        return self.rd.camera().values["yaw"]

    # ---- safety ------------------------------------------------------------------------
    def check(self, hp0=None):
        if self.focus.focused is False:
            raise Abort("game window lost focus")
        if self.rd.self_types().values.get("chr_type") != self.chr0:
            raise Abort("character type changed (summoned?)")
        s = self.state()
        x, y, t = self.last_pos
        now = time.perf_counter()
        if math.hypot(s["loc_x"] - x, s["loc_y"] - y) > 4.0 and now - t < 1.0:
            raise Abort("character teleported")
        self.last_pos = (s["loc_x"], s["loc_y"], now)
        if hp0 is not None and s["hp"] < hp0:
            raise Abort("took damage")
        for c in self.rd.slots():
            if c["chr_type"] in PLAYER_TYPES and c["hp"] > 0:
                raise Abort(f"another player is here (slot {c['slot']}, chr type {c['chr_type']})")
        return s

    # ---- stick helpers -----------------------------------------------------------------
    def stick_heading(self, h, mag=1.0):
        return self.steer.stick_for_heading(h, self.cam_yaw(), magnitude=mag)

    def facing(self):
        r = self._f("rotation")
        return math.atan2(math.sin(r + math.pi), math.cos(r + math.pi))   # matches G.facing_heading

    def to_centre(self):
        """Heading and distance to the work spot (2.5 m off our summon sign, toward the centre)."""
        s = self.state()
        hx, hy = self.home
        return math.atan2(hx - s["loc_x"], hy - s["loc_y"]), math.hypot(hx - s["loc_x"], hy - s["loc_y"])

    def send(self, lx=MIDDLE, ly=MIDDLE, buttons=0):
        p = self.pad
        p.reset()
        p.lx, p.ly, p.buttons = lx, ly, buttons
        p.send()

    # ---- between trials ----------------------------------------------------------------
    def settle(self):
        """Idle, near the arena centre, stamina up."""
        self.send()
        t_end = time.perf_counter() + 20
        while time.perf_counter() < t_end:
            h, d = self.to_centre()
            if d > 0.8:
                lx, ly = self.stick_heading(h)
                self.send(lx, ly)
                time.sleep(0.03)
                self.check()
                continue
            self.send()
            s = self.check()
            a, _ = self.anim()
            if a == 0 and s["stamina"] >= MIN_STAMINA:
                time.sleep(0.4)
                if self.anim()[0] == 0:
                    return
            time.sleep(0.05)
        raise Abort("couldn't settle (stuck in an animation or out of stamina)")


def fwd_stick(rig):
    return rig.stick_heading(rig.facing())


# ---- base actions: a function (rig, t_since_start) -> (lx, ly, buttons) --------------------------
def base_kick(rig, t, cache={}):
    if t < 0.08:
        return MIDDLE, MIDDLE, 0
    if t < 0.18:
        if "fwd" not in cache or t < 0.09:
            cache["fwd"] = fwd_stick(rig)
        return (*cache["fwd"], R1)
    return MIDDLE, MIDDLE, 0


def base_roll(rig, t, cache={}):
    # Like the bot: B for 60 ms, stick held 300 ms. Letting go of the stick on the same frame as B
    # (the roll fires on B's release) often gave no roll at all (live 2026-11-25).
    if t < 0.30:
        if t < 0.01 or "h" not in cache:
            cache["h"] = rig.stick_heading(rig.to_centre()[0])
        return (*cache["h"], CIRCLE if t < 0.06 else 0)
    return MIDDLE, MIDDLE, 0


def base_backstep(rig, t):
    return (MIDDLE, MIDDLE, CIRCLE) if t < 0.10 else (MIDDLE, MIDDLE, 0)


def base_r1(rig, t):
    return (MIDDLE, MIDDLE, R1) if t < 0.10 else (MIDDLE, MIDDLE, 0)


def base_jump(rig, t, cache={}):
    if t < 0.08:
        return MIDDLE, MIDDLE, 0
    if t < 0.18:
        if t < 0.09 or "fwd" not in cache:
            cache["fwd"] = fwd_stick(rig)
        return (*cache["fwd"], R2)
    return MIDDLE, MIDDLE, 0


BASES = {"kick": base_kick, "roll": base_roll, "backstep": base_backstep, "r1": base_r1, "jump": base_jump}


# ---- follow-up spam: (rig, t_since_spam_start, phase) -> (lx, ly, buttons) -------------------------
def pulse(t, phase):
    period = PULSE_ON + PULSE_OFF
    return ((t + phase) % period) < PULSE_ON


def spam_roll(rig, t, phase):
    lx, ly = rig.stick_heading(rig.to_centre()[0])
    return (lx, ly, CIRCLE) if pulse(t, phase) else (lx, ly, 0)


def spam_r1(rig, t, phase):
    return (MIDDLE, MIDDLE, R1) if pulse(t, phase) else (MIDDLE, MIDDLE, 0)


def spam_kick(rig, t, phase):
    # a kick needs the stick pushed forward on the same frame as R1, from centre: 80 ms centred,
    # then 70 ms forward + R1
    period = 0.15
    k = (t + phase) % period
    if k < 0.08:
        return MIDDLE, MIDDLE, 0
    return (*fwd_stick(rig), R1)


def spam_stick(rig, t, phase):
    return (*rig.stick_heading(rig.to_centre()[0]), 0)


FOLLOWUPS = {"roll": spam_roll, "r1": spam_r1, "kick": spam_kick, "stick": spam_stick}


def run_trial(rig, base, follow=None, phase=0.0, timeout=4.0):
    """Returns (transitions [(ms from animation start, type, id)], start_ms_after_press)."""
    rig.settle()
    hp0 = rig.state()["hp"]
    a0 = rig.anim()
    t_press = time.perf_counter()
    started = None
    trans = []
    last = a0
    last_check = 0.0
    while True:
        now = time.perf_counter()
        t = now - t_press
        if started is None:
            lx, ly, b = BASES[base](rig, t)
        else:
            lx, ly, b = BASES[base](rig, t)
            if follow is not None and b == 0 and lx == MIDDLE and ly == MIDDLE:
                lx, ly, b = FOLLOWUPS[follow](rig, now - started, phase)
        rig.send(lx, ly, b)
        cur = rig.anim()
        if cur != last:
            if started is None and cur[0] != 0:
                started = now
            if started is not None:
                trans.append((round((now - started) * 1000), cur[0], cur[1]))
            last = cur
        if started is not None and cur[0] == 0 and (now - started) > 0.15:
            break                                   # back to idle
        if t > timeout:
            break
        if now - last_check > 0.1:
            rig.check(hp0)
            last_check = now
        time.sleep(0.002)
    rig.send()
    if started is None:
        return None, None
    return trans, round((started - t_press) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(BASES))
    ap.add_argument("--follow", default=",".join(FOLLOWUPS))
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    bases = [b for b in a.only.split(",") if b]
    follows = [f for f in a.follow.split(",") if f]
    rig = Rig()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    results["_meta"] = {"two_handing": rig.state()["two_handing"], "r_weapon": rig._f("r_weapon"),
                        "date": time.strftime("%Y-%m-%d %H:%M")}
    try:
        if rig.focus.focused is not True:
            print("note: can't confirm the game window is focused; continuing (aborts if it reports unfocused)")
        for base in bases:
            res = results.setdefault(base, {})
            fulls, types = [], set()
            for rep in range(a.reps):
                tr, lag = run_trial(rig, base)
                if not tr:
                    print(f"{base}: didn't start (rep {rep + 1})")
                    continue
                end = tr[-1][0] if tr[-1][1] == 0 else None
                types |= {ty for _, ty, _ in tr if ty != 0}
                fulls.append(end)
                print(f"{base} full #{rep + 1}: started {lag} ms after the press, idle again at {end} ms, "
                      f"sequence {[(ms, ty) for ms, ty, _ in tr]}")
            ok = [f for f in fulls if f is not None]
            res["full_ms"] = st.median(ok) if ok else None
            res["full_all"] = fulls
            res["types"] = sorted(types)
            res.setdefault("cancel", {})
            for fol in follows:
                outs = []
                for rep in range(a.reps):
                    phase = rep * (PULSE_ON + PULSE_OFF) / a.reps
                    tr, lag = run_trial(rig, base, fol, phase)
                    if not tr:
                        continue
                    # first frame that isn't part of the base action. Walking reads as type 0 too,
                    # so going "idle" well before the full length is a cancel (by the stick).
                    first = next(((ms, ty) for ms, ty, _ in tr if ty not in types), None)
                    full = res.get("full_ms")
                    if first and (full is None or first[0] < full - 50):
                        into = "walk/idle (0)" if first[1] == 0 else first[1]
                        outs.append({"ms": first[0], "into": first[1]})
                        print(f"  {base} -> {fol} #{rep + 1}: cancelled at {first[0]} ms into {into}")
                    else:
                        outs.append({"ms": None, "ended_at": first[0] if first else None})
                        print(f"  {base} -> {fol} #{rep + 1}: no cancel (ended at {first[0] if first else '?'} ms)")
                ms = [o["ms"] for o in outs if o["ms"] is not None]
                res["cancel"][fol] = {"min_ms": min(ms) if ms else None,
                                      "median_ms": st.median(ms) if ms else None, "runs": outs}
            OUT.write_text(json.dumps(results, indent=1))
    except Abort as ex:
        print(f"ABORTED: {ex}")
    finally:
        OUT.write_text(json.dumps(results, indent=1))
        rig.pad.close()
        rig.focus.close()
    print("\nsummary (ms from the first animation frame):")
    for base in bases:
        r = results.get(base, {})
        c = r.get("cancel", {})
        print(f"  {base:9} full {r.get('full_ms')}  " + "  ".join(
            f"{f}:{c[f]['min_ms']}" for f in follows if f in c))


if __name__ == "__main__":
    main()
