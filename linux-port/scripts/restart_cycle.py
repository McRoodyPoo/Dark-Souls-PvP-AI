"""Restart Dark Souls every couple of hours (user 2026-11-26), never during a multiplayer session.

  .venv/bin/python -u scripts/restart_cycle.py            # supervise forever (logs/restart-cycle.log)
  .venv/bin/python -u scripts/restart_cycle.py --now      # one restart right away, then supervise
  .venv/bin/python -u scripts/restart_cycle.py --probe    # menu probe: one START per line typed into
                                                          #   logs/probe.cmd, a screenshot after each

A restart:
  1. waits until the game has run --every hours and nobody else has been in the bot's world (and
     the bot hasn't been summoned) for --quiet seconds, and the user isn't driving (handoff);
  2. stops the bot cleanly (SIGTERM: it writes logs/quick_item.json), closes the game window;
  3. launches the game in gamescope (DSCM off for the launch, then on, DSCM outside gamescope),
     moves gamescope to the LEFT monitor;
  4. with its own pad in XInput slot 0: START until the character select screen (A on the
     mctde-Link warning box), then DOWN + A (slot 2, "hmgc"), waits for the character to load;
  5. starts the bot again, carrying over the quick-item count.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DATA = Path.home() / "Games/Dark Souls Prepare to Die Edition/DATA"
LOG_DIR = ROOT / "logs"
BOT_LOG = LOG_DIR / "run-stdout.log"
QUICK_ITEM_FILE = LOG_DIR / "quick_item.json"
SCRATCH = Path(os.environ.get("PTDE_SCRATCH", LOG_DIR / "restart-shots"))
BOT_CMD = ["kde-inhibit", "--power", "--screenSaver", str(ROOT / ".venv/bin/python"), "-u",
           "scripts/run_bot.py", "--red-sign", "--start-as-bot", "--stream"]
PLAYER_CHR_TYPES = {0, 1, 2, 8}


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- processes

def game_pid() -> int | None:
    from ptde_ai.process import find_game_pid
    try:
        return find_game_pid()
    except Exception:
        return None


def proc_start_time(pid: int) -> float:
    """Wall-clock start time of a process."""
    ticks = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    boot = next(float(l.split()[1]) for l in Path("/proc/stat").read_text().splitlines()
                if l.startswith("btime"))
    return boot + ticks / os.sysconf("SC_CLK_TCK")


def bot_pids() -> list[int]:
    """The bot's python process(es) - not kde-inhibit, not this script."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if argv and argv[0].endswith(b"python") and any(a.endswith(b"scripts/run_bot.py") for a in argv):
            out.append(int(d.name))
    return out


def pids_named(fragment: str) -> list[int]:
    r = subprocess.run(["pgrep", "-f", fragment], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if int(x) != os.getpid()]


# ---------------------------------------------------------------- KWin

def kwin_run(js: str, name: str) -> None:
    f = Path(tempfile.mkstemp(suffix=".js", prefix="ptde_restart_")[1])
    f.write_text(js)
    q = lambda *a: subprocess.run(["qdbus6", "org.kde.KWin", "/Scripting", *a],
                                  capture_output=True, text=True, timeout=5).stdout.strip()
    try:
        q("org.kde.kwin.Scripting.unloadScript", name)
        q("org.kde.kwin.Scripting.loadScript", str(f), name)
        q("org.kde.kwin.Scripting.start")
        time.sleep(0.5)
    finally:
        q("org.kde.kwin.Scripting.unloadScript", name)
        f.unlink(missing_ok=True)


def gamescope_to_left() -> None:
    kwin_run("""
var screens = workspace.screens.slice().sort(function(a, b) { return a.geometry.x - b.geometry.x; });
var list = workspace.windowList();
for (var i = 0; i < list.length; i++) {
    var w = list[i];
    if (String(w.resourceClass).toLowerCase().indexOf("gamescope") >= 0) workspace.sendClientToScreen(w, screens[0]);
}
""", "ptde_gamescope_left")


def close_game_window() -> None:
    kwin_run("""
var list = workspace.windowList();
for (var i = 0; i < list.length; i++) {
    var w = list[i];
    if (String(w.resourceClass).toLowerCase().indexOf("gamescope") >= 0 || w.caption.toUpperCase() == "DARK SOULS")
        w.closeWindow();
}
""", "ptde_close_game")


# ---------------------------------------------------------------- game state

def reader():
    from ptde_ai.memory import ProcMem
    from ptde_ai.state import StateReader
    pid = game_pid()
    return None if pid is None else StateReader(ProcMem(pid))


def session_active(r) -> tuple[bool, str]:
    """(busy, why): the bot is summoned, or another player is in its world."""
    try:
        me = r.self_types().values.get("chr_type")
    except Exception:
        return True, "can't read our character (loading?)"
    if me is None:
        return True, "no character loaded"
    if me in (1, 2):
        return True, f"we're summoned (chr_type {me})"
    try:
        others = [s for s in r.slots() if s["chr_type"] in PLAYER_CHR_TYPES and s["hp"] > 0]
    except Exception:
        return True, "can't read the character table"
    if others:
        return True, f"{len(others)} other player(s) in our world"
    return False, "alone at home"


def user_driving() -> bool:
    """The user took the controller (handoff); last control line in the bot log says YOU."""
    try:
        with BOT_LOG.open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 200_000))
            tail = f.read().decode(errors="replace")
    except OSError:
        return False
    i_you, i_bot = tail.rfind("control -> YOU"), tail.rfind("control -> BOT")
    return i_you > i_bot


def character_loaded(r) -> bool:
    try:
        return r.self_types().values.get("chr_type") in (0, 8) and r.player() is not None
    except Exception:
        return False


# ---------------------------------------------------------------- screen

def screenshot_left(path: Path):
    """Left monitor (x 0-1919) as a PIL image, also saved to path."""
    from PIL import Image
    full = path.with_suffix(".full.png")
    im = None
    for attempt in range(4):
        # spectacle can return before the file is on disk (2026-11-26 23:24: the open failed, the
        # file turned up a moment later, and the uncaught error killed the whole cycle with the
        # game left on the title screen all night): wait for it, and take another if it never comes
        full.unlink(missing_ok=True)
        try:
            subprocess.run(["spectacle", "-b", "-n", "-f", "-o", str(full)], capture_output=True,
                           timeout=20)
        except subprocess.TimeoutExpired:
            log("  screenshot: spectacle timed out")
        t0 = time.time()
        while time.time() - t0 < 10.0:
            try:
                im = Image.open(full).convert("RGB")     # convert() loads it: a half-written
                break                                    # file raises and we look again
            except (OSError, SyntaxError):
                im = None
                time.sleep(0.25)
        if im is not None:
            break
        log(f"  screenshot: no file after try {attempt + 1}")
    if im is None:
        raise RuntimeError("no screenshot from spectacle")
    left = im.crop((0, 0, 1920, 1080))
    left.save(path)
    full.unlink(missing_ok=True)
    return left


def menu_screen(shot_dir: Path, n: int) -> str | None:
    """Which known screen is up: "warning" (mctde-Link's DLL box; START doesn't close it, A does),
    "char_select" (the Data List), or None. Fixed boxes of the left monitor compared with crops
    from the 2026-11-26 probe (assets/<name>_ref.png + .json); diffs were 0 vs 33-54 elsewhere."""
    from PIL import Image, ImageChops, ImageStat
    shot = screenshot_left(shot_dir / f"menu-{n:02d}.png")
    diffs = {}
    for name in ("warning", "char_select"):
        meta = json.loads((ROOT / "assets" / f"{name}_ref.json").read_text())
        ref = Image.open(ROOT / "assets" / f"{name}_ref.png").convert("RGB")
        d = sum(ImageStat.Stat(ImageChops.difference(shot.crop(tuple(meta["box"])), ref)).mean) / 3
        diffs[name] = d
        if d < meta.get("threshold", 12.0):
            log(f"  menu check {n}: {name} ({d:.1f})")
            return name
    log(f"  menu check {n}: " + ", ".join(f"{k} {v:.1f}" for k, v in diffs.items()))
    return None


# ---------------------------------------------------------------- restart steps

def stop_bot() -> bool:
    pids = bot_pids()
    if not pids:
        log("bot isn't running")
        return True
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    t0 = time.time()
    while time.time() - t0 < 30 and any(Path(f"/proc/{p}").exists() for p in pids):
        time.sleep(0.5)
    left = [p for p in pids if Path(f"/proc/{p}").exists()]
    if left:
        log(f"bot didn't stop in 30 s ({left}): killing")
        for p in left:
            os.kill(p, signal.SIGKILL)
    log("bot stopped")
    return True


def close_game() -> None:
    close_game_window()
    t0 = time.time()
    while time.time() - t0 < 45 and game_pid() is not None:
        time.sleep(1)
    if game_pid() is not None:
        log("game didn't close politely in 45 s: terminating gamescope")
        for p in pids_named("gamescope -W 1920"):
            os.kill(p, signal.SIGTERM)
        time.sleep(10)
    if game_pid() is not None:
        log("still running: killing it")
        for p in [game_pid()] + pids_named("gamescope -W 1920"):
            if p:
                os.kill(p, signal.SIGKILL)
        time.sleep(3)
    subprocess.run(["pkill", "-f", "mctde-launcher-cli dscm"], capture_output=True)
    time.sleep(3)
    log("game closed")


def launch_game() -> bool:
    cli = lambda *a: subprocess.run(["./mctde-launcher-cli", *a], cwd=DATA, capture_output=True,
                                    text=True, timeout=30)
    cli("set", "dscm", "off")          # DSCM inside gamescope covers the game window
    env = {k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "LD_LIBRARY_PATH")}
    env["SDL_JOYSTICK_HIDAPI_XBOX"] = "0"
    subprocess.Popen(["gamescope", "-W", "1920", "-H", "1080", "-w", "1920", "-h", "1080", "-f",
                      "--", "./mctde-launcher-cli", "play", "--wait"], cwd=DATA, env=env,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 120 and game_pid() is None:
        time.sleep(1)
    cli("set", "dscm", "on")           # the user's setting back
    if game_pid() is None:
        log("game didn't start in 120 s")
        return False
    log(f"game started (pid {game_pid()})")
    subprocess.Popen(["./mctde-launcher-cli", "dscm"], cwd=DATA, env=env, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(5):                 # the window can take a moment to map
        time.sleep(2)
        gamescope_to_left()
    return True


def to_character(shot_dir: Path) -> bool:
    """START until the character select screen (A on mctde-Link's warning box), then DOWN and
    enter (A: START does nothing on the Data List, tested 2026-11-26); wait for the character."""
    from run_bot import claim_slot_zero, release_slot_zero
    from ptde_ai.gamepad import CROSS, DDOWN, START
    pad, mac = claim_slot_zero()
    try:
        t0, n = time.time(), 0
        while True:
            if time.time() - t0 > 240:
                log("no character select screen after 4 min")
                return False
            n += 1
            screen = menu_screen(shot_dir, n)
            if screen == "char_select":
                break
            pad.tap(CROSS if screen == "warning" else START, hold=0.12)
            time.sleep(2.0)
        log("character select: DOWN, A (slot 2, hmgc)")
        time.sleep(1.0)
        pad.tap(0, hat=DDOWN, hold=0.12)
        time.sleep(1.0)
        pad.tap(CROSS, hold=0.12)
        t0 = time.time()
        while time.time() - t0 < 90:
            r = reader()
            if r is not None and character_loaded(r):
                time.sleep(8)          # let the area finish loading
                log("character loaded")
                return True
            time.sleep(1)
        log("character didn't load in 90 s")
        return False
    finally:
        release_slot_zero(pad, mac)
        time.sleep(1.5)


def start_bot(quick: dict | None) -> None:
    if quick is not None:              # carry the d-pad count over the restart (fresh for 120 s)
        quick["t"] = time.time()
        QUICK_ITEM_FILE.write_text(json.dumps(quick))
    out = BOT_LOG.open("ab")
    subprocess.Popen(BOT_CMD, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                     start_new_session=True)
    log("bot started")


def restart() -> bool:
    """One restart; any error in it is a failed restart (logged), never the end of the cycle."""
    try:
        return _restart()
    except Exception:
        import traceback
        log("restart crashed:\n" + traceback.format_exc())
        return False


def _restart() -> bool:
    shot_dir = SCRATCH / time.strftime("%Y%m%d-%H%M%S")
    shot_dir.mkdir(parents=True, exist_ok=True)
    log("=== restart: stopping the bot")
    stop_bot()
    try:
        quick = json.loads(QUICK_ITEM_FILE.read_text())
    except (OSError, ValueError):
        quick = None
    log(f"quick item saved by the bot: {quick}")
    close_game()
    if not launch_game():
        return False
    if not to_character(shot_dir):
        return False
    start_bot(quick)
    log("=== restart done")
    return True


# ---------------------------------------------------------------- probe

def probe() -> None:
    """Interactive menu probe: each line appended to logs/probe.cmd is one action
    (start / down / a / b / shot / quit); a screenshot is saved after each."""
    from run_bot import claim_slot_zero, release_slot_zero
    from ptde_ai.gamepad import CROSS, CIRCLE, DDOWN, START
    shot_dir = SCRATCH / ("probe-" + time.strftime("%H%M%S"))
    shot_dir.mkdir(parents=True, exist_ok=True)
    cmd = LOG_DIR / "probe.cmd"
    cmd.write_text("")
    pad, mac = claim_slot_zero()
    log(f"probe: pad up; shots in {shot_dir}")
    seen, n = 0, 0
    try:
        while True:
            lines = cmd.read_text().splitlines()
            for c in lines[seen:]:
                c = c.strip()
                n += 1
                if c == "quit":
                    return
                if c == "start":
                    pad.tap(START, hold=0.12)
                elif c == "down":
                    pad.tap(0, hat=DDOWN, hold=0.12)
                elif c == "a":
                    pad.tap(CROSS, hold=0.12)
                elif c == "b":
                    pad.tap(CIRCLE, hold=0.12)
                time.sleep(1.5)
                screenshot_left(shot_dir / f"{n:02d}-{c}.png").resize((960, 540)).save(
                    shot_dir / f"{n:02d}-{c}.small.png")
                log(f"probe: {c} -> {n:02d}")
            seen = len(lines)
            time.sleep(0.3)
    finally:
        release_slot_zero(pad, mac)


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=2.0, help="hours of game uptime between restarts")
    ap.add_argument("--quiet", type=float, default=60.0,
                    help="seconds with no multiplayer session before restarting")
    ap.add_argument("--now", action="store_true", help="restart once right away (still waits for quiet)")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    if a.probe:
        probe()
        return
    log(f"restart cycle: every {a.every} h of game uptime, after {a.quiet:.0f} s without a session")
    force = a.now
    quiet_since, last_why = None, None
    while True:
        pid = game_pid()
        if pid is None:
            time.sleep(30)
            continue
        due = force or time.time() - proc_start_time(pid) >= a.every * 3600
        if not due:
            time.sleep(60)
            continue
        r = reader()
        busy, why = session_active(r) if r is not None else (True, "no game")
        if busy and force and not bot_pids() and (r is None or not character_loaded(r)):
            busy, why = False, "stuck before the character loaded (bot not running)"
        if not busy and user_driving():
            busy, why = True, "you have the controller"
        if why != last_why:
            log(f"restart due: {why}")
            last_why = why
        if busy:
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.time()
        elif time.time() - quiet_since >= a.quiet:
            ok = restart()
            for attempt in range(2):     # half-done restart: no character, so never "quiet" again
                if ok:
                    break
                log("restart failed; trying again in 1 min")
                time.sleep(60)
                ok = restart()
            if not ok:
                log("restart failed 3 times; waiting 30 min")
                time.sleep(1800)
                force = True
                continue
            force, quiet_since, last_why = False, None, None
        time.sleep(2)


if __name__ == "__main__":
    main()
