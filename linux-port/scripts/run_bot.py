"""Run the PvP bot against the live game.

  python scripts/run_bot.py               # you play; click L3+R3 to hand over to the bot
  python scripts/run_bot.py --dry-run     # read memory and print decisions, no controller
  python scripts/run_bot.py --bot-only    # no handoff: the bot drives from the start
  python scripts/run_bot.py --red-sign    # while the bot drives, keep a red sign down

Handoff (default): the bot's virtual pad is the only controller the game reads, and
your real controller is passed through it. Click L3 + R3 (both sticks, within 0.4 s) to let the
bot play; touch anything to take control back. The bot only fights player characters
(humans, hollows, red phantoms), never NPCs.
"""
from __future__ import annotations

import argparse
import faulthandler
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ptde_ai.adapt import Adapter, Profiles               # noqa: E402
from ptde_ai.brain import Brain, Config                    # noqa: E402
from ptde_ai import brain as brain_mod                     # noqa: E402
from ptde_ai import geometry as G                          # noqa: E402
from ptde_ai.character import CharacterTracker, fightable, pick_target  # noqa: E402
from ptde_ai.escape import (ARRIVAL_LOOK_MS, ArrivalWatch, DONE, TRAVERSAL_TRINKET,  # noqa: E402
                            DugoutEscape, should_queue_on_arrival)
from ptde_ai.focus import FocusWatch                       # noqa: E402
from ptde_ai.freeze import FreezeWatch                     # noqa: E402
from ptde_ai.gamepad import DDOWN                         # noqa: E402
from ptde_ai.gamepad import R3 as R3_BTN                  # noqa: E402
from ptde_ai import offsets as O_                          # noqa: E402
from ptde_ai.escape import CROWD_STABLE_MS, CROWD_WATCH_MS  # noqa: E402
from ptde_ai.greet import Greeter, _faces as faces          # noqa: E402
from ptde_ai import roundend as RE                          # noqa: E402
from ptde_ai.dragonblood import DRAGON_BLOOD_ITEM, DragonBlood, has_dragon_blood   # noqa: E402
from ptde_ai.humanity import FAR_M as HUMANITY_FAR_M, HUMANITY_ITEM, Humanity   # noqa: E402
import ptde_ai.humanity as humanity_mod   # noqa: E402  (live rules.txt knobs: MIRROR_CLEAR_M)
from ptde_ai.heal import FAR_M as HEAL_FAR_M, Gate as HealGate, Healer, RoundWatch   # noqa: E402
from ptde_ai.character import Sub                          # noqa: E402
from ptde_ai.fightlog import FightLog, Identities, RoundLog  # noqa: E402
from ptde_ai.postround import PostRoundWatch  # noqa: E402
from ptde_ai import players                                # noqa: E402
from ptde_ai.handoff import BOT, MANUAL, Handoff           # noqa: E402
from ptde_ai.memory import ProcMem                         # noqa: E402
from ptde_ai.nets import MODEL_DIR, MLP                    # noqa: E402
from ptde_ai.offsets import HOME_CHR_TYPES, PLAYER_CHR_TYPES, npc_target  # noqa: E402
from ptde_ai import home as home_mod                         # noqa: E402  (the home sequence)
from ptde_ai.process import find_game_pid                  # noqa: E402
from ptde_ai.recorder import Recorder                       # noqa: E402
from ptde_ai.redsign import RedSign, soapstone_ready       # noqa: E402
from ptde_ai.ringswap import RingSwap                     # noqa: E402
from ptde_ai.itemack import ItemAck                       # noqa: E402
from ptde_ai.forest import ForestChase                    # noqa: E402
from ptde_ai.retrain import Retrainer                      # noqa: E402
from ptde_ai.state import StateReader                      # noqa: E402
from ptde_ai.steer import CAL_PATH, Steering               # noqa: E402


ROOT = Path(__file__).resolve().parent.parent


def code_mtime() -> float:
    files = list((ROOT / "ptde_ai").glob("*.py")) + [Path(__file__).resolve()]
    return max(f.stat().st_mtime for f in files)


CONTROL = ROOT / "control" / "press"
LOG_DIR = ROOT / "logs"          # everything printed, one file per day (gitignored like records/)
# The selected quick item can't be read from memory: the bot counts its own d-pad presses. A restart
# used to reset that count to "soapstone" whatever was selected - live 2026-11-25 a restart mid-way
# back from the knives left it 2 items off: "Dragon Blood" presses at home used the trinket, over
# and over, and it never signed ("He's stuck at home and won't rsd"). So the count is saved on the
# way out and picked up by a restart within QUICK_ITEM_FRESH_S (older: the user may have changed it).
QUICK_ITEM_FILE = LOG_DIR / "quick_item.json"
QUICK_LAYOUT_FILE = LOG_DIR / "quick_layout.json"   # the quick slots with the trinket in
RING_ARRIVE_MS = 3500             # summoned: start the ring swap this long after arriving (spawn-in; live
                                 # 2026-11-27 the Dragon Blood d-pad presses at +3.5 s registered)
ROCK_HOLD_MS = 1500             # Darkroot: still "on the rock" this long after the floor reads under him
DB_SAFE_M = 4.0                  # Dragon Blood off mid-round only with nobody this close
DB_SYNC_RETRY_MS = 20000         # ours off / the host's on: one attempt to turn it back on per this long
QUICK_ITEM_FRESH_S = 120


class _Tee:
    """Print to the terminal AND logs/bot-YYYYMMDD.log (the terminal's scrollback loses what
    went wrong hours ago)."""

    def __init__(self, stream):
        self.stream, self.day, self.f = stream, None, None

    def write(self, s):
        self.stream.write(s)
        try:
            day = time.strftime("%Y%m%d")
            if day != self.day:
                LOG_DIR.mkdir(exist_ok=True)
                if self.f:
                    self.f.close()
                self.f, self.day = open(LOG_DIR / f"bot-{day}.log", "a", buffering=1), day
            self.f.write(s)
        except OSError:
            pass
        return len(s)

    def flush(self):
        self.stream.flush()
        if self.f:
            self.f.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def read_press_script() -> list[tuple[int, int, float]]:
    """Test hook: control/press holds lines like "SELECT 120", "DDOWN 100", "WAIT 500".
    Returns [(buttons, hat, ms)] and deletes the file. Only used for development."""
    from ptde_ai import gamepad as gp
    steps = []
    try:
        text = CONTROL.read_text()
        CONTROL.unlink()
    except OSError:
        return steps
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        name, ms = parts[0].upper(), float(parts[1]) if len(parts) > 1 else 120.0
        rel = float(parts[2]) if len(parts) > 2 else 80.0      # release after the press
        if name == "WAIT":
            steps.append((0, gp.DCENTER, ms))
        elif name == "FWD":                       # push the left stick forward
            steps.append((-1, gp.DCENTER, ms))
            steps.append((0, gp.DCENTER, rel))
        elif name == "MDOWN":                     # d-pad down inside a menu: not a quick-item cycle
            steps.append((-2, gp.DDOWN, ms))
            steps.append((0, gp.DCENTER, rel))
        elif name in ("DUP", "DDOWN", "DLEFT", "DRIGHT"):
            steps.append((0, getattr(gp, name), ms))
            steps.append((0, gp.DCENTER, rel))
        elif hasattr(gp, name):
            steps.append((getattr(gp, name), gp.DCENTER, ms))
            steps.append((0, gp.DCENTER, rel))
    return steps


def code_imports() -> tuple[bool, str]:
    """Does the code on disk import? (checked in a separate process before a hot reload)"""
    import subprocess
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                        "import ptde_ai.brain, ptde_ai.escape, ptde_ai.redsign, ptde_ai.hud, "
                        "ptde_ai.freeze, ptde_ai.threat, ptde_ai.adapt, ptde_ai.retrain; "
                        "import py_compile; py_compile.compile(sys.argv[2], doraise=True)",
                        str(ROOT), str(Path(__file__).resolve())],
                       capture_output=True, text=True, timeout=30)
    return r.returncode == 0, (r.stderr.strip().splitlines() or ["?"])[-1]


class Reload(Exception):
    """Code changed while idle at home: restart in place to pick it up."""


class NullPad:
    """Stands in for the virtual pad in --dry-run."""
    def __init__(self):
        self.reset()

    def reset(self):
        from ptde_ai.gamepad import DCENTER, MIDDLE
        self.lx = self.ly = self.rx = self.ry = MIDDLE
        self.buttons, self.hat = 0, DCENTER

    def send(self):
        pass

    def close(self):
        pass


def load_net(name: str):
    path = MODEL_DIR / f"{name}.npz"
    if not path.exists():
        print(f"warning: {path.name} missing, run tools/train_nets.py ({name} net disabled)")
        return None
    return MLP.load(path)


def claim_slot_zero():
    """Create the bot pad so it owns XInput slot 0, moving a connected Bluetooth
    controller behind it. Returns (pad, real_mac or None)."""
    from ptde_ai.gamepad import VirtualPad
    from ptde_ai.realpad import (bluetooth_connect, bluetooth_disconnect, bluetooth_mac,
                                 find_real_controller)
    real = find_real_controller()
    mac = bluetooth_mac(real) if real else None
    if real and not mac:
        print(f"note: {real.name} looks wired. Unplug it now and plug it back in after "
              "the bot starts, or the game will keep reading it instead of the bot.")
    if mac:
        print(f"moving {real.name} behind the bot's pad (Bluetooth reconnect)...")
        bluetooth_disconnect(mac)
        time.sleep(1.5)
    pad = VirtualPad()
    time.sleep(1.5)            # let Wine register it in the free slot 0
    if mac:
        if bluetooth_connect(mac):
            print("controller reconnected")
        else:
            print("couldn't reconnect it automatically: press the Xbox button on your controller")
    return pad, mac


def wired_controller() -> str | None:
    """Name of a real controller plugged in by USB (not Bluetooth), or None."""
    from ptde_ai.realpad import bluetooth_mac, find_real_controller
    try:
        real = find_real_controller()
    except OSError:
        return None
    if real is None:
        return None
    try:
        return None if bluetooth_mac(real) else real.name
    finally:
        real.close()


def release_slot_zero(pad, mac):
    """Remove the bot pad and bounce the real controller so it gets slot 0 back."""
    from ptde_ai.realpad import bluetooth_connect, bluetooth_disconnect
    pad.close()
    if mac:
        bluetooth_disconnect(mac)
        time.sleep(1.5)
        if not bluetooth_connect(mac):
            print("press the Xbox button on your controller to reconnect it")



_TERMINATED = False


def _carried_quick_item(n_items: int):
    """The last run's quick-item count, if it stopped moments ago with the same item list."""
    import json as _json
    try:
        d = _json.loads(QUICK_ITEM_FILE.read_text())
    except (OSError, ValueError):
        return None
    if time.time() - d.get("t", 0) > QUICK_ITEM_FRESH_S or d.get("n_items") != n_items:
        return None
    return int(d.get("cycles", 0)) % n_items


def startup_quick_items(raw: list[int], summoned: bool) -> tuple[list[int], str | None]:
    """The quick slots to set up from. The arena mod takes the Traversal Trinket away while we're
    summoned, so a restart mid-invasion read [101, -1, 291, 217] and turned the red sign off for the
    whole run (live 2026-11-28). Then the layout last seen with the trinket in is used instead."""
    import json as _json
    if TRAVERSAL_TRINKET in raw:
        try:
            QUICK_LAYOUT_FILE.write_text(_json.dumps(raw))
        except OSError:
            pass
        return raw, None
    # (summoned: the arena mod takes the trinket away. At home too, right after an invasion: it comes back with
    # a received-item box a moment later, and the last Humanity may be used up - live 2026-11-28 a restart then
    # read [101, -1, 291, 217], red sign got disabled and he sat at home for the whole run)
    try:
        saved = [int(i) for i in _json.loads(QUICK_LAYOUT_FILE.read_text())]
    except (OSError, ValueError, TypeError):
        return raw, None
    missing = set(i for i in saved if i > 0) - set(i for i in raw if i > 0)
    if ([i for i in saved if i > 0 and i not in missing] == [i for i in raw if i > 0]
            and missing and missing <= {TRAVERSAL_TRINKET, HUMANITY_ITEM}):
        return saved, (f"quick items: {sorted(missing)} out for now ({'summoned' if summoned else 'just home'}, "
                       f"slots {raw}): setting up from the home layout {saved}")
    return raw, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print decisions, don't press anything")
    ap.add_argument("--bot-only", action="store_true", help="no handoff: the bot drives from the start")
    ap.add_argument("--hz", type=float, default=120.0, help="decision rate (subroutine windows are 30-50 ms)")
    ap.add_argument("--start-as-bot", action="store_true",
                    help="with handoff: the bot starts in control (touch your controller to take over)")
    ap.add_argument("--red-sign", action="store_true",
                    help="while the bot is in control at home, place Red Sign Soapstone signs")
    ap.add_argument("--no-record", action="store_true", help="don't save fight recordings")
    ap.add_argument("--no-greet", action="store_true", help="don't bow to the host after being summoned")
    ap.add_argument("--sign-down", action="store_true",
                    help="a red sign is already placed (set automatically on hot reload)")
    ap.add_argument("--no-reload", action="store_true",
                    help="don't restart automatically when the code changes")
    ap.add_argument("--trinket-selected", action="store_true",
                    help="arena: the Traversal Trinket is the selected quick item (e.g. stopped "
                         "mid-escape); walk to the centre, switch to the soapstone and sign")
    ap.add_argument("--allow-r1", action="store_true",
                    help="earlier style: pokes and R1 punishes (default build is backstab-only)")
    ap.add_argument("--stream", action="store_true",
                    help="OBS streams only while he's away from home (obs-websocket; see ptde_ai/stream.py)")
    ap.add_argument("--no-attack-net", action="store_true")
    ap.add_argument("--no-defense-net", action="store_true")
    a = ap.parse_args()
    # SIGTERM (how a restart stops it) used to kill the process outright: none of the shutdown
    # below ran - no quick-item count saved, no kick tuner / profile saves, recording not closed.
    # Now it's a normal stop, minus the Bluetooth bounce (that's for the user stopping it).
    import signal

    def _on_term(signum, frame):
        global _TERMINATED
        _TERMINATED = True
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, _on_term)

    if not CAL_PATH.exists() and not a.dry_run:
        sys.exit("No calibration.json yet: run `python scripts/probe.py --calibrate-steering` first.")

    mem = ProcMem(find_game_pid())
    reader = StateReader(mem)
    cfg = Config(use_attack_net=not a.no_attack_net, use_defense_net=not a.no_defense_net,
                 backstab_only=not a.allow_r1)
    from ptde_ai.hitmemory import HitMemory
    hits = HitMemory()
    if hits.table:
        print(f"hit damage memory: {len(hits.table)} attacks known")
    brain = Brain(Steering.load(), load_net("defense"), load_net("attack"), cfg, hits=hits)
    # rules.txt: the knobs, editable while the bot runs (ptde_ai/rulefile.py)
    from ptde_ai.rulefile import RuleFile
    rulefile = RuleFile(brain.cfg)
    for line in rulefile.poll():
        print(line)
    last_rules_check = 0.0
    # ab_test.txt: one arm of an experiment per round, results to records/ab.jsonl (ptde_ai/abtest.py)
    from ptde_ai.abtest import ABTest
    abtest = ABTest(rulefile)
    for line in abtest.poll():
        print(line)
    ab_round_set = False
    if (MODEL_DIR / "threat.npz").exists():
        brain.threat_net = MLP.load(MODEL_DIR / "threat.npz")
        print("backstab threat net: trained on the bot's own fights (replaces the old defense net)")
    from ptde_ai.arena_map import ArenaMap
    from ptde_ai.escape import load_arena
    brain.arena = ArenaMap.from_arena(load_arena())
    from ptde_ai.kicktune import KickTuner
    brain.kick = KickTuner()     # kick self-tuning (user 2026-11-25); learns from every attempt
    print(f"kick tuner: {'trained, ' + str(len(brain.kick.per)) + ' opponent models' if brain.kick.shared else 'no model yet (always presses)'}")
    if brain.arena is not None:
        print(f"arena walls: {len(brain.arena.polygon)}-sided walkable area, {brain.arena.area:.0f} m^2 "
              "(back to the wall = cover; no rolling into walls)")
    me = CharacterTracker(is_player=True, weapon_range=cfg.player_weapon_range)
    them = CharacterTracker(is_player=False, weapon_range=cfg.enemy_weapon_range)
    them.timings = hits                 # learned hit times for attacks missing from the table

    quick_raw, note = startup_quick_items(reader.quick_items(),
                                          reader.self_types().values.get("chr_type") == 2)
    if note:
        print(note)
    autostream = None
    if a.stream:
        from ptde_ai.stream import AutoStream
        autostream = AutoStream()
        print("stream: OBS streams while he's away from home, stops once he's back")
    redsign = None
    if a.red_sign:
        ok, why = soapstone_ready(quick_raw)
        print(f"red sign: {why}")
        if ok:
            redsign = RedSign()      # no screenshots (user 2026-11-24: "Don't do screenshots")
            if a.sign_down:
                redsign.sign_down, redsign.last_sign_ms = True, time.perf_counter() * 1000.0
                print("red sign: already down (carried over from the previous run)")
            if reader.self_types().values.get("chr_type") == 2:
                # started while already summoned (restarted mid-fight): no arrival - no bow,
                # no dugout queue, just carry on fighting
                redsign.was_away = True
                print("red sign: started while summoned: carrying on the fight")
        else:
            print("red sign disabled")

    # Arena mod: after dying the bot reloads in a dugout; it uses the Traversal Trinket,
    # walks to the arena centre and signs again (positions in arena.json).
    quick = [i for i in quick_raw if i > 0]
    escape = None
    dblood = None
    humanity = None
    if TRAVERSAL_TRINKET in quick:
        escape = DugoutEscape(n_items=len(quick))
        # where each item sits in the d-pad cycle, counted from the soapstone (quick-slot order)
        from ptde_ai.offsets import RED_SIGN_SOAPSTONE
        from ptde_ai.redsign import POISON_KNIFE
        if RED_SIGN_SOAPSTONE in quick:
            s0 = quick.index(RED_SIGN_SOAPSTONE)
            escape.trinket_at = (quick.index(TRAVERSAL_TRINKET) - s0) % len(quick)
            if POISON_KNIFE in quick:
                escape.knife_at = (quick.index(POISON_KNIFE) - s0) % len(quick)
            if DRAGON_BLOOD_ITEM in quick:
                dblood = DragonBlood((quick.index(DRAGON_BLOOD_ITEM) - s0) % len(quick))
                escape.dragon_at = dblood.dragon_at
                print(f"dragon blood: {dblood.dragon_at} press(es) from the soapstone (used to match the host's, "
                      "turned off before signing at home)")
            if HUMANITY_ITEM in quick:
                humanity = Humanity((quick.index(HUMANITY_ITEM) - s0) % len(quick))
                escape.humanity_at = humanity.humanity_at
                print(f"humanity: {humanity.humanity_at} press(es) from the soapstone (heals while invading, "
                      f"nobody within {HUMANITY_FAR_M:.0f} m; never in the arena)")
            escape.order = quick[s0:] + quick[:s0]
            escape.present = {i for i in reader.quick_items() if i > 0} or None   # (the slots as they are now)
        print(f"quick items: {quick} -> trinket {escape.trinket_at} press(es) from the soapstone"
              + (f", poison knives {escape.knife_at}" if escape.knife_at is not None else ""))
        brain.items = escape                  # the brain throws knives: it shares the item count
        # No screenshots (user 2026-11-24: "Don't do screenshots. Keep the whole thing simple"):
        # the bot counts its own d-pad presses, nothing else.
        escape.hud = None
        if escape.ready and a.trinket_selected:
            from ptde_ai.escape import WALK
            escape.cycles = escape.trinket_at
            p0 = CharacterTracker(is_player=True, weapon_range=cfg.player_weapon_range).update(reader.player())
            if p0 is not None and escape.in_dugout(p0):
                print("dugout escape: on; trinket selected and we're in the dugout: waiting our turn, "
                      "then using it.")
            else:
                escape.state, escape.t_state = WALK, time.perf_counter() * 1000.0
                print("dugout escape: on; trinket selected, so walking to the centre and switching "
                      "back to the soapstone first.")
        elif escape.ready and (carried := _carried_quick_item(len(quick))) is not None:
            escape.cycles = carried
            print(f"dugout escape: on. Quick item carried over from the last run: {carried} press(es) "
                  "past the soapstone (the bot counts its own d-pad presses).")
        elif escape.ready:
            print("dugout escape: on. Start with the SOAPSTONE selected (the bot counts its own "
                  "d-pad presses; don't change quick items while it drives).")
        else:
            print("dugout escape: off (arena.json needs 'dugout' and 'center')")
            escape = None

    mac, real, handoff = None, None, None
    if a.dry_run:
        pad = NullPad()
    else:
        pad, mac = claim_slot_zero()
        print(f"bot pad at {pad.ui.device.path}")
        if not a.bot_only:
            from ptde_ai.realpad import RealPad
            real = RealPad()
            handoff = Handoff(start_as_bot=a.start_as_bot)
            who = "the bot is" if a.start_as_bot else "you're"
            print(f"{who} in control. Click L3+R3 (both sticks, within 0.4 s) to let the bot play;"
                  " touch anything to take back over.")

    # disconnect messages: A presses after their causes (user 2026-11-26), on whatever goes out that tick
    from ptde_ai.dismiss import Dismisser
    dismisser = Dismisser()
    _pad_send = pad.send

    def _send_dismissing():
        if handoff is None or handoff.mode == BOT:      # (never while the user's playing)
            dismisser.apply(time.perf_counter() * 1000.0, pad)
        _pad_send()
    pad.send = _send_dismissing
    prev_world = None

    # Dark Souls ignores the controller while its window is in the background.
    focus = None if a.dry_run else FocusWatch()
    focus_noted = None

    rec = None if a.no_record else Recorder()
    if rec is not None:
        print(f"recording fights to {rec.path.relative_to(rec.path.parent.parent)}")

    def record(mode):
        if rec is not None and p is not None and e is not None and fightable(e, self_type)[0]:
            rec.tick(now_ms, mode, self_type, p, e, pad, brain if mode == "bot" else None)

    def forest_search() -> bool:
        """Darkroot, nobody he can believe in (user 2026-11-28: "He should know to look in every place he's
        ever found a phantom or host if he can't see one"): run round the remembered spots
        (forest.SPOT_*). True: drove the pad this tick (caller sends it)."""
        if (chase is None or ledges is None or a.dry_run or self_type != 2 or p is None or p.hp <= 0
                or "yaw" not in cam.values or (brain.arena is not None and brain.arena.here(p))):
            return False
        ph = p.raw.get("loc_h")
        if ph is None or (chase.mesh.nearest(p.loc_x, p.loc_y, ph, radius=12.0) is None
                          and not ledges.walked(p.loc_x, p.loc_y, ph, r=3.0)):
            return False                          # (not in Darkroot)
        pad.reset()
        for line in (chase.search(p, now_ms, pad, brain.steer, cam.values["yaw"], p.stamina),
                     ledges.guard(p, None, pad, brain.steer, cam.values["yaw"], now_ms, on_trail=chase.following)):
            if line:
                print(f"[{now_ms / 1000:10.3f}] {line}")
                if rec is not None:
                    rec.event(now_ms, line)
        brain.reset_routines()
        return True

    period = 1.0 / a.hz
    start_mtime, last_code_check, reloading = code_mtime(), 0.0, False
    press_steps, press_until, last_press_check = [], 0.0, 0.0
    greeter = Greeter()
    rings = RingSwap()
    itemack, itemack_read_at, itemack_prev_type = ItemAck(), -1e12, None
    # Darkroot (user 2026-11-27: Forest Hunter - learn the forest; trees are things to run round, not walls)
    chase, forest_look = None, False
    ledges = None
    try:
        from ptde_ai.navmesh import NavMesh
        _mesh = NavMesh.load()
        _mesh.load_obstacles()
        # the game's own collision (user 2026-11-28, "Yes, rebuild it"): trees, rocks, real floors and real
        # drops - the navmesh only for the long way round (ptde_ai/collgrid.py)
        _grid = None
        try:
            from ptde_ai.collgrid import CollGrid
            _grid = CollGrid.load()
            print(f"Darkroot collision grid: {_grid.nx}x{_grid.nz} cells")     # (impassable spots: learned per run, not kept)
        except Exception as ex:
            print(f"Darkroot collision grid not loaded ({ex}): navmesh only")
        chase = ForestChase(_mesh, grid=_grid)
        chase.async_plan = True                    # (grid routes planned in a thread: a 0.7 s plan froze his ticks)
        if _grid is not None:
            for _t in chase.saved:                  # walked ground the collision lacks (object tops)
                for _q in _t:
                    _grid.add_floor(_q[0], _q[1], _q[2])
            _grid._derive()
        print(f"Darkroot navmesh: {len(_mesh.t)} triangles, {len(_mesh.obstacles)} remembered obstacle(s)")
        # fatal ledges (user 2026-11-28): the last word on his inputs in Darkroot (ptde_ai/ledges.py)
        from ptde_ai.ledges import Ledges
        ledges = Ledges(_mesh, grid=_grid)
        ledges.trail_src = lambda: [q[:3] for q in chase.trail] + [q[:3] for t in chase.saved for q in t]
        from ptde_ai.falldamage import FallDamage
        ledges.falldmg = FallDamage()                    # every fall's damage, logged; no drop that'd cost his HP
        ledges.falldmg.max_hp_fn = reader.max_hp
        print(f"fall damage log: {len(ledges.falldmg.falls)} fall(s) known")
        print(f"Darkroot ledges: {len(ledges.edges)} edge(s), {len(ledges.falls)} remembered fall(s)")
    except Exception as ex:                       # no game files / unreadable: just no forest chase
        print(f"Darkroot navmesh not loaded ({ex}): no forest chase")
    ring2, ring_read_at = None, -1e12
    target_slot, last_target_check = None, -1e9
    ghost_e, ghost_ci = None, None                 # the opponent last tick (x, y, hp, t, ChrIns); who vanished
    host_death_bowed = False                       # forest visit: bowed to the dead host already
    items_locked = False                           # invading with Humanity selected: no item changes
    forest_dead = False                            # his death in Darkroot already remembered (forest.died)
    host_heal_t, host_heal_prev = None, False     # when the host's current heal started (mirror heal: at once or never)
    forest_idle_said = -1e12                       # last "Darkroot, idle and not searching" line
    forest_beat_at = -1e12                         # last Darkroot heartbeat line
    others_in_arena = others_in_world = None
    user_hat = 0
    last_use_anim = None                     # quick-item use animations fix the item count
    bad_mtime = None
    held_for = None                          # the wired controller a code reload is waiting on
    freeze = FreezeWatch()
    arrived_t, arrival_decided, greet_attacked = None, True, False
    crowd_since, re_corner = None, None
    arrival = ArrivalWatch()
    npcs_seen: set = set()
    healer, heal_max, heal_gate, rounds = Healer(), 0, HealGate(), RoundWatch()
    quick_read_at, my_max_hp, max_hp_read_at = -1e12, None, -1e12
    rock_until = -1e12
    roundend, arena_people, rt_prev_hp = RE.RoundEnd(), {}, None
    postround = PostRoundWatch()             # killed before healing after a round end? (records/postround.jsonl)
    last_slots, db_arrival, db_host_check = [], None, -1e9
    home_step, home_step_prev = None, None         # this tick's home step (ptde_ai/home.py), home only
    dismiss_was, dismiss_clear_t = False, -1e12    # home: the message box's last A, for the settle after it
    menu_check = home_mod.MenuCheck()              # home: a menu left open after a ring swap / dead item uses
    DB_ARRIVAL_MAX_MS = 12000                      # the arrival Dragon Blood check never holds him longer than this
    db_sync_next = 0.0                       # no "ours is off, the host's is on" attempt before this
    fights = FightLog()
    idents, roundlog, target_ci = Identities(), RoundLog(), None   # who's who (by ChrIns), round ends

    def chr_ins_of(slot):
        try:
            return players.enemy_chr_ins(mem, slot)
        except (OSError, ValueError):
            return None

    def name_of(slot):
        ci = chr_ins_of(slot)
        pid = idents.get(ci)
        if pid is None and ci:
            try:
                pid = players.identify(mem, ci)
            except (OSError, ValueError):
                pid = None
            idents.remember(ci, pid)
        return pid.steam_name if pid else None
    profiles = Profiles()
    adapter = Adapter(profiles)
    retrainer = Retrainer()
    if retrainer.running:
        print(f"retrain: still running from before the reload (pid {retrainer.pid})")
    brain_err_t = -1e9
    idle_reported = None
    dry_sign_noted = False
    print("running; Ctrl+C to stop")
    try:
        while True:
            t0 = time.perf_counter()
            now_ms = t0 * 1000.0
            # a tick stuck over 5 s dumps every thread's stack to stderr (run-stdout.log). Live 2026-11-28
            # a whole Darkroot invasion (311476-311527) went by with no tick finishing and no traceback.
            # Re-armed every tick.
            faulthandler.dump_traceback_later(5, exit=False)
            if now_ms - last_rules_check > 1000:
                last_rules_check = now_ms
                rules_m = rulefile.mtime
                for line in rulefile.poll():
                    print(f"[{now_ms / 1000:10.3f}] {line}")
                if rulefile.mtime != rules_m:
                    abtest.reapply()               # (rules.txt set its own values: the round's arm back on top)
                ab_lines = abtest.poll()
                for line in ab_lines:
                    print(f"[{now_ms / 1000:10.3f}] {line}")
                if ab_lines:
                    ab_round_set = False           # (a new experiment: its arm from the next engaged tick)
            p = me.update(reader.player(), brain.history, now_ms)
            pr_line = postround.tick(now_ms, p.hp if p is not None else None)
            if pr_line:
                print(f"[{now_ms / 1000:10.3f}] {pr_line}")
                if rec is not None:
                    rec.event(now_ms, pr_line)
            cam = reader.camera()
            self_type = reader.self_types().values.get("chr_type")
            dismisser.home = self_type in HOME_CHR_TYPES
            if autostream is not None:
                autostream.update(self_type)
            # Darkroot heartbeat (2026-11-28: a whole invasion with no ring swap, no bow, no chase and
            # nothing in the log - say every 5 s what every routine that can hold the loop is doing)
            if chase is not None and chase.visit is not None and now_ms - forest_beat_at > 5000:
                forest_beat_at = now_ms
                try:
                    _e = reader.enemy(target_slot or 1)
                    print(f"[{now_ms / 1000:10.3f}] darkroot beat: p {'ok' if p else 'NONE'} hp {getattr(p, 'hp', '?')}"
                          f", target slot {target_slot} e {'ok' if _e else 'NONE'}, yaw {'ok' if 'yaw' in cam.values else 'MISSING'}"
                          f", focus {game_focused}, mode {handoff.mode if handoff else '-'}, greeter {greeter.state}"
                          f", rings {rings.active}, escape {escape.state if escape else '-'}, itemack {itemack.active}"
                          f", humanity {humanity.active if humanity else '-'}, dblood {dblood.active if dblood else '-'}"
                          f", freeze {getattr(freeze, 'state', '?')}, presses {len(press_steps)}, idle {idle_reported}")
                except Exception as ex:
                    print(f"[{now_ms / 1000:10.3f}] darkroot beat failed: {ex!r}")
            if p is not None and now_ms - last_target_check > 200:
                last_target_check = now_ms
                arena = brain.arena if brain.arena is not None and brain.arena.here(p) else None
                inside = (lambda x, y: arena.wall_distance(x, y) > -0.7) if arena else None
                slots = reader.slots()
                last_slots = slots
                # other players (not NPCs) anywhere in this world: one-on-one = no dugout queue
                # fighters: players, plus the Havelmom summon (the one NPC that's an opponent)
                fighter = lambda sl: sl["chr_type"] in PLAYER_CHR_TYPES or npc_target(sl["chr_type"], sl["entity_id"])
                others_in_world = sum(1 for sl in slots if fighter(sl))
                if (self_type == 2 and prev_world is not None and others_in_world < prev_world
                        and not a.dry_run):
                    print(f"[{now_ms / 1000:10.3f}] {dismisser.schedule(now_ms, 'a player left the world')}")
                prev_world = others_in_world if self_type == 2 else None
                if brain.arena is not None:
                    # players inside the walls, at ANY HP: for the dugout queue. Live 2026-11-24
                    # one of the two dropped to 1 HP (round over) but was still standing in the
                    # arena, and the bot left the dugout 1.7 s after arriving. It's our turn
                    # when someone actually leaves.
                    others_in_arena = sum(1 for sl in slots if fighter(sl)
                                          and sl["hp"] > 0
                                          and brain.arena.wall_distance(sl["x"], sl["y"]) > -0.7)
                    # the dugout queue, by person (Steam ID): who's connected, who's outside the arena,
                    # who's in it - so he knows who he's waiting on and when they've gone in or left
                    if escape is not None and escape.state in ("settle", "wait-turn"):
                        conn = {pid.steam_id for pid in players.session_players(mem).values()}
                        q_out, q_in = {}, {}
                        for sl in slots:
                            if sl["chr_type"] in PLAYER_CHR_TYPES and sl["hp"] > 0:
                                pid = idents.get(sl["addr"]) or players.identify(mem, sl["addr"])
                                if pid is None:
                                    continue
                                idents.remember(sl["addr"], pid)
                                (q_in if brain.arena.wall_distance(sl["x"], sl["y"]) > -0.7 else q_out)[
                                    pid.steam_id] = pid.steam_name
                        escape.queue_view = (conn, q_out, q_in)
                    elif escape is not None:
                        escape.queue_view = None
                    # each fighter's HP and whether they're inside the walls (the dugout isn't):
                    # for the round-end ritual (someone at 1 HP)
                    arena_people = {sl["slot"]: (sl["hp"], brain.arena.wall_distance(sl["x"], sl["y"]) > -0.7)
                                    for sl in slots if fighter(sl)}
                # log each NPC that's inside the arena once: the Havelmom summon (entity 1269420)
                # is the only NPC the bot may fight; this shows what else is there
                for sl in slots:
                    if sl["chr_type"] in PLAYER_CHR_TYPES or (inside and not inside(sl["x"], sl["y"])):
                        continue
                    key = (sl["slot"], sl["chr_type"], sl["team_type"], sl["entity_id"])
                    if key not in npcs_seen and sl["hp"] > 0:
                        npcs_seen.add(key)
                        tgt = npc_target(sl["chr_type"], sl["entity_id"])
                        line = (f"NPC in the arena: entity {sl['entity_id']} slot {sl['slot']} type {sl['chr_type']} team "
                                f"{sl['team_type']} hp {sl['hp']} weapons {sl['r_weapon']}/{sl['l_weapon']}"
                                f" -> {'fighting it (' + tgt + ')' if tgt else 'leaving it alone'}")
                        print(f"[{now_ms / 1000:10.3f}] {line}")
                        if rec is not None:
                            rec.event(now_ms, line)
                # The slot we're tracking can change hands when a player leaves the world (live 2026-11-26
                # 09:58: "a player left the world", and slot 1 - player_d87a6f a tick before - held a red
                # phantom standing in the dugout; the bot "waited in the middle" for 5 s while the real
                # player_d87a6f took 450 HP off it and won the round). Follow the character, not the number.
                cur_ci = chr_ins_of(target_slot) if target_slot is not None else None
                if target_slot is not None and target_ci and cur_ci != target_ci:
                    moved = next((sl["slot"] for sl in slots if sl["addr"] == target_ci), None)
                    dump = ", ".join(f"{sl['slot']}:type {sl['chr_type']} hp {sl['hp']}" for sl in slots)
                    line = (f"slot {target_slot} now holds a different character: "
                            + (f"our opponent is in slot {moved} now" if moved else "our opponent's gone - picking again")
                            + f" (slots: {dump})")
                    print(f"[{now_ms / 1000:10.3f}] {line}")
                    if rec is not None:
                        rec.event(now_ms, line)
                    if moved is not None:
                        target_slot = moved
                    else:
                        target_slot, target_ci = None, None
                        brain.reset_routines()
                        # gone from the table mid-round, close by a moment ago: their hits may still
                        # land (brain.GHOST_*) - keep moving until they're back
                        if (ghost_e is not None and now_ms - ghost_e[3] < 500 and ghost_e[2] > 1 and p.hp > 1
                                and math.hypot(ghost_e[0] - p.loc_x, ghost_e[1] - p.loc_y) <= brain_mod.GHOST_NEAR_M):
                            ghost_ci = ghost_e[4]
                            line = brain.ghost((ghost_e[0], ghost_e[1]), now_ms)
                            print(f"[{now_ms / 1000:10.3f}] {line}")
                            if rec is not None:
                                rec.event(now_ms, line)
                if brain.ghost_on() and ghost_ci and any(sl["addr"] == ghost_ci for sl in slots):
                    brain.ghost_off()                     # they're back in the table: fight on
                pick = pick_target(slots, self_type, (p.loc_x, p.loc_y), target_slot, in_arena=inside)
                if pick is None:
                    # nobody passes the arena test, but a player's right on top of us while the one
                    # we're tracking is far off (or gone): that's who we're fighting
                    cur = next((sl for sl in slots if sl["slot"] == target_slot), None)
                    cur_d = math.hypot(cur["x"] - p.loc_x, cur["y"] - p.loc_y) if cur else 99.0
                    near = [(math.hypot(sl["x"] - p.loc_x, sl["y"] - p.loc_y), sl["slot"]) for sl in slots
                            if sl["slot"] != target_slot and sl["hp"] > 1
                            and sl["chr_type"] in O_.FIGHTABLE_BY_SELF.get(self_type, O_.FIGHTABLE_UNKNOWN_SELF)]
                    near = [n for n in near if n[0] <= 5.0]
                    if near and cur_d > 10.0:
                        pick = min(near)[1]
                if pick is None and target_slot is None:
                    # nobody in the arena yet: watch whoever we'd fight (the bot waits in the middle)
                    pick = pick_target(slots, self_type, (p.loc_x, p.loc_y), None)
                new_ci = chr_ins_of(pick) if pick is not None and pick != target_slot else None
                if pick is not None and pick != target_slot and new_ci and new_ci == target_ci:
                    target_slot = pick                    # same character, renumbered slot: nothing changes
                elif pick is not None and pick != target_slot:
                    known = idents.get(new_ci)
                    if target_slot is not None:
                        print(f"[{now_ms / 1000:10.3f}] new target: character slot {pick}"
                              + (f" ({known.steam_name})" if known else ""))
                    target_slot, target_ci = pick, new_ci
                    them = CharacterTracker(is_player=False, weapon_range=cfg.enemy_weapon_range)
                    them.timings = hits
                    brain.reset_routines()
                    fights.retarget()
                    adapter.abort()
                    adapter.sid, adapter.name = None, "?"   # don't credit them until identified
                    if known is not None:
                        # seen them already in this world: named at once, no lookup gap (2026-11-26)
                        msg = fights.set_opponent(known)
                        line = adapter.set_opponent(known.steam_id, known.steam_name)
                        for m in (msg, line):
                            if m:
                                print(f"[{now_ms / 1000:10.3f}] {m}")
                    if rec is not None:
                        rec.event(now_ms, f"new target: character slot {pick}")
            e = them.update(reader.enemy(target_slot or 1), brain.history, now_ms)
            if e is not None and target_slot is not None and target_ci and fightable(e, self_type)[0]:
                ghost_e = (e.loc_x, e.loc_y, e.hp, now_ms, target_ci)
            if brain.ghost_on():
                rounds.last_foe = now_ms              # (not "between fights": no Blessing menu now)
            if redsign is not None:
                msg = redsign.update_location(self_type, now_ms)
                if msg and "summoned" in msg and not a.no_greet:
                    greeter.start(now_ms)
                if msg and "summoned" in msg:
                    arrived_t, arrival_decided, greet_attacked = now_ms, False, False
                    host_death_bowed = False
                    arrival = ArrivalWatch()
                    db_arrival = now_ms if dblood is not None else None   # check the host's Dragon Blood
                    forest_look = True                # look whether we landed in Darkroot (once loaded)
                    if humanity is not None:
                        humanity.new_visit()
                if msg:
                    npcs_seen.clear()                 # new world: new NPCs
                    rings.reset_tries()
                if msg and "back in our world" in msg:
                    if chase is not None:
                        chase.end_visit(now_ms)
                    forest_look = False
                    if not a.dry_run:
                        print(f"[{now_ms / 1000:10.3f}] {dismisser.schedule(now_ms, 'sent home')}")
                    db_arrival = None
                    greeter.state = "done"        # a greeting cut short (you took over) ends here
                    arrived_t, arrival_decided = None, True
                if msg:
                    freeze.arrived(now_ms)
                    brain.reset_routines()
                    idents.clear()                    # new world: addresses mean other people now
                    roundlog.reset()
                    target_ci = None
                    fights.new_fight()
                    adapter.abort()
                    adapter.sid, adapter.name = None, "?"
                    print(f"[{now_ms / 1000:10.3f}] {msg}")
                    if rec is not None:
                        rec.event(now_ms, msg)

            # every round end in the arena, named (the scoreboard is built from these lines)
            if p is not None and brain.arena is not None and brain.arena.here(p):
                rl_people = dict(arena_people)
                if e is not None and target_slot is not None and fightable(e, self_type)[0]:
                    rl_people[target_slot] = (e.hp, brain.arena.wall_distance(e.loc_x, e.loc_y) > -0.7)
                for line in roundlog.watch(p.hp, rl_people, target_slot, name_of):
                    print(f"[{now_ms / 1000:10.3f}] {line}")
                    if rec is not None:
                        rec.event(now_ms, line)

            # who we're fighting (Steam name / ID) and how it ends -> records/fights.jsonl
            # (only his own fights: not while he waits his turn or stands outside the arena walls)
            spectating = (p is not None and (
                (escape is not None and escape.state in ("settle", "wait-turn"))
                or (brain.arena is not None and brain.arena.here(p)
                    and brain.arena.wall_distance(p.loc_x, p.loc_y) <= -0.7)))
            if spectating:
                fights.pause()
                ab_round_set = False
            if p is not None and e is not None and fightable(e, self_type)[0]:
                if fights.want_lookup(now_ms):
                    ci = chr_ins_of(target_slot or 1)
                    try:
                        who = players.identify(mem, ci) if ci else None
                    except (OSError, ValueError):
                        who = None
                    idents.remember(ci, who)
                    if target_ci is None:
                        target_ci = ci
                    msg = fights.set_opponent(who)
                    if msg:
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                        if rec is not None:
                            rec.event(now_ms, msg)
                        line = adapter.set_opponent(who.steam_id, who.steam_name)
                        print(f"[{now_ms / 1000:10.3f}] {line}")
                if not ab_round_set and abtest.name and not spectating:
                    ab_round_set = True
                    line = abtest.next_round(fights.opponent.steam_name if fights.opponent else None)
                    print(f"[{now_ms / 1000:10.3f}] {line}")
                    if rec is not None:
                        rec.event(now_ms, line)
                ab_started = fights.started
                result = None if spectating else fights.tick(
                    p.hp, e.hp, now_ms, (e.loc_x, e.loc_y),
                    who=chr_ins_of(target_slot) if target_slot is not None else None,   # (same character?)
                    world_drop_t=escape.world_drop_t if escape is not None else None)
                if result and abtest.name:
                    oname = fights.opponent.steam_name if fights.opponent else None
                    row = fights.last_row or {}
                    for line in (abtest.record(result, oname, row.get("bot_hp", p.hp), row.get("their_hp", e.hp),
                                               round((now_ms - (ab_started or now_ms)) / 1000, 1)),
                                 abtest.next_round(oname)):
                        if line:
                            print(f"[{now_ms / 1000:10.3f}] {line}")
                            if rec is not None:
                                rec.event(now_ms, line)
                if result:
                    o = fights.opponent
                    msg = (f"{'WON against' if result == 'won' else 'lost to'} "
                           f"{o.steam_name if o else 'an unidentified player'} (records/fights.jsonl)")
                    if result == "won" and fights.bail:
                        # (they're back at full HP: his between-rounds heal is due too - a round break,
                        # closed early as ever if they hit or swing at him)
                        from ptde_ai.heal import ROUND_BREAK_MS
                        rounds.break_until = now_ms + ROUND_BREAK_MS
                        msg = (f"round end: {o.steam_name if o else 'an unidentified player'} bailed out "
                               f"({fights.bail}) instead of losing - counted as a win. " + msg)
                    print(f"[{now_ms / 1000:10.3f}] {msg}")
                    if rec is not None:
                        rec.event(now_ms, msg)

            # background retraining of the backstab net: only while idle, frozen during fights
            if not a.dry_run:
                idle_now = (p is not None and self_type in HOME_CHR_TYPES
                            and (handoff is None or handoff.mode == BOT)
                            and not (e is not None and fightable(e, self_type)[0])
                            and not (escape is not None and escape.active))
                for line in retrainer.tick(now_ms, idle_now):
                    print(f"[{now_ms / 1000:10.3f}] {line}")

            if handoff is not None:
                s = real.snapshot()
                changed = handoff.update(s, now_ms, real.connects)
                if changed:
                    brain.reset_routines()
                    why = f" ({handoff.why})" if changed == MANUAL else ""
                    print(f"[{now_ms / 1000:10.3f}] control -> {changed.upper()}{why}")
                if handoff.mode == MANUAL:
                    if escape is not None:        # your quick-item presses (d-pad down) count too
                        h = s.hat()
                        if h == DDOWN and user_hat != DDOWN:
                            escape.user_pressed_ddown()
                        user_hat = h
                    s.apply_to(pad)
                    pad.send()
                    record("you")
                    if p is not None and e is not None:
                        brain.observe(p, e, now_ms)
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue

            # Bot is driving (or --bot-only / --dry-run).
            if not a.dry_run and now_ms - last_press_check > 250:
                last_press_check = now_ms
                greet_file = CONTROL.with_name("greet")
                if greet_file.exists():           # test hook: run the greeting now
                    greet_file.unlink(missing_ok=True)
                    greeter.start(now_ms, force=True)
                    print(f"[{now_ms / 1000:10.3f}] test hook: greeting")
                if CONTROL.exists():
                    press_steps = read_press_script()
                    press_until = now_ms
                    print(f"[{now_ms / 1000:10.3f}] test hook: {len(press_steps)} steps")
            if press_steps or now_ms < press_until:
                if now_ms >= press_until and press_steps:
                    btn, hat, ms = press_steps.pop(0)
                    pad.reset()
                    if btn == -1:
                        pad.ly = 1                        # stick forward
                    elif btn == -2:
                        pad.hat = hat                     # MDOWN: no item count
                    else:
                        pad.buttons, pad.hat = btn, hat
                        if escape is not None and hat == DDOWN:
                            escape.user_pressed_ddown()
                    press_until = now_ms + ms
                pad.send()
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                continue
            game_focused = focus.focused if focus is not None else None
            if game_focused is not None and game_focused != focus_noted:
                if not game_focused:
                    print(f"[{now_ms / 1000:10.3f}] game window isn't focused: Dark Souls ignores the"
                          " controller until you click its window (red signs paused)")
                elif focus_noted is False:
                    print(f"[{now_ms / 1000:10.3f}] game window focused again")
                focus_noted = game_focused
            # Round end (user 2026-11-25): "If someone's HP hits 1 (excluding anybody in the dugout),
            # stop fighting, use a divine blessing, then bow towards the opponent. Do not do this in
            # the dugout." Then 1v1 stay; 3-4 people in the world: trinket to the dugout.
            if p is not None and not a.dry_run and game_focused is not False and (handoff is None or handoff.mode == BOT):
                ar = brain.arena if brain.arena is not None and brain.arena.here(p) else None
                inside_w = (lambda x, y: ar.wall_distance(x, y) > -0.7) if ar else (lambda x, y: False)
                me_in_arena = inside_w(p.loc_x, p.loc_y) and not (
                    escape is not None and (escape.in_dugout(p) or escape.active))
                foe_e = e is not None and fightable(e, self_type)[0] and e.hp > 0
                people = dict(arena_people)
                if foe_e and target_slot is not None:
                    people[target_slot] = (e.hp, inside_w(e.loc_x, e.loc_y))   # every tick, not 5 Hz
                msg = roundend.watch(now_ms, p.hp, me_in_arena, people)
                if msg:
                    re_corner = None
                    pr_line = postround.start(now_ms, "lost" if roundend.lost else "won", p.hp,
                                              name_of(target_slot) if target_slot is not None else None,
                                              abtest.name, abtest.arm)
                    if pr_line:
                        print(f"[{now_ms / 1000:10.3f}] {pr_line}")
                if msg and roundend.lost and escape is not None and (others_in_world or 0) + 1 >= 3:
                    # lost in a fight club: straight out, no Blessing, no bow (user 2026-11-25:
                    # "when he loses, he needs to get the fuck out of the arena")
                    roundend.state = RE.IDLE
                    postround.note(phase="leave")
                    msg = "lost the round: straight out to the dugout (no Blessing, no bow)"
                    m2 = escape.leave_round(now_ms, (others_in_world or 0) + 1)
                    msg += "" if m2 else " - but the trinket trip didn't start"
                if msg:
                    print(f"[{now_ms / 1000:10.3f}] {msg}")
                    if rec is not None:
                        rec.event(now_ms, msg)
                    brain.reset_routines()
                    greeter.state = "done"                 # (a greeting in progress is over)
                hit_now = rt_prev_hp is not None and 1 < p.hp < rt_prev_hp - 5
                rt_prev_hp = p.hp
                if roundend.active:
                    postround.note(phase=roundend.state)
                    d_rt = G.distance(p, e) if foe_e else 99.0
                    swung = (foe_e and not roundend.in_grace(now_ms) and d_rt < e.weapon_range + 1.0
                             and faces(e, p, 45.0) and e.sub in (
                                 Sub.WINDUP, Sub.WINDUP_CLOSING, Sub.WINDUP_GHOST_HIT, Sub.ACTIVE_DURING_HURTBOX))
                    if swung or hit_now:
                        msg = roundend.abort(now_ms, "they hit us" if hit_now else "they're swinging at us")
                        postround.note(aborted=True, killer=name_of(target_slot) if target_slot is not None else None)
                        healer.abort(now_ms, pad)          # back out of the menu (the heal block closes it)
                        greeter.state = "done"
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                        if rec is not None:
                            rec.event(now_ms, msg)
                        # the round's still over: lost it in a fight club -> out to the dugout anyway
                        if escape is not None and roundend.lost:
                            m = escape.leave_round(now_ms, (others_in_world or 0) + 1)
                            if m:
                                print(f"[{now_ms / 1000:10.3f}] {m}")
                                if rec is not None:
                                    rec.event(now_ms, m)
                    else:
                        pad.reset()
                        lines = []
                        if roundend.state == RE.STOP and not roundend.lost and re_corner is None \
                                and brain.arena is not None and brain.arena.here(p) and escape is not None:
                            # won: to the far corner first (user 2026-11-26), away from where people land
                            tp = escape.arena.get("teleport") or escape.arena["dugout"]   # where the trinket lands people
                            origin = escape.landed or (tp["x"], tp["y"])
                            re_corner = RE.far_corner(brain.arena.polygon, origin)
                            roundend.go(RE.WALK, now_ms)
                            lines.append(f"won the round: to the far corner ({re_corner[0]:.1f}, {re_corner[1]:.1f}) "
                                         f"before the Blessing and the bow")
                        if roundend.state == RE.WALK:
                            cdx, cdy = re_corner[0] - p.loc_x, re_corner[1] - p.loc_y
                            if math.hypot(cdx, cdy) <= RE.CORNER_ARRIVE_M or now_ms - roundend.t > RE.CORNER_MAX_MS:
                                lines.append("at the far corner" if math.hypot(cdx, cdy) <= RE.CORNER_ARRIVE_M
                                             else "didn't reach the far corner in time: carrying on here")
                                roundend.go(RE.STOP, now_ms)
                                roundend.idle_since = None
                            else:
                                if p.locked_on and (now_ms - roundend.t) % 600.0 < 40.0:
                                    pad.buttons |= R3_BTN          # unlocked: he walks there facing forward
                                pad.lx, pad.ly = brain.steer.stick_for_heading(math.atan2(cdx, cdy), cam.values.get("yaw"))
                        if roundend.state == RE.STOP:
                            if roundend.stop_step(now_ms, p.animation_type == 0 and p.sub in (Sub.NEUTRAL, Sub.RECOVER)):
                                m = healer.start(p.hp, now_ms)          # every round end, whatever our HP
                                if m:
                                    roundend.go(RE.HEAL, now_ms)
                                    postround.note(phase=RE.HEAL, heal_started=True)
                                    lines.append(f"{m} ({p.hp} HP)")
                                else:
                                    roundend.go(RE.BOW, now_ms)
                                    greeter.start(now_ms, force=True)
                                    lines.append("can't use a Divine Blessing right now: bowing")
                        if roundend.state == RE.HEAL:
                            m = healer.update(p.hp, p.animation_type, now_ms, pad)
                            if m:
                                lines.append(m)
                            if not healer.active or now_ms - roundend.t > RE.HEAL_MAX_MS:
                                roundend.go(RE.BOW, now_ms)
                                greeter.start(now_ms, force=True)
                        elif roundend.state == RE.BOW:
                            if roundend.bow_target_lost(now_ms, foe_e):
                                greeter.state = "done"
                                lines.append("nobody to bow to")
                            else:
                                m = greeter.tick(p, e, now_ms, pad, brain.steer, cam.values.get("yaw"), foe_e)
                                if m:
                                    lines.append(m)
                            if not greeter.active:
                                roundend.go(RE.DONE, now_ms)
                                lines.append("round-end ritual done")
                                n_world = (others_in_world or 0) + 1
                                if escape is not None and roundend.lost:
                                    # fight club: the loser leaves, the winner stays (user 2026-11-25)
                                    m = escape.leave_round(now_ms, n_world)
                                    lines.append(m or f"{n_world} in the world: staying in the arena")
                                else:
                                    lines.append(f"won the round, {n_world} in the world: staying in the arena")
                        for m in lines:
                            print(f"[{now_ms / 1000:10.3f}] {m}")
                            if rec is not None:
                                rec.event(now_ms, m)
                        record("roundend")
                        pad.send()
                        time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                        continue

            # Heal between fights with a Divine Blessing (user 2026-11-24), also between 1 HP
            # rounds: only between fights (heal.RoundWatch: waiting in the dugout, a 12 s break after a round,
            # or no opponent near) and nobody's swinging at us. Not while trinketing/walking (the dugout wait
            # is fine), and at 1 HP with 2+ others around the dugout exit goes first.
            if p is not None and not a.dry_run and game_focused is not False:
                heal_max = max(heal_max, p.hp)
                d_e = G.distance(p, e) if e is not None else 99.0
                foe = e is not None and fightable(e, self_type)[0] and e.hp > 0
                swinging = (foe and d_e < e.weapon_range + 1.0 and e.sub in (
                    Sub.WINDUP, Sub.WINDUP_CLOSING, Sub.WINDUP_GHOST_HIT, Sub.ACTIVE_DURING_HURTBOX))
                fight_on = not rounds.update(
                    now_ms, escape is not None and escape.state in ("settle", "wait-turn"), p.hp,
                    foe and d_e <= HEAL_FAR_M, e.hp if foe else None, swinging)
                esc_ok = escape is None or escape.state in ("idle", "done", "settle", "wait-turn")
                leaving = (escape is not None and escape.state in ("idle", "done") and p.hp <= 1
                           and (others_in_world or 0) >= 2)
                # Divine Blessing only in the arena when summoned, never while invading
                # (user 2026-11-28; Humanity heals then - see below)
                in_arena_now = (brain.arena is not None and brain.arena.here(p)) or (
                    escape is not None and escape.in_dugout(p))
                safe = (p.hp > 0 and not fight_on and not swinging and esc_ok and not leaving
                        and self_type == 2 and in_arena_now
                        and not greeter.active and (handoff is None or handoff.mode == BOT))
                # not too early: between fights and standing idle (no animation of ours) for a bit
                settled = heal_gate.ready(now_ms, safe, p.animation_type == 0)
                if healer.active:
                    # once started, finish it unless someone actually swings at us (or you take over)
                    msg = None
                    if swinging or greeter.active or (handoff is not None and handoff.mode != BOT):
                        msg = healer.abort(now_ms, pad)
                    pad.reset()
                    msg = healer.update(p.hp, p.animation_type, now_ms, pad) or msg
                    if msg:
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                        if rec is not None:
                            rec.event(now_ms, msg)
                    record("heal")
                    pad.send()
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue
                if settled and Healer.wants(p.hp, heal_max) and (handoff is None or handoff.mode == BOT):
                    msg = healer.start(p.hp, now_ms)
                    if msg:
                        postround.note(phase="heal (between fights)", heal_started=True)
                        print(f"[{now_ms / 1000:10.3f}] {msg} ({p.hp}/{heal_max} HP)")
                        if rec is not None:
                            rec.event(now_ms, msg)
                        pad.reset(); healer.update(p.hp, p.animation_type, now_ms, pad); pad.send()
                        time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                        continue

            # Summoned and two players are already in the arena: straight to the dugout, no
            # bow (user 2026-11-24). Decided once per summon, ARRIVAL_LOOK_MS after arriving.
            if (escape is not None and not a.dry_run and not arrival_decided and arrived_t is not None
                    and now_ms - arrived_t >= ARRIVAL_LOOK_MS and not escape.active and p is not None):
                verdict = arrival.decide(self_type == 2, now_ms - arrived_t, others_in_arena, p.hp, now_ms)
                arrival_decided = verdict is not None
                if verdict == "queue":
                    greeter.state = "done"            # no bow: just get out
                    msg = escape.queue(now_ms)
                    if msg:
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                        if rec is not None:
                            rec.event(now_ms, msg)
            # Landed and there are two in the arena after all: straight back out (user 2026-11-26)
            if (escape is not None and not a.dry_run and p is not None and self_type == 2 and p.hp > 1
                    and not escape.active and (others_in_arena or 0) >= 2
                    and now_ms - escape.landed_at < CROWD_WATCH_MS
                    and brain.arena is not None and brain.arena.wall_distance(p.loc_x, p.loc_y) > -0.7):
                crowd_since = crowd_since if crowd_since is not None else now_ms
                if now_ms - crowd_since >= CROWD_STABLE_MS:
                    crowd_since = None
                    greeter.state = "done"
                    roundend.state = RE.IDLE
                    brain.reset_routines()
                    msg = escape.queue(now_ms)
                    if msg:
                        msg = "landed with " + msg
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                        if rec is not None:
                            rec.event(now_ms, msg)
            else:
                crowd_since = None
            if chase is not None and self_type == 2 and last_slots:
                chase.observe_players(last_slots, PLAYER_CHR_TYPES)    # every player's steps -> the map's memory
            # landed in Darkroot? (looked at once the summon has loaded: at the flip to red phantom
            # the position is still our own world's)
            if (forest_look and chase is not None and p is not None and self_type == 2
                    and arrived_t is not None and now_ms - arrived_t > 2500):
                forest_look = False
                line = chase.arrived(now_ms, p, self_type, reader.self_types().values.get("team_type"))
                if line and greeter.active:
                    # forest hunter invasion: no bow on arrival - he bows when the host dies (user 2026-11-28)
                    greeter.state = "done"
                    line += " - no arrival bow (bowing when the host dies)"
                if line:
                    print(f"[{now_ms / 1000:10.3f}] {line}")
                    if rec is not None:
                        rec.event(now_ms, line)
            # Forest hunter invasion: bow when the host dies (user 2026-11-28: "stop bowing at the start of
            # forest hunter invasions. Instead, he should bow when the host dies")
            if (chase is not None and chase.visit is not None and not host_death_bowed and not a.no_greet
                    and e is not None and getattr(e, "chr_type", None) in (0, 8) and e.hp <= 0 and p is not None
                    and p.hp > 0):
                host_death_bowed = True
                greeter.start(now_ms, force=True)
                print(f"[{now_ms / 1000:10.3f}] the host died: bowing")
            # Received-item prompt (user 2026-11-28): the arena mod gives the Traversal Trinket back
            # once we're home after an invasion, with a box - A before the home routine
            # (ptde_ai/itemack.py). While summoned, note whether it was taken away.
            # Home is told by the character type itself (not redsign's "back in our world", which
            # doesn't run when the sign is disabled - live 2026-11-28, the box stayed up).
            if self_type == 2 and now_ms - itemack_read_at > 1000:
                itemack_read_at = now_ms
                itemack.note(reader.quick_items())
            if self_type is not None:
                if (self_type in HOME_CHR_TYPES and itemack_prev_type is not None
                        and itemack_prev_type not in HOME_CHR_TYPES and not a.dry_run):
                    m = itemack.home(now_ms, reader.quick_items())
                    if m:
                        print(f"[{now_ms / 1000:10.3f}] {m}")
                        if rec is not None:
                            rec.event(now_ms, m)
                elif self_type == 2 and itemack_prev_type != 2:
                    itemack.summoned()
                elif (itemack_prev_type is None and self_type in HOME_CHR_TYPES and not a.dry_run
                      and TRAVERSAL_TRINKET not in reader.quick_items()):
                    # started at home with the trinket still out: just back from an invasion (a restart as it
                    # ended, live 2026-11-28 - no invasion->home change seen, the box stayed up): wait, then A
                    m = itemack.home(now_ms, reader.quick_items())
                    if m:
                        print(f"[{now_ms / 1000:10.3f}] {m} (started at home with it out)")
                itemack_prev_type = self_type
            if (itemack.active and not a.dry_run and p is not None and game_focused is not False
                    and (handoff is None or handoff.mode == BOT)):
                if self_type not in HOME_CHR_TYPES:
                    itemack.summoned()                # (summoned again before it finished)
                else:
                    pad.reset()
                    msg = itemack.update(now_ms, pad, reader.quick_items)
                    if msg:
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                        if rec is not None:
                            rec.event(now_ms, msg)
                    brain.reset_routines()
                    record("itemack")
                    pad.send()
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue
            # The home sequence (user 2026-11-28): at home only one step acts per tick - message box, Cat ring,
            # Dragon Blood off, the dugout trip, the red sign selected while walking to the centre, the sign.
            # Summoned: untouched (home_step None).
            home_step = None
            if (p is not None and self_type in HOME_CHR_TYPES and not a.dry_run and escape is not None
                    and redsign is not None):
                if now_ms - ring_read_at > 500:
                    ring_read_at = now_ms
                    ring2 = reader.rings()[1]
                _db_on = dblood is not None and has_dragon_blood(reader.self_effects())
                _dis_now = dismisser.pending(now_ms)
                if dismiss_was and not _dis_now:
                    dismiss_clear_t = now_ms              # the last A just finished: settle from here
                    menu_check.request()                  # (that A may have opened something - a message read off
                                                          # the ground, live 2026-11-28: check he can move)
                dismiss_was = _dis_now
                home_step = home_mod.home_step(home_mod.HomeFacts(
                    menu_check=menu_check.pending,
                    message_pending=_dis_now or now_ms - dismiss_clear_t < home_mod.DISMISS_SETTLE_MS,
                    ring_needed=ring2 is not None and rings.needed(True, ring2, now_ms) is not None,
                    ring_busy=rings.active,
                    dragon_on=_db_on, dragon_busy=dblood is not None and dblood.active,
                    in_dugout=escape.in_dugout(p),
                    trip_active=escape.active,
                    trip_midpress=escape.active and escape.state not in ("settle", "wait-turn", "idle", "done"),
                    sign_selected=(escape.n_items <= 0 or escape.cycles % escape.n_items == 0)
                                  and now_ms >= escape.wait_until,
                    at_centre=escape.at_centre(p),
                    sign_down=redsign.sign_down, sign_busy=redsign.busy(now_ms)))
                if (home_step == home_mod.RING and not rings.active and not menu_check.pending
                        and now_ms - getattr(menu_check, "t_done", -1e12) > 5000):
                    menu_check.request()                  # (before a ring swap: start from a closed menu - its Start
                    home_step = home_mod.MENU             #  toggled an open one shut and ran the rest in the world)
                if home_step != home_step_prev:
                    print(f"[{now_ms / 1000:10.3f}] home: {home_step}")
                if home_step == home_mod.MENU and cam.values.get("yaw") is not None:
                    pad.reset()
                    msg = menu_check.update(now_ms, pad, p, brain.steer, cam.values.get("yaw"))
                    if msg:
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                    home_step_prev = home_step
                    brain.reset_routines()
                    pad.send()
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue
            home_step_prev = home_step
            # Ring swap (user 2026-11-27): Cat Covenant Ring at home, Hornet Ring in a session (slot 2),
            # through the equipment menu with the user's own button sequences (ptde_ai/ringswap.py).
            # Runs ahead of Dragon Blood, which waits for it (both need the d-pad / menu).
            if (not a.dry_run and p is not None and game_focused is not False
                    and (handoff is None or handoff.mode == BOT)):
                if rings.active or now_ms - ring_read_at > 500:
                    ring_read_at = now_ms
                    ring2 = reader.rings()[1]
                if (not rings.active and p.hp > 0 and p.animation_type == 0 and not roundend.active
                        and not dismisser.pending(now_ms)):     # (an A mid-menu shifts the sequence)
                    why = None
                    if (self_type in HOME_CHR_TYPES
                            and (escape is None or not escape.active or home_step == home_mod.RING)
                            # (the home step says ring: the dugout trip is only waiting - live it waited on the
                            # ring and the ring waited on it, and he stood in the dugout)
                            and (redsign is None or not redsign.busy(now_ms))
                            and home_step in (None, home_mod.RING)):
                        why = "at home"
                    elif (self_type == 2 and p.hp > 1
                          and (arrived_t is None or now_ms - arrived_t >= RING_ARRIVE_MS)   # (still loading)
                          and ((escape is not None and escape.state == "wait-turn" and escape.in_dugout(p))
                               or ((escape is None or not escape.active)
                                   and (greeter.active or e is None
                                        or math.hypot(p.loc_x - e.loc_x, p.loc_y - e.loc_y) > DB_SAFE_M)))):
                        # while spawning in, before Dragon Blood and the bow (user 2026-11-27: "he should
                        # swap rings before bowing; he can do it while spawning in"); queued straight to
                        # the dugout, there instead; later only with nobody close
                        why = "joined a session"
                    want = rings.needed(self_type in HOME_CHR_TYPES, ring2, now_ms) if why else None
                    if want is not None:
                        msg = rings.start(want, now_ms, why, p.l_weapon)
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                        if rec is not None:
                            rec.event(now_ms, msg)
                if rings.active:
                    pad.reset()
                    msg = rings.update(now_ms, pad, ring2, p.l_weapon)
                    if msg:
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                    if not rings.active and self_type in HOME_CHR_TYPES:
                        menu_check.request()              # (home: make sure the menu really closed)
                        if rec is not None:
                            rec.event(now_ms, msg)
                    brain.reset_routines()
                    record("rings")
                    pad.send()
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue
            # quick-item use animations fix the item count (before Humanity, which reads used_item)
            if escape is not None and p is not None and p.anim_id != last_use_anim:
                last_use_anim = p.anim_id
                msg = escape.saw_use_anim(p.anim_id)
                if msg:
                    print(f"[{now_ms / 1000:10.3f}] {msg}")
                    if rec is not None:
                        rec.event(now_ms, msg)
            # Which quick items are in their slots (the arena mod empties the trinket's during an
            # invasion; the d-pad skips it, so the count must too).
            if escape is not None and now_ms - quick_read_at > 500:
                quick_read_at = now_ms
                escape.present = {i for i in reader.quick_items() if i > 0} or None
            # Humanity (user 2026-11-28): the heal while invading, never in the arena. Selected once the
            # Hornet Ring is on at the start of an invasion; used with nobody within 10 m and HP not full.
            if (humanity is not None and escape is not None and not a.dry_run and game_focused is not False
                    and p is not None and (handoff is None or handoff.mode == BOT)):
                invading = (self_type == 2 and p.hp > 0
                            and (arrived_t is None or now_ms - arrived_t >= RING_ARRIVE_MS)
                            and not (brain.arena is not None and brain.arena.here(p))
                            and not escape.in_dugout(p) and not escape.active)
                items_locked = bool(invading and humanity.preselected)   # (Humanity's selected: no other item)
                brain.items_locked = items_locked
                if not invading:
                    if humanity.active:
                        msg = humanity.abort()
                        if msg:
                            print(f"[{now_ms / 1000:10.3f}] {msg}")
                else:
                    if now_ms - max_hp_read_at > 1000:
                        max_hp_read_at, my_max_hp = now_ms, reader.max_hp()
                    near = [math.hypot(sl["x"] - p.loc_x, sl["y"] - p.loc_y) for sl in last_slots
                            if sl["chr_type"] in PLAYER_CHR_TYPES and sl["hp"] > 0]
                    nearest = min(near) if near else None
                    rings_done = not rings.active and rings.needed(False, ring2, now_ms) is None
                    if (rings_done and not humanity.preselected and not humanity.active
                            and escape.present is not None
                            and (dblood is None or not dblood.active)):
                        humanity.preselected = True
                        escape.want_item = humanity.humanity_at     # (the item overlay presses toward it)
                        print(f"[{now_ms / 1000:10.3f}] invading: rings done, switching to Humanity")
                    # Mirror heal (user 2026-11-28): the host starts estus / Humanity / Divine Blessing
                    # -> crush a Humanity at once; not with another phantom within MIRROR_CLEAR_M.
                    phantoms_near = [d for sl in last_slots
                                     if sl["chr_type"] in PLAYER_CHR_TYPES and sl["chr_type"] not in (0, 8)
                                     and sl["hp"] > 0
                                     and (d := math.hypot(sl["x"] - p.loc_x, sl["y"] - p.loc_y)) < humanity_mod.MIRROR_CLEAR_M]
                    # Backstab window (user 2026-11-28): three players, the other two in a backstab with each
                    # other, HP not full -> Humanity now, whoever's close (humanity.backstab_window)
                    if (rings_done and (dblood is None or not dblood.active) and my_max_hp
                            and p.hp <= my_max_hp - 1 and not humanity.bs_window
                            and humanity_mod.backstab_window(last_slots, PLAYER_CHR_TYPES)):
                        msg = humanity.start(p.hp, my_max_hp, now_ms, bs_window=True)
                        if msg:
                            print(f"[{now_ms / 1000:10.3f}] {msg}")
                            if rec is not None:
                                rec.event(now_ms, msg)
                    if humanity.mirror and not humanity.bs_window and phantoms_near:
                        msg = humanity.abort()
                        if msg:
                            print(f"[{now_ms / 1000:10.3f}] {msg} (a phantom at {min(phantoms_near):.1f} m - no mirror heal)")
                    hh = e is not None and e.chr_type in (0, 8) and Humanity.host_healing(e)
                    if hh and not host_heal_prev:
                        host_heal_t = now_ms                 # their heal just started
                    host_heal_prev = hh
                    if (not phantoms_near and rings_done and e is not None and e.chr_type in (0, 8)
                            and host_heal_t is not None and now_ms - host_heal_t <= humanity_mod.MIRROR_LATE_MS
                            and (dblood is None or not dblood.active) and Humanity.host_healing(e)
                            and my_max_hp and p.hp <= my_max_hp - 1 and not humanity.mirror
                            and Humanity._idle(p)):      # (in an animation: no mirror heal - it'd be late)
                        msg = humanity.start(p.hp, my_max_hp, now_ms, mirror=True)
                        if msg:
                            print(f"[{now_ms / 1000:10.3f}] {msg} (host anim {e.anim_id} type {e.animation_type})")
                            if rec is not None:
                                rec.event(now_ms, msg)
                    if (humanity.active and not humanity.mirror and nearest is not None
                            and nearest < HUMANITY_FAR_M - 2.0):
                        msg = humanity.abort()
                        if msg:
                            print(f"[{now_ms / 1000:10.3f}] {msg} ({nearest:.1f} m)")
                    elif (not humanity.active and rings_done and (dblood is None or not dblood.active)
                          and Humanity.wants(p.hp, my_max_hp, nearest)):
                        msg = humanity.start(p.hp, my_max_hp, now_ms)
                        if msg:
                            print(f"[{now_ms / 1000:10.3f}] {msg}")
                            if rec is not None:
                                rec.event(now_ms, msg)
                    if humanity.active:
                        pad.reset()
                        msg = humanity.update(now_ms, pad, escape, p, p.hp, my_max_hp)
                        if msg:
                            print(f"[{now_ms / 1000:10.3f}] {msg}")
                            if rec is not None:
                                rec.event(now_ms, msg)
                        brain.reset_routines()
                        record("humanity")
                        pad.send()
                        time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                        continue
            # Dragon Blood (user 2026-11-25): match the host's on arriving (before the bow; or in the
            # dugout if we queued straight there), and turn ours off at home before signing.
            if (dblood is not None and escape is not None and not a.dry_run and game_focused is not False
                    and p is not None and p.hp > 0 and (handoff is None or handoff.mode == BOT)):
                have_db = has_dragon_blood(reader.self_effects())
                ring_first = (self_type == 2 and greeter.active
                              and rings.needed(False, ring2, now_ms) is not None)   # Hornet first, then this
                if not dblood.active and not roundend.active and not ring_first:
                    why, want = None, None
                    if self_type == 2 and db_arrival is not None and arrival_decided:
                        host = next((sl for sl in last_slots if sl["chr_type"] in (0, 8)), None)
                        waiting = escape.state == "wait-turn"
                        if host is not None and (waiting or not escape.active):
                            if has_dragon_blood(reader.effects(host["addr"])):
                                if not have_db:
                                    why, want = "the host has it on" + (" (using it in the dugout)" if waiting else ""), True
                            db_arrival = None
                        elif host is None and now_ms - db_arrival > 10000:
                            db_arrival = None                 # couldn't find the host: bow anyway
                    elif (self_type in HOME_CHR_TYPES and have_db and not escape.active
                          and not escape.in_dugout(p) and home_step in (None, home_mod.DRAGON)):
                        why, want = "back home with it on", False
                    elif (self_type == 2 and have_db and now_ms - db_host_check > 1000
                          and ((escape.state == "wait-turn" and escape.in_dugout(p))
                               or (not escape.active and (e is None or math.hypot(p.loc_x - e.loc_x, p.loc_y - e.loc_y)
                                                          > DB_SAFE_M)))):
                        # the host turned theirs off: ours goes off too (user 2026-11-25: first "when he
                        # happens to find himself in the dugout", then "if the host turns off dragon blood,
                        # so should bot king") - anywhere, at a safe moment: in the dugout, or nobody
                        # within DB_SAFE_M (the toggle is ~1 s of item switching and use)
                        db_host_check = now_ms
                        host = next((sl for sl in last_slots if sl["chr_type"] in (0, 8)), None)
                        if host is not None and not has_dragon_blood(reader.effects(host["addr"])):
                            why, want = ("the host turned it off" + (" (in the dugout)" if escape.in_dugout(p) else "")), False
                    elif (self_type == 2 and not have_db and db_arrival is None and arrival_decided
                          and now_ms - db_host_check > 1000 and now_ms >= db_sync_next
                          and ((escape.state == "wait-turn" and escape.in_dugout(p))
                               or (not escape.active and (e is None or math.hypot(p.loc_x - e.loc_x, p.loc_y - e.loc_y)
                                                          > DB_SAFE_M)))):
                        # ours is off and the host's is on (a stray "use" on it, or it never took): back on,
                        # at the same safe moments - without it a lost round is a death and a trip home
                        # (user 2026-11-26: "Why does he keep turning off dragon blood?")
                        db_host_check = now_ms
                        host = next((sl for sl in last_slots if sl["chr_type"] in (0, 8)), None)
                        if host is not None and has_dragon_blood(reader.effects(host["addr"])):
                            why, want = ("ours is off and the host's is on"
                                         + (" (in the dugout)" if escape.in_dugout(p) else "")), True
                            db_sync_next = now_ms + DB_SYNC_RETRY_MS
                    if why and items_locked:
                        why = None      # (invading with Humanity selected: no item changes - user 2026-11-28)
                    if why:
                        msg = dblood.start(want, now_ms, why)
                        if msg:
                            print(f"[{now_ms / 1000:10.3f}] {msg}")
                            if rec is not None:
                                rec.event(now_ms, msg)
                if dblood.active:
                    pad.reset()
                    msg = dblood.update(now_ms, pad, escape, p, have_db)
                    if msg:
                        print(f"[{now_ms / 1000:10.3f}] {msg}")
                        if rec is not None:
                            rec.event(now_ms, msg)
                    brain.reset_routines()
                    record("dragon")
                    pad.send()
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue
            if (escape is not None and not a.dry_run and game_focused is not False
                    and home_step in (None, home_mod.DUGOUT)):        # (home: only on its step)
                was_active = escape.active
                pad.reset()
                # Also when summoned: in 1 HP rounds the arena puts a "dead" red phantom in the
                # host world's dugout (same coordinates), and the bot walked into its walls for
                # 25 s (2026-11-23). Only signing (redsign) is home-only.
                msg = escape.update(p, self_type in HOME_CHR_TYPES or self_type == 2, now_ms, pad,
                                    brain.steer, cam.values.get("yaw"), others_in_arena,
                                    others_in_world, summoned=self_type == 2)
                if msg:
                    print(f"[{now_ms / 1000:10.3f}] {msg}")
                    if self_type in HOME_CHR_TYPES and "keeps not registering" in msg:
                        menu_check.request(close_first=True)   # (home: a menu / message open is the usual reason)
                if escape.state == DONE and was_active and self_type == 2:
                    escape.done_at = None      # summoned: no sign press follows, so a quick return to
                                               # the dugout isn't "the sign press used the trinket"
                    if not a.no_greet:
                        greeter.start(now_ms, force=True)   # back in the arena: bow, then fight (user 2026-11-25)
                elif escape.state == DONE and was_active and redsign is not None:
                    redsign.last_sign_ms, redsign.returned_at = -1e12, None
                    redsign.retry_at, redsign.fails, redsign.sign_down = 0.0, 0, False
                if escape.active:
                    brain.reset_routines()
                    pad.send()
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue
            if db_arrival is not None and now_ms - db_arrival > DB_ARRIVAL_MAX_MS:
                # (2026-11-28: with the ring swap unable to start, Dragon Blood's check waited for it forever and
                # this gate held him still for whole invasions - give up on the check, bow and fight)
                print(f"[{now_ms / 1000:10.3f}] Dragon Blood arrival check: no answer in "
                      f"{DB_ARRIVAL_MAX_MS // 1000} s - skipping it, bowing and fighting")
                db_arrival = None
            if greeter.active and not a.dry_run and db_arrival is not None and self_type == 2:
                pad.reset()                       # Dragon Blood first, then the bow (user 2026-11-25)
                pad.send()
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                continue
            if greeter.active and not a.dry_run:
                pad.reset()
                host_ok = e is not None and fightable(e, self_type)[0]
                msg = greeter.tick(p, e, now_ms, pad, brain.steer, cam.values.get("yaw"), host_ok)
                if msg and "attacked" in msg:
                    greet_attacked = True         # someone came for us: it's our round now
                if msg:
                    print(f"[{now_ms / 1000:10.3f}] {msg}")
                    if rec is not None:
                        rec.event(now_ms, msg)
                pad.send()
                record("greet")
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                continue
            # killed in Darkroot: remember where, as a place to look for them (forest.died)
            if p is not None and p.hp <= 0 and not forest_dead and chase is not None and self_type == 2:
                forest_dead = True
                ph = p.raw.get("loc_h")
                if ph is not None and (chase.visit is not None
                                       or chase.mesh.nearest(p.loc_x, p.loc_y, ph, radius=12.0) is not None):
                    killer = e if (e is not None and ledges is not None and ledges.believable(p, e)) else None
                    line = chase.died(p, killer)
                    if line:
                        print(f"[{now_ms / 1000:10.3f}] {line}")
                        if rec is not None:
                            rec.event(now_ms, line)
            elif p is not None and p.hp > 0:
                forest_dead = False
            idle_reason = None
            if p is None or e is None or "yaw" not in cam.values:
                # (split up 2026-11-28: a whole Darkroot invasion idled on the old combined message
                # and nobody could tell which it was)
                idle_reason = ("own character not readable" if p is None else
                               f"no opponent readable (target slot {target_slot})" if e is None else
                               "camera not readable")
            elif p.hp <= 0:
                idle_reason = "dead"
            else:
                ok, desc = fightable(e, self_type)
                if not ok:
                    idle_reason = f"not engaging: other character is {desc}"
            if idle_reason:
                for line in freeze.update(p, pad, cam.values, now_ms, engaged=False):
                    print(f"[{now_ms / 1000:10.3f}] {line}")
                if idle_reported != idle_reason:
                    print(idle_reason + " -> idling")
                    idle_reported = idle_reason
                pad.reset()
                if idle_reason != "dead" and game_focused is not False and (handoff is None or handoff.mode == BOT):
                    if not forest_search() and self_type == 2 and chase is not None and chase.visit is not None \
                            and now_ms - forest_idle_said > 5000:
                        forest_idle_said = now_ms     # (in Darkroot and not even searching: say why)
                        print(f"[{now_ms / 1000:10.3f}] Darkroot, idle and not searching: {idle_reason}; "
                              f"yaw {'ok' if 'yaw' in cam.values else 'MISSING'}, focus {game_focused}, "
                              f"target slot {target_slot}, slots "
                              + ", ".join(f"{sl['slot']}:t{sl['chr_type']} hp{sl['hp']}" for sl in (last_slots or [])))
                if (redsign is not None and p is not None and game_focused is not False
                        and self_type in HOME_CHR_TYPES):
                    if escape is not None and escape.in_dugout(p):
                        pass                      # never sign from the dugout
                    elif home_step in (home_mod.DISMISS, home_mod.RING, home_mod.DRAGON, home_mod.DUGOUT):
                        pass                      # (another home step has the pad)
                    elif home_step == home_mod.ARENA:
                        # the red sign selected while walking to the centre (d-pad and stick together)
                        if (escape.n_items > 0 and escape.cycles % escape.n_items != 0) or now_ms < escape.wait_until:
                            escape.restore_soapstone(now_ms, pad, p.animation_type == 0 and p.sub in (Sub.NEUTRAL, Sub.RECOVER))
                        if not escape.at_centre(p):
                            walk = escape.home_recentre(p, now_ms, pad, brain.steer, cam.values.get("yaw"))
                            if walk:
                                print(f"[{now_ms / 1000:10.3f}] {walk}")
                    elif (escape is not None and escape.n_items > 0 and not escape.active
                          and (escape.cycles % escape.n_items != 0 or now_ms < escape.wait_until)):
                        # (until the d-pad press back to the soapstone AND its after-wait are over: live
                        # 2026-11-28 the count read "soapstone" the instant the press started, the sign's
                        # Square went in with it, and the game used Humanity - heal spam at home)
                        escape.restore_soapstone(now_ms, pad, p.animation_type == 0 and p.sub in (Sub.NEUTRAL, Sub.RECOVER))   # knives left selected
                    elif a.dry_run:
                        if not dry_sign_noted:
                            print("red sign: would place a sign now (dry run, nothing pressed)")
                            dry_sign_noted = True
                    elif (escape is not None and not redsign.busy(now_ms)
                          and (walk := escape.home_recentre(p, now_ms, pad, brain.steer, cam.values.get("yaw"))) is not None):
                        if walk:                  # drifted off the centre: back to it first
                            print(f"[{now_ms / 1000:10.3f}] {walk}")
                    else:
                        msg = redsign.tick(p, now_ms, pad)
                        if msg:
                            print(f"[{now_ms / 1000:10.3f}] {msg}")
                            if "didn't register" in msg:      # a message box blocks items
                                print(f"[{now_ms / 1000:10.3f}] {dismisser.schedule(now_ms, 'use item blocked')}")
                pad.send()
                # Hot reload: only when nothing is in progress (home, alive, sign down,
                # no escape), so the item count and sign state carry over exactly.
                settled = (not a.dry_run and not a.no_reload and p is not None and p.hp > 0
                           and self_type in HOME_CHR_TYPES
                           and (redsign is None or (redsign.sign_down and not redsign.busy(now_ms)))
                           and (escape is None or (not escape.active and escape.cycles == 0
                                                   and not escape.in_dugout(p))))
                if settled and now_ms - last_code_check > 2000:
                    last_code_check = now_ms
                    if brain.kick is not None and brain.kick.data:
                        n = brain.kick.learn_at_home()
                        print(f"[{now_ms / 1000:10.3f}] kick tuner: learned from {n} new kick attempt(s)")
                    if retrainer.model_updated() and (MODEL_DIR / "threat.npz").exists():
                        brain.threat_net = MLP.load(MODEL_DIR / "threat.npz")
                        print(f"[{now_ms / 1000:10.3f}] loaded the retrained backstab net")
                    m = code_mtime()
                    # only once the edits have settled: live 2026-11-23 a reload landed between
                    # two edits seconds apart and the half-edited brain crashed mid-duel
                    if m != start_mtime and time.time() - m > 5:
                        # live 2026-11-24 a reload landed on a half-edited import and the new
                        # process died at startup: only reload code that imports cleanly
                        ok, err = code_imports()
                        wired = wired_controller()
                        if ok and wired:
                            # live 2026-11-26 08:05: a reload with the user's Xbox controller plugged
                            # in by USB gave it controller slot 0 (the new bot pad came up as
                            # event22), so the game ignored every bot input for the whole summon -
                            # no Dragon Blood, no bow, no movement. Hold the reload until it's gone.
                            if held_for != wired:
                                held_for = wired
                                print(f"[{now_ms / 1000:10.3f}] code changed: holding the reload while "
                                      f"{wired} is plugged in by USB (a reload would hand it the game's "
                                      "controller slot and the bot's inputs would be ignored)")
                        elif ok:
                            raise Reload
                        elif bad_mtime != m:
                            bad_mtime = m
                            print(f"[{now_ms / 1000:10.3f}] code changed but doesn't load, "
                                  f"keeping the running version: {err}")
            else:
                if idle_reported:
                    print(f"opponent: {fightable(e, self_type)[1]} -> engaging")
                idle_reported = None
                # Darkroot, and the "opponent" can't be anyone in the forest with him: go looking (forest.SPOT_*)
                if (chase is not None and ledges is not None and self_type == 2 and not ledges.believable(p, e)
                        and forest_search()):
                    pad.send()
                    record("search")
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue
                if chase is not None and ledges is not None and self_type == 2:
                    chase.saw(e)
                # Darkroot: far from them (or a tree / drop between): run the navmesh path, not the brain
                if (chase is not None and not a.dry_run and self_type == 2
                        and not (brain.arena is not None and brain.arena.here(p)) and chase.wants(p, e)):
                    if (line := chase.pop_msg()):
                        print(f"[{now_ms / 1000:10.3f}] {line}")
                        if rec is not None:
                            rec.event(now_ms, line)
                    pad.reset()
                    line = chase.update(p, e, now_ms, pad, brain.steer, cam.values["yaw"], p.stamina)
                    if line:
                        print(f"[{now_ms / 1000:10.3f}] {line}")
                        if rec is not None:
                            rec.event(now_ms, line)
                    if ledges is not None:
                        line = ledges.guard(p, e, pad, brain.steer, cam.values["yaw"], now_ms,
                                            on_trail=chase.following)
                        if line:
                            print(f"[{now_ms / 1000:10.3f}] {line}")
                            if rec is not None:
                                rec.event(now_ms, line)
                    brain.reset_routines()
                    pad.send()
                    record("chase")
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue
                if chase is not None:
                    chase.idle(p, e, now_ms)
                    if (line := chase.pop_msg()):
                        print(f"[{now_ms / 1000:10.3f}] {line}")
                        if rec is not None:
                            rec.event(now_ms, line)
                # per-opponent styles: score the last exchange / wake-up, pick the next style
                for line in adapter.update(now_ms, p, e, G.distance(p, e), brain.is_down(p)):
                    print(f"[{now_ms / 1000:10.3f}] {line}")
                    if rec is not None:
                        rec.event(now_ms, line)
                brain.style = adapter.style()
                brain.foe = None if adapter.name in (None, "?") else adapter.name
                in_forest = (ledges is not None and self_type == 2
                             and not (brain.arena is not None and brain.arena.here(p)))
                brain.back_blocked = bool(in_forest and ledges.back_blocked(p, e))
                brain.kick_first = bool(in_forest)    # Darkroot: kicking them is the plan (brain.KICK_FIRST_*)
                ph = p.raw.get("loc_h")
                rock_now = bool(in_forest and chase is not None and ph is not None
                                and chase.on_rock((p.loc_x, ph, p.loc_y)))
                if rock_now:
                    rock_until = now_ms + ROCK_HOLD_MS
                # (held a moment: rock tops have patches of floor - live 2026-11-28 one flipped him back to
                # the walk-in kick and the race round them for 2 s, up there)
                brain.on_rock = rock_now or (in_forest and now_ms < rock_until)
                brain.roll_ok_fn = ledges.roll_ok if in_forest else None
                try:
                    brain.tick(p, e, cam.values["yaw"], now_ms, pad)
                except Exception:                 # never leave the character standing idle
                    import traceback
                    if now_ms - brain_err_t > 10000:
                        brain_err_t = now_ms
                        print(f"[{now_ms / 1000:10.3f}] brain error (carrying on):")
                        traceback.print_exc()
                    brain.reset_routines()
                    pad.reset()
                if not a.dry_run:
                    for line in freeze.update(p, pad, cam.values, now_ms, engaged=True):
                        print(f"[{now_ms / 1000:10.3f}] {line}")
                        if rec is not None:
                            rec.event(now_ms, line)
                    if freeze.inputs_dead:
                        # the game isn't reading the bot pad (2026-11-26): a fresh process makes a
                        # fresh pad - unless a USB-wired controller would just take the slot again
                        wired = wired_controller()
                        if wired is None:
                            print(f"[{now_ms / 1000:10.3f}] the game isn't reading the bot's pad (frozen, "
                                  "rolls don't start): restarting the bot for a fresh pad")
                            raise Reload
                        if held_for != ("dead", wired):
                            held_for = ("dead", wired)
                            print(f"[{now_ms / 1000:10.3f}] the game isn't reading the bot's pad: {wired} is "
                                  "plugged in by USB and has the controller slot - unplug it")
                if (ledges is not None and not a.dry_run and self_type == 2
                        and not (brain.arena is not None and brain.arena.here(p))):
                    line = ledges.guard(p, e, pad, brain.steer, cam.values["yaw"], now_ms)
                    if line:
                        print(f"[{now_ms / 1000:10.3f}] {line}")
                        if rec is not None:
                            rec.event(now_ms, line)
                pad.send()
                record("bot")
                for line in brain.log:
                    print(f"[{now_ms / 1000:10.3f}] {line}")
                brain.log.clear()
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    except Reload:
        reloading = True
        print(f"[{now_ms / 1000:10.3f}] code changed: restarting to load it")
    finally:
        brain.hits.maybe_save(force=True)
        try:
            if escape is not None:
                import json as _json
                QUICK_ITEM_FILE.write_text(_json.dumps({"cycles": escape.cycles % max(1, escape.n_items),
                                                        "n_items": escape.n_items, "t": time.time()}))
        except Exception as ex:                    # never block shutdown on this
            print(f"quick item count: couldn't save ({ex})")
        try:
            if brain.kick is not None and brain.kick.data:
                print(f"kick tuner: learned from {brain.kick.learn_at_home()} new kick attempt(s)")
        except Exception as ex:                    # never block shutdown on this
            print(f"kick tuner: couldn't save ({ex})")
        profiles.save(force=True)
        retrainer.release()
        if rec is not None:
            rec.close()
            print(f"recorded {rec.ticks} fight ticks to {rec.path.name}")
        if focus is not None:
            focus.close()
        if real is not None:
            if mac is None and real.device is not None:   # controller connected mid-session
                from ptde_ai.realpad import bluetooth_mac
                mac = bluetooth_mac(real.device)
            real.close()
        if isinstance(pad, NullPad) or reloading or _TERMINATED:
            pad.close()                      # reload / restart: no Bluetooth bounce
            if _TERMINATED:
                print("stopped (SIGTERM): state saved")
        else:
            release_slot_zero(pad, mac)
            print("stopped, controller released")
    if reloading:
        argv = [x for x in sys.argv if x not in ("--trinket-selected", "--sign-down")]
        if redsign is not None and redsign.sign_down:
            argv.append("--sign-down")
        if handoff is not None and handoff.mode == BOT and "--start-as-bot" not in argv:
            argv.append("--start-as-bot")
        os.execv(sys.executable, [sys.executable, "-u"] + argv)   # (-u: keep run-stdout.log live)


if __name__ == "__main__":
    sys.stdout = _Tee(sys.stdout)
    main()
