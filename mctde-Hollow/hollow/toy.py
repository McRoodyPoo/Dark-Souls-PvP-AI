"""A test duel. NOT Dark Souls.

This exists so the learning stack can be run, tested and compared without the game: two fighters on
a flat arena with health, stamina, movement, a roll with i-frames, one or two attacks with startup /
active / recovery, stuns, a backstab from behind, and the network picture the real game has (the
other fighter is seen late, its animation later still, hits are decided on the attacker's side).
Attack numbers can come from the real move sheets, but the physics are a few lines of geometry.
Nothing learned here says anything about the real game; training happens in the live game and on
recordings (docs/DESIGN.md).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace

from . import actions as A
from . import obs
from .env import STEP_MS
from .frames import AnimFacts, kind
from .latency import Latency, Trail
from .obs import Char, wrap
from .reward import ROUND_OVER_HP, Reward

ARENA_RADIUS = 12.0
ROUND_MS = 90_000.0
BACKSTAB_RANGE, BACKSTAB_ANGLE = 1.3, math.radians(50)
BACKSTAB_LOCK_MS = 3000.0
ANIM_IDLE, ANIM_ROLL, ANIM_BACKSTEP, ANIM_GUARD, ANIM_THROWN, ANIM_THROW = 0, 700, 680, 100, 9000, 9001
STUN_ANIM = {1: 2000, 2: 2004, 3: 2010}
STUN_MS = {1: 600.0, 2: 1033.0, 3: 1433.0}       # when a stun's normal exits open (TAE, a00_2000 / 2004 / 2010)


@dataclass(frozen=True)
class ToyAttack:
    anim: int
    startup_ms: float
    active_end_ms: float
    act_ms: float                 # can act again
    damage: float
    reach: float
    stamina: float
    stun_level: int = 1


@dataclass(frozen=True)
class ToyBuild:
    name: str = "fighter"
    hp: float = 1500.0
    stamina: float = 160.0
    stamina_regen: float = 45.0   # per second
    walk: float = 2.5             # m/s
    sprint: float = 5.0
    roll_ms: float = 833.0
    roll_iframes_ms: float = 367.0
    roll_dist: float = 3.5
    roll_stamina: float = 28.0
    turn: float = math.radians(480)   # rad/s while locked on
    backstab_damage: float = 900.0
    r1: ToyAttack = ToyAttack(234000, 533, 667, 700, 300, 3.3, 30, 1)
    r2: ToyAttack | None = None

    @classmethod
    def murakumo(cls) -> "ToyBuild":
        """Mid-roll Murakumo, two-handed: R1 numbers from mctde's files (a51_4000), reach from the sheet."""
        return cls(name="murakumo", r1=ToyAttack(514000, 733, 867, 933, 550, 3.5, 40, 2),
                   r2=ToyAttack(514300, 1033, 1167, 1567, 660, 5.25, 70, 3), backstab_damage=1000.0)

    @classmethod
    def chaos_blade(cls) -> "ToyBuild":
        """Flip-roll Chaos Blade, two-handed: R1 from a29_4000. The longer, safer roll is a guess."""
        return cls(name="chaos_blade", r1=ToyAttack(294000, 433, 567, 667, 290, 3.65, 34, 1),
                   roll_iframes_ms=430.0, roll_dist=4.2, roll_ms=800.0, backstab_damage=700.0)


@dataclass
class _Fighter:
    build: ToyBuild
    x: float = 0.0
    y: float = 0.0
    facing: float = 0.0
    hp: float = 0.0
    stamina: float = 0.0
    state: str = "neutral"        # neutral | attack | roll | stun | thrown | throw | guard
    t: float = 0.0                # ms into the state
    attack: ToyAttack | None = None
    hit_done: bool = False
    end_ms: float = 0.0
    move_dir: float = 0.0         # world heading of a roll
    regen_wait: float = 0.0

    def anim(self) -> int:
        if self.state == "attack":
            return self.attack.anim
        return {"neutral": ANIM_IDLE, "roll": ANIM_ROLL, "guard": ANIM_GUARD, "thrown": ANIM_THROWN, "throw": ANIM_THROW}.get(
            self.state, STUN_ANIM.get(getattr(self, "stun_level", 1), 2000))

    def char(self) -> Char:
        return Char(x=self.x, y=self.y, facing=self.facing, hp=self.hp, max_hp=self.build.hp, stamina=self.stamina,
                    max_stamina=self.build.stamina, anim=self.anim(), anim_ms=self.t, two_hand=True, reach=self.build.r1.reach)

    def invulnerable(self) -> bool:
        return (self.state == "roll" and self.t <= self.build.roll_iframes_ms) or self.state in ("thrown", "throw")


class ToyFrames:
    """Frame facts for the toy's animations, in the same shape the real TAE gives."""

    def __init__(self, builds):
        self._attacks = {a.anim: a for b in builds for a in (b.r1, b.r2) if a}

    def facts(self, anim: int, weight_rate: float = 0.0) -> AnimFacts:
        a = self._attacks.get(anim)
        if a:
            return AnimFacts(anim, "attack", hits=((a.startup_ms, a.active_end_ms),), act_ms=a.act_ms)
        if anim in (2000, 2004, 2010):
            lv = {2000: 1, 2004: 2, 2010: 3}[anim]
            return AnimFacts(anim, "reaction", act_ms=STUN_MS[lv])
        if anim == ANIM_ROLL:
            return AnimFacts(anim, "roll", act_ms=800.0, flags={8: ((0.0, 367.0),)})
        return AnimFacts(anim, kind(anim))


class _View:
    """One side's picture of the other: position and animation arrive every `tick` frames and one
    network delay late, and the animation clock starts when the news of it arrives."""

    def __init__(self, one_way_ms: float, tick_frames: int, phase: int):
        self.one_way_ms, self.tick, self.phase = one_way_ms, max(1, tick_frames), phase
        self.queue: list = []
        self.seen: Char | None = None
        self.anim_started = 0.0

    def update(self, frame: int, now_ms: float, truth: Char) -> Char:
        if frame % self.tick == self.phase or self.seen is None:
            self.queue.append((now_ms + self.one_way_ms, replace(truth)))
        while self.queue and self.queue[0][0] <= now_ms:
            _t, c = self.queue.pop(0)
            if self.seen is None or c.anim != self.seen.anim or c.anim_ms < 1.0:
                self.anim_started = now_ms
            self.seen = c
        if self.seen is None:
            self.seen = replace(truth)
        return replace(self.seen, anim_ms=now_ms - self.anim_started, hp=truth.hp)   # health is its own, timely message


class ToyDuel:
    """Two fighters; step both at once. Use `Versus` for one bot's side against a fixed opponent."""
    n_actions = A.N

    def __init__(self, build_a: ToyBuild | None = None, build_b: ToyBuild | None = None, one_way_ms=(15.0, 120.0),
                 tick_frames: int = 5, seed: int = 0, reward: Reward | None = None):
        self.builds = (build_a or ToyBuild.murakumo(), build_b or ToyBuild.chaos_blade())
        self.delay_range = one_way_ms if isinstance(one_way_ms, tuple) else (one_way_ms, one_way_ms)
        self.tick_frames = tick_frames
        self.rng = random.Random(seed)
        self.frames = ToyFrames(self.builds)
        self.rewards = (reward or Reward(), reward or Reward())
        self.obs_size = obs.size(A.N)
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self):
        self.now, self.frame = 0.0, 0
        delay = self.rng.uniform(*self.delay_range)       # a different connection every round
        self.latency = Latency(one_way_ms=delay, local_ms=0.0, anim_tick_ms=self.tick_frames * STEP_MS)
        ang = self.rng.uniform(0, 2 * math.pi)
        self.f = [_Fighter(b, hp=b.hp, stamina=b.stamina) for b in self.builds]
        for i, f in enumerate(self.f):
            s = 1 if i == 0 else -1
            f.x, f.y = s * 3.0 * math.sin(ang), s * 3.0 * math.cos(ang)
            f.facing = ang + (math.pi if i == 0 else 0.0)
        self.views = [_View(delay, self.tick_frames, self.rng.randrange(self.tick_frames)) for _ in range(2)]
        self.trails = [Trail(), Trail()]
        self.pending = []                                 # (arrive ms, victim index, damage, stun level, backstab)
        self.last = [-1, -1]
        self.done = False
        return [self._observe(i) for i in range(2)]

    def _observe(self, i: int):
        me, foe = self.f[i], self.f[1 - i]
        seen = self.views[i].update(self.frame, self.now, foe.char())
        self.trails[i].add(self.now, me.x, me.y, me.facing)
        v = obs.build(me.char(), seen, self.latency, self.frames, seen_me=self.trails[i].as_seen(self.now, self.latency),
                      time_left=1.0 - self.now / ROUND_MS, last_action=self.last[i], n_actions=A.N)
        return v, A.mask(me.stamina)

    # ------------------------------------------------------------------ one frame
    def step(self, a0: int, a1: int):
        assert not self.done, "round over: reset()"
        before = [f.hp for f in self.f]
        seen = [self.views[i].seen or self.f[1 - i].char() for i in range(2)]
        for i, a in enumerate((a0, a1)):
            self._act(i, A.ACTIONS[a], seen[i])
            self.last[i] = a
        for i in range(2):
            self._advance(i, seen[i])
        for arrive, victim, dmg, stun, backstab in [p for p in self.pending if p[0] <= self.now]:
            self._land(victim, dmg, stun, backstab)
        self.pending = [p for p in self.pending if p[0] > self.now]
        self.now += STEP_MS
        self.frame += 1
        hp = [f.hp for f in self.f]
        timed_out = self.now >= ROUND_MS
        self.done = timed_out or min(hp) <= ROUND_OVER_HP
        out = []
        for i in range(2):
            j = 1 - i
            if self.done:
                r = self.rewards[i].end(hp[i], hp[j], timed_out)
                won = None if timed_out or max(hp) <= ROUND_OVER_HP else hp[j] <= ROUND_OVER_HP
            else:
                r = self.rewards[i].step(before[i], hp[i], before[j], hp[j], self.f[i].build.hp, self.f[j].build.hp)
                won = None
            o, m = self._observe(i)
            out.append((o, m, r, self.done, {"won": won, "timed_out": timed_out and self.done}))
        return out

    def _act(self, i: int, act: A.Action, seen_foe: Char) -> None:
        f, b = self.f[i], self.f[i].build
        if f.state in ("attack", "roll", "stun", "thrown", "throw"):
            return                                        # committed (no buffering in the toy)
        to_foe = math.atan2(seen_foe.x - f.x, seen_foe.y - f.y)
        f.state = "neutral"
        tap = act.tap
        if tap & A.CIRCLE and f.stamina > A.ROLL_STAMINA_MIN:
            f.state, f.t, f.end_ms = "roll", 0.0, b.roll_ms
            f.move_dir = to_foe + (math.radians(act.move) if act.move is not None else math.pi)
            self._spend(f, b.roll_stamina)
            return
        attack = b.r1 if tap & A.R1 else b.r2 if tap & A.R2 and b.r2 else None
        if attack and f.stamina > 0:
            foe = self.f[1 - i]
            behind = obs.off_back(f.x, f.y, replace(seen_foe)) <= BACKSTAB_ANGLE
            close = math.hypot(seen_foe.x - f.x, seen_foe.y - f.y) <= BACKSTAB_RANGE
            if tap & A.R1 and act.move is None and behind and close and not foe.invulnerable() \
                    and abs(wrap(f.facing - seen_foe.facing)) <= BACKSTAB_ANGLE:
                f.state, f.t, f.end_ms = "throw", 0.0, BACKSTAB_LOCK_MS
                self.pending.append((self.now + self.latency.one_way_ms, 1 - i, b.backstab_damage, 0, True))
                return
            f.state, f.t, f.attack, f.hit_done, f.end_ms = "attack", 0.0, attack, False, attack.act_ms
            self._spend(f, attack.stamina)
            return
        if act.hold & A.L1:
            f.state = "guard"
        if act.move is not None:
            speed = b.sprint if act.hold & A.CIRCLE and f.stamina > 0 else b.walk * (0.6 if f.state == "guard" else 1.0)
            h = to_foe + math.radians(act.move)
            f.x += math.sin(h) * speed * STEP_MS / 1000
            f.y += math.cos(h) * speed * STEP_MS / 1000
            if act.hold & A.CIRCLE:
                self._spend(f, 12.0 * STEP_MS / 1000)
                f.facing = h                              # sprinting: unlocked, face where you run
                return
        turn = wrap(to_foe - f.facing)
        f.facing += max(-b.turn * STEP_MS / 1000, min(b.turn * STEP_MS / 1000, turn))

    def _spend(self, f: _Fighter, amount: float) -> None:
        f.stamina = max(0.0, f.stamina - amount)
        f.regen_wait = 500.0

    def _advance(self, i: int, seen_foe: Char) -> None:
        f, b, foe = self.f[i], self.f[i].build, self.f[1 - i]
        f.t += STEP_MS
        f.regen_wait = max(0.0, f.regen_wait - STEP_MS)
        if f.regen_wait <= 0 and f.state not in ("attack", "roll"):
            f.stamina = min(b.stamina, f.stamina + b.stamina_regen * (0.3 if f.state == "guard" else 1.0) * STEP_MS / 1000)
        if f.state == "roll":
            v = b.roll_dist / (b.roll_ms / 1000)
            f.x += math.sin(f.move_dir) * v * STEP_MS / 1000
            f.y += math.cos(f.move_dir) * v * STEP_MS / 1000
            f.facing = f.move_dir
        if f.state == "attack" and not f.hit_done and f.attack.startup_ms <= f.t <= f.attack.active_end_ms:
            # decided on the attacker's machine: against where and how it SEES the other fighter
            d = math.hypot(seen_foe.x - f.x, seen_foe.y - f.y)
            aimed = abs(wrap(math.atan2(seen_foe.x - f.x, seen_foe.y - f.y) - f.facing)) <= math.radians(60)
            seen_rolling = seen_foe.anim == ANIM_ROLL and seen_foe.anim_ms <= foe.build.roll_iframes_ms
            if d <= f.attack.reach and aimed and not seen_rolling and seen_foe.anim not in (ANIM_THROWN, ANIM_THROW):
                f.hit_done = True
                self.pending.append((self.now + self.latency.one_way_ms, 1 - i, f.attack.damage, f.attack.stun_level, False))
        if f.state in ("attack", "roll", "stun", "thrown", "throw") and f.t >= f.end_ms:
            f.state, f.t = "neutral", 0.0
        r = math.hypot(f.x, f.y)
        if r > ARENA_RADIUS:
            f.x, f.y = f.x * ARENA_RADIUS / r, f.y * ARENA_RADIUS / r

    def _land(self, victim: int, damage: float, stun: int, backstab: bool) -> None:
        f = self.f[victim]
        if backstab:
            f.state, f.t, f.end_ms = "thrown", 0.0, BACKSTAB_LOCK_MS
        else:
            if f.state == "guard":
                damage *= 0.2
                self._spend(f, 40.0)
                stun = 0 if f.stamina > 0 else 2
            if stun:
                f.state, f.t, f.end_ms, f.stun_level = "stun", 0.0, STUN_MS[stun], stun
        f.hp = max(ROUND_OVER_HP, f.hp - damage)


class Versus:
    """One bot's side of a ToyDuel against a fixed opponent policy (see hollow/env.py)."""

    def __init__(self, duel: ToyDuel, opponent, side: int = 0):
        self.duel, self.opponent, self.side = duel, opponent, side
        self.obs_size, self.n_actions = duel.obs_size, duel.n_actions
        self._foe_obs = self._foe_mem = None

    def reset(self):
        both = self.duel.reset()
        self._foe_obs, self._foe_mem = both[1 - self.side], None
        return both[self.side]

    def step(self, action: int):
        foe_action, self._foe_mem = self.opponent(self._foe_obs[0], self._foe_obs[1], self._foe_mem)
        acts = (action, foe_action) if self.side == 0 else (foe_action, action)
        both = self.duel.step(*acts)
        self._foe_obs = both[1 - self.side][:2]
        return both[self.side]
