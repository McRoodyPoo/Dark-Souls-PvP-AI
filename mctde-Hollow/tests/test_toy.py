"""The test duel behaves like a duel: hits, i-frames, stuns, backstabs, rounds, latency."""
import math

from hollow import actions as A
from hollow import partners
from hollow.env import STEP_MS
from hollow.reward import Reward
from hollow.toy import ARENA_RADIUS, ROUND_MS, ToyBuild, ToyDuel, Versus

I = A.INDEX


def duel(**kw):
    kw.setdefault("one_way_ms", 0.0)
    kw.setdefault("tick_frames", 1)
    d = ToyDuel(ToyBuild.murakumo(), ToyBuild.chaos_blade(), **kw)
    return d


def place(d, dist=2.0):
    a, b = d.f
    a.x, a.y, a.facing = 0.0, 0.0, 0.0
    b.x, b.y, b.facing = 0.0, dist, math.pi
    see(d)


def see(d):
    """Each side's picture of the other, brought up to date (as if they had stood there a while)."""
    for i, v in enumerate(d.views):
        v.seen, v.queue, v.anim_started = d.f[1 - i].char(), [], d.now


def run(d, a0, a1, frames):
    out = None
    for _ in range(frames):
        if d.done:
            break
        out = d.step(I[a0], I[a1])
    return out


def test_a_swing_in_reach_lands_on_its_active_frames_and_stuns():
    d = duel(); place(d)
    d.step(I["r1"], I["stand"])
    run(d, "stand", "stand", 20)                         # 700 ms: Murakumo R1 hits at 733
    assert d.f[1].hp == d.f[1].build.hp
    run(d, "stand", "stand", 4)
    assert d.f[1].hp == d.f[1].build.hp - 550 and d.f[1].state == "stun"
    assert d.f[0].stamina < 160


def test_out_of_reach_misses_and_rolling_through_it_avoids_it():
    d = duel(); place(d, dist=5.0)
    d.step(I["r1"], I["stand"]); run(d, "stand", "stand", 30)
    assert d.f[1].hp == d.f[1].build.hp
    d = duel(); place(d)
    d.step(I["r1"], I["stand"]); run(d, "stand", "stand", 15)     # 533 ms in; the hit is 733-867
    d.step(I["stand"], I["roll_left"]); run(d, "stand", "stand", 12)
    assert d.f[1].hp == d.f[1].build.hp                   # i-frames (and distance) covered the active frames


def test_backstab_from_behind_locks_both_and_hurts():
    d = duel(); place(d)
    a, b = d.f
    a.x, a.y, a.facing = 0.0, 3.0, math.pi                # a stands behind b, facing its back
    see(d)
    d.step(I["r1"], I["stand"]); d.step(I["stand"], I["stand"])
    assert a.state == "throw" and b.state == "thrown" and b.hp == b.build.hp - a.build.backstab_damage


def test_round_ends_at_one_hp_with_win_and_loss_or_on_the_clock_as_a_loss_for_both():
    d = duel(reward=Reward(damage_weight_start=0.0)); place(d)
    d.f[1].hp = 100.0
    d.step(I["r1"], I["stand"])
    out = run(d, "stand", "stand", 40)
    assert d.done and d.f[1].hp == 1.0
    assert out[0][2] == 1.0 and out[0][4]["won"] is True and out[1][2] == -1.0 and out[1][4]["won"] is False
    d = duel(); place(d, dist=8.0)
    d.now = ROUND_MS - 2 * STEP_MS
    out = run(d, "stand", "stand", 5)
    assert d.done and out[0][2] == -1.0 and out[1][2] == -1.0 and out[0][4]["won"] is None and out[0][4]["timed_out"]


def test_fighters_stay_in_the_arena_and_stamina_gates_rolls():
    d = duel(); place(d)
    run(d, "sprint_away", "stand", 400)
    assert math.hypot(d.f[0].x, d.f[0].y) <= ARENA_RADIUS + 1e-6
    d = duel(); place(d, dist=9.0)
    d.f[0].stamina = 5.0
    _obs, mask = d._observe(0)
    assert not mask[I["roll_left"]] and mask[I["move_left"]]


def test_with_latency_the_other_fighter_is_seen_late_and_hits_arrive_ahead_of_the_animation():
    d = ToyDuel(one_way_ms=100.0, tick_frames=5, seed=3); place(d)
    d.views[1].phase = 4                                  # b learns of a's swing at the end of a packet interval
    d.step(I["r1"], I["stand"])
    seen_at_hit = None
    for _ in range(40):
        d.step(I["stand"], I["stand"])
        if d.f[1].hp < d.f[1].build.hp and seen_at_hit is None:
            seen_at_hit = d.now - d.views[1].anim_started if d.views[1].seen.anim == 514000 else -1.0
    # on b's screen the swing had not reached its first active frame (733 ms) when the hit landed
    assert seen_at_hit is not None and seen_at_hit < 733


def test_versus_gives_one_side_and_partners_play():
    env = Versus(ToyDuel(seed=1), partners.r1_spammer())
    o, m = env.reset()
    assert len(o) == env.obs_size and len(m) == env.n_actions == A.N
    total, done, steps = 0.0, False, 0
    while not done and steps < 4000:
        o, m, r, done, info = env.step(I["stand"])
        total += r; steps += 1
    assert done and info["won"] is False and total < 0     # standing still loses to an R1 spammer
    slow = partners.reaction_delayed(partners.random_policy(1), 200.0)
    a, mem = slow(o, m, None); a2, mem = slow(o, m, mem)
    assert 0 <= a < A.N and mem[2] == 2 * STEP_MS


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
