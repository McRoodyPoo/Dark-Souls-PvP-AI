"""Run the whole learning stack on the test duel: two bots, two builds, a league, round results.

  python scripts/train_toy.py --rounds 400

This checks that the pieces work together and gives a place to compare learning methods without the
game. The test duel is NOT Dark Souls (hollow/toy.py): nothing learned here carries over.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hollow import partners                                  # noqa: E402
from hollow.evaluate import wilson                           # noqa: E402
from hollow.league import League                             # noqa: E402
from hollow.learn.dqn import Config, Learner                 # noqa: E402
from hollow.learn.loop import Repeat, play_round             # noqa: E402
from hollow.learn.replay import Replay                       # noqa: E402
from hollow.reward import Reward                             # noqa: E402
from hollow.toy import ToyBuild, ToyDuel, Versus             # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=400, help="rounds per bot")
    ap.add_argument("--updates", type=int, default=30, help="learning steps after each round")
    ap.add_argument("--save-every", type=int, default=100, help="rounds between saved versions")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="hollow-toy-"))
    names = ("murakumo", "chaos_blade")
    builds = {"murakumo": ToyBuild.murakumo(), "chaos_blade": ToyBuild.chaos_blade()}
    league = League(out, seed=args.seed)
    league.add_partner("r1_spammer", partners.r1_spammer())
    league.add_partner("random", partners.random_policy(args.seed))
    duel = {n: ToyDuel(builds[n], builds[names[1 - i]], seed=args.seed + i, reward=Reward(fade_rounds=args.rounds))
            for i, n in enumerate(names)}
    learners = {n: Learner(duel[n].obs_size, duel[n].n_actions, Config(seed=args.seed + i)) for i, n in enumerate(names)}
    stores = {n: Replay(seed=args.seed + i) for i, n in enumerate(names)}
    for n in names:
        league.set_current(n, learners[n].policy(epsilon=0.05, frozen=False))
    t0 = time.time()
    for k in range(1, args.rounds + 1):
        eps = max(0.05, 1.0 - k / (0.5 * args.rounds))
        for n in names:
            foe = league.opponent_for(n)
            policy = foe.policy if foe.kind != "partner" else partners.reaction_delayed(foe.policy)
            env = Repeat(Versus(duel[n], policy), frames=3)
            ep, info = play_round(env, learners[n].policy(epsilon=eps, frozen=False))
            stores[n].add(ep)
            league.record(n, foe, info.get("won"), round=k)
            for _ in range(args.updates):
                learners[n].learn(stores[n])
            if k % args.save_every == 0:
                league.save_version(n, learners[n])
        if k % 50 == 0:
            line = []
            for n in names:
                recent = [r for r in league.results.rows if r["who"] == n][-50:]
                w = sum(1 for r in recent if r["won"])
                lo, hi = wilson(w, len(recent))
                line.append(f"{n} won {w}/{len(recent)} ({lo:.0%}-{hi:.0%})")
            print(f"round {k:5d}  eps {eps:.2f}  {'  '.join(line)}  [{time.time() - t0:.0f} s]", flush=True)
    print("\nby opponent (all rounds):")
    for n in names:
        for opp, (w, r, lo, hi) in sorted(league.results.table(by="opponent", who=n).items()):
            print(f"  {n:12s} vs {opp:16s} {w:4d}/{r:<4d} {lo:.0%}-{hi:.0%}")
    print("results and saved versions in", out)


if __name__ == "__main__":
    main()
