"""Outcome learner: which response works against which situation, per opponent (user 2026-11-26).

  "he's just falling for the same old tricks over and over and over again with zero improvement"
  "he needs to be able to tune himself at a certain point with a lot of things"

Before this, every response was a hand-written rule, so the same attack beat the same response all
night (vs the user's curved sword, 68 min: its R1 hit him while he pivoted 15x then 18x, while he
rolled 0x then 17x). Now, at a decision point (first: an incoming hit), the bot picks one of the
responses the hard rules allow, and scores it by what happens over the next WINDOW_MS:

  reward = (damage dealt - damage taken) / 1000, plus BS_BONUS for a backstab we land and minus
  BS_BONUS for one they land on us, clipped to +-REWARD_CLIP.

Backstabs (user 2026-11-26: "He should be getting more points for backstabs than losing for getting
hit without getting stunned"): the window stays open until our backstab animation is over (+BS_TAIL_MS),
so its damage counts - before, it usually landed after the 2.5 s and the log said "dealt 0". And a hit
we poise through (no stun / knockdown within STUN_LOOK_MS of the HP drop) costs only TANK_WEIGHT of
its damage; a hit that stuns us costs all of it.

Scores are kept per situation at several levels, most specific first - e.g. for an incoming hit:
this opponent + their attack + distance band, this opponent + their attack, anyone + that attack +
band, anyone - and each level is shrunk toward the next (SHRINK examples' worth), down to the
response's prior. The priors reproduce the old hand-written order (outspace > strafe backstab >
roll > ...), so with nothing learned he plays as before; three bad results for a response against
an opponent's attack are enough to make him try another one, in the same fight.

Exploration: with probability `explore` a random allowed response instead of the best one.
Storage: the bot's hit memory (models/hit_damage.json, saved as it plays), keys "oc:<n|m>:<ctx>|<resp>";
a separate seed file from the recordings (models/outcome_seed.json, tools/seed_outcomes.py) is the
starting point under the live values.
"""
from __future__ import annotations

import json
from pathlib import Path

WINDOW_MS = 2500
BS_BONUS = 1.0
BS_TAIL_MS = 300             # after our backstab animation ends, keep counting this long (its damage)
BS_MAX_EXTRA_MS = 4000       # but never hold a choice open more than this past WINDOW_MS
TANK_WEIGHT = 0.5            # share of the damage a hit we poise through costs
STUN_LOOK_MS = 300           # a stun / knockdown starting this soon after the HP drop: the hit stunned us
REWARD_CLIP = 2.5
# The reward is backstabs (user 2026-11-26: "Change the learner's reward to backstabs landed and eaten";
# "the backstab is the most important thing in this game. Everything bot king does must serve his hunger
# for backstabs"): +BS_BONUS for one he lands, -BS_BONUS for one he eats. Damage dealt and taken no longer
# counts (DAMAGE_WEIGHT 0; it's still added up for the log line): scored on damage, every response came
# out negative against a strong player and he drifted to the least-bad passive one - he rolled 103 of the
# user's 130 swings. Scores from before this were wiped once (brain.py, "oc:reset:bsreward").
# 2026-11-27, the reward is HP again, with the backstab bonus kept (user: "Look at ALL the data ...
# What do we really need to do to get this thing better than a player?" -> "Yes, build it"). 940 fights,
# 21 h of recordings: his backstab rate is ~1 a minute against everyone, on every build; what loses
# rounds is damage taken (vs the user ~3,900 HP a minute against ~1,250 dealt), and a reward of
# backstabs alone can't see that - it kept picking whatever lands one backstab a minute at any cost in
# HP. So: (dealt - taken) / 1000 * DAMAGE_WEIGHT, +-BS_BONUS for backstabs on top. A landed backstab is
# ~1,280 HP: +2.3 with the bonus; a 301 HP hit: -0.3. The drift to passive play that the backstab-only
# reward was brought in against is what the A/B tests (abtest.py) are for: judged by round results.
# Scores from the backstab-only reward are wiped once (brain.py, "oc:reset:hpreward1").
DAMAGE_WEIGHT = 1.0
# Losing the round (user 2026-11-26: "The penalty he gets for dying? Yeah, he should get the same penalty
# for hitting 1HP"): dropping to 1 HP ends the round for most players (fightlog.ROUND_OVER_HP), so it
# costs the same as dying - ROUND_LOST on top of the clipped reward, either way. Dying from 1 HP (Dragon
# Blood / 1 HP mode) counts too; sitting at 1 HP doesn't count again.
ROUND_LOST = 2.0
SHRINK = 2.0                 # how many examples the next level up is worth
SEED_PATH = Path(__file__).resolve().parent.parent / "models" / "outcome_seed.json"


class OutcomeLearner:
    def __init__(self, hits, rng, seed_path: Path | None = SEED_PATH):
        self.hits = hits                       # HitMemory (.table, .record_value, maybe_save)
        self.rng = rng
        self.seed: dict[str, float] = {}
        if seed_path is not None:
            try:
                self.seed = json.loads(Path(seed_path).read_text())
            except (OSError, ValueError):
                self.seed = {}
        self.pending: list[dict] = []
        self.log: list[str] = []

    # ------------------------------------------------------------------ stats
    def _get(self, kind: str, ctx: str, resp: str) -> float:
        key = f"oc:{kind}:{ctx}|{resp}"
        if key in self.hits.table:
            return self.hits.table[key]
        return self.seed.get(key, 0.0)

    def estimate(self, ctxs: list[str], resp: str, prior: float) -> tuple[float, float]:
        """(estimated reward, examples behind it at the most specific level that has any)."""
        est, n_top = prior, 0.0
        for ctx in reversed(ctxs):             # general -> specific, each shrunk toward the last
            n = self._get("n", ctx, resp)
            if n > 0:
                m = self._get("m", ctx, resp)
                est = (n * m + SHRINK * est) / (n + SHRINK)
                n_top = n
        return est, n_top

    def choose(self, ctxs: list[str], allowed: dict[str, float], explore: float, rng=None) -> tuple[str, str]:
        """allowed: {response: prior}. Returns (response, why). rng: a separate random stream (so a new
        decision point doesn't shift the brain's other random choices)."""
        rng = rng or self.rng
        ests = {r: self.estimate(ctxs, r, pr) for r, pr in allowed.items()}
        best = max(ests, key=lambda r: ests[r][0])
        if explore > 0 and len(allowed) > 1 and rng.random() < explore:
            pick = rng.choice(sorted(r for r in allowed if r != best))
            return pick, f"trying {pick} (best so far: {best} {ests[best][0]:+.2f})"
        e, n = ests[best]
        others = ", ".join(f"{r} {v[0]:+.2f}" for r, v in sorted(ests.items(), key=lambda kv: -kv[1][0]) if r != best)
        return best, f"{best} {e:+.2f} over {n:.0f} ({others})"

    # ---------------------------------------------------------------- scoring
    def begin(self, now: float, ctxs: list[str], resp: str, my_hp: int, their_hp: int, label: str) -> None:
        self.pending.append({"t": now, "ctxs": ctxs, "resp": resp, "hp0": (my_hp, their_hp),
                             "lost": 0.0, "dealt": 0.0, "last": (my_hp, their_hp),
                             "bs_us": False, "bs_them": False, "label": label,
                             "bs_end": None, "tank": []})

    def bonus(self, amount: float) -> int:
        """Add to the reward of every choice still being scored (e.g. a second backstab in a round)."""
        for d in self.pending:
            d["bonus"] = d.get("bonus", 0.0) + amount
        return len(self.pending)

    def update(self, now: float, my_hp: int, their_hp: int, we_backstab: bool, they_backstab: bool,
               stunned: bool = True) -> None:
        """Every tick: add up what happened since each pending choice; score the ones past WINDOW_MS.
        stunned: we're stunned / knocked down / in their backstab right now (default: count hits in full)."""
        done = []
        for d in self.pending:
            lm, lt = d["last"]
            if (lm > 1 >= my_hp) or (lm > 0 >= my_hp):
                d["round_lost"] = True                         # dropped to 1 HP, or died
            if 0 < lm - my_hp < 1500:
                d["tank"].append((now, lm - my_hp))          # stunned or tanked? decided over STUN_LOOK_MS
            if 0 < lt - their_hp < 1500:
                d["dealt"] += lt - their_hp
            d["last"] = (my_hp, their_hp)
            keep = []
            for t, dmg in d["tank"]:
                if stunned:
                    d["lost"] += dmg
                elif now - t >= STUN_LOOK_MS:
                    d["lost"] += TANK_WEIGHT * dmg
                    d["tanked"] = d.get("tanked", 0.0) + dmg
                else:
                    keep.append((t, dmg))
            d["tank"] = keep
            if we_backstab:
                d["bs_us"] = True
                d["bs_end"] = None
            elif d["bs_us"] and d["bs_end"] is None:
                d["bs_end"] = now                              # our backstab animation just ended
            d["bs_them"] |= they_backstab
            end = d["t"] + WINDOW_MS
            if d["bs_us"]:                                     # wait for our backstab's damage
                end = max(end, (d["bs_end"] if d["bs_end"] is not None else now + 1) + BS_TAIL_MS)
                end = min(end, d["t"] + WINDOW_MS + BS_MAX_EXTRA_MS)
            if now >= end:
                done.append(d)
        for d in done:
            self.pending.remove(d)
            for t, dmg in d["tank"]:                           # (undecided at the end: tanked)
                d["lost"] += TANK_WEIGHT * dmg
                d["tanked"] = d.get("tanked", 0.0) + dmg
            r = (DAMAGE_WEIGHT * (d["dealt"] - d["lost"]) / 1000.0
                 + BS_BONUS * d["bs_us"] - BS_BONUS * d["bs_them"])
            r = max(-REWARD_CLIP, min(REWARD_CLIP, r)) + d.get("bonus", 0.0)   # (the bonus on top of the clip)
            r -= ROUND_LOST * d.get("round_lost", False)                     # (so is losing the round)
            for ctx in d["ctxs"]:
                self.record(ctx, d["resp"], r)
            tanked = d.get("tanked", 0.0)
            self.log.append(f"learned: {d['label']} -> {d['resp']} scored {r:+.2f} "
                            f"(took {d['lost']:.0f}{f' incl. {tanked:.0f} tanked x{TANK_WEIGHT}' if tanked else ''}, "
                            f"dealt {d['dealt']:.0f}"
                            f"{', our backstab' if d['bs_us'] else ''}{', their backstab' if d['bs_them'] else ''}"
                            f"{', round lost' if d.get('round_lost') else ''})")

    def record(self, ctx: str, resp: str, r: float) -> None:
        nk, mk = f"oc:n:{ctx}|{resp}", f"oc:m:{ctx}|{resp}"
        n, m = self._get("n", ctx, resp), self._get("m", ctx, resp)
        n2 = min(n + 1.0, 30.0)                # (a running mean that keeps adapting: at most 30 examples)
        self.hits.table[nk] = round(n2, 3)
        self.hits.table[mk] = round(m + (r - m) / n2, 4)
        self.hits._dirty_since = self.hits._dirty_since or __import__("time").monotonic()
