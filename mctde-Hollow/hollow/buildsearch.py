"""The outer loop: which builds to keep, judged by results.

Learning to fight and choosing gear at the same time makes both unstable (a build is only as good as
the bot's skill with it), so there are two loops (docs/DESIGN.md). Inside, a bot fights with a fixed
build long enough to learn it. Outside, between training blocks, this module changes builds and
keeps or drops them on round results. It is given facts, not answers: only legal builds at the
level, candidates from the data, and random changes so it can still find what nobody listed.

Equipment changes happen between rounds. Changing gear mid-fight through the menu (and the move
swap that comes with it) is left out until the bots fight competently.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

from .data import builds as B
from .data import weapons
from .evaluate import wilson


def seeds(level: int = 125) -> list:
    """The two builds the project starts from (user 2026-11-30): "one bot with a mid-roll Murakumo
    build, and then another bot with a flip-roll Chaos Blade build". Weapon, rings and the stat
    spread come from the files; ARMOUR IS LEFT EMPTY for the user to fill in (it decides poise and
    which roll the load gives)."""
    def spend(b):
        from .data import defense
        return B.spend_for_damage(b, lambda x: defense.average_hit(weapons.attack_parts(x.weapon, x.attack_stats, x.two_hand)))
    kumo = spend(B.Build(level=level, weapon=weapons.find("Murakumo")[0][0], two_hand=True, name="mid-roll Murakumo"))
    chaos = spend(B.Build(level=level, weapon=next(w for w, n in weapons.find("Chaos Blade") if n == "Chaos Blade"), two_hand=True,
                          rings=(B.ring_id("Dark Wood Grain Ring"),), name="flip-roll Chaos Blade"))
    return [kumo, chaos]


def mutate(b, rng: random.Random, tries: int = 50):
    """A legal neighbour of a build: another weapon or infusion, a few stat points moved, the grip
    flipped, a ring or armour piece changed. Returns the build unchanged if nothing legal turns up."""
    catalog = weapons.melee_ids()
    for _ in range(tries):
        kind = rng.choice(("weapon", "infusion", "stats", "grip", "ring", "armor"))
        c = b
        if kind == "weapon":
            c = replace(b, weapon=rng.choice(catalog))
        elif kind == "infusion":
            family = [w for w in catalog if w // 1000 == b.weapon // 1000]
            c = replace(b, weapon=rng.choice(family)) if family else b
        elif kind == "stats":
            a, z = rng.sample(("VIT", "END", "STR", "DEX", "INT", "FTH"), 2)
            n = rng.randint(1, 5)
            if b.stat(a) - n >= B.BASE_STAT and b.stat(z) + n <= 99:
                c = b.with_stat(a, b.stat(a) - n).with_stat(z, b.stat(z) + n)
        elif kind == "grip":
            c = replace(b, two_hand=not b.two_hand)
        elif kind == "ring":
            rings = list(B._rings())
            c = replace(b, rings=tuple(rng.sample(rings, 2)))
        else:
            piece = rng.choice(list(B._armor()))
            slot = next((s for s in B.SLOTS if B._armor()[piece][s]), None)
            if slot:
                c = replace(b, armor=tuple(a for a in b.armor if not B._armor()[a][slot]) + (piece,))
        if c != b and not B.problems(c) and B.sheet(c)["roll"] != "over":
            return replace(c, name="")
    return b


@dataclass
class Population:
    """Builds with their round results. `next_generation` keeps the ones whose win rate is credibly
    best (by the low end of the interval, so a lucky few rounds don't win) and fills up with changed
    copies of them."""
    builds: list
    seed: int = 0
    record: dict = field(default_factory=dict)             # build -> [wins, rounds]

    def __post_init__(self):
        self.rng = random.Random(self.seed)

    def result(self, build, won: bool | None) -> None:
        w = self.record.setdefault(build, [0, 0])
        w[1] += 1
        w[0] += 1 if won else 0

    def ranked(self) -> list:
        return sorted(self.builds, key=lambda b: -wilson(*self.record.get(b, [0, 0]))[0])

    def next_generation(self, keep: int = 2, mutate_fn=mutate) -> list:
        size = len(self.builds)
        best = self.ranked()[:keep]
        new = list(best)
        while len(new) < size:
            child = mutate_fn(self.rng.choice(best), self.rng)
            new.append(child)
        self.builds = new
        return new
