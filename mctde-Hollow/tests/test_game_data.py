"""The game-data layer against the real mctde files. Skipped when PTDE_DATA doesn't point at them
(no game files are kept in the repository)."""
import math

from hollow.data import defense, paths

HAVE = paths.have_game_files()


def needs_files(fn):
    def run():
        if not HAVE:
            print("   skipped (no game files; set PTDE_DATA):", fn.__name__)
            return
        fn()
    run.__name__ = fn.__name__
    return run


def test_split_damage_loses_to_two_defenses():
    """User 2026-11-30: split damage is two numbers, each against its own defense."""
    assert defense.hit_damage((600, 0, 0, 0), (250, 250, 250, 250)) > defense.hit_damage((300, 300, 0, 0), (250, 250, 250, 250))
    a = defense.after_defense(300, 300)                     # the two branches meet
    b = defense.after_defense(300.0001, 300)
    assert abs(a - b) < 6 and defense.after_defense(0, 100) == 0 and defense.after_defense(100, 0) == 100
    assert defense.after_defense(400, 200) > defense.after_defense(300, 200) > defense.after_defense(100, 200) > 0


@needs_files
def test_state_machine_and_frame_data_load():
    from hollow.data import esd, tae
    g = esd.groups()
    assert len(g[0]["states"]) == 225 and len(g[1]["states"]) == 282
    assert esd.animation(g[1]["states"][46]) == "3000" and esd.animation(g[1]["states"][52]) == "3100"
    assert [(round(e["start"] * 1000), round(e["end"] * 1000)) for e in tae.events(2004) if e["type"] == 0 and e["jt"] == 32][0] == (33, 67)
    assert tae.all_refs()[793301] == 793300                 # a79_3301 borrows a79_3300's events


@needs_files
def test_weapon_move_sheets_match_what_was_measured():
    from hollow.data import weapons
    kumo = weapons.find("Murakumo")[0][0]
    m = weapons.move(kumo, "2h", "r1")
    assert m.anim == 514000 and m.hits == ((733, 867),) and m.recover_ms == 933 and m.stun_level == 2 and not m.has_whiff
    mlgs = next(w for w, n in weapons.find("Moonlight Greatsword"))
    assert weapons.move(mlgs, "1h", "r2").hits[0] == (1133, 1267)      # King's recordings: blade at 1.17-1.27 s
    halberd = weapons.find("Halberd")[0][0]
    h = weapons.move(halberd, "2h", "r1")
    assert h.has_whiff and h.miss_recover_ms - h.recover_ms == 333        # "Halberds all have a whiff animation"
    assert all(weapons.is_real(w) for w in weapons.melee_ids())
    assert weapons.name(851100) is not None and not weapons.is_real(851100)   # the row once listed as "Crystal Grant"
    assert weapons.max_level(kumo) == 15 and weapons.requirements(kumo, True)[0] == 19


@needs_files
def test_builds_are_checked_against_the_level_and_get_their_roll_and_poise():
    from hollow.data import builds as B, weapons
    grant = next(w for w, n in weapons.find("Grant") if n == "Grant")
    assert any("requirement" in p for p in B.problems(B.Build(weapon=grant, two_hand=False)))
    assert any("stat points" in p for p in B.problems(B.Build(level=20, stats=(40, 11, 40, 11, 11, 11, 11, 11))))
    havel = B.Build(stats=(40, 11, 40, 28, 11, 11, 11, 11), weapon=weapons.find("Great Club")[0][0],
                    armor=tuple(B.armor_id(n) for n in ("Mask of the Mother", "Havel's Armor", "Havel's Gauntlets", "Havel's Leggings")),
                    rings=(B.ring_id("Havel's Ring"), B.ring_id("Ring of Favor and Protection")))
    s = B.sheet(havel)
    assert not B.problems(havel) and s["roll"] == "mid" and s["poise"] > 76 and s["attack"][1:] == (0, 0, 0)
    flip = B.Build(weapon=next(w for w, n in weapons.find("Chaos Blade") if n == "Chaos Blade"), rings=(B.ring_id("Dark Wood Grain Ring"),))
    assert B.sheet(flip)["roll"] == "flip"


@needs_files
def test_reach_tiers_and_techs():
    from hollow.data import reach, techs, tiers, weapons
    assert reach.reach("Crystal Murakumo", "2h r1") == 3.5 and reach.reach("Chaos Blade", "1h rolling") == 2.95
    assert reach.reach("Whip", "1h running") is None
    esc = {r["anim"]: r for r in techs.swap_escapes()}
    assert esc[2004]["window_ms"] == (33, 67) and esc[2004]["gain_ms"] == 1000 and esc[2010]["window_ms"] == (367, 400)
    assert esc[2014]["gain_ms"] > 1900 and 2015 not in esc and esc[2050]["gain_ms"] == 167
    chaos = next(w for w, n in weapons.find("Chaos Blade") if n == "Chaos Blade")
    swap = {r["move"]: r for r in techs.move_swap(chaos, weapons.find("Murakumo")[0][0])}
    assert swap["1h rolling"]["swap_before_ms"] == 233 and swap["1h rolling"]["stun_level"] == (1, 2)
    ranked = tiers.neutral(125)
    families = [r["family"] for r in ranked]             # (names can repeat: the unique "Crystal Greatsword" and a crystal Greatsword)
    assert len(families) == len(set(families)) and ranked[0]["tier"] == "S" and ranked[-1]["tier"] == "D"
    grant = next(r for r in ranked if r["name"] == "Grant")
    assert grant["tier"] in "CD" and grant["grip"] == "2h"                # only fits two-handed at 125
    assert any("Great Club" in r["name"] for r in tiers.backstab(125, top=3))


@needs_files
def test_frames_service_and_build_seeds():
    from hollow.buildsearch import mutate, seeds
    from hollow.data import builds as B
    from hollow.frames import Frames
    import random
    f = Frames().facts(2004)
    assert f.kind == "reaction" and f.swap_open(50) and not f.swap_open(500) and f.act_ms == 1033
    assert Frames().facts(700).flag(8, 100) and Frames().facts(514000).next_hit_ms(500) == 233
    kumo, chaos = seeds(125)
    assert not B.problems(kumo) and not B.problems(chaos) and B.sheet(chaos)["roll"] == "flip"
    rng = random.Random(0)
    for _ in range(10):
        child = mutate(kumo, rng)
        assert not B.problems(child) and B.sheet(child)["roll"] != "over"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
