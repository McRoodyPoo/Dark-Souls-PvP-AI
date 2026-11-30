"""Win-rate intervals, round-by-round comparison, and league matchmaking."""
import tempfile
from collections import Counter
from pathlib import Path

from hollow import partners
from hollow.evaluate import Results, better, rounds_needed, wilson
from hollow.league import League
from hollow.learn.dqn import Config, Learner


def test_intervals_and_how_many_rounds_it_takes():
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert wilson(0, 0) == (0.0, 1.0) and wilson(10, 10)[1] == 1.0 and wilson(0, 10)[0] == 0.0
    assert rounds_needed(0.10) == 97 and rounds_needed(0.05) == 385       # "about 100" and "about 400"
    assert better(36, 416, 380, 416) == "b" and better(52, 100, 48, 100) is None and better(90, 100, 50, 100) == "a"


def test_results_are_kept_and_tallied_by_any_tag():
    with tempfile.TemporaryDirectory() as d:
        r = Results(Path(d) / "sub" / "results.jsonl")
        for i in range(10):
            r.add("murakumo", "chaos_blade", i % 2 == 0, build="mid-roll", ping=40)
        r.add("murakumo", "human", None, build="mid-roll", ping=120)           # a timeout: a round not won
        again = Results(r.path)
        t = again.table(by="opponent", who="murakumo")
        assert t["chaos_blade"][:2] == (5, 10) and t["human"][:2] == (0, 1)
        assert again.table(by="ping")[40][1] == 10


def test_matchmaking_mixes_rival_past_versions_and_partners():
    with tempfile.TemporaryDirectory() as d:
        lg = League(Path(d), seed=1)
        a, b = Learner(4, 3, Config(hidden=8)), Learner(4, 3, Config(hidden=8))
        try:
            lg.opponent_for("a"); assert False
        except LookupError:
            pass
        lg.set_current("a", a.policy(frozen=False)); lg.set_current("b", b.policy(frozen=False))
        assert all(lg.opponent_for("a").name == "b" for _ in range(20))        # only the rival exists so far
        lg.save_version("a", a); lg.save_version("b", b); lg.save_version("b", b)
        lg.add_partner("r1_spammer", partners.r1_spammer())
        assert lg.version("b") == 2 and (Path(d) / "b-v0002.pt").exists()
        kinds = Counter(lg.opponent_for("a").kind for _ in range(2000))
        assert 900 < kinds["current"] < 1100 and 500 < kinds["past"] < 700 and 300 < kinds["partner"] < 500
        assert "a" in {lg.opponent_for("a").name for _ in range(300)}           # it also meets its own past self
        opp = [m for m in lg.members if m.kind == "past" and m.name == "b"][-1]
        lg.record("a", opp, True, ping=20)
        assert lg.results.rows[-1]["opponent"] == "b@2" and lg.results.rows[-1]["opponent_kind"] == "past"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
