"""ab_test.txt: one arm per round, balanced per opponent, logged; rules.txt edits don't undo the arm."""
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ptde_ai import brain as B                         # noqa: E402
from ptde_ai.abtest import ABTest, parse               # noqa: E402
from ptde_ai.brain import Config                       # noqa: E402
from ptde_ai.rulefile import RuleFile, render          # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import ab_report                                       # noqa: E402


def write(path, text):
    path.write_text(text)
    t = time.time() + write.n
    write.n += 1
    os.utime(path, (t, t))


write.n = 1
EXP = "name = hold\n[A]\nBAIT_HOLD_BLOCK = True\nbait = True\n[B]\nBAIT_HOLD_BLOCK = False\nBAIT_OVEREXT_M = 2.0\n"


def test_arms_alternate_per_opponent_are_logged_and_restore():
    old_hold, old_ext = B.BAIT_HOLD_BLOCK, B.BAIT_OVEREXT_M
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        cfg = Config()
        write(d / "rules.txt", render())                            # (as shipped: there before any arm)
        rf = RuleFile(cfg, path=d / "rules.txt")
        rf.poll()
        ab = ABTest(rf, path=d / "ab_test.txt", log_path=d / "ab.jsonl")
        assert ab.poll() == [] and ab.next_round("X") is None       # no file: no experiment
        write(d / "ab_test.txt", EXP)
        msgs = ab.poll()
        assert any("A/B test 'hold'" in m for m in msgs), msgs
        seen = []
        for i in range(6):
            line = ab.next_round("Poker")
            seen.append(ab.arm)
            if ab.arm == "A":
                assert B.BAIT_HOLD_BLOCK is True and B.BAIT_OVEREXT_M == old_ext and cfg.bait is True, line
            else:
                assert B.BAIT_HOLD_BLOCK is False and B.BAIT_OVEREXT_M == 2.0, line
            assert "arm " + ab.arm in ab.record("lost" if i % 3 else "won", "Poker", 500, 1200, 30.0)
        assert seen == ["A", "B", "A", "B", "A", "B"], seen
        ab.next_round("Newcomer")                                    # a new opponent starts balanced too
        assert ab.arm == "A"
        rows = [json.loads(l) for l in (d / "ab.jsonl").read_text().splitlines()]
        assert len(rows) == 6 and rows[1]["arm"] == "B" and rows[1]["knobs"] == {"BAIT_HOLD_BLOCK": False, "BAIT_OVEREXT_M": 2.0}
        assert rows[0]["opponent"] == "Poker" and rows[0]["result"] == "won" and rows[0]["exp"] == "hold"
        # a restart picks the counts back up from the log
        ab2 = ABTest(RuleFile(Config(), path=d / "rules.txt"), path=d / "ab_test.txt", log_path=d / "ab.jsonl")
        ab2.poll()
        assert ab2.counts == {("Poker", "A"): 3, ("Poker", "B"): 3}, ab2.counts
        # rules.txt re-read mid-round: its values go in, the arm's knobs stay on top
        ab.next_round("Poker")                                       # (3-3: not the arm that's on, so B)
        assert ab.arm == "B"
        write(d / "rules.txt", render().replace(f"BAIT_OVEREXT_M = {old_ext}", "BAIT_OVEREXT_M = 1.6"))
        m0 = rf.mtime
        rf.poll()
        assert rf.mtime != m0 and B.BAIT_OVEREXT_M == 1.6
        ab.reapply()
        assert B.BAIT_OVEREXT_M == 2.0 and B.BAIT_HOLD_BLOCK is False
        ab._set_arm("A")
        assert B.BAIT_OVEREXT_M == 1.6                               # (A doesn't set it: the rules.txt value)
        # the experiment's removed: everything back to rules.txt
        (d / "ab_test.txt").unlink()
        ab.poll()
        assert ab.name is None and B.BAIT_OVEREXT_M == 1.6 and B.BAIT_HOLD_BLOCK is old_hold
        (d / "rules.txt").unlink()
        rf.poll()
    assert B.BAIT_OVEREXT_M == old_ext and B.BAIT_HOLD_BLOCK is old_hold


def test_bad_lines_are_reported_not_used():
    name, arms, errs = parse("name = x\nFOO = 1\n[A]\nwhat\nBAIT_OVEREXT_M = 1.0\n[B]\n")
    assert name == "x" and arms == {"A": {"BAIT_OVEREXT_M": "1.0"}, "B": {}} and len(errs) == 2, (arms, errs)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rf = RuleFile(Config(), path=d / "rules.txt")
        rf.poll()
        ab = ABTest(rf, path=d / "ab_test.txt", log_path=None)
        write(d / "ab_test.txt", "name = x\n[A]\nNO_SUCH_KNOB = 1\nBAIT_OVEREXT_M = 'far'\n[B]\n")
        msgs = ab.poll()
        assert any("no knob called NO_SUCH_KNOB" in m for m in msgs) and any("not used" in m for m in msgs), msgs
        assert ab.name is None, msgs                                 # nothing left to test


def test_report_needs_rounds_then_calls_it_on_the_hp_margin():
    def rows(arm, n, bot_hp, their_hp, won=0):
        return [{"exp": "e", "arm": arm, "knobs": {}, "opponent": "P", "result": "won" if i < won else "lost",
                 "bot_hp": bot_hp + (i % 5) * 40, "their_hp": their_hp, "secs": 30.0} for i in range(n)]
    out = []
    r = ab_report.report(rows("A", 10, 1, 1500) + rows("B", 10, 1, 600), out.append)
    assert r["best"] is None and "not enough rounds" in r["verdict"], r["verdict"]
    r = ab_report.report(rows("A", 40, 1, 1500) + rows("B", 40, 1, 600, won=4), out.append)
    assert r["best"] == "B" and "better" in r["verdict"], r["verdict"]
    r = ab_report.report(rows("A", 40, 1, 1000) + rows("B", 40, 1, 1000), out.append)
    assert r["best"] is None and "no real difference" in r["verdict"], r["verdict"]


if __name__ == "__main__":
    ok = 0
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        try:
            t()
            print("ok   ", t.__name__)
            ok += 1
        except Exception as e:                                      # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAIL ", t.__name__, e)
    print(f"{ok}/{len(tests)} passed")
