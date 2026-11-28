"""rules.txt: edits apply to the running modules and brain.cfg, and removed lines revert."""
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ptde_ai import brain as B, walls as W            # noqa: E402
from ptde_ai.brain import Config                      # noqa: E402
from ptde_ai.rulefile import RULES_PATH, RuleFile, parse, render   # noqa: E402


def write(path, text):
    path.write_text(text)
    t = time.time() + write.n
    write.n += 1
    import os
    os.utime(path, (t, t))


write.n = 1


def test_the_shipped_file_matches_the_code():
    """rules.txt as shipped changes nothing (every value equals the code's)."""
    vals, errs = parse(RULES_PATH.read_text())
    assert not errs, errs
    rf = RuleFile(Config(), path=RULES_PATH)
    msgs = rf.poll()
    assert not [m for m in msgs if "overrides" in m or "not used" in m or "no " in m], msgs
    assert len(vals) > 300


def test_edits_apply_and_revert():
    cfg = Config()
    old_race, old_wall, old_tuple = B.RACE_BS_M, W.WALL_BS_M, B.TURTLE_GAP_MS
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "rules.txt"
        write(p, render())
        rf = RuleFile(cfg, path=p)
        assert rf.poll() == []
        txt = p.read_text()
        txt = txt.replace(f"RACE_BS_M = {old_race!r}", "RACE_BS_M = 4   # edited")
        txt = txt.replace(f"WALL_BS_M = {old_wall!r}", "WALL_BS_M = 9.5")
        txt = txt.replace("backstab_only = True", "backstab_only = False")
        txt = txt.replace(f"TURTLE_GAP_MS = {old_tuple!r}", "TURTLE_GAP_MS = (100, 200)")
        txt = txt.replace("KICK_LEAD_S = 0.15", "KICK_LEAD_S = banana")
        write(p, txt)
        msgs = rf.poll()
        try:
            assert B.RACE_BS_M == 4.0 and isinstance(B.RACE_BS_M, float), msgs
            assert W.WALL_BS_M == 9.5 and B.WALL_BS_M == 9.5, "brain's imported copy follows"
            assert cfg.backstab_only is False
            assert B.TURTLE_GAP_MS == (100, 200)
            assert B.KICK_LEAD_S == 0.15 and any("KICK_LEAD_S" in m for m in msgs)
            # delete the lines: back to the code's values
            write(p, "\n".join(ln for ln in txt.splitlines()
                               if not ln.startswith(("RACE_BS_M", "WALL_BS_M", "backstab_only",
                                                     "TURTLE_GAP_MS"))))
            rf.poll()
            assert B.RACE_BS_M == old_race and W.WALL_BS_M == old_wall and B.WALL_BS_M == old_wall
            assert cfg.backstab_only is True and B.TURTLE_GAP_MS == old_tuple
        finally:
            B.RACE_BS_M, W.WALL_BS_M, B.WALL_BS_M, B.TURTLE_GAP_MS = old_race, old_wall, old_wall, old_tuple


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
