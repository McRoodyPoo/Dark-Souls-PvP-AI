from ptde_ai.postround import PostRoundWatch


def test_killed_before_heal(tmp_path):
    w = PostRoundWatch(tmp_path / "p.jsonl")
    w.start(0, "won", 400, "player_f289ef")
    w.note(phase="walk")
    assert w.tick(100, 400) is None
    assert w.tick(200, 150) is None
    line = w.tick(300, 0)
    assert "KILLED by player_f289ef" in line
    assert w.last_row["outcome"] == "killed" and w.last_row["hits"] == 1 and w.last_row["phase"] == "walk"
    assert not w.open and w.tick(400, 0) is None


def test_healed_and_gone(tmp_path):
    w = PostRoundWatch(tmp_path / "p.jsonl")
    w.start(0, "lost", 1, None)
    assert w.tick(100, 1) is None
    assert "HEALED" in w.tick(200, 1500)
    w.start(1000, "won", 300, "x")
    assert w.tick(1100, None) is None
    assert "GONE" in w.tick(4200, None)
    assert len((tmp_path / "p.jsonl").read_text().splitlines()) == 2
