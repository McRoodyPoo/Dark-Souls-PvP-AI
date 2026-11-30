"""Latency filter, the opponent's view of us, delay lines, and reading Link's messages."""
import struct

from hollow import link
from hollow.latency import ANIM_TICK_FRAMES, FRAME_MS, DelayLine, Latency, Trail


def test_one_number_smoothed_and_used_both_ways():
    lat = Latency(local_ms=50)
    lat.sample(80)
    assert lat.one_way_ms == 80 and lat.seen_ms == 130 and lat.round_trip_ms == 210
    for _ in range(60):
        lat.sample(40)
    assert 39.5 < lat.one_way_ms < 41 and lat.bucket() == 40
    lat.sample(-1)                                       # "no ping" is not a sample
    assert lat.samples == 61


def test_hits_can_land_up_to_one_animation_packet_early():
    """User 2026-11-30: hit packets every frame, animation packets every ~5: the hit can arrive up to
    5 frames before the animation we see says the attack is active."""
    lat = Latency()
    early, late = lat.hit_window_ms(733, 867)            # Murakumo R1
    assert abs(early - (733 - ANIM_TICK_FRAMES * FRAME_MS)) < 1e-6 and late == 867


def test_where_they_see_us_is_where_we_were():
    """The fake-out (user 2026-11-30): run to their back, cut to the other side - "the latency will
    have them thinking you were in the original place"."""
    lat = Latency(one_way_ms=100, anim_tick_ms=100)
    trail = Trail()
    for i in range(31):                                  # 1 m/s along x, sampled every 33 ms
        trail.add(i * 33.0, i * 0.033, 0.0, 0.0)
    x, y, _rot = trail.as_seen(990.0, lat)               # they see us 150 ms ago
    assert 0.80 < x < 0.86 and y == 0.0
    assert trail.at(-5) is None and Trail().as_seen(0, lat) is None


def test_delay_line_holds_values_back():
    d = DelayLine(100)
    assert d.push(0, "a") == "a"                          # nothing older yet: the first value
    assert d.push(50, "b") == "a" and d.push(100, "c") == "a"
    assert d.push(150, "d") == "b" and d.push(400, "e") == "d"
    assert DelayLine(0).push(0, 1) == 1


def test_reads_links_messages_and_prefers_true_ping():
    msg = ('{"type":"mctde_hp","version":1,"seq":7,"timeMs":1,"players":['
           '{"isLocal":true,"hasPing":false,"ping":-1,"hasTruePing":false,"truePing":-1,"steamId":"1"},'
           '{"isLocal":false,"hasPing":true,"ping":48,"hasTruePing":true,"truePing":15,"trueRtt":30,"steamId":"2"},'
           '{"isLocal":false,"hasPing":true,"ping":90,"hasTruePing":false,"truePing":-1,"steamId":"3"}]}')
    rows = link.parse(msg)
    assert [link.one_way_ms(r) for r in rows] == [15.0, 90.0]
    assert link.parse("not json") == [] and link.parse('{"type":"other"}') == []
    c = link.LinkClient()
    c.players = rows
    assert c.ping_for("3") == 90.0 and c.ping_for("9") is None and c.ping_for() == 15.0


def test_websocket_frames():
    def source(data):
        box = [data]
        def recv(n):
            out, box[0] = box[0][:n], box[0][n:]
            return out
        return recv
    assert link.read_frame(source(b"\x81\x05hello")) == "hello"
    long = b"x" * 300
    assert link.read_frame(source(b"\x81\x7e" + struct.pack(">H", 300) + long)) == "x" * 300
    assert link.read_frame(source(b"\x88\x00")) is None and link.read_frame(source(b"")) is None
    assert link.read_frame(source(b"\x89\x00")) == ""    # ping frame: nothing for us


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
