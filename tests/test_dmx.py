"""DMX over the network, sACN E1.31: the packets, what goes out, and a desk that runs the show. Everything stays on this PC."""
import socket, time
import numpy as np
import pytest
from lights import desk, engine as eng, geometry as g, levels, room, sacn
from lights.outputs import dmx
from lights.shows import SCENES
from tests.test_engine import flashes, make
from tests.test_room import until

# made by a second implementation (the Python package sacn 1.11): universe 300, slots 1 2 3, sequence 7, sender 00 01 02 ... 0f
OTHER = bytes.fromhex("001000004153432d45312e3137000000726e00000004000102030405060708090a0b0c0d0e0f725800000002393237204c69676874730000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000006400000700012c720b02a10000000102010001020300").ljust(638, b"\0")
FOUND = bytes.fromhex("001000004153432d45312e3137000000706e00000008000102030405060708090a0b0c0d0e0f705800000002393237204c696768747300000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000700e000000010000000100020003")
CID = bytes(range(16))


def test_the_packets_are_the_ones_everybody_else_sends():
    assert sacn.pack(300, bytes([1, 2, 3]).ljust(512, b"\0"), 7, cid=CID) == OTHER and sacn.discovery([3, 1, 2], cid=CID) == FOUND and sacn.group(1) == "239.255.0.1" and sacn.group(300) == "239.255.1.44"
    p = sacn.unpack(OTHER); assert (p["universe"], p["sequence"], p["name"], p["priority"], p["over"], p["cid"]) == (300, 7, "927 Lights", 100, False, CID) and p["data"][:4] == b"\1\2\3\0" and len(p["data"]) == 512
    short = sacn.pack(9, b"abc", 300, over=True); assert len(short) == 129 and sacn.unpack(short)["data"] == b"abc" and sacn.unpack(short)["over"] and sacn.unpack(short)["sequence"] == 44


def test_junk_is_not_light():
    good, r = bytearray(sacn.pack(1, bytes(range(100)), 1)), np.random.default_rng(0); assert sacn.unpack(good)
    for at, v in ((0, 1), (5, 0), (21, 5), (43, 1), (117, 3), (118, 0), (125, 0xDD), (112, 0x80), (113, 255), (123, 255)): b = bytearray(good); b[at] = v; assert sacn.unpack(bytes(b)) is None, at
    for n in range(0, len(good), 7): assert sacn.unpack(bytes(good[:n])) is None
    for _ in range(300): sacn.unpack(r.integers(0, 256, r.integers(0, 700), np.uint8).tobytes())
    assert sacn.unpack(FOUND) is None


def test_late_packets():
    assert [sacn.late(*x) for x in ((5, 4), (4, 4), (4, 5), (0, 255), (250, 3), (200, 10), (10, 40))] == [False, True, True, False, True, False, False]                 # ETC: not newer, and not a jump of 20 or more


@pytest.fixture
def wire(monkeypatch):
    """What a DMX node on this PC would hear."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", 0)); s.setblocking(False); monkeypatch.setattr(sacn, "PORT", s.getsockname()[1]); got = []

    def hear():
        while True:
            try: got.append((time.monotonic(), sacn.unpack(s.recv(1500))))
            except BlockingIOError: return got
    yield hear; s.close()


def test_what_goes_out(wire):
    o = dmx.Dmx(5, "127.0.0.1"); o.frame = [bytes([1] * 351), bytes([2] * 512)]; o.start(); assert until(lambda: len(wire()) >= 8); until(lambda: wire() is None, 1.8); n = wire(); one = [t for t, p in n if p["universe"] == 5]
    assert {p["universe"] for _, p in n} == {5, 6} and 5 <= len(one) <= 7 and np.diff(one[:4]).max() < .1 and .75 < np.diff(one)[3:].min() and all(len(p["data"]) == {5: 351, 6: 512}[p["universe"]] for _, p in n)               # stands still: four, then one every 0.8 s
    start = len(wire()); end = time.monotonic() + 1; k = 0
    while time.monotonic() < end: k += 1; o.frame = [bytes([k % 256] * 351), bytes([2] * 512)]; time.sleep(.004)
    assert 30 <= sum(p["universe"] == 5 for _, p in wire()[start:]) <= 46                                       # never faster than a DMX cable
    start = len(wire()); o.stop(); last = [p for _, p in wire()[start:] if p["universe"] == 5]; assert [p["over"] for p in last[-6:]] == [False] * 3 + [True] * 3 and not any(any(p["data"]) for p in last[-6:])          # dark, then goodbye three times
    seq = [p["sequence"] for _, p in wire() if p["universe"] == 5]; assert all((b - a) % 256 == 1 for a, b in zip(seq, seq[1:]))


def test_the_room_universe():
    ring = np.zeros((8, 3)); ring[2] = (1, .5, 0); u = dmx.room(ring, np.array([0, 0, .25]), .5, 6500); assert len(u) == 154 and u[6:9] == bytes([255, 128, 0]) and u[24:29] == bytes([0, 0, 64, 128, 255])
    assert u[112:118] == bytes([255, 255, 128, 0, 0, 0]) and int.from_bytes(u[152:154], "big") == round(.25 * 65535) and not any(u[29:100])
    assert dmx.private("10.1.2.3") and dmx.private("127.0.0.1") and not any(map(dmx.private, ("8.8.8.8", "0.0.0.0", "", "house", "1.2.3")))


def test_the_engine_sends_what_the_lamps_get(wire, tmp_path):
    e = make(tmp_path); e.change(dict(scene="inferno", dmx=True, dmx_to="127.0.0.1", dmx_universe=20, master=.8)); e.rig.lit = True
    for _ in range(60): out, lid = e.render(.01); k, l = e.bytes(out, lid); e.rig.paint(e.light(out), e.master.gain, .01, k, l); time.sleep(.01)
    assert until(lambda: {20, 21, 22, 23} <= {p["universe"] for _, p in wire()}); time.sleep(.1); last = {p["universe"]: p["data"] for _, p in wire()}; assert last[20] == k.tobytes() and last[21] + last[22] == l.tobytes() and max(last[23][:24]) > 0
    assert e.rig.status()[4]["word"] == "SENDING"; e.change(dict(dmx_universe=30)); [(e.rig.paint(e.light(out), 1, .01, k, l), time.sleep(.01)) for _ in range(60)]; assert until(lambda: any(p["universe"] == 30 for _, p in wire())) and [p["over"] for _, p in wire() if p["universe"] == 20][-1]          # it moved, and said goodbye
    e.rig.stop(); e.change(dict(dmx_to="8.8.8.8")); assert e.state["dmx_to"] == "127.0.0.1"                     # never out of the house


def test_faders():
    f = lambda *v: desk.faders(bytes(v), None); assert f(255, 0, 1)["scene"] == desk.shows()[0] and f(255)["master"] == 1 and f()["master"] == 0 and f(0, 200)["dark"] is True and not any(SCENES[s].private for s in desk.shows())
    assert f(9, 0, 0, 1, 255, 128, 255, 255, 1, 0, 128) == dict(master=9 / 255, dark=False, speed=.25, hue=360, sat=pytest.approx(.75), contrast=3, bright=1, lid=0, room=pytest.approx(.5)) and f(0, 0, 255) == dict(master=0, dark=False)
    a = bytes([10, 0, 5]); assert desk.faders(a, a) == {} and desk.faders(bytes([10, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 200, 200]), a) == dict(tour=True, ring=True) and desk.faders(bytes([10] + [0] * 13 + [255]), bytes([10] + [0] * 13 + [200])) == {}
    names = [n for n, _ in desk.CHANNELS]; assert len(names) == 15 and all(eng.clean({k: v}) == {k: v} for k, v in f(9, 0, 1, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9).items())


def test_a_desk_runs_the_show(tmp_path, monkeypatch):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); free = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); free.bind(("", 0)); monkeypatch.setattr(sacn, "PORT", free.getsockname()[1]); free.close(); count = [0]
    def say(u, data, cid=CID, **k): count[0] += 1; s.sendto(sacn.pack(u, bytes(data), count[0], cid=cid, name="My desk", **k), ("127.0.0.1", sacn.PORT))
    e = make(tmp_path); e.change(dict(scene="inferno", master=.9, desk=True, desk_universe=40)); saved = e.file.read_text(); e.desk.start(); e.desk.want(True, 40); word = lambda: e.desk.status()["word"]
    assert until(lambda: say(40, [128, 0, 1]) or word() == "LIVE") and e.state["master"] == pytest.approx(.502, abs=.001) and e.state["scene"] == desk.shows()[0] and e.desk.status()["name"] == "My desk"
    assert e.file.read_text() == saved                                                                           # what a desk does is not what the lights start with
    e.change(dict(master=.7)); assert make(tmp_path).state["master"] == .7 and make(tmp_path).state["scene"] == "inferno"; say(40, [128, 0, 1]); time.sleep(.1); assert e.state["master"] == .7                          # the panel moved last
    say(40, [255], cid=sacn.ME); say(40, [255], cid=b"another desk 16b"); say(41, [255], cid=sacn.ME); time.sleep(.2); assert e.state["master"] == .7 and e.desk.painted() is None                                       # neither our own, nor a second desk
    say(40, [51], cid=b"another desk 16b", priority=150); assert until(lambda: abs(e.state["master"] - .2) < .001)                                                                                                    # a more important one takes over
    e.change(dict(master=1.0, lid=1.0)); [e.render(.01) for _ in range(100)]; r = np.random.default_rng(3); keys, lid = r.integers(0, 256, 351, np.uint8), r.integers(0, 256, 810, np.uint8)
    paint = lambda: [say(41, keys), say(42, lid[:512]), say(43, lid[512:])]; assert until(lambda: paint() and e.desk.painted() is not None); time.sleep(.1); [e.render(.01) for _ in range(200)]; paint(); time.sleep(.1); k, l = e.bytes(*e.render(.01))
    assert np.abs(k.ravel().astype(int) - keys).max() <= 1 and np.abs(l.astype(int) - lid).max() <= 1 and e.desk.status()["picture"]                          # every lamp exactly as painted
    [say(u, [], over=True) for u in (41, 42, 43)]; assert until(lambda: e.desk.painted() is None); e.desk.want(False, 40); assert until(lambda: word() == "OFF"); s.close()


def test_a_desk_cannot_make_a_strobe_either(tmp_path):
    e = make(tmp_path); on = [True]; e.desk.painted = lambda: (np.full((117, 3), float(on[0])), np.full(810, float(on[0]))); seen = []
    for n in range(800): on[0] = n % 10 < 5; out, lid = e.render(.01); seen.append((out.mean(), lid.mean()))
    for part in np.array(seen).T:
        f = flashes(part); assert len(f) and all(((f >= a) & (f < a + 100)).sum() <= 3 for a in f)
