"""The lights around the laptop. No real light is needed: every device has a stand-in here that behaves like the real one did when it was measured."""
import asyncio, json, socket, threading, time, types
import numpy as np
import pytest
from aiohttp import web
from lights import engine as eng, geometry as g, outputs, rig, room
from lights.outputs import amaran, govee, keychron, litra
from lights.outputs.keychron import N, Keychron
from lights.shows import SCENES
from tests.test_engine import flashes, make


@pytest.fixture(autouse=True)
def own_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(outputs, "BEFORE", tmp_path / "before.json")


def until(true, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if true(): return True
        time.sleep(.01)
    return False


# ---- a Keychron. Two kinds of firmware: the one here, measured with a camera, and the one Keychron published a month later (keychron_rgb.c, mixed_rgb.c, per_key_rgb.c, rgb_matrix.c, color.c) ------------------
def qmk_rgb(h, s, v):
    h, s, v = int(h), int(s), int(room.CURVE[int(v)])
    if s == 0: return v, v, v
    part = h * 6 // 255; rest = ((h * 2 - part * 85) * 3) & 0xFFFF
    p, q, t = v * (255 - s) >> 8, v * (255 - (s * rest >> 8)) >> 8, v * (255 - (s * (255 - rest) >> 8)) >> 8
    return {0: (v, t, p), 6: (v, t, p), 1: (q, v, p), 2: (p, v, t), 3: (p, q, v), 4: (t, p, v)}.get(part, (v, p, q))


class Board:
    """What it does with every message, and what its LEDs would show."""
    def __init__(self, leds=N, able=0x80, noise=False, built="2025-04-30-10:52:04"):
        self.saved = dict(bright=190, speed=127, color=[0, 255]); self.built, self.single, self.flashed = built, built < "2025-05-30", []
        self.s = dict(leds=[43, 255, 255] * leds, groups=[0] * leds, does=[[5, 0, 255, 127, 136, 19, 0, 0]] + [[0] * 8 for _ in range(4)] + [[2, 0, 255, 127, 136, 19, 0, 0]] + [[0] * 8 for _ in range(4)], type=0, effect=5, **{k: v for k, v in self.saved.items()})
        self.n, self.able, self.noise, self.out, self.quiet, self.drawn, self.at, self.mode, self.told = leds, able, noise, [], False, 5, 0.0, 5, 0

    def draw(self):
        """Every 16 ms. A new effect takes brightness, speed and color from flash again: that is the trap. flashed: the brightest key of every picture it really drew."""
        if time.monotonic() - self.at > .016:
            if self.s["effect"] != self.drawn: self.s |= {k: v for k, v in self.saved.items()}; self.drawn = self.s["effect"]
            self.at = time.monotonic(); self.flashed.append(int(self.shows().max()))

    def write(self, b):
        self.draw(); self.told += 1
        assert len(b) == 33 and b[0] == 0; d = bytearray(b[1:]); s = self.s
        if self.quiet: return 33
        if d[0] == 0xA2: d[2] = self.able
        elif d[0] == 0xA1: d[1:] = f"v1.1.1 {self.built}".encode().ljust(31, b"\0")
        elif d[0] == 0xA7: assert d[1] == 0x0B; d[2:7] = 0, 88, 2, 32, 28
        elif d[0] in (7, 8) and d[1] == 3:
            name = {1: "bright", 2: "effect", 3: "speed", 4: "color"}[d[2]]
            if d[0] == 7:
                if name == "effect": s[name] = d[3]; self.mode = d[3] or self.mode; self.at = time.monotonic()
                elif s["effect"]: s[name] = [d[3], d[4]] if name == "color" else d[3] * 255 >> 8 if name == "bright" and d[3] < 255 else d[3]             # switched off, it takes none of these
            elif name == "color": d[3:5] = bytes(s["color"])
            else: d[3] = s[name]
        elif d[0] == 0xA8:
            what, a, n = d[1], d[2], d[3]
            assert what not in (2, 9 + 256), "never the save command"
            if what == 5: d[3] = self.n
            elif what == 7: d[3] = s["type"]
            elif what == 8: s["type"] = d[2]; d[2] = 0
            elif what == 9: d[3:3 + 3 * n] = bytes(s["leds"][3 * a:3 * (a + n)])
            elif what == 10: assert n <= 9 and a + n <= self.n; s["leds"][3 * a:3 * (a + n)] = list(d[4:4 + 3 * n]); d[2] = 0
            elif what == 12: d[3:3 + n] = bytes(s["groups"][a:a + n])
            elif what == 13: assert n <= 28 and a + n <= self.n and max(d[4:4 + n]) < 2; s["groups"][a:a + n] = list(d[4:4 + n]); d[2] = 0
            elif what == 14: d[3:11] = bytes(s["does"][5 * d[2] + d[3]])
            elif what == 15: assert d[4] == 1 and d[5] < 24; s["does"][5 * d[2] + d[3]] = list(d[5:13]); d[2] = 0
            else: raise AssertionError(f"command {what:02x} is not one of ours")
        else: raise AssertionError(d.hex())
        if self.noise: self.out.append(bytes([0xA3, 1, 2]) + bytes(29))         # Keychron Launcher asked something, and Windows hands us the answer too
        self.out.append(bytes(d)); return 33

    def read(self, n, timeout=0): self.draw(); return list(self.out.pop(0)) if self.out else []
    def set_nonblocking(self, on): pass
    def error(self): return ""
    def close(self): pass

    def switch(self): self.s["effect"] = 0 if self.s["effect"] else self.mode; self.at = 0; self.draw()                    # its own key, Fn and Tab

    def shows(self):
        """(108, 3) bytes, as its LEDs would be."""
        s = self.s; hsv = np.array(s["leds"]).reshape(-1, 3); own = s["effect"] in (23, 24) and self.single
        dark = np.array([s["effect"] == 0 or s["effect"] == 24 and s["does"][5 * g][0] != 23 for g in s["groups"]])
        return np.array([(0, 0, 0) if off else qmk_rgb(*c[:2], c[2] if own else s["bright"]) for off, c in zip(dark, hsv)])


@pytest.fixture
def board(monkeypatch):
    b = Board()
    monkeypatch.setattr(keychron.hid, "enumerate", lambda *a: [dict(usage_page=0xFF60, usage=0x61, path=b"x")]); monkeypatch.setattr(keychron, "on_air", lambda: False)
    monkeypatch.setattr(keychron.hid, "device", lambda: types.SimpleNamespace(open_path=lambda p: None, **{k: getattr(b, k) for k in ("write", "read", "set_nonblocking", "error", "close")}))
    return b


BUILT = "2025-04-30-10:52:04", "2025-05-30-09:00:00"                          # a brightness for every key, one brightness for all
rest = lambda s: {n: v for n, v in s.items() if n != "bright"}


def test_keychron_map_is_the_real_keyboard():
    x, y, w, h, use = room.BOARD.T
    assert len(room.BOARD) == 108 and x.max() < 429 and len({(a, b) for a, b in zip(x, y)}) == 108
    at = {int(u): (a, b) for a, b, u in zip(x, y, use) if u}
    row = lambda s: [at[4 + ord(c) - 97][0] for c in s]
    assert all(np.allclose(np.diff(row(s)), 19.05, atol=.11) for s in ("qwertyuiop", "asdfghjkl", "zxcvbnm")) and at[0x29][0] < at[0x3A][0] and at[0x28][0] > at[0x34][0]
    assert w[use == 0x2C] == 6.25 and h[use == 0x57] == 2 and h[use == 0x58] == 2
    light = lambda code: int(np.flatnonzero(use == code)[0]); assert [light(c) for c in (0x29, 0x45, 0x35, 0x56, 0x2B, 0x57, 0x39, 0x28, 0x5C, 0xE1, 0xE5, 0x59, 0x58, 0xE0, 0x63)] == [0, 12, 20, 40, 41, 61, 62, 74, 75, 78, 89, 91, 94, 95, 107] and (x[19], y[19]) == (419.1, 9.5)     # its own answer to A8 06: Esc, F12, `, KP-, Tab, KP+, Caps, Enter, KP4, both Shifts, KP1, KP Enter, Ctrl, KP.
    order = np.lexsort((x, np.where(h == 2, y - 9.5, y))); assert (order == np.arange(108)).all()                    # row by row, from left to right. Four keys at the right edge once broke that, and 76 keys showed their neighbor's light


def test_same_key_same_light():
    r = np.random.default_rng(1); light = r.random((117, 3)); out = room.TO_BOARD @ light
    assert np.allclose(room.TO_BOARD.sum(1), 1) and room.TO_BOARD.min() >= 0 and out.min() >= 0 and out.max() <= 1
    for u in [*range(4, 0x28), 0x29, 0x2A, 0x2B, 0x2C, 0x28, 0xE1, 0xE5, 0x52, 0x4F, 0x50, 0x51, *range(0x59, 0x63)]:
        i, j = np.flatnonzero(room.BOARD[:, 4] == u), np.flatnonzero(g.USAGE == u)
        assert len(i) == 1 and len(j) >= 1 and any(np.allclose(out[i[0]], light[k]) for k in j), hex(u)


def test_colors_survive_the_firmware():
    r = np.random.default_rng(0); c = np.vstack([r.integers(0, 256, (3000, 3)), np.eye(3) * 255, [[255] * 3, [0] * 3, [255, 128, 0], [128, 0, 255]]]).astype(int); hsv = room.to_hsv(c / 255); back = np.array([qmk_rgb(*x) for x in hsv])
    assert (room.shown(hsv) == back).all() and np.abs(back - c).max() <= 4 and np.abs(back - c).mean() < .6
    c = r.integers(0, 13, (3000, 3)); back = room.shown(room.to_hsv(c / 255)); assert np.abs(back - c).max() <= 1 and (back == c).all(1).mean() > .85                    # at night: a master at 14 % leaves five steps of light
    assert (room.CURVE[[0, 1, 9, 10, 64, 128, 254, 255]] == [0, 1, 1, 2, 12, 48, 253, 255]).all() and (np.diff(room.CURVE) >= 0).all() and np.abs(room.CURVE[room.VALUE] - np.arange(256)).max() <= 1            # led_tables.c
    assert (room.shown(room.to_hsv([[7, 7, 7], [0, 0, 0], [-1, 0, 0], [2, 0, 0]])) == [[255] * 3, [0] * 3, [0] * 3, [255, 0, 0]]).all()


@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("built", BUILT)
def test_keychron_plays_and_gets_everything_back(board, noise, built):
    board.__init__(noise=noise, built=built); before = json.loads(json.dumps(board.s)); r = np.random.default_rng(3)
    k = Keychron(); h = k.open()
    assert board.shows().max() == 0 and "keychron" in outputs.waiting() and k.single == (built == BUILT[0])             # it starts dark, and the note is on disk before anything changes
    hue = r.random(108); f = np.stack([.5 + .5 * np.sin(6.28 * (hue + p)) for p in (0, .33, .66)], 1); f[::3] = 0
    for _ in range(6): k.write(h, f); time.sleep(.02)
    now = board.shows()
    assert now[::3].max() == 0 and (now.max(1)[f.max(1) > .4] > (255 * f.max(1)[f.max(1) > .4] - 3 if k.single else 200)).all()               # black is black, and the rest is lit
    lit = now.max(1) > 0; assert np.abs(now[lit] / now[lit].max(1, keepdims=True) - f[lit] / f[lit].max(1, keepdims=True)).max() < .05      # in the right colors
    count = board.told; assert k.write(h, f) is False and board.told == count                           # nothing changed, nothing sent
    for level in (.5, .1, .02):
        k.write(h, f * level); top = np.partition(f.max(1), -3)[-3] if not k.single else f.max(); assert abs(board.shows().max() - 255 * level * top) < 3             # as much light as the picture has, through the curve of the board
    k.write(h, f * 0); assert board.shows().max() == 0
    k.release(h)
    assert rest(board.s) == rest(before) and abs(board.s["bright"] - before["bright"]) <= 1 and not outputs.waiting()


def test_every_key_has_its_own_brightness(board):
    k = Keychron(); h = k.open(); f = np.linspace(0, 1, 108)[:, None] * [1, .5, .25]; k.write(h, f); assert np.abs(board.shows() - 255 * f).max() <= 3                    # from black to full, side by side
    k.range = .1, .5, 1.0; k.write(h, f); now = board.shows(); assert abs(now.max() - 127) <= 2 and 24 <= now.max(1).min() <= 27 and (np.diff(now.max(1)) >= -1).all()       # darkest and brightest of its fader: black keeps a glow, in a color
    k.range = .1, .5, .0196; k.write(h, f); assert board.shows().max() == 2 or board.shows().max() == 3; k.range = 0, 1, 0; k.write(h, f); assert board.shows().max() == 0       # and the master takes all of it down
    k.range = 0, 1, 1; k.write(h, f); told, f[5] = board.told, (0, 0, 1); k.write(h, f); assert board.told == told + 1 and list(board.shows()[5]) == [0, 0, 255]                # one key changes: one message


@pytest.mark.parametrize("built", BUILT)
def test_keychron_after_a_crash(board, built):
    board.__init__(built=built); before = json.loads(json.dumps(board.s)); k = Keychron(); h = k.open(); k.write(h, np.ones((108, 3)))
    k2 = Keychron(); h = k2.open(); k2.write(h, np.ones((108, 3)) * .5)                                  # the first one died: the second must not take the show for the keyboard's own lighting
    assert k2.before["effect"] == 5; k2.release(h)
    assert rest(board.s) == rest(before) and not outputs.waiting()


@pytest.mark.parametrize("built", BUILT)
def test_keychron_can_end_in_the_dark(board, tmp_path, built):
    board.__init__(built=built); before = json.loads(json.dumps(board.s)); but = lambda s: {n: v for n, v in s.items() if n not in ("bright", "effect")}; full = np.ones((108, 3))
    k = Keychron(); h = k.open(); k.write(h, full); k.write(h, full * 0); time.sleep(.02); board.flashed.clear(); k.dark = True; k.release(h); outputs.forget_dark(); time.sleep(.02); board.draw()
    assert max(board.flashed) == 0 and board.shows().max() == 0 and but(board.s) == but(before) and board.s["effect"] == 0 and not outputs.waiting() and outputs.asleep("keychron")["bright"] == 190        # not one picture of its own light, and it is really off
    board.switch(); assert board.s["effect"] == 5 and board.s["bright"] == 190; board.switch()                                                                               # Fn and Tab: its own light, as bright as always
    k = Keychron(); h = k.open(); assert (k.before["bright"], k.before["effect"]) == (190, 5) and outputs.asleep("keychron") is None; k.write(h, full); k.release(h); assert rest(board.s) == rest(before) and abs(board.s["bright"] - 190) <= 1 and not outputs._read()        # the next show knows how it was
    k = Keychron(); k.dark = True; k.release(k.open()); board.switch(); board.s["bright"] = 80; k = Keychron(); h = k.open(); assert k.before["bright"] == 80; k.release(h); assert abs(board.s["bright"] - 80) <= 1 and not outputs._read()                                         # you switched it on in the night, and turned it down: that counts now
    board.switch(); k = Keychron(); h = k.open(); k.write(h, full); assert board.shows().max() == 255; k.release(h); assert board.shows().max() == 0 and board.s["effect"] == 0 and not outputs._read(); board.s["effect"] = 5                                                    # its light was off before the show: off it is
    e = make(tmp_path); e.change(dict(keychron=True, boards="dark")); red = np.zeros((117, 3)); red[:, 0] = 1; paint = lambda: (e.rig.paint(red, 1, .01), time.sleep(.01))[0]; word = lambda: e.rig.status()[0]["word"]
    e.rig.lit = True; assert until(lambda: paint() or board.shows().max() > 200); e.change(dict(keychron=False)); paint(); assert word() == "HANDING BACK" and until(lambda: paint() or word() == "OFF") and board.s["effect"] == 5                                   # switched off in the middle of a show: you still have to read it
    e.change(dict(keychron=True)); assert until(lambda: paint() or word() == "LIVE" and board.shows().max() > 200); e.rig.lit = False; paint(); assert word() == "GOING DARK" and until(lambda: paint() or word() == "OFF") and board.shows().max() == 0
    e.rig.lit = True; assert until(lambda: paint() or board.shows().max() > 200); e.rig.stop(); assert board.shows().max() == 0 and but(board.s) == but(before)


def test_keychron_says_when_it_is_on_bluetooth(board, monkeypatch):
    k = Keychron(); h = k.open(); air = [True]; monkeypatch.setattr(keychron, "on_air", lambda: air[0]); f = np.ones((108, 3)); k.write(h, f); assert "after 10 minutes" in k.hint and "CABLE" in k.hint
    air[0] = False; k.write(h, f); assert k.hint; k.looked -= 6; k.write(h, f); assert k.hint == "" and board.shows().max() == 255


def play(k, frames, hz=60):
    """What the whole board looks like, picture by picture."""
    seen = []
    for f in frames: lit, _, level = k(f, 1 / hz); seen.append(lit * level / 255)
    return np.array(seen)


def test_keychron_never_flashes_as_a_whole():
    """A few keys that flicker set the brightness of a board that has only one. Without the guard that would be a strobe."""
    frames = []
    for n in range(300):
        f = np.full((108, 3), .35); f[:4] = 1 if n // 5 % 2 else .35; frames.append(f)                    # 6 times a second
    k = room.OneLevel(108); k.guard = lambda picture, real: picture; got = flashes(play(k, frames).mean(1)); assert max(((got >= a) & (got < a + 60)).sum() for a in got) > 4
    got = flashes(play(room.OneLevel(108), frames).mean(1)); assert len(got) and all(((got >= a) & (got < a + 60)).sum() <= 3 for a in got)
    k = room.Steady(108); strobe = [np.full((108, 3), float(n // 5 % 2)) for n in range(300)]; got = flashes(np.array([k(f, 1 / 60).mean() for f in strobe])); assert len(got) and all(((got >= a) & (got < a + 60)).sum() <= 3 for a in got)
    k = room.Steady(108); assert all(np.allclose(k(f, 1 / 60), f) for f in frames)                         # four keys may flicker as much as they like when the others stay as they are


def test_keychron_background_does_not_blink_with_sparks():
    frames = []
    for n in range(480):
        f = np.full((108, 3), .1); f[:5] = 1 if n < 240 and n % 15 < 3 else .1; frames.append(f)          # a spark four times a second, then none
    dim = play(room.OneLevel(108), frames)[:, 50]
    assert (np.diff((dim > 0).astype(int)) != 0).sum() <= 2 and dim[30:240].max() == 0 and abs(dim[-1] - .1) < .01       # it goes once, and comes back once


def test_keychron_fades_to_the_end():
    """A picture that fades as a whole keeps its shape: nothing is cut off early."""
    shape = np.linspace(.35, 1, 108)[:, None] * np.ones(3)
    seen = play(room.OneLevel(108), [shape * np.exp(-n / 18) for n in range(80)]); assert all((s > 0).all() for s in seen[:60]) and abs(seen[40].max() - np.exp(-40 / 18)) < .03


@pytest.mark.parametrize("wrong, says", [(dict(able=0), "no per-key"), (dict(leds=100), "100 lights")])
def test_other_keychrons_are_left_alone(board, monkeypatch, wrong, says):
    board.__init__(**wrong); before = json.dumps(board.s)
    with pytest.raises(OSError, match=says): Keychron().open()
    assert json.dumps(board.s) == before and not outputs.waiting()


def test_keychron_pulled_out(board):
    k = Keychron(); h = k.open(); board.quiet = True; k.answered -= 4
    with pytest.raises(OSError, match="stopped answering"): k.write(h, np.zeros((108, 3)))


# ---- Govee lights: a few on this machine, each with its own address ----------------------------------------------------------------
class Lamp(threading.Thread):
    def __init__(self, ip, on=1, drop=0.0):
        super().__init__(daemon=True); self.ip, self.drop, self.log, self.r, self.lose, self.hasty, self.last = ip, drop, [], np.random.default_rng(0), [], False, []
        self.state = dict(onOff=on, brightness=7, color=dict(r=255, g=0, b=0), colorTemInKelvin=0); self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.s.bind((ip, 0)); self.port = self.s.getsockname()[1]; self.start()

    def run(self):
        while True:
            try: raw, who = self.s.recvfrom(4096)
            except OSError: return
            m = json.loads(raw)["msg"]; cmd, d = m["cmd"], m["data"]
            if self.r.random() < self.drop: continue                                                        # UDP: now and then one is lost
            if cmd in self.lose: self.lose.remove(cmd); continue
            if self.hasty and cmd not in ("scan", "devStatus"):                                             # several at once: the real ones lose the last of them now and then
                self.last = [*self.last[-2:], time.monotonic()]
                if len(self.last) == 3 and self.last[2] - self.last[0] < .1 and cmd == "turn": continue
            if cmd not in ("scan", "devStatus"): self.log.append((cmd, d, time.monotonic()))
            if cmd == "scan": self.tell("scan", dict(ip=self.ip, device=f"AA:{self.ip}", sku="H61E5"))
            if cmd == "devStatus": self.tell("devStatus", self.state)
            if cmd == "turn": self.state["onOff"] = d["value"]
            if cmd == "brightness": self.state |= dict(brightness=d["value"], onOff=1)                     # it switches a dark one on, like the real ones
            if cmd == "colorwc": self.state |= dict(color=d["color"], colorTemInKelvin=d["colorTemInKelvin"], onOff=1)

    def tell(self, cmd, data): self.s.sendto(json.dumps(dict(msg=dict(cmd=cmd, data=data))).encode(), ("127.0.0.1", govee.HEAR))


@pytest.fixture
def house(monkeypatch):
    free = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); free.bind(("", 0)); monkeypatch.setattr(govee, "HEAR", free.getsockname()[1]); free.close()
    lamps = {}
    def add(*a, **k): l = Lamp(*a, **k); lamps[l.ip] = l; return l
    monkeypatch.setattr(govee.Govee, "look", lambda self, h: [h.sendto(json.dumps(dict(msg=govee.SCAN)).encode(), (l.ip, l.port)) for l in lamps.values()])
    monkeypatch.setattr(govee.Govee, "say", lambda self, h, ip, cmd, data=None: h.sendto(json.dumps(dict(msg=dict(cmd=cmd, data=data or {}))).encode(), (ip, lamps[ip].port)))
    yield add
    for l in lamps.values(): l.s.close()


def test_govee_plays_only_what_was_picked(house):
    a, b, c = house("127.0.0.11"), house("127.0.0.12", on=0), house("127.0.0.13"); was = [json.loads(json.dumps(x.state)) for x in (a, b, c)]
    o = govee.Govee(); o.frame = {}; o.start()
    assert until(lambda: len(o.lights) == 3 and all(d["state"] for d in o.lights.values()) and o.seen)
    time.sleep(.2); assert not a.log and not b.log and not c.log                                             # finding a light changes nothing
    o.frame = {"AA:127.0.0.11": (10, 20, 30, 25), "AA:127.0.0.12": (0, 0, 255, 25)}
    assert until(lambda: a.state["color"] == dict(r=10, g=20, b=30) and b.state["onOff"] == 1 and b.state["color"]["b"] == 255 and a.state["brightness"] == 25) and not c.log
    o.frame = {"AA:127.0.0.11": (10, 20, 30, 25)}                                                         # one does not play any more: dark at once
    assert until(lambda: b.state["onOff"] == 0 and o.blacked == {"AA:127.0.0.12"} and set(outputs.waiting()) == {"govee AA:127.0.0.11"})
    n = len(a.log); time.sleep(.3); assert len(a.log) == n                                               # nothing changed, nothing sent
    o.stop(); assert a.state == was[0] and b.state["onOff"] == 0 and c.state == was[2] and not outputs.waiting()


@pytest.mark.parametrize("drop", [0, .4])
def test_switched_off_means_dark(house, drop):
    """A lamp that was white before the show does not jump back to white when you switch it off. It does when it plays again until the end."""
    a, b = house("127.0.0.15"), house("127.0.0.16"); A, B = "AA:127.0.0.15", "AA:127.0.0.16"; white = dict(onOff=1, brightness=100, color=dict(r=255, g=255, b=255), colorTemInKelvin=0)
    for x in (a, b): x.state = json.loads(json.dumps(white))
    o = govee.Govee(); o.frame = {A: (9, 9, 9, 5), B: (9, 9, 9, 5)}; o.start(); assert until(lambda: a.state["color"]["r"] == b.state["color"]["r"] == 9); a.drop = b.drop = drop; n = len(a.log)
    o.frame = {B: (9, 9, 9, 5)}; assert until(lambda: a.state["onOff"] == 0 and A in o.blacked, 8) and {c for c, _, _ in a.log[n:]} == {"turn"}                  # only off: not a glimpse of its old white on the way
    o.leave(dark=True); o.join(9); assert b.state["onOff"] == 0 and not outputs.waiting()                                                                          # the whole kind switched off
    a.drop = b.drop = 0; o = govee.Govee(); o.frame = {A: (7, 7, 7, 5)}; o.start(); assert until(lambda: a.state["onOff"] == 1 and a.state["color"]["r"] == 7); o.stop()
    assert a.state == white and b.state["onOff"] == 0; outputs.forget_dark(); assert not outputs._read()


def test_govee_puts_back_even_when_messages_get_lost(house):
    a = house("127.0.0.21"); was = json.loads(json.dumps(a.state)); o = govee.Govee(); o.frame = {"AA:127.0.0.21": (1, 2, 3, 30)}; o.start()
    assert until(lambda: a.state["color"] == dict(r=1, g=2, b=3)); a.drop = .4; o.stop(); assert a.state == was and not outputs.waiting()


def test_govee_light_that_was_off_goes_off_without_a_flash(house):
    a = house("127.0.0.23", on=0); a.state["brightness"] = 100; o = govee.Govee(); o.frame = {"AA:127.0.0.23": (1, 2, 3, 30)}; o.start(); assert until(lambda: a.state["onOff"] == 1 and a.state["brightness"] == 30 and a.state["color"] == dict(r=1, g=2, b=3))
    a.hasty, n = True, len(a.log); o.stop(); assert a.state["onOff"] == 0 and {c for c, _, _ in a.log[n:]} == {"turn"} and not outputs.waiting()


def test_govee_says_it_again_when_a_command_got_lost(house):
    a = house("127.0.0.24"); a.state |= dict(brightness=100, color=dict(r=255, g=255, b=255)); a.lose = ["brightness", "brightness", "colorwc"]; o = govee.Govee(); o.frame = {"AA:127.0.0.24": (9, 8, 7, 5)}; o.start()
    assert until(lambda: a.state["brightness"] == 5 and a.state["color"] == dict(r=9, g=8, b=7), 6); time.sleep(1.2); n = len(a.log); time.sleep(1.5); assert len(a.log) == n                # and then it is quiet
    a.lose = ["brightness"]; end = time.monotonic() + 3                                                    # the colors move on all the time, and the brightness is asked for all the same
    while time.monotonic() < end and a.state["brightness"] != 40: o.frame = {"AA:127.0.0.24": (int(time.monotonic() * 50) % 200, 8, 7, 40)}; time.sleep(.02)
    assert a.state["brightness"] == 40; o.stop()


def test_govee_after_a_crash(house):
    a = house("127.0.0.31"); was = json.loads(json.dumps(a.state)); outputs.remember("govee AA:127.0.0.31", was); a.state |= dict(color=dict(r=9, g=9, b=9), brightness=80)
    o = govee.Govee(); o.frame = {}; o.start(); assert until(lambda: a.state == was and not outputs.waiting()); o.stop()        # nobody picked it, so it goes straight back


def test_govee_port_taken(monkeypatch):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("", 0)); monkeypatch.setattr(govee, "HEAR", s.getsockname()[1])
    with pytest.raises(OSError, match="already listens"): govee.Govee().open()
    s.close()


# ---- amaran Desktop ---------------------------------------------------------------------------------------------------------------------
class App(threading.Thread):
    """A WebSocket server that answers the way the real one did."""
    def __init__(self, **lights):
        super().__init__(daemon=True); self.lights = {f"000Q5-{k}": dict(name=k, sleep=False, hsi=dict(hue=306, sat=100, intensity=57), cct=dict(cct=5600, intensity=57, gm=100)) | v for k, v in lights.items()}
        self.log, self.ready, self.port = [], threading.Event(), 0; self.start(); assert self.ready.wait(5)

    def run(self): asyncio.run(self.serve())

    async def serve(self):
        async def ws(r):
            w = web.WebSocketResponse(); await w.prepare(r)
            async for m in w:
                q = json.loads(m.data); a, node, args = q["action"], q["node_id"], q["args"]; assert q["version"] == 2 and q["token"] and q["client_id"]
                await w.send_str(json.dumps(dict(type="event", event="hsi_changed", data={})))              # other news in between
                l = self.lights.get(node); data = None
                if a == "get_device_list": data = [dict(node_id=i, name=v["name"]) for i, v in self.lights.items()] + [dict(node_id="80594640123", name="All")]
                elif a.startswith("get_"): data = l[a[4:]]
                else:
                    self.log.append((node, a, args, time.monotonic()))
                    if a == "set_sleep": l["sleep"] = args["sleep"]
                    elif a == "set_hsi": assert set(args) == {"hue", "sat", "intensity"} and all(isinstance(v, int) for v in args.values()) and args["hue"] < 361 and args["sat"] < 101 and args["intensity"] < 1001; l["hsi"] = dict(args)
                    elif a == "set_cct": l["cct"] = dict(args)
                    else: raise AssertionError(a)
                await w.send_str(json.dumps(dict(code=0, message="ok", version=2, type="response", client_id=q["client_id"], request_id=q["request_id"], node_id=node, action=a, data=data)))
            return w
        app = web.Application(); app.router.add_get("/ws", ws); run = web.AppRunner(app); await run.setup(); site = web.TCPSite(run, "127.0.0.1", 0); await site.start()
        self.port = site._server.sockets[0].getsockname()[1]; self.ready.set(); await asyncio.Event().wait()


def test_sky_lights(monkeypatch):
    app = App(left={}, right=dict(sleep=True, hsi=dict(hue=0, sat=0, intensity=300), cct=dict(cct=3200, intensity=300, gm=100)), other={}); monkeypatch.setattr(amaran, "PORT", app.port); was = json.loads(json.dumps(app.lights)); L, R = "000Q5-left", "000Q5-right"
    o = amaran.Amaran(); o.frame = {}; o.start(); assert until(lambda: len(o.lights) == 3 and o.seen); time.sleep(.3); assert not app.log
    for n in range(40): o.frame = {L: (n * 9, 80, n * 2), R: (200, 100, 50)}; time.sleep(.03)
    assert until(lambda: app.lights[L]["hsi"] == dict(hue=351, sat=80, intensity=78)) and not app.lights[R]["sleep"]
    for i in (L, R):
        at = [t for node, a, _, t in app.log if node == i and a != "set_sleep"]; assert np.diff(at).min() > .15, np.diff(at).min()         # one command every 200 ms
    o.stop(); assert not outputs.waiting() and app.lights == {i: v | ({} if v["hsi"]["sat"] else dict(hsi=app.lights[i]["hsi"])) for i, v in was.items()}          # a white one gets its white back


def test_sky_switched_off_goes_dark_and_wakes_up_again(monkeypatch):
    app = App(left={}, right={}); monkeypatch.setattr(amaran, "PORT", app.port); was = json.loads(json.dumps(app.lights)); L, R = "000Q5-left", "000Q5-right"
    o = amaran.Amaran(); o.frame = {L: (10, 80, 50), R: (10, 80, 50)}; o.start(); assert until(lambda: all(l["hsi"]["hue"] == 10 for l in app.lights.values()))
    o.frame = {R: (10, 80, 50)}; assert until(lambda: app.lights[L]["sleep"] and o.blacked == {L}) and not app.lights[R]["sleep"]
    o.frame = {L: (20, 80, 50), R: (10, 80, 50)}; assert until(lambda: app.lights[L]["hsi"]["hue"] == 20 and not app.lights[L]["sleep"]) and not o.blacked
    o.leave(dark=True); o.join(9); assert app.lights[L]["sleep"] and app.lights[R]["sleep"]
    o = amaran.Amaran(); o.frame = {L: (30, 80, 50)}; o.start(); assert until(lambda: app.lights[L]["hsi"]["hue"] == 30 and not app.lights[L]["sleep"]); o.stop()
    assert app.lights[L] == was[L] and app.lights[R]["sleep"] and not outputs.waiting()                      # the one that played to the end gets its own light back, the other one stays dark


def test_no_amaran_app(monkeypatch):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); monkeypatch.setattr(amaran, "PORT", s.getsockname()[1]); s.close()
    with pytest.raises(OSError, match="not running"): amaran.Amaran().open()


# ---- Litra Glow -------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lost", [0, .4])
def test_litra(monkeypatch, lost):
    s = dict(on=0, lumen=56, kelvin=5000); was, out, log, r = dict(s), [], [], np.random.default_rng(1)
    def write(b):
        assert len(b) == 20 and tuple(b[:3]) == (0x11, 0xFF, 4); what, v = b[3], int.from_bytes(b[4:6], "big"); log.append(what)
        if what == 0x1C: s["on"] = b[4]
        if what == 0x4C: assert 20 <= v <= 250; s["lumen"] = v
        if what == 0x9C: assert 2700 <= v <= 6500 and v % 100 == 0; s["kelvin"] = v
        out.append(bytes.fromhex("11ff043a00380000").ljust(20, b"\0"))                                       # the answer to somebody else's question
        if r.random() >= lost: out.append(bytes([0x11, 0xFF, 4, what]) + ({1: bytes([s["on"]]), 0x31: s["lumen"].to_bytes(2, "big"), 0x81: s["kelvin"].to_bytes(2, "big")}.get(what, b"")).ljust(16, b"\0"))
        return 20
    monkeypatch.setattr(litra.hid, "enumerate", lambda *a: [dict(usage_page=0xFF43, path=b"x")]); monkeypatch.setattr(litra.hid, "device", lambda: types.SimpleNamespace(open_path=lambda p: None, write=write, read=lambda n, t=0: list(out.pop(0)) if out else [], close=lambda: None))
    o = litra.Litra(); h = o.open(); show = lambda *f: [o.write(h, f) for _ in range(4)]
    show(.5, 3000); assert s == dict(on=1, lumen=135, kelvin=3000)
    n = len(log); assert o.write(h, (.5, 3000)) is False and len(log) == n                                    # nothing changed, nothing sent
    show(0, 3000); assert s["on"] == 0; show(1, 9000); assert s == dict(on=1, lumen=250, kelvin=6500)
    o.release(h); assert s == was and not outputs.waiting()
    s |= dict(on=1); o = litra.Litra(); h = o.open(); o.leave(dark=True); o.release(h); assert s["on"] == 0 and not outputs.waiting()                                     # switched off: dark, even if it was on before
    o = litra.Litra(); h = o.open(); [o.write(h, (.5, 3000)) for _ in range(4)]; assert s["on"] == 1; o.release(h); assert s == was | dict(on=1)


# ---- the room ------------------------------------------------------------------------------------------------------------------------------------
def test_directions():
    r = room.Room(); r.place([0, 90, 180, 270])
    for where, best in ((g.X > 300, 1), (g.X < 100, 3), (g.Y < 85, 0), (g.Y > 160, 2)):
        light = np.zeros((117, 3)); light[where] = 1; r = room.Room(); r.place([0, 90, 180, 270])
        for _ in range(200): ring, sky, face = r.step(light, .01)
        assert ring[:, 1].argmax() == best and (sky[1] > .3) == (best == 0 or best in (1, 3) and sky[1] > .3)


def test_a_mix_keeps_its_color():
    light = np.zeros((117, 3)); light[::2] = (1, 0, 0)                                                       # half the lamps red, half dark: red, not gray or pink
    c = room.vivid(light, np.ones((1, 117)))[0]; assert c[1] == c[2] == 0 and .5 < c[0] <= 1
    assert room.vivid(np.zeros((117, 3)), np.ones((1, 117))).max() == 0


@pytest.mark.parametrize("hz", [4, 7, 12, 25])
def test_no_lamp_ever_strobes(hz):
    """Not one of them, not even when the picture as a whole stands still."""
    r = room.Room(); r.place([0, 60, 120, 180, 240, 300]); ring, sky = [], []; left, right = np.zeros((117, 3)), np.zeros((117, 3)); left[g.X < 200] = 1; right[g.X >= 200] = 1
    for n in range(600): a, b, c = r.step(left if n * hz * 2 // 100 % 2 else right, .01); ring.append(a @ room.LUMA); sky.append([b @ room.LUMA, c @ room.LUMA])
    for lamp in np.hstack([ring, sky]).T:
        f = flashes(lamp); assert all(((f >= a) & (f < a + 100)).sum() <= 3 for a in f), (hz, len(f))


@pytest.mark.parametrize("name", ["blinders", "storm", "lake", "aurora", "boom", "tarmac"] if {"blinders", "storm", "lake", "aurora", "boom", "tarmac"} <= set(SCENES) else list(SCENES)[::20])
def test_shows_in_the_room(name, tmp_path):
    e = make(tmp_path); e.change(dict(scene=name)); r = room.Room(); r.place([0, 90, 180, 270]); seen = []
    for n in range(1500):
        out, _ = e.render(.01); ring, sky, face = r.step(np.minimum(out ** eng.GAMMA_KEYS * e.scene.punch, 1), .01); seen.append([*(ring @ room.LUMA), sky @ room.LUMA, face @ room.LUMA])
        h, s, v = room.to_hsi(sky); lum, kelvin = room.to_white(face); assert 0 <= h < 360 and 0 <= s <= 100 and 0 <= v <= 1 and 0 <= lum <= 1 and 2700 <= kelvin <= 6500
    for lamp in np.array(seen).T:
        f = flashes(lamp); assert all(((f >= a) & (f < a + 100)).sum() <= 3 for a in f)


def test_hsi():
    assert room.to_hsi((1, 0, 0)) == (0, 100, 1) and room.to_hsi((0, .5, 0)) == (120, 100, .5) and room.to_hsi((0, 0, 1))[0] == 240 and room.to_hsi((.2, .2, .2)) == (0, 0, .2) and room.to_hsi((0, 0, 0)) == (0, 0, 0)
    assert room.to_white((1, 0, 0))[1] == 2700 and room.to_white((0, 0, 1))[1] == 6500 and room.to_white((1, 1, 1))[1] == 4600


# ---- the engine with everything ----------------------------------------------------------------------------------------------------------
def test_nothing_is_on_by_itself(tmp_path):
    e = make(tmp_path); assert not any(e.state[k] for k in rig.KINDS) and e.state["places"] == {} and e.state["ceiling"] <= .1 and e.state["face"] <= .1
    e.rig.lit = True; e.rig.paint(np.zeros((117, 3)), 1, .01); assert not e.rig.running and [k["word"] for k in e.rig.status()] == ["OFF"] * len(rig.KINDS) == ["OFF"] * 5


def test_places_are_kept(tmp_path):
    e = make(tmp_path); e.change(dict(places={"a": dict(at=370, on=True, name="Sofa\n" + "x" * 50), "b": 3, "c": dict(at="no", on=1, evil=2, trim=7)}, govee=True, room=9, ceiling=-1))
    assert e.state["places"] == {"a": dict(at=10, on=True, name="Sofa" + "x" * 20), "c": dict(trim=2)} and e.state["room"] == 1 and e.state["ceiling"] == 0
    e.change(dict(places={"a": dict(at=20)})); assert e.state["places"]["a"] == dict(at=20, on=True, name="Sofa" + "x" * 20)
    assert make(tmp_path).state["places"] == e.state["places"] and make(tmp_path).state["govee"] is True


@pytest.mark.parametrize("after", ["dark", "before"])
def test_when_the_show_ends(house, tmp_path, after):
    """Dark, or back to how it was. A lamp that was off before stays off either way, and nothing waits on disk."""
    a, b, c = house("127.0.0.71"), house("127.0.0.72", on=0), house("127.0.0.73"); was = [json.loads(json.dumps(x.state)) for x in (a, b, c)]; e = make(tmp_path); red = np.zeros((117, 3)); red[:, 0] = 1; A, B = "AA:127.0.0.71", "AA:127.0.0.72"
    paint = lambda: (e.rig.paint(red, 1, .05), time.sleep(.01))[0]; plays = lambda x: x.state["onOff"] and x.state["color"]["r"] > 200 and x.state["brightness"] == 30
    assert e.state["after"] == "dark"; e.change(dict(govee=True, after=after, places={A: dict(on=True), B: dict(on=True)})); e.rig.lit = True; assert until(lambda: paint() or plays(a) and plays(b))
    e.rig.lit = False; paint(); assert e.rig.status()[1]["word"] == dict(dark="GOING DARK", before="HANDING BACK")[after] and until(lambda: paint() or e.rig.status()[1]["word"] == "OFF"); dark = lambda: [x.state["onOff"] for x in (a, b)] == [0, 0]; back = lambda: a.state == was[0] and b.state["onOff"] == 0; assert dark() if after == "dark" else back()
    e.rig.lit = True; assert until(lambda: paint() or plays(a) and plays(b)); n = len(a.log); e.rig.stop(); outputs.forget_dark(); assert (dark() and {k for k, _, _ in a.log[n:]} == {"turn"}) if after == "dark" else back()
    assert c.state == was[2] and not c.log and not outputs._read()


def test_when_windows_shuts_down(house, tmp_path, monkeypatch):
    """Exactly the messages Windows sends, to a whole running engine. When the last one is answered, Windows may close us at any moment, so the lamps have to be dark by then."""
    import ctypes
    from lights.outputs import laptop
    monkeypatch.setattr(laptop, "model", lambda: "HP Pavilion"); a, b = house("127.0.0.81"), house("127.0.0.82"); was = json.loads(json.dumps(b.state)); e = make(tmp_path); A = "AA:127.0.0.81"
    e.change(dict(scene="aurora", govee=True, places={A: dict(on=True)})); e.start(); threading.Thread(target=eng.farewell, args=(e,), daemon=True).start()
    assert until(lambda: e.window and a.state["onOff"] and a.state["brightness"] == 30) and e.status()["error"] == ""
    tell = ctypes.WinDLL("user32").SendMessageW; tell.argtypes, tell.restype = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t), ctypes.c_ssize_t
    assert tell(e.window, 0x0011, 0, 0) == 1; time.sleep(.3); assert e.is_alive() and a.state["onOff"]                    # a question is not an order
    assert tell(e.window, 0x0016, 0, 0) == 0; time.sleep(.3); assert e.is_alive() and a.state["onOff"]                    # another program said no
    start = time.monotonic(); assert tell(e.window, 0x0016, 1, 0) == 0; took = time.monotonic() - start
    assert not e.is_alive() and a.state["onOff"] == 0 and took < 4.5 and b.state == was and not b.log and not outputs._read(), took


def test_rig_starts_and_hands_back(house, tmp_path):
    a, b = house("127.0.0.41"), house("127.0.0.42"); was = [json.loads(json.dumps(x.state)) for x in (a, b)]; e = make(tmp_path); blue = np.zeros((117, 3)); blue[:, 2] = 1
    paint = lambda t=.05: (e.rig.paint(blue, 1, .01), time.sleep(t))[0]
    e.change(dict(govee=True, after="before")); e.rig.lit = True; paint(); word = lambda: e.rig.status()[1]["word"]; assert word() in ("LOOKING", "LIVE")
    assert until(lambda: paint(.01) or word() == "LIVE") and [l["on"] for l in e.rig.status()[1]["lamps"]] == [False, False] and not a.log
    e.change(dict(places={"AA:127.0.0.41": dict(on=True)})); assert until(lambda: paint(.01) or a.state["color"]["b"] > 200) and not b.log and len(e.rig.colors()) == 6 and until(lambda: paint(.01) or e.rig.colors()[2] > 200)
    e.rig.lit = False; paint(); assert word() == "HANDING BACK" and until(lambda: paint(.01) or word() == "OFF") and [x.state for x in (a, b)] == was           # lights off: back
    e.rig.lit = True; assert until(lambda: paint(.01) or a.state["color"]["b"] > 200 and a.state["brightness"] == 30); e.rig.stop(); assert [x.state for x in (a, b)] == was and not outputs.waiting()


def test_the_desk_reaches_the_lamps(house, tmp_path):
    """Range of the zone, trim of the lamp, master, blackout, and off means dark: all the way to what the lamp was told."""
    a, b = house("127.0.0.61"), house("127.0.0.62"); A, B = "AA:127.0.0.61", "AA:127.0.0.62"; was = json.loads(json.dumps(a.state)); e = make(tmp_path); red = np.zeros((117, 3)); red[:, 0] = 1; gain = [1.0]
    paint = lambda light=red: (e.rig.paint(light, gain[0], .05), time.sleep(.01))[0]; gives = lambda x: x.state["onOff"] * x.state["brightness"] / 100 * x.state["color"]["r"] / 255
    e.change(dict(govee=True, after="before", room=.4, places={A: dict(on=True), B: dict(on=True, trim=.5)})); e.rig.lit = True
    assert until(lambda: paint() or abs(gives(a) - .4) < .01 and abs(gives(b) - .2) < .01), (a.state, b.state); assert e.rig.sent["room"][1] == pytest.approx(.4 ** .5, abs=.02)
    gain[0] = .25; assert until(lambda: paint() or abs(gives(a) - .1) < .005 and abs(gives(b) - .05) < .005)
    gain[0] = .003; assert until(lambda: paint() or 0 < gives(a) < .0015); gain[0] = 0; assert until(lambda: paint() or gives(a) == gives(b) == 0); gain[0] = 1.0
    e.change(dict(room_low=.1)); assert until(lambda: paint(np.zeros((117, 3))) or abs(gives(a) - .1) < .01 and a.state["color"]["r"] > 3 * a.state["color"]["g"])          # the picture is black: the darkest, in the last color
    e.change(dict(places={B: dict(on=False)})); assert until(lambda: paint() or b.state["onOff"] == 0 and [l["dark"] for l in e.rig.status()[1]["lamps"]] == [False, True])
    e.change(dict(govee=False)); paint(); assert e.rig.status()[1]["word"] == "GOING DARK" and until(lambda: paint() or e.rig.status()[1]["word"] == "OFF") and a.state["onOff"] == b.state["onOff"] == 0
    e.change(dict(govee=True)); assert until(lambda: paint() or gives(a) > .3); e.rig.stop(); assert a.state == was and b.state["onOff"] == 0


def test_hand_back_says_what_it_did(monkeypatch, house):
    assert list(rig.hand_back()) == ["Every light around the laptop is back the way it was."]
    a = house("127.0.0.51"); was = json.loads(json.dumps(a.state)); outputs.remember("govee AA:127.0.0.51", was); outputs.remember("litra", dict(on=1)); a.state["brightness"] = 99
    monkeypatch.setattr(litra.hid, "enumerate", lambda *a: []); said = list(rig.hand_back()); assert a.state == was and said == ["Litra: no Litra Glow on USB.", "Still waiting to be put back: litra"]
