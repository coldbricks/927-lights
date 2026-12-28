"""Runs the real engine inside a web page. Whatever touches Windows, USB or the network is a stand-in; the scenes never notice."""
import json
import sys
import threading
import types
from pathlib import Path


class Anything:
    """Says yes to everything."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return self

    def __getattr__(self, name):
        return Anything()


def stand_in(name, **have):
    m = types.ModuleType(name)
    m.__dict__.update(have)
    sys.modules[name] = m


stand_in("aiohttp", web=Anything(), WSMsgType=Anything())
stand_in("lights.outputs", laptop=Anything(), forget_dark=lambda: None)
stand_in("lights.outputs.laptop", ours=lambda: True, Keyboard=Anything, Lid=Anything, Nobody=Anything)
stand_in("lights.desk", Desk=type("Desk", (Anything,), dict(painted=lambda self: None)), CHANNELS=[], private=lambda a: False)              # nor a lighting desk
stand_in("lights.rig", KINDS={}, Rig=Anything, hand_back=Anything())          # no lights around the laptop in here
import numpy as np  # noqa: E402
from lights import engine  # noqa: E402
from lights import geometry as g  # noqa: E402
from lights.inputs import Analyzer  # noqa: E402
from lights.pace import Pretend  # noqa: E402
from lights import room  # noqa: E402
from lights.shows import GROUPS, SCENES  # noqa: E402
from lights.sheet import demo_feeds, demo_tick  # noqa: E402

# Slow, but in some part of the picture they can flash more than once a second (measured over whole loops), so they are not on the calm list. test_web.py looks again.
LIVELY = {"above", "amradio", "backlightsback", "blackout77", "bowlingalley", "brainwaves", "champagneroom", "channels", "cruise", "dabaui", "diamond", "eightdifficult", "emg", "fmradio", "ghostlight", "glowglow", "graveyardcab", "harmony", "hostoutage", "laundromat", "mathtest", "modulation", "motelpool", "neon", "orbit", "prism", "redeye", "rollerparty", "slit", "snowday", "stubbedtoe", "ticket847", "uvb76", "y2k"}
LEFT_OUT = set(json.loads((Path(__file__).parent / "left_out.json").read_text()))
for group in GROUPS.values():
    for name in LEFT_OUT & set(group):
        del group[name]
for name in LEFT_OUT & set(SCENES):
    del SCENES[name]
for s in SCENES.values():
    s.wild = False                                          # on a public page the flash limit has no exceptions
STRUCK = []
_hit = SCENES["soundcheck"].hit


def _loud(self, drum, power=1.0):
    STRUCK.append([drum, power])
    _hit(self, drum, power)


SCENES["soundcheck"].hit = _loud


class Hands:
    """The visitor's keyboard, as lamp numbers."""

    def __init__(self):
        self.new, self.held = [], set()

    def off_pressed(self):
        return False

    def poll(self):
        new, self.new = self.new, []
        return new


hands, spot, lamps = Hands(), [None], Pretend()
engine.pointer = lambda: spot[0]
E = engine.Engine(Path("/tmp/state.json"), hands, types.SimpleNamespace(an=Analyzer(), wanted=threading.Event(), error=""), demo_feeds())
E.change(dict(rings=True, stay=45.0, airport="JFK", level=True))        # level: a picture with a real up and down stands upright on the slanted banner, everything else runs along it


class Around:
    """The room of the page. It is made up, but what it shows comes out of the code that drives real lights: a second keyboard, eight lamps around the desk, and the ceiling."""
    AT = 24, 66, 108, 152, 208, 252, 294, 336               # degrees around the laptop, 0 is straight ahead
    PACE = .02, .05, .20                                    # seconds between two pictures: a Keychron on USB, Govee lights over the network, Aputure lights over Bluetooth

    def __init__(self):
        self.room, self.board, self.due = room.Room(), room.OneLevel(len(room.BOARD)), [0.0] * 3
        self.room.place(self.AT)
        self.now = [np.zeros((n, 3)) for n in (len(room.BOARD), len(self.AT), 1)]

    def step(self, light, real, gain):
        ring, sky, _ = self.room.step(light, real)
        lit, hs, level = self.board(room.TO_BOARD @ np.minimum(light, 1), real)
        for k, new in enumerate((room.from_hs(hs, level) * lit[:, None] * gain, ring * gain, sky[None] * gain)):
            self.due[k] -= real
            if self.due[k] <= 0:
                self.now[k], self.due[k] = new.copy(), max(self.due[k] + self.PACE[k], 0)
        return b"".join(np.rint(255 * np.clip(a, 0, 1)).astype(np.uint8).tobytes() for a in self.now)


around = [None]


def film(name):
    """The film a scene needs, if it is one: the page fetches it first."""
    return getattr(SCENES[name], "FILE", "")


def layout():
    words = lambda h: (h.split(": ", 1)[-1] if h.startswith(("JUST ADDED", "NEW")) else h).replace("ON YOUR 5090", "ON AN RTX 5090").replace("FOR DAD", "CLASSIC CARS")
    lay = g.panel_layout()
    for k in lay["keys"]:
        k["u"] = int(g.USAGE[k["i"]])
        if k["y"] < 85:
            k["h"] = 10.0 if k["y"] < 70 else 11.2          # the two top rows are flatter than the panel draws them
        if k["u"] == 0xE0:
            k["w"] = 22.5
    more = g._NAMES | {0x47: "SCR", 0x49: "INS", 0x4B: "PGUP", 0x4D: "END", 0x4E: "PGDN"}
    lay |= dict(board=[dict(x=round(x, 1), y=round(y, 1), w=round(19.05 * w, 1), h=round(19.05 * h, 1), n=more.get(int(k), "")) for x, y, w, h, k in room.BOARD], around=Around.AT)
    return json.dumps(lay | dict(scenes=[
        dict(id=k, name=s.name, tag=s.tag, accent=[round(float(x) * 255) for x in s.accent], game=s.game, keys=s.keys, music=s.audio or s.hears, film=film(k), level=s.can_level, live=bool(s.needs), calm=bool(s.gentle or film(k)) and k not in LIVELY, group=words(h))
        for h, group in GROUPS.items() for k, s in group.items()]))


def tell(change):
    change = json.loads(change)
    if "around" in change:
        around[0] = Around() if change.pop("around") else None
    E.change(change)


def hear(sound):
    E.audio.an.feed(np.asarray(sound, np.float32))


def frame(dt, new, held, x, y):
    """One frame: the 351 and 810 bytes the laptop's lamps would hold right now. The same bytes, at the pace its USB allows. With the room on, 351 more: 108 keys, eight lamps, one ceiling."""
    hands.new += list(new)
    hands.held = set(held)
    spot[0] = (x, y) if x >= 0 else None
    demo_tick(E.feeds, E.t)
    real = min(dt, .1)
    out, lid = E.render(real)
    keys, lid = lamps.step(*E.bytes(out, lid), real)
    return keys.tobytes() + lid.tobytes() + (around[0].step(E.light(out), real, E.master.gain) if around[0] else b"")


def struck():
    new, STRUCK[:] = list(STRUCK), []
    return json.dumps(new)


def says():
    return E.scene.info if E.scene else ""
