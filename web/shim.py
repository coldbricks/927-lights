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
stand_in("devices", Keyboard=Anything, Lid=Anything)
import numpy as np  # noqa: E402
import engine  # noqa: E402
import geometry as g  # noqa: E402
from inputs import Analyzer  # noqa: E402
from scenes import GROUPS, SCENES  # noqa: E402
from sheet import demo_feeds, demo_tick  # noqa: E402

# Slow, but in some part of the picture they can flash more than once a second (measured over whole loops), so they are not on the calm list. test_web.py looks again.
LIVELY = {"above", "amradio", "backlightsback", "blackout77", "bowlingalley", "brainwaves", "champagneroom", "channels", "cruise", "dabaui", "diamond", "emg", "fmradio", "ghostlight", "glowglow", "graveyardcab", "harmony", "hostoutage", "laundromat", "mathtest", "modulation", "motelpool", "neon", "orbit", "prism", "redeye", "rollerparty", "slit", "snowday", "stubbedtoe", "ticket847", "uvb76", "y2k"}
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


hands, spot = Hands(), [None]
engine.pointer = lambda: spot[0]
E = engine.Engine(Path("/tmp/state.json"), hands, types.SimpleNamespace(an=Analyzer(), wanted=threading.Event(), error=""), demo_feeds())
E.change(dict(rings=True, stay=45.0, airport="JFK", level=True))        # level: a picture with a real up and down stands upright on the slanted banner, everything else runs along it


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
    return json.dumps(lay | dict(scenes=[
        dict(id=k, name=s.name, tag=s.tag, accent=[round(float(x) * 255) for x in s.accent], game=s.game, keys=s.keys, music=s.audio or s.hears, film=film(k), level=s.can_level, live=bool(s.needs), calm=bool(s.gentle or film(k)) and k not in LIVELY, group=words(h))
        for h, group in GROUPS.items() for k, s in group.items()]))


def tell(change):
    E.change(json.loads(change))


def hear(sound):
    E.audio.an.feed(np.asarray(sound, np.float32))


def frame(dt, new, held, x, y):
    """One frame: 351 bytes of key colors, 117 of extra punch, 810 of lid. All before the lamps' own curve."""
    hands.new += list(new)
    hands.held = set(held)
    spot[0] = (x, y) if x >= 0 else None
    demo_tick(E.feeds, E.t)
    out, lid = E.render(min(dt, .1))
    punch = np.broadcast_to(np.asarray(E.scene.punch, float).reshape(-1, 1) if np.ndim(E.scene.punch) else E.scene.punch, (g.N, 1))
    return np.rint(255 * np.concatenate([out.ravel(), np.clip(punch.ravel() / 4, 0, 1), lid])).astype(np.uint8).tobytes()


def struck():
    new, STRUCK[:] = list(STRUCK), []
    return json.dumps(new)


def says():
    return E.scene.info if E.scene else ""
