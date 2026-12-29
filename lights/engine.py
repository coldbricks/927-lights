"""927 Lights: drives the SCAR 18 keyboard, light bar and lid as one display.

pythonw toggle.py              on / off (Ctrl+Alt+A). Off means closed: nothing keeps running
pythonw -m lights [--open]     run (a second launch only opens the panel)
python  -m lights --release    after a crash: hand the laptop's lights back to ASUS, and put the ones around it back the way they were

On any other PC, or with --no-laptop, only the lights around it play. --any-laptop is for other ROG laptops with the same lid; nobody has tried it.
"""
import asyncio
import ctypes
import ctypes.wintypes
import json
import logging
import math
import random
import sys
import threading
import time
import types
import urllib.request
import webbrowser
from pathlib import Path
import numpy as np
from aiohttp import web, WSMsgType
from lights import cuts, levels, presets
from lights.clock import nap
from lights.desk import CHANNELS, Desk, private
from lights import geometry as g
from lights import lidtext
from lights import pixels
from lights.feeds import AIRPORTS, Feeds
from lights.inputs import Audio, Keys, pointer
from lights.outputs import forget_dark
from lights.outputs import laptop as devices
from lights.pixels import LETTERS, Guard, echo, key_at
from lights.rig import KINDS, Rig, hand_back
from lights.shows import GROUPS, SCENES
from lights.shows.base import KeyRings

HERE = Path(__file__).parent
PORT = 8835
URL = f"http://127.0.0.1:{PORT}/"
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
GAMMA_KEYS, GAMMA_LID, TICK = 1.8, 1.6, 0.01
DEFAULTS = dict(scene="approach", speed=1.0, rings=True, flip=False, on=True, text="COLDBRICKS", airport="JFK",
                textall=False, hue=0.0, sat=1.0, tour=False, stay=30.0, stars=[], level=False, places={}, after="dark", boards="own", presets=[], fade=2.0, start="", along=False, letters="need", desk=False, desk_universe=11.0, dmx_universe=1.0, dmx_to="") | levels.SETTINGS | dict.fromkeys(KINDS, False) | lidtext.STYLE
LIMITS = levels.LIMITS | dict(desk_universe=(1.0, 63990.0), dmx_universe=(1.0, 63990.0), speed=(0.25, 2.5), hue=(0.0, 360.0), sat=(0.0, 1.5), stay=(8.0, 180.0), fade=(0.0, 10.0)) | lidtext.RANGES
CHOICES = dict(after=("dark", "before"), boards=("own", "dark"), scene=SCENES, airport=AIRPORTS, font=lidtext.FONTS, fx=lidtext.EFFECTS, motion=lidtext.MOTIONS, letters=LETTERS)
SWITCHES = ("rings", "flip", "on", "dark", "desk", "textall", "slant", "sharp", "caps", "tour", "level", "along", *KINDS)
FACTORY = {k: v for k, v in DEFAULTS.items() if k not in {"scene", "on", "dark", "text", "airport", "stars", "places", "presets", "desk", "desk_universe", "dmx_universe", "dmx_to", *KINDS}}              # not what is yours: your words, your room, your presets
TURN = .7                       # seconds from one view of the lid to the other: along the banner, level with the laptop
log = logging.getLogger("lights")


METERS = 2 * len(levels.ZONES) + 1


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def place(p):
    """One lamp in the room: where it is around the laptop, whether it plays, how much it gets against the others, and what you call it."""
    return ({"at": round(p["at"] % 360, 1)} if number(p.get("at")) else {}) | ({"trim": round(min(max(p["trim"], 0), 2), 2)} if number(p.get("trim")) else {}) | ({"on": p["on"]} if isinstance(p.get("on"), bool) else {}) | (
        {"name": "".join(ch for ch in p["name"] if ch.isprintable())[:24]} if isinstance(p.get("name"), str) else {})


def clean(change):
    """Keep only known settings with sane values."""
    out = {}
    for k, v in change.items():
        if k in LIMITS and number(v):
            out[k] = min(max(float(v), LIMITS[k][0]), LIMITS[k][1])
        elif k in SWITCHES and isinstance(v, bool):
            out[k] = v
        elif k in CHOICES and isinstance(v, str) and v in CHOICES[k]:
            out[k] = v
        elif k == "text" and isinstance(v, str):
            out[k] = "".join(ch for ch in v if ch.isprintable())[:60]
        elif k == "dmx_to" and isinstance(v, str) and (not v.strip() or private(v.strip())):
            out[k] = v.strip()                              # only an address in your own house
        elif k == "stars" and isinstance(v, list):
            out[k] = [name for name in SCENES if name in v]
        elif k == "places" and isinstance(v, dict):
            out[k] = {i[:80]: place(p) for i, p in list(v.items())[:100] if isinstance(p, dict)}
        elif k == "start" and isinstance(v, str):
            out[k] = v[:40]
        elif k == "presets":
            out[k] = presets.clean(v, clean)
    return out


def merge(state, change):
    """The panel sends one lamp at a time, and a preset only knows whether one plays: the rest of it stays."""
    old = state["places"]
    return change | dict(places=old | {i: old.get(i, {}) | p for i, p in change["places"].items()}) if "places" in change else change


def recolor(rgb, hue, sat):
    """Turn every color around the wheel by `hue` degrees, keeping its brightness; sat 0 is black and white."""
    a, gray = math.radians(hue), np.array([.299, .587, .114])
    c, s, third = math.cos(a), math.sin(a), 1 / 3
    k = third * (1 - c)
    q = math.sqrt(third) * s
    turn = np.array([[c + k, k - q, k + q], [k + q, c + k, k - q], [k - q, k + q, c + k]])
    out = rgb @ turn.T
    light = (out @ gray)[:, None]
    return np.clip(light + (out - light) * sat, 0, 1)


class Engine(threading.Thread):
    def __init__(self, state_file=HERE.parent / "state.json", keys=None, audio=None, feeds=None):
        super().__init__(daemon=True)
        self.window = None                                  # the one farewell() makes
        self.file, self.state = state_file, dict(DEFAULTS)
        try:
            self.state |= clean(json.loads(state_file.read_text()))
        except (OSError, ValueError, AttributeError):
            pass
        self.state |= merge(self.state, self.find(self.state["start"]) or {})                     # how it starts, if you picked something for that
        self.state |= dict(on=True, dark=False, master=self.state["master"] or 1.0)              # starting it means wanting the lights
        if SCENES[self.state["scene"]].private:
            self.state["scene"] = DEFAULTS["scene"]
        self.public = self.state["scene"]                   # what the lights open with next time: never a private scene
        self.saved = dict(self.state)                        # what goes into the file: everything you set, and nothing a lighting desk did
        self.keys, self.audio, self.feeds = keys or Keys(), audio or Audio(), feeds or Feeds()
        self.kb = self.lid = None
        self.laptop = devices.ours()                        # if not, only the lights around it play
        self.dimmer = devices.Dimmer() if self.laptop else None
        self.own, self.looked, self.others = None, 0.0, 1.0  # the step of the keyboard's own dimmer, when we looked, and what it leaves for everything else
        self.faders = levels.Faders(self.state)             # where they really are: a preset takes its time
        self.rig = Rig(self.state, self.faders)             # whatever else plays along
        self.master, self.range = levels.Master(self.faders), levels.Range()
        self.undo, self.tired = {}, False                   # what the last preset changed, and: is it bedtime?
        self.desk = Desk(self.moved)                        # a lighting desk that may run all this
        self.rings, self.scene, self.scene_id, self.words = KeyRings(), None, None, lidtext.Words()
        self.t, self.last, self.cut = 0.0, None, None
        self.level, self.turn = False, None                 # is the lid drawn level right now; the old picture while it changes
        self.shown, self.touched, self.empty, self.deck = 0.0, 99.0, 0.0, []             # TOUR's clocks, in real seconds
        self.guards = Guard(np.ones((g.N, 3))), Guard(g.LID_MASK)
        self.preview, self.cost, self.error = bytes(3 * g.N + g.LID_N + METERS), 0.0, ""
        self.quit, self.leaving = threading.Event(), None
        self.panels = set()                                 # open panels: (event loop, "new frame" event, how many frames to skip)
        self.silent, self.carry, self.lift = 0.0, 0.0, 1.0  # seconds since a caption was left out, how much of the keys' light the lid shows instead, and how much that is raised
        self.taps = []                                      # places touched from outside, as if a key had been pressed there
        self.lock = threading.RLock()

    def moved(self, change):
        """A lighting desk moved a fader. That counts now, but it is not what the lights start with next time."""
        if change.pop("ring", False):
            self.taps = [*self.taps, int(key_at(200, 122))][-8:]
        self.change(change, keep=False)

    def change(self, change, keep=True, fade=0):
        """fade: seconds the faders take. By hand they are there at once."""
        with self.lock:
            change = merge(self.state, clean(change))
            self.state |= change
            self.faders.take({k: v for k, v in change.items() if not fade or k not in levels.LIMITS})
            if fade:
                self.faders.fade({k: v for k, v in change.items() if k in levels.LIMITS}, fade)
            self.saved |= change if keep else {}
            if keep and "scene" in change and not SCENES[change["scene"]].private:
                self.public = change["scene"]
            if not keep:
                return
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.saved | dict(scene=self.public), indent=1))
            tmp.replace(self.file)

    def find(self, which):
        """What a preset sets. "factory" is every setting that is not yours."""
        return FACTORY if which == "factory" else presets.find(self.state, which)

    def play(self, which, fade=None):
        """One of the presets. "undo" is how it was before the last one, and then the other way round."""
        with self.lock:
            keep = self.undo if which == "undo" else self.find(which)
            if not keep:
                return False
            keep = dict(dark=False) | keep                  # whoever picks a preset wants to see it
            places = self.state["places"]
            self.undo = {k: self.state[k] for k in keep if k != "places"} | ({"places": {i: dict(on=places.get(i, {}).get("on", False), trim=places.get(i, {}).get("trim", 1.0)) for i in keep["places"]}} if "places" in keep else {})
            self.bedtime(0)
            self.change(keep, fade=self.state["fade"] if fade is None else min(max(fade, 0), 600))
            return True

    def save(self, text, parts=(), which=None):
        """One more of your own, the way it is now. The same name again, or its id, means that one."""
        with self.lock:
            old = next((p for p in self.state["presets"] if p["id"] == which), None)
            made = presets.new(self.state, old["name"], parts or old["parts"]) if old else presets.new(self.state, text, parts)
            rest = [p for p in self.state["presets"] if p["id"] != made["id"]]
            if len(rest) >= presets.MOST:
                return False
            at = next((n for n, p in enumerate(self.state["presets"]) if p["id"] == made["id"]), len(rest))
            self.change(dict(presets=[*rest[:at], made, *rest[at:]]))
            return True

    def rename(self, which, text):
        self.change(dict(presets=[p | dict(name=presets.name(text) or p["name"]) if p["id"] == which else p for p in self.state["presets"]]))

    def forget(self, which):
        self.change(dict(presets=[p for p in self.state["presets"] if p["id"] != which]) | (dict(start="") if self.state["start"] == which else {}))

    def bedtime(self, minutes):
        """Everything sinks to black over this many minutes. Then the show is over, and all of it stays dark. 0: not yet, and the light comes back."""
        with self.lock:
            self.tired = minutes > 0
            self.faders.fade(dict(rest=0.0), 60 * minutes) if self.tired else self.faders.fade(dict(rest=1.0), 2.0)

    def render(self, dt):
        """One frame: (117, 3) and (810,) floats, 0..1, before brightness."""
        s = self.state
        if s["scene"] != self.scene_id:
            self.scene, self.scene_id, self.t = SCENES[s["scene"]](), s["scene"], 0.0       # every story starts at its beginning
            self.shown = self.empty = 0.0
            self.cut = cuts.Cut(self.last, self.scene.accent, self.cut and self.cut.kind) if self.last else None
            self.level, self.turn = s["level"] and self.scene.can_level, None
            self.listen(True)
        if self.level != (s["level"] and self.scene.can_level):
            self.level, self.turn = not self.level, [self.last[1], 0.0] if self.last else None
        real, dt = dt, dt * s["speed"]
        with self.lock:                                     # a finger on a fader counts more than a fade
            self.faders.step(real)
        self.master.step(self.faders, real)
        self.t += dt
        rings = (s["rings"] or s["scene"] == "shock") and not self.scene.game and not self.scene.solo
        self.feeds.traffic.airport = self.feeds.weather.airport = s["airport"]
        lidtext.use(s)
        text = s["text"].strip() or "COLDBRICKS"
        text = text.upper() if s["caps"] else text
        taps, self.taps = self.taps, []
        c = types.SimpleNamespace(t=self.t, dt=dt, real=real, audio=self.audio.an, text=text, feeds=self.feeds,
                                  hits=self.keys.poll() + taps if rings or self.scene.keys else [], held=self.keys.held,
                                  mouse=pointer() if self.scene.mouse else None, clock=time.time(), level=self.level)
        pixels.allowed[0], before = LETTERS[s["letters"]], pixels.hidden[0]
        out, lid = self.scene.step(c)
        self.silent = 0.0 if pixels.hidden[0] != before else self.silent + real
        gap = self.silent < .1 and np.clip(lid, 0, 1)[g.LID_MASK].mean() < .02            # a caption would be here, and nothing else is
        self.carry += (gap - self.carry) * (1 - math.exp(-real / .4))
        if self.carry > .01:
            glow = echo(np.clip(out, 0, 1))
            self.lift += (min(max(.5 / max(glow.max(), .1), .7), 3) - self.lift) * (1 - math.exp(-real / 1.2))              # a very dark show gets a little more
            lid = np.maximum(lid, self.carry * np.minimum(self.lift * glow, .75))
        if s["textall"] and s["scene"] != "bricks":
            lid = self.words.draw(dt, text)
        if rings:
            out, lid = self.rings.apply(c, out, lid, self.scene.accent, self.scene.gentle)
        out, lid = np.clip(out, 0, 1), np.clip(lid, 0, 1)
        if painted := self.desk.painted():                  # a lighting desk draws every lamp itself
            out, lid = painted[0] ** (1 / GAMMA_KEYS), np.zeros_like(lid)
            lid[g.LID_V, g.LID_U] = painted[1] ** (1 / GAMMA_LID)
        if self.turn:
            old, k = self.turn
            k = self.turn[1] = k + real / TURN
            w = k * k * (3 - 2 * k) if k < 1 else 1.0
            lid = old * (1 - w) + lid * w
            self.turn = self.turn if k < 1 else None
        if self.cut and self.cut.k < 1:
            out, lid = self.cut(real, out, lid)
        plain, (k, up) = (out, lid), (levels.steepness(self.faders, z) for z in ("keys", "lid"))
        out, lid = levels.steeper(out, k), lid if up == 1 else lid ** up
        if not self.scene.wild:
            out, lid = self.guards[0](out, real), self.guards[1](lid, real)
        self.last = (out, lid) if k == up == 1 else plain  # the next show fades in over this one, and gets the contrast again
        self.tour(real, bool(c.hits or c.held))
        if s["hue"] % 360 or s["sat"] != 1:
            out = recolor(out, s["hue"], s["sat"])
        flat = (lid[::-1, ::-1] if s["flip"] else lid)[g.LID_V, g.LID_U]
        return out, flat

    def bytes(self, out, lid):
        """What the lamps themselves get: after their curve, the show's punch, the range of their zone and the master."""
        (low, high), gain = levels.span(self.faders, "lid"), 255 * self.master.gain
        return (np.rint(gain * np.minimum(self.range(out ** GAMMA_KEYS * self.scene.punch, *levels.span(self.faders, "keys")), 1)).astype(np.uint8),
                np.rint(gain * self.others * (low + (high - low) * lid ** GAMMA_LID)).astype(np.uint8))

    def watch(self, real):
        """The keyboard has a dimmer of its own, on Fn+F2 and Fn+F3, and it sits behind everything we send. We only look which step it is on, and the lid and the lamps go along if you want that."""
        self.looked += real
        if self.dimmer and self.looked > .1:
            self.looked, self.own = 0.0, self.dimmer.step()
        want = 1.0 if self.own is None or not self.state["along"] else self.own / self.dimmer.FULL
        self.others += (want - self.others) * (1 - math.exp(-real / levels.Master.GLIDE))
        self.others = want if abs(want - self.others) < 1e-4 else self.others

    def light(self, out):
        """The keys as light, 0..1, before anybody turned it down."""
        return np.minimum(out ** GAMMA_KEYS * self.scene.punch, 1)

    def meters(self, keys, lid):
        """What every zone sends out right now: average and peak, a byte each, then the master. Not what it should be: what the lamps got."""
        own = 1 if self.own is None else self.own / self.dimmer.FULL
        sent = dict(keys=levels.meter(own * keys.max(1) / 255), lid=levels.meter(lid / 255)) | self.rig.sent
        return bytes(round(255 * min(v, 1)) for v in (*(v for z in levels.ZONES for v in sent.get(z, (0, 0))), math.sqrt(self.master.gain)))

    def listen(self, on):
        """Speakers and live feeds run only for the scene on screen, and only while the lights are on."""
        (self.audio.wanted.set if on and (self.scene.audio or self.scene.hears) else self.audio.wanted.clear)()
        self.feeds.want(self.scene.needs + self.scene.likes if on else ())

    def pool(self):
        """What may come up by itself: your stars, or everything that is not private."""
        return [n for n in SCENES if n in self.state["stars"]] or [n for n, s in SCENES.items() if not s.private]

    def next_scene(self):
        names, order = self.pool(), list(SCENES)
        here = order.index(self.state["scene"])
        self.change(dict(scene=next((n for n in names if order.index(n) > here), names[0])))

    def deal(self):
        """The next card of a shuffled deck: nothing repeats until everything has played."""
        pool, here = self.pool(), self.state["scene"]
        self.deck = [n for n in self.deck if n in pool]
        if not self.deck:
            self.deck = random.sample(pool, len(pool))
            if self.deck[0] == here:
                self.deck.append(self.deck.pop(0))
        return self.deck.pop(0)

    def stay(self):
        """How long TOUR holds this scene. A story gets to finish."""
        return max(self.state["stay"], min(getattr(self.scene, "LOOP", 0), 75))

    def tour(self, real, touched):
        """Moves on by itself. A game you are playing waits for you, and a scene with nothing to show (no music, no data) is skipped."""
        self.shown += real
        self.touched = 0.0 if touched else self.touched + real
        if not self.state["tour"]:
            return
        sc, feeds = self.scene, self.feeds.all()
        nothing = (sc.audio and self.audio.an.level < 1e-3) or any(not feeds[n].at for n in sc.needs)
        self.empty = self.empty + real if nothing else 0.0
        playing = sc.game and self.touched < 10 and self.shown < 120
        if (self.shown > self.stay() and not playing) or self.empty > 8:
            self.shown = self.empty = 0.0
            name = self.deal()
            if name != self.state["scene"]:
                self.change(dict(scene=name))

    def lights(self, on):
        self.rig.lit = on
        if on and self.kb is None:
            self.kb, self.lid = (devices.Keyboard(), devices.Lid()) if self.laptop else (devices.Nobody(), devices.Nobody())
            self.kb.start(), self.lid.start()
            if self.scene:
                self.listen(True)
        elif not on and self.kb is not None:
            self.rig.settle()                               # the lamps end together with the keyboard, not after it
            self.kb.dark = self.state["boards"] == "dark"
            self.kb.stop(), self.lid.stop()
            self.kb = self.lid = None
            self.listen(False)
            self.preview = bytes(3 * g.N + g.LID_N + METERS)

    def run(self):
        forget_dark()                                       # an earlier run left them dark because you wanted it
        prev, n = time.perf_counter(), 0
        due = prev
        while not self.quit.is_set():
            now = time.perf_counter()
            try:
                # Windows takes ~3 s to act on a shortcut's hotkey. Go dark at once; toggle.py then arrives and closes us.
                if self.leaving is None and self.keys.off_pressed():
                    self.leaving = now
                if self.leaving is not None and now - self.leaving > 10:
                    break                                   # it never came, so close ourselves
                self.lights(self.state["on"] and self.leaving is None)
                self.desk.want(self.state["desk"] and self.kb is not None, self.state["desk_universe"])
                if self.kb is None:                         # lights off: do nothing at all
                    self.rig.settle()
                    self.quit.wait(.15)
                    prev = due = time.perf_counter()
                    continue
                real = min(now - prev, .1)
                out, lid = self.render(real)
                self.kb.frame, self.lid.frame = keys, banner = self.bytes(out, lid)
                self.watch(real)
                self.rig.paint(self.light(out), self.master.gain * self.others, real, keys, banner)
                self.preview = np.rint(255 * out).astype(np.uint8).tobytes() + np.rint(255 * lid).astype(np.uint8).tobytes() + self.rig.colors() + self.meters(keys, banner)
                self.error, n = "", n + 1
                if self.tired and not self.faders["rest"]:  # bedtime is over. Tonight nothing goes back to white, whatever the switches say
                    self.state |= dict(after="dark", boards="dark")
                    break
                for loop, fresh, every in tuple(self.panels):
                    if n % every == 0:
                        loop.call_soon_threadsafe(fresh.set)
            except Exception as e:                          # one bad frame must not strand the lights
                if str(e) != self.error:
                    log.exception("render")
                self.error = str(e)
                nap(.2)
            prev = now
            done = time.perf_counter()
            self.cost = self.cost * .98 + (done - now) * 1000 * .02
            due = max(due + TICK, done)
            nap(due - done)
        self.lights(False)
        self.rig.stop()
        forget_dark()

    def status(self):
        kb, lid = self.kb, self.lid
        live = [f.error for n, f in self.feeds.all().items() if self.scene and n in self.scene.needs]
        errors = [e for e in (self.error, kb and kb.error, lid and lid.error, self.scene and self.scene.audio and self.audio.error, *live) if e]
        said = [self.scene.info, f"tour: next in {max(self.stay() - self.shown, 0):.0f} s" if self.state["tour"] else ""] if self.scene and kb else []
        info = "  |  ".join(s for s in said if s)
        rest = self.faders.way.get("rest", (0, 0))[1] if self.tired else 0
        return dict(state={k: v for k, v in self.state.items() if k != "presets"}, presets=presets.every(self.state), undo=bool(self.undo), bedtime=math.ceil(rest), fading=any(k in levels.LIMITS for k in tuple(self.faders.way)), kb=round(kb.fps) if kb else 0, lid=round(lid.fps) if lid else 0,
                    ms=round(self.cost, 2) if kb else 0, laptop=self.laptop, own=self.own, info=info, error=" / ".join(errors), room=self.rig.status(), desk=self.desk.status())


def hotkeys(engine):
    """Ctrl+Alt+N = next scene, while the engine runs. (Ctrl+Alt+A lives on the Start menu shortcut.)"""
    user, msg = ctypes.windll.user32, ctypes.wintypes.MSG()
    for _ in range(20):                                     # off and on again at once: the one before still has it, until the room is dark
        if user.RegisterHotKey(None, 1, 0x4003, ord("N")):  # Ctrl + Alt, no auto-repeat
            break
        nap(1)
    else:
        log.warning("Ctrl+Alt+N is taken by another program")
        return
    while user.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        if msg.message == 0x0312:
            engine.next_scene()


def farewell(engine):
    """Windows shuts down or you sign out: the show ends first, so no lamp stays on in its last color. Only a window is told about that, so here is one that nobody sees."""
    w, user, kernel = ctypes.wintypes, ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    Heard = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    user.DefWindowProcW.argtypes, user.DefWindowProcW.restype = (w.HWND, w.UINT, w.WPARAM, w.LPARAM), ctypes.c_ssize_t
    user.CreateWindowExW.argtypes = w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, *[ctypes.c_int] * 4, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID
    user.CreateWindowExW.restype, kernel.GetModuleHandleW.restype = w.HWND, w.HMODULE

    class Kind(ctypes.Structure):                           # Windows calls it WNDCLASSW
        _fields_ = [("style", w.UINT), ("heard", Heard), ("more", ctypes.c_int), ("extra", ctypes.c_int), ("module", w.HINSTANCE), ("icon", w.HANDLE),
                    ("cursor", w.HANDLE), ("brush", w.HANDLE), ("menu", w.LPCWSTR), ("name", w.LPCWSTR)]

    @Heard
    def heard(window, message, value, more):
        if message == 0x0011:                               # WM_QUERYENDSESSION: any objections? None
            return 1
        if message == 0x0016:                               # WM_ENDSESSION. value 0: another program objected, so the show goes on
            if value:
                engine.quit.set()
                engine.join(4.5)                            # after 5 s Windows would ask whether to close us anyway
            return 0
        return user.DefWindowProcW(window, message, value, more)

    kernel.SetProcessShutdownParameters(0x3FF, 0)           # first in line, while the apps that pass our colors on are still there
    kind = Kind(heard=heard, module=kernel.GetModuleHandleW(None), name=f"lights927 {time.perf_counter_ns()}")
    engine.window = user.RegisterClassW(ctypes.byref(kind)) and user.CreateWindowExW(0, kind.name, "927 Lights", 0, 0, 0, 0, 0, None, None, kind.module, None)
    if not engine.window:
        log.warning("Windows gave us no window, so a shutdown will not switch the lamps off")
        return
    msg = w.MSG()
    while user.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        user.DispatchMessageW(ctypes.byref(msg))


@web.middleware
async def local_only(request, handler):
    """The preview shows key presses, so only our own page may talk to this server."""
    origin = request.headers.get("Origin")
    if request.host not in HOSTS or (origin and origin.removeprefix("http://") not in HOSTS):
        raise web.HTTPForbidden()
    if (request.method == "POST" or request.path == "/ws") and request.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
        raise web.HTTPForbidden()
    return await handler(request)


def make_app(engine):
    app = web.Application(middlewares=[local_only], client_max_size=4096)
    async def page(r):
        return web.FileResponse(HERE / "panel.html", headers={"Cache-Control": "no-store"})

    async def layout(r):
        scenes = [dict(id=k, name=s.name, tag=s.tag, accent=[round(float(x) * 255) for x in s.accent], game=s.game, private=s.private, level=s.can_level, group=heading)
                  for heading, group in GROUPS.items() for k, s in group.items()]
        return web.json_response(g.panel_layout() | dict(
            scenes=scenes, limits=LIMITS, defaults={k: DEFAULTS[k] for k in LIMITS}, zones=[dict(id=z, name=n, top=top) for z, (n, top, _) in levels.ZONES.items()], channels=CHANNELS, airports=sorted(AIRPORTS), effects=lidtext.EFFECTS, motions=lidtext.MOTIONS, style=lidtext.STYLE,
            fonts=[dict(id=k, name=v[0], css=v[3]) for k, v in lidtext.FONTS.items()]))

    async def told(r):
        try:
            body = await r.json()
        except ValueError:
            raise web.HTTPBadRequest()
        if not isinstance(body, dict):
            raise web.HTTPBadRequest()
        return body

    async def update(r):
        engine.change(await told(r))
        return web.json_response(engine.status())

    async def preset(r):
        """{"play": id, "fade": seconds}, {"save": name, "parts": [...]}, {"update": id}, {"rename": id, "name": name} or {"forget": id}"""
        b = await told(r)
        what, which = next(((k, b[k]) for k in ("play", "save", "update", "rename", "forget") if isinstance(b.get(k), str)), ("", ""))
        own, parts = which in [p["id"] for p in engine.state["presets"]], b.get("parts") if isinstance(b.get("parts"), list) else ()
        if what == "play" and engine.play(which, b["fade"] if number(b.get("fade")) else None) or what == "save" and engine.save(which, parts) or what == "update" and own and engine.save("", parts, which):
            return web.json_response(engine.status())
        if not own or what not in ("rename", "forget"):
            raise web.HTTPBadRequest(text="No such preset, or there are too many")
        engine.rename(which, b.get("name", "")) if what == "rename" else engine.forget(which)
        return web.json_response(engine.status())

    async def bedtime(r):
        """{"minutes": 20}. Zero: not yet."""
        minutes = (await told(r)).get("minutes")
        if not number(minutes) or not 0 <= minutes <= 600:
            raise web.HTTPBadRequest()
        engine.bedtime(minutes)
        return web.json_response(engine.status())

    async def own(r):
        """{"step": 0 to 3}: presses Fn+F2 or Fn+F3 until the keyboard is there"""
        step = (await told(r)).get("step")
        if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step <= 3 or not engine.dimmer:
            raise web.HTTPBadRequest(text="No keyboard with a dimmer of its own here, or no such step")
        try:
            engine.own = await asyncio.to_thread(engine.dimmer.set, step)
        except OSError as e:
            raise web.HTTPBadGateway(text=str(e))
        return web.json_response(engine.status())

    async def tap(r):
        """Touch the picture: x and y, 0..1, from the upper left key to the lower right one. A ring goes out from there."""
        try:
            b = await r.json()
            x, y = float(b["x"]), float(b["y"])
        except (ValueError, KeyError, TypeError):
            raise web.HTTPBadRequest()
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            raise web.HTTPBadRequest()
        engine.taps = [*engine.taps, int(key_at(26 + 350 * x, 66 + 116 * y))][-8:]
        return web.json_response(dict(ok=True))

    async def stop(r):
        engine.quit.set()
        asyncio.get_running_loop().call_later(.3, app["done"].set)
        return web.json_response(dict(ok=True))

    async def ws(r):
        sock = web.WebSocketResponse(heartbeat=20, compress=False)
        await sock.prepare(r)

        async def push():
            told = 0.0
            while not sock.closed:
                # The render thread paces this. asyncio.sleep(.01) returns at once on Windows and would spin a whole core.
                try:
                    await asyncio.wait_for(fresh.wait(), .4)
                except asyncio.TimeoutError:
                    pass                                    # lights off: just keep the status current
                fresh.clear()
                await sock.send_bytes(engine.preview)
                if time.monotonic() - told > .25:
                    told = time.monotonic()
                    await sock.send_json(engine.status())
        fresh = asyncio.Event()
        me = asyncio.get_running_loop(), fresh, 1 if r.query.get("every") == "1" else 2          # 100 pictures a second, or 50
        engine.panels.add(me)
        task = asyncio.create_task(push())
        try:
            async for m in sock:
                if m.type == WSMsgType.ERROR:
                    break
        finally:
            engine.panels.discard(me)
            task.cancel()
        return sock

    app.router.add_get("/", page)
    app.router.add_get("/layout", layout)
    app.router.add_get("/ws", ws)
    app.router.add_post("/set", update)
    app.router.add_post("/preset", preset)
    app.router.add_post("/bedtime", bedtime)
    app.router.add_post("/own", own)
    app.router.add_post("/tap", tap)
    app.router.add_post("/stop", stop)
    return app


async def serve(engine):
    app = make_app(engine)
    app["done"] = asyncio.Event()
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", PORT).start()     # fails here if already running, before lights are touched
    engine.audio.start()
    engine.feeds.start()
    engine.desk.start()
    engine.start()
    for listener in (hotkeys, farewell):
        threading.Thread(target=listener, args=(engine,), daemon=True).start()
    if "--open" in sys.argv:
        webbrowser.open(URL)
    try:
        stopped = asyncio.create_task(app["done"].wait()), asyncio.create_task(asyncio.to_thread(engine.join))
        await asyncio.wait(stopped, return_when=asyncio.FIRST_COMPLETED)
    finally:
        engine.quit.set()
        await runner.cleanup()                              # first, so the next Ctrl+Alt+A can start a new one while the room still goes dark
        await asyncio.to_thread(engine.join, 12)


def main():
    if "--release" in sys.argv:
        for d in (devices.Keyboard(), devices.Lid()) if devices.ours() else ():
            h = d.open()
            d.release(h)
            h.close()
            print(f"{type(d).__name__} handed back to ASUS.")
        print(*hand_back(), sep="\n")
        return
    logging.basicConfig(filename=HERE.parent / "lights.log", level=logging.WARNING, format="%(asctime)s %(message)s")
    try:
        asyncio.run(serve(Engine()))
    except OSError:
        try:
            urllib.request.urlopen(URL, timeout=2).close()
            webbrowser.open(URL)
        except OSError:
            log.exception("could not start")
            raise


if __name__ == "__main__":
    main()
