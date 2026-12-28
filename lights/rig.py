"""Everything around the laptop: which of it is wanted, which of it is there, and what each light gets to see.

The engine calls paint() for every frame and never waits for a light: every kind has a thread of its own, and hands back on that thread too.
Nothing here is on until you switch it on, and a lamp only plays when you picked it: the ones in the bedroom stay out of it.
"""
import time
import numpy as np
from lights import room
from lights.outputs import waiting
from lights.outputs.amaran import Amaran
from lights.outputs.govee import Govee
from lights.outputs.keychron import Keychron
from lights.outputs.litra import Litra

KINDS = dict(keychron=("KEYCHRON", "Q6 Max, on USB. Every key plays what the same key on the laptop does.", Keychron),
             govee=("GOVEE", "Lights around you, over your own network. The laptop's light bar, only bigger.", Govee),
             sky=("SKY", "Aputure and amaran lights at the ceiling, through amaran Desktop. The sky over the picture.", Amaran),
             litra=("LITRA GLOW", "The light that points at you. As warm as the show, and dim unless you say otherwise.", Litra))
MANY = "govee", "sky"                                       # kinds that are many lamps, picked one by one
LATE = 15.0                                                 # seconds without a word from a light before the panel says so


class Rig:
    def __init__(self, state):
        self.state = state                                  # the engine's settings. Only read here
        self.running, self.leaving = {}, {}                 # kind -> output
        self.lit = False                                    # are the lights on at all?
        self.room, self.shown = room.Room(), {}             # light -> its color right now

    def settle(self):
        """Bring what runs in line with what is wanted. An output that is still handing back gets to finish first."""
        if self.leaving:
            self.leaving = {k: o for k, o in self.leaving.items() if o.is_alive()}
        for kind, (_, _, make) in KINDS.items():
            want, now = self.lit and self.state[kind], self.running.get(kind)
            if want and now is None and kind not in self.leaving:
                self.running[kind] = make()
                self.running[kind].start()
            elif not want and now is not None:
                self.leaving[kind] = self.running.pop(kind)
                self.leaving[kind].leave()

    def stop(self, wait=8.0):
        """Hand everything back. All at once, so it takes as long as the slowest light."""
        out, end = [*self.running.values(), *self.leaving.values()], time.monotonic() + wait
        self.running, self.leaving, self.lit = {}, {}, False
        for o in out:
            o.leave()
        for o in out:
            o.stop(max(end - time.monotonic(), .1))

    def lamps(self, kind):
        """Every lamp of a kind: {id: (where it is around the laptop, in degrees, and whether it plays)}. A new one gets a free place on the ring and does not play yet."""
        o, places = self.running.get(kind), self.state["places"]
        ids = sorted(o.lights) if o else []
        return {i: (places.get(i, {}).get("at", (30 + 360 * n / len(ids)) % 360), places.get(i, {}).get("on", False)) for n, i in enumerate(ids)}

    def paint(self, light, bright, real):
        """light: (117, 3), linear, 0..1: what the laptop shows right now. bright: the KEYS slider."""
        self.settle()
        on, s = self.running, self.state
        if not on:
            self.shown = {}
            return
        if "keychron" in on:
            on["keychron"].frame = room.TO_BOARD @ np.minimum(light * bright, 1)
        if len(on) == ("keychron" in on):
            self.shown = {}
            return
        around = {i: at for i, (at, plays) in self.lamps("govee").items() if plays}
        self.room.place(around.values())
        ring, sky, face = self.room.step(light, real)
        shown = dict(zip(around, ring))
        if "govee" in on:
            on["govee"].level = s["room"]
            on["govee"].frame = {i: np.rint(255 * c).astype(int).tolist() for i, c in shown.items()}
        if "sky" in on:
            hue, sat, level = room.to_hsi(sky)
            up = [i for i, (_, plays) in self.lamps("sky").items() if plays]
            on["sky"].frame = {i: (hue, sat, 1000 * level * s["ceiling"]) for i in up}
            shown |= {i: sky for i in up}
        if "litra" in on:
            level, kelvin = room.to_white(face)
            on["litra"].frame = level * s["face"], kelvin
        self.shown = shown

    def colors(self):
        """What the lamps show right now, three bytes each, in the order of status()."""
        return b"".join(bytes(np.rint(255 * np.clip(self.shown.get(i, room.DARK), 0, 1) ** .55).astype(np.uint8)) for kind in MANY for i in self.lamps(kind))

    def status(self):
        """For the panel: one entry for every kind, with its lamps."""
        out, now, names = [], time.time(), self.state["places"]
        for kind, (name, about, _) in KINDS.items():
            o = self.running.get(kind)
            word = ("HANDING BACK" if kind in self.leaving else "OFF") if o is None else "NOT THERE" if o.error else "LOOKING" if not o.seen else "LATE" if now - o.seen > LATE else "LIVE"
            out.append(dict(id=kind, name=name, about=about, on=bool(self.state[kind]), word=word, note=o.error if o else "", seen=o.seen if o else 0, many=kind in MANY, lamps=[
                dict(id=i, name=names.get(i, {}).get("name") or o.lights[i]["name"], at=at, on=plays, late=now - o.lights[i]["seen"] > LATE, seen=o.lights[i]["seen"]) for i, (at, plays) in self.lamps(kind).items()] if kind in MANY else []))
        return out


def hand_back():
    """After a crash: whatever still waits to be put back gets put back now. Says how it went."""
    left = {w.split()[0] for w in waiting()}
    for kind, make in dict(keychron=Keychron, govee=Govee, amaran=Amaran, litra=Litra).items():
        if kind in left:
            try:
                make().put_back()
            except OSError as e:
                yield f"{kind.capitalize()}: {e}."
    left = waiting()
    yield "Still waiting to be put back: " + ", ".join(left) if left else "Every light around the laptop is back the way it was."
