"""Everything around the laptop: which of it is wanted, which of it is there, and what each light gets to see.

The engine calls paint() for every frame and never waits for a light: every kind has a thread of its own, and hands back on that thread too.
Nothing here is on until you switch it on, and a lamp only plays when you picked it: the ones in the bathroom stay out of it.
What you switch off goes dark, and so does every lamp when the show ends. Or they go back to how they were before the show: that is a switch in the panel. A keyboard gets its own lighting back, unless you want that dark as well.
"""
import math
import time
import numpy as np
from lights import levels, room
from lights.outputs import waiting
from lights.outputs import dmx
from lights.outputs.amaran import Amaran
from lights.outputs.govee import Govee
from lights.outputs.keychron import Keychron
from lights.outputs.litra import Litra

KINDS = dict(keychron=("KEYCHRON", "Q6 Max, plugged in, the switch at its back on CABLE. Every key plays what the same key on the laptop does.", Keychron),
             govee=("GOVEE", "Lights around you, over your own network. The laptop's light bar, only bigger.", Govee),
             sky=("SKY", "Aputure and amaran lights at the ceiling, through amaran Desktop. The sky over the picture.", Amaran),
             litra=("LITRA GLOW", "The light that points at you. As warm as the show, and dim unless you say otherwise.", Litra),
             dmx=("DMX OUT", "Four universes of sACN (E1.31) on your own network, 44 pictures a second. For stage lights, DMX nodes and WLED.", dmx.Dmx))
MANY = "govee", "sky"                                       # kinds that are many lamps, picked one by one
LATE = 15.0                                                 # seconds without a word from a light before the panel says so


class Rig:
    def __init__(self, state, faders=None):
        self.state, self.faders = state, state if faders is None else faders              # the engine's settings, and where the faders stand right now. Only read here
        self.running, self.leaving = {}, {}                 # kind -> output
        self.lit = False                                    # are the lights on at all?
        self.room, self.shown = room.Room(), {}             # light -> its color right now
        self.stage, self.stage_range = room.Room(), {z: levels.Range() for z in ("room", "ceiling")}              # the same for eight lamps in fixed places: what goes out as DMX
        self.stage.place(dmx.AROUND)
        self.range, self.sent = {z: levels.Range() for z in ("room", "ceiling")}, {}              # zone -> (average, peak) of what really went out

    def settle(self):
        """Bring what runs in line with what is wanted. An output that is still handing back gets to finish first."""
        if self.leaving:
            self.leaving = {k: o for k, o in self.leaving.items() if o.is_alive()}
        for kind, (_, _, make) in KINDS.items():
            where = (int(self.state["dmx_universe"]), self.state["dmx_to"]) if kind == "dmx" else ()
            want, now = self.lit and self.state[kind], self.running.get(kind)
            want = want and not (where and now and (now.first, now.to) != where)             # it moves: this one says goodbye first
            if want and now is None and kind not in self.leaving:
                self.running[kind] = make(*where)
                self.running[kind].start()
            elif not want and now is not None:
                self.leaving[kind] = self.running.pop(kind)
                self.leaving[kind].leave(dark=self.ends_dark(kind))

    def ends_dark(self, kind):
        """A lamp you switch off goes dark, and when the show ends it is the way you want it. A keyboard you have to read, so it only goes dark at the end, and only if you say so."""
        return not self.lit and self.state["boards"] == "dark" if kind == "keychron" else self.lit or self.state["after"] == "dark"

    def stop(self, wait=8.0):
        """The show is over. All at once, so it takes as long as the slowest light."""
        out, end = [*self.running.values(), *self.leaving.values()], time.monotonic() + wait
        kinds = [*self.running, *self.leaving]
        self.running, self.leaving, self.lit = {}, {}, False
        for kind, o in zip(kinds, out):
            o.leave(dark=self.ends_dark(kind))
        for o in out:
            o.stop(max(end - time.monotonic(), .1))

    def lamps(self, kind):
        """Every lamp of a kind: {id: (where it is around the laptop, in degrees, whether it plays, and its trim)}. A new one gets a free place on the ring and does not play yet."""
        o, places = self.running.get(kind), self.state["places"]
        ids = sorted(o.lights) if o else []
        return {i: (places.get(i, {}).get("at", (30 + 360 * n / len(ids)) % 360), places.get(i, {}).get("on", False), places.get(i, {}).get("trim", 1.0)) for n, i in enumerate(ids)}

    def paint(self, light, gain, real, keys=None, lid=None):
        """light: (117, 3), linear, 0..1: what the laptop shows right now, before anybody turned it down. gain: the master. keys, lid: the bytes its lamps get."""
        self.settle()
        on, s, self.sent = self.running, self.faders, {}
        if not on:
            self.shown = {}
            return
        if "keychron" in on:
            o = on["keychron"]
            o.range, o.frame = (*levels.span(s, "board"), gain), room.TO_BOARD @ levels.steeper(light, s["board_contrast"])
            low, high = o.range[:2]
            self.sent["board"] = levels.meter((low + (high - low) * np.minimum(o.frame.max(1), 1)) * gain)
        if "dmx" in on and keys is not None:
            (*ends, face), white = (levels.span(s, z) for z in ("room", "ceiling", "face")), self.stage.step(light, real, [s[f"{z}_contrast"] for z in ("room", "ceiling", "face")])
            ring, sky = (self.stage_range[z](c, *e) * gain for z, c, e in zip(("room", "ceiling"), (white[0], white[1][None]), ends))
            level, kelvin = room.to_white(white[2])
            on["dmx"].frame = [keys.tobytes(), lid[:512].tobytes(), lid[512:].tobytes(), dmx.room(ring, sky, gain * (face[0] + (face[1] - face[0]) * level), kelvin)]
        if len(on) == ("keychron" in on) + ("dmx" in on):
            self.shown = {}
            return
        around = {i: (at, trim) for i, (at, plays, trim) in self.lamps("govee").items() if plays}
        self.room.place([at for at, _ in around.values()])
        ring, sky, face = self.room.step(light, real, [s[f"{z}_contrast"] for z in ("room", "ceiling", "face")])
        shown = dict(zip(around, ring))
        if "govee" in on:
            low, high = levels.span(s, "room")
            out, frame = self.range["room"](ring, low, high) * gain, {}
            for (i, (_, trim)), c in zip(around.items(), out):
                most = min(max(math.ceil(100 * min(high * trim, 1) * gain - 1e-6), 1), 100)              # the lamp's own brightness goes along with the fader, so a dim lamp still has all its colors
                frame[i] = *np.rint(255 * np.minimum(c * trim * 100 / most, 1)).astype(int).tolist(), most
            on["govee"].frame = frame
            self.sent["room"] = levels.meter([max(f[:3]) * f[3] / 25500 for f in frame.values()])
        if "sky" in on:
            c = self.range["ceiling"](sky[None], *levels.span(s, "ceiling"))[0] * gain
            hue, sat, level = room.to_hsi(c)
            up = {i: trim for i, (_, plays, trim) in self.lamps("sky").items() if plays}
            on["sky"].frame = {i: (hue, sat, 1000 * min(level * trim, 1)) for i, trim in up.items()}
            self.sent["ceiling"] = levels.meter([f[2] / 1000 for f in on["sky"].frame.values()])
            shown |= {i: sky for i in up}
        if "litra" in on:
            (low, high), (level, kelvin) = levels.span(s, "face"), room.to_white(face)
            level = gain * (low + (high - low) * level)
            on["litra"].frame = level, kelvin
            self.sent["face"] = levels.meter([level])
        self.shown = shown

    def colors(self):
        """What the lamps show right now, three bytes each, in the order of status()."""
        return b"".join(bytes(np.rint(255 * np.clip(self.shown.get(i, room.DARK), 0, 1) ** .55).astype(np.uint8)) for kind in MANY for i in self.lamps(kind))

    def status(self):
        """For the panel: one entry for every kind, with its lamps."""
        out, now, names = [], time.time(), self.state["places"]
        for kind, (name, about, _) in KINDS.items():
            o = self.running.get(kind)
            word = ("OFF" if kind not in self.leaving else "GOING DARK" if self.leaving[kind].dark else "HANDING BACK") if o is None else "NOT THERE" if o.error else "LOOKING" if not o.seen else "LATE" if now - o.seen > LATE else "SENDING" if kind == "dmx" else "LIVE"              # nobody answers DMX, so all we know is that we send
            out.append(dict(id=kind, name=name, about=about, on=bool(self.state[kind]), word=word, note=(o.error or o.hint) if o else "", seen=o.seen if o else 0, many=kind in MANY, lamps=[
                dict(id=i, name=names.get(i, {}).get("name") or o.lights[i]["name"], at=at, on=plays, trim=trim, dark=i in o.blacked, late=now - o.lights[i]["seen"] > LATE, seen=o.lights[i]["seen"]) for i, (at, plays, trim) in self.lamps(kind).items()] if kind in MANY else []))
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
