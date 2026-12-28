"""A lighting desk may run the show: DMX that comes in, as sACN (E1.31).

  the first universe      the faders, see CHANNELS. Zero means "leave it as it is", except for the master: on a desk, zero is dark
  the next three          a picture: every lamp of the keyboard and every LED of the lid, in the same layout outputs/dmx.py sends. While it comes in, it is the show

Nothing listens until you switch it on. The last one who moves a fader wins, the desk or the panel. What a desk sets is not saved, and when the desk goes away everything stays the way it left it.
Two desks at once: the one with the higher priority runs the show, and with the same priority the one that was there first. A picture from a desk goes through the flash limit like every show.
"""
import socket
import threading
import time
import numpy as np
from lights import geometry as g, levels, sacn
from lights.clock import nap
from lights.outputs.dmx import private
from lights.outputs.govee import networks
from lights.shows import SCENES

SIZES = 3 * g.N, sacn.SLOTS, g.LID_N - sacn.SLOTS           # the three universes of a picture
CHANNELS = [("MASTER", "0 is dark, 255 is full"), ("BLACKOUT", "from 128 on"), ("SHOW", "0 as it is, then the number of the show"), ("SPEED", "0 as it is, 1 to 255 is 0.25 to 2.5 times"), ("HUE", "0 as it is, 1 to 255 is once around"),
            ("COLOR", "0 as it is, 1 to 255 is none to 150%"), ("CONTRAST", "0 as it is, 1 to 255 is 0.3 to 3"), *((name, "0 as it is, 1 to 255 is how bright it gets") for name, _, _ in levels.ZONES.values()), ("TOUR", "0 as it is, 1 to 127 off, from 128 on"), ("RING", "a ring goes out every time it comes up over 127")]


def shows():
    """The shows a desk can call up, in their order. The private ones are not on the list."""
    return [k for k, s in SCENES.items() if not s.private]


def faders(now, before):
    """What a desk moved: the settings for every channel that is different from before. A ring comes back as "ring"."""
    out, v = {}, bytes(now).ljust(len(CHANNELS), b"\0")
    was = [-1] * len(CHANNELS) if before is None else bytes(before).ljust(len(CHANNELS), b"\0")
    spread = lambda low, high, x: low + (high - low) * (x - 1) / 254
    for n, x in enumerate(v[:len(CHANNELS)]):
        if x == was[n]:
            continue
        name = CHANNELS[n][0]
        if name == "MASTER":
            out["master"] = x / 255
        elif name == "BLACKOUT":
            out["dark"] = x > 127
        elif name == "RING":
            out |= {"ring": True} if x > 127 >= was[n] else {}
        elif not x:
            continue
        elif name == "SHOW":
            out |= {"scene": shows()[x - 1]} if x <= len(shows()) else {}
        elif name == "TOUR":
            out["tour"] = x > 127
        elif name in ("SPEED", "HUE", "COLOR", "CONTRAST"):
            key, low, high = dict(SPEED=("speed", .25, 2.5), HUE=("hue", 0, 360), COLOR=("sat", 0, 1.5), CONTRAST=("contrast", *levels.CONTRAST))[name]
            out[key] = spread(low, high, x)
        else:
            out[next(top for zone, top, _ in levels.ZONES.values() if zone == name)] = spread(0, 1, x)
    return out


class Desk(threading.Thread):
    def __init__(self, moved):
        super().__init__(daemon=True)
        self.moved = moved                                  # told about every fader: moved({setting: value})
        self.wanted, self.first = threading.Event(), 0
        self.who, self.picture, self.before = {}, {}, None  # universe, counted from the first -> (who, priority, sequence, when, name)
        self.error, self.seen, self.name = "", 0.0, ""

    def want(self, on, first):
        first = int(first)
        if first != self.first:
            self.first = first                              # the thread sees it and listens somewhere else
        if on != self.wanted.is_set():
            (self.wanted.set if on else self.wanted.clear)()

    def open(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)          # other lighting software on this PC may listen, too
            s.bind(("", sacn.PORT))
            for me in [a for a in networks() if private(a)] or ["127.0.0.1"]:
                for u in range(self.first, self.first + 4):
                    try:
                        s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(sacn.group(u)) + socket.inet_aton(me))
                    except OSError:
                        pass                                # a network that is not up
            s.settimeout(.25)
        except OSError:
            s.close()
            raise OSError("something on this PC keeps DMX (port 5568) for itself") from None
        return s

    def run(self):
        while True:
            self.wanted.wait()
            first = self.first
            self.who, self.picture, self.before = {}, {}, None
            try:
                with self.open() as s:
                    self.error = ""
                    while self.wanted.is_set() and self.first == first:
                        try:
                            self.take(s.recv(1500), first)
                        except TimeoutError:
                            pass
            except OSError as e:
                self.error = str(e)
                nap(1)
            self.who = {}

    def take(self, packet, first):
        p, now = sacn.unpack(packet), time.monotonic()
        if p is None or p["cid"] == sacn.ME or not 0 <= (u := p["universe"] - first) <= 3:
            return                                          # not light, our own, or not for us
        who = self.who.get(u)
        if who and now - who[3] < sacn.LOST:
            if who[0] != p["cid"]:
                if p["priority"] <= who[1]:
                    return                                  # somebody else runs this one
            elif sacn.late(p["sequence"], who[2]):
                return
        if p["over"]:
            self.who.pop(u, None)
            return
        self.who[u] = p["cid"], p["priority"], p["sequence"], now, p["name"]
        self.seen, self.name = time.time(), p["name"]
        if u:
            self.picture[u] = p["data"]
        elif p["data"] != self.before:
            before, self.before = self.before, p["data"]
            if change := faders(p["data"], before):
                self.moved(change)

    def live(self):
        now = time.monotonic()
        return {u for u, w in tuple(self.who.items()) if now - w[3] < sacn.LOST}

    def painted(self):
        """The picture a desk sends right now, as light: 351 and 810 numbers, 0..1. None if there is none."""
        here = self.live() - {0} if self.wanted.is_set() else ()
        if not here:
            return None
        parts = [np.frombuffer((self.picture[u] if u in here else b"").ljust(size, b"\0")[:size], np.uint8) / 255 for u, size in enumerate(SIZES, 1)]
        return parts[0].reshape(-1, 3), np.concatenate(parts[1:])

    def status(self):
        on, live = self.wanted.is_set(), self.live()
        return dict(on=on, word="OFF" if not on else "NOT THERE" if self.error else "LIVE" if live else "LISTENING", note=self.error, seen=self.seen, name=self.name, picture=bool(live - {0}))
