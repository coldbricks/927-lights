"""The show as DMX, for lights this program does not know: sACN (E1.31) on your own network. Lighting desks, DMX nodes and WLED understand it.

  first      the keys, the light bar and the logo of the laptop: 117 lamps, red green blue, channels 1 to 351
  second     the lid: 810 white lamps, one channel each, the first 512
  third      the lid: the other 298
  fourth     the room, for lamps you put up yourself. See ROOM below

Everybody who listens gets it (multicast), or only the one address you type in. When it ends, everything goes to zero first: a lamp that keeps its last picture would stay on for good.
"""
import ipaddress
import socket
import time
import numpy as np
from lights import sacn
from lights.outputs import Output
from lights.outputs.govee import networks

AROUND = 0, 45, 90, 135, 180, 225, 270, 315                 # degrees around the laptop: straight ahead, front right, right, back right, behind you, back left, left, front left
ROOM = dict(around=1, ceiling=25, face=28, warmth=29, fine=101)                          # channels of the fourth universe. From 101 on the nine colors again with 16 bits: coarse, fine


def room(ring, sky, level, kelvin):
    """The fourth universe. ring: (8, 3) light, sky: (3,), level and kelvin of the white light on you."""
    u, colors = np.zeros(154, np.uint8), np.clip(np.vstack([ring, sky]), 0, 1).ravel()
    u[:27], u[27], u[28] = np.rint(255 * colors), round(255 * min(level, 1)), round(255 * (kelvin - 2700) / 3800)
    fine = np.rint(65535 * colors).astype(int)
    u[100:154:2], u[101:154:2] = fine >> 8, fine & 255
    return u.tobytes()


def private(address):
    """Is this an address in your own house?"""
    try:
        a = ipaddress.IPv4Address(address)
        return a.is_private and not a.is_unspecified
    except ValueError:
        return False


class Dmx(Output):
    period = 1 / sacn.RATE

    def __init__(self, first=1, to=""):
        super().__init__()
        self.first, self.to = first, to

    def open(self):
        out = []
        for me in [""] if self.to else [a for a in networks() if private(a)] or [""]:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 8)
            if me:
                s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(me))
            out.append(s)
        self.count, self.old, self.told = {}, {}, -sacn.TELL
        return out

    def close(self, h):
        for s in h:
            s.close()

    def send(self, h, universe, packet):
        for s in h:
            try:
                s.sendto(packet, (self.to or sacn.group(universe), sacn.PORT))
                self.seen = time.time()
            except OSError:
                pass                                        # a network that is not up

    def universe(self, h, u, data, over=False):
        self.count[u] = self.count.get(u, -1) + 1
        self.send(h, u, sacn.pack(u, data, self.count[u], over))

    def write(self, h, frame):
        """frame: a list of bytes, one for every universe."""
        now, sent = time.monotonic(), False
        for u, data in enumerate(frame, self.first):
            last, times, at = self.old.get(u, (None, 0, 0.0))
            times = times + 1 if data == last else 1
            if times <= sacn.AGAIN or now - at >= sacn.KEEP:
                self.universe(h, u, data)
                self.old[u], sent = (data, times, now), True
        if now - self.told >= sacn.TELL and not self.to:
            self.told = now
            self.send(h, sacn.DISCOVERY, sacn.discovery(list(self.old)))
        return sent

    def release(self, h):
        for over in (False, True):
            for _ in range(3):
                for u, (data, _, _) in self.old.items():
                    self.universe(h, u, bytes(len(data)), over)
