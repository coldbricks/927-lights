"""Govee lights, over Govee's own LAN interface. No cloud, no account, no key.

  Every light needs "LAN Control" switched on once, in the Govee Home app: the light, settings, LAN Control.
  find     {"msg": {"cmd": "scan", ...}} to 239.255.255.250, port 4001. Answers come back on port 4002
  read     devStatus to the light, port 4003
  set      turn, brightness, colorwc, port 4003. Nothing confirms these, so we ask what the light really shows

Seen on five models: a color or a brightness switches a dark light on. And when several commands come at once, now and then the last one gets lost.

https://app-h5.govee.com/user-manual/wlan-guide. Only one program can hear the answers on port 4002: if another one has it, this one leaves the lights alone, because it could not put them back.
A light that was playing one of Govee's own scenes comes back in a plain color. The interface tells what color a light has, but not which scene.
"""
import json
import socket
import time
from lights.clock import nap
from lights.outputs import Output, forget, remember, stays_dark, waiting

GROUP, FIND, HEAR, TALK = "239.255.255.250", 4001, 4002, 4003
SCAN = {"cmd": "scan", "data": {"account_topic": "reserve"}}
STATUS = {"cmd": "devStatus", "data": {}}


def networks():
    """Our own addresses. A search has to leave through every one of them: with a VPN or a virtual machine around, Windows picks the wrong one."""
    try:
        return sorted({a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)} - {"127.0.0.1"}) or [""]
    except OSError:
        return [""]


class Govee(Output):
    period = 1 / 20                                         # a light takes about this many changes a second; more only makes it stutter
    ASK, LOOK = 4.0, 15.0                                   # seconds between two questions "what do you show?", and between two searches for new lights

    def open(self):
        h = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            h.bind(("", HEAR))
        except OSError:
            h.close()
            raise OSError("another program already listens for Govee lights (port 4002)") from None
        h.setblocking(False)
        end = time.monotonic() + 2.5
        while time.monotonic() < end and not self._halt.is_set():
            self.look(h)
            for _ in range(20):
                self.hear(h)
                nap(.02)
        if not self.lights:
            h.close()
            raise OSError("no Govee light answered. Is LAN Control on, in the Govee Home app?")
        self.shown, self.told, self.asked, self.looked, self.blacked = {}, {}, 0.0, time.monotonic(), set()
        self.mine = {i: was for i, was in waiting("govee").items() if i in self.lights}          # an earlier run could not put these back
        return h

    def look(self, h):
        for me in networks():
            try:
                if me:
                    h.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(me))
                h.sendto(json.dumps({"msg": SCAN}).encode(), (GROUP, FIND))
            except OSError:
                pass                                        # a network that is not up

    def say(self, h, ip, cmd, data=None):
        try:
            h.sendto(json.dumps({"msg": {"cmd": cmd, "data": data or {}}}).encode(), (ip, TALK))
        except OSError:
            pass                                            # gone from the network: it shows, because it stops reporting

    def hear(self, h):
        while True:
            try:
                raw, (ip, _) = h.recvfrom(4096)
                msg = json.loads(raw)["msg"]
                cmd, data = msg["cmd"], msg["data"]
            except BlockingIOError:
                return
            except (OSError, ValueError, KeyError, TypeError):
                continue                                    # a light that just left, or somebody else's noise
            if not isinstance(data, dict):
                continue
            if cmd == "scan" and isinstance(data.get("device"), str):
                d = self.lights.setdefault(data["device"], dict(name=str(data.get("sku", "Govee"))[:24], state=None, seen=0.0))
                d["ip"] = ip
                if d["state"] is None:
                    self.say(h, ip, "devStatus")
            elif cmd == "devStatus" and "onOff" in data:
                for d in self.lights.values():
                    if d.get("ip") == ip:
                        d["state"], d["seen"] = data, time.time()
                        self.seen = d["seen"]

    def write(self, h, frame):
        """frame: {id: (r, g, b, most)}, only the lights that play: three bytes, and how bright it may get, 1..100. Each one hears from us only when something changed."""
        self.hear(h)
        now, sent = time.monotonic(), False
        for i in [i for i in self.mine if i not in frame]:
            self.back(h, i, dark=i in self.shown)           # you took it out of the show: dark. One that never played this time is left over from a crash
        for i, (*rgb, most) in frame.items():
            d, rgb, most = self.lights.get(i), tuple(int(v) for v in rgb), int(most)
            if d is None or d["state"] is None:
                continue                                    # never touch a light before we know how to put it back
            if i not in self.mine:
                self.mine[i] = remember(f"govee {i}", d["state"])
                self.blacked.discard(i)
                self.say(h, d["ip"], "turn", dict(value=1))
            if self.shown.get(i) != (most, rgb):
                t = self.told.setdefault(i, dict(sure=(0, ()), asked=0.0))
                if self.shown.get(i, ())[:1] != (most,):
                    self.say(h, d["ip"], "brightness", dict(value=most))
                    t["dimmed"] = now
                self.say(h, d["ip"], "colorwc", dict(color=dict(zip("rgb", rgb)), colorTemInKelvin=0))
                self.shown[i], t["moved"], t["tries"], sent = (most, rgb), now, 0, True
        self.doubt(h, now)
        if now - self.asked > self.ASK:
            self.asked = now
            for d in self.lights.values():
                self.say(h, d["ip"], "devStatus")
        if now - self.looked > self.LOOK:
            self.looked = now
            self.look(h)
        return sent

    def doubt(self, h, now):
        """Did it arrive? A light is asked after every change of its brightness, and when its picture stands still. What is wrong is said again: a lost brightness could be a lamp at full power in the middle of the night."""
        for i, t in self.told.items():
            d, (most, rgb) = self.lights[i], self.shown[i]
            if t["sure"] == (most, rgb) or t["tries"] > 4 or now < .6 + (t["moved"] if t["sure"][0] == most else t["dimmed"]):
                continue
            if not t["asked"]:
                self.say(h, d["ip"], "devStatus")
                t["asked"] = time.time()
            elif d["seen"] > t["asked"] or time.time() > t["asked"] + .5:
                got = d["state"] if d["seen"] > t["asked"] else {}
                t["sure"], t["asked"], t["tries"] = (got.get("brightness"), tuple((got.get("color") or {}).get(c) for c in "rgb")), 0.0, t["tries"] + 1
                if t["sure"][0] != most:
                    self.say(h, d["ip"], "brightness", dict(value=most))
                    t["dimmed"] = now
                elif t["sure"][1] != rgb and now > t["moved"] + .6:
                    self.say(h, d["ip"], "colorwc", dict(color=dict(zip("rgb", rgb)), colorTemInKelvin=0))
                    t["moved"] = now

    def restore(self, h, i):
        """A light that was off is only switched off: its color and its brightness would light it up again. One that was on gets its color first, then its brightness."""
        was, ip = self.mine[i], self.lights[i]["ip"]
        if not was.get("onOff"):
            self.say(h, ip, "turn", dict(value=0))
            return
        self.say(h, ip, "colorwc", dict(color=was.get("color") or dict(r=0, g=0, b=0), colorTemInKelvin=was.get("colorTemInKelvin", 0)))
        self.say(h, ip, "brightness", dict(value=was.get("brightness", 100)))

    @staticmethod
    def same(now, was):
        return bool(now) and all(now.get(k) == was.get(k) for k in (("onOff", "brightness", "color", "colorTemInKelvin") if was.get("onOff") else ("onOff",)))

    def back(self, h, *ids, dark=False, seconds=4.0):
        """Put lights back, or make them dark, and ask them until they say themselves that they are. Nothing confirms a single command, so it is said again until then."""
        ids, end = set(ids), time.monotonic() + seconds
        while ids and time.monotonic() < end:
            for i in ids:
                self.say(h, self.lights[i]["ip"], "turn", dict(value=0)) if dark else self.restore(h, i)
            nap(.3)
            for i in ids:
                self.lights[i]["state"] = None
                self.say(h, self.lights[i]["ip"], "devStatus")
            for _ in range(20):
                nap(.02)
                self.hear(h)
                if all(self.lights[i]["state"] for i in ids):
                    break
            for i in [i for i in ids if self.same(self.lights[i]["state"], dict(onOff=0) if dark else self.mine[i])]:
                self.blacked |= {i} if dark else set()
                (stays_dark if dark else forget)(f"govee {i}")
                ids.discard(i)
                del self.mine[i]
                self.shown.pop(i, None), self.told.pop(i, None)
        for i in ids:                                       # it does not answer: it stays on the list on disk
            self.mine.pop(i), self.shown.pop(i, None), self.told.pop(i, None)

    def release(self, h):
        self.back(h, *self.mine, dark=self.dark)
