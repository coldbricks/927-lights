"""Aputure and amaran lights, through the amaran Desktop app. Made for two Aputure STORM 400x.

The app has to run on this PC with the lights connected to it. It opens a WebSocket for other programs on this machine, ws://127.0.0.1:33782/ws, and passes everything on by Bluetooth.
Aputure's own description: https://tools.sidus.link/openapi/docs/protocol. One light takes one command every 200 milliseconds at most, so this is for slow light: skies, sunsets, the glow of a storm.
These are powerful lights. How bright they may get at all is a slider of its own, and it starts low. The app says that it took a command; the light itself says nothing.
"""
import base64
import json
import os
import time
from lights.clock import nap
from lights.outputs import Output, forget, remember, stays_dark, waiting
from lights.outputs.wire import Socket

HOST, PORT = "127.0.0.1", 33782
STEP = .2                                                   # Aputure's limit for one light


class Amaran(Output):
    period = STEP
    ASK = 5.0                                               # seconds between two questions "are you there?"

    def open(self):
        try:
            h = Socket(HOST, PORT, "/ws")
        except OSError:
            raise OSError("amaran Desktop is not running on this PC") from None
        try:
            self.n = 0
            found = self.ask(h, "get_device_list")["data"]
            self.lights = {d["node_id"]: dict(name=str(d["name"])[:24], seen=time.time()) for d in found if "-" in d["node_id"]}           # a group has a plain long number
            if not self.lights:
                raise OSError("amaran Desktop knows no lights yet")
            self.shown, self.asked, self.blacked = {}, time.monotonic(), set()
            self.mine = {i: was for i, was in waiting("amaran").items() if i in self.lights}     # an earlier run could not put these back
        except Exception:
            h.close()
            raise
        return h

    def ask(self, h, action, node=None, **args):
        self.n += 1
        h.send(json.dumps(dict(version=2, type="request", client_id="927-lights", request_id=f"q{self.n}", node_id=node, action=action, args=args, token=base64.b64encode(os.urandom(38)).decode())))
        end = time.monotonic() + 3
        while time.monotonic() < end:
            m = json.loads(h.receive(end - time.monotonic()))
            if m.get("request_id") == f"q{self.n}":
                if m.get("code"):
                    raise OSError(f"amaran Desktop: {m.get('message')}")
                self.seen = time.time()
                if node in self.lights:
                    self.lights[node]["seen"] = self.seen
                return m
        raise OSError("amaran Desktop does not answer")

    def write(self, h, frame):
        """frame: {id: (hue 0..360, saturation 0..100, brightness 0..1000)}, only the lights that play."""
        sent = False
        for i in [i for i in self.mine if i not in frame]:
            self.back(h, i, dark=i in self.shown)           # you took it out of the show: dark. One that never played this time is left over from a crash
        for i, (hue, sat, level) in frame.items():
            new = int(round(hue)) % 360, int(round(sat)), int(round(level))
            if i not in self.lights or self.shown.get(i) == new:
                continue
            if i not in self.mine:
                now = dict(sleep=self.ask(h, "get_sleep", i)["data"], hsi=self.ask(h, "get_hsi", i)["data"], cct=self.ask(h, "get_cct", i)["data"])
                self.mine[i], asleep = remember(f"amaran {i}", dict(now)), now["sleep"]
                self.blacked.discard(i)
                if asleep:
                    self.ask(h, "set_hsi", i, hue=new[0], sat=new[1], intensity=0)
                    nap(STEP)
                    self.ask(h, "set_sleep", i, sleep=False)
                    nap(STEP)
            self.ask(h, "set_hsi", i, hue=new[0], sat=new[1], intensity=new[2])
            self.shown[i], sent = new, True
        if time.monotonic() - self.asked > self.ASK:
            self.asked = time.monotonic()
            for i in self.lights:
                self.ask(h, "get_sleep", i)
        return sent

    def back(self, h, i, dark=False):
        was = self.mine.pop(i)
        self.shown.pop(i, None)
        hsi, cct = was["hsi"], was["cct"]
        nap(STEP)
        if dark:
            self.ask(h, "set_sleep", i, sleep=True)
            self.blacked.add(i)
            return stays_dark(f"amaran {i}")
        if was["sleep"]:
            self.ask(h, "set_sleep", i, sleep=True)
            nap(STEP)
        if hsi["sat"]:
            self.ask(h, "set_hsi", i, hue=hsi["hue"], sat=hsi["sat"], intensity=hsi["intensity"])
        else:
            self.ask(h, "set_cct", i, cct=cct["cct"], intensity=cct["intensity"], **({"gm": cct["gm"]} if "gm" in cct else {}))
        if was["sleep"]:
            nap(STEP)
            self.ask(h, "set_sleep", i, sleep=True)
        forget(f"amaran {i}")

    def release(self, h):
        for i in list(self.mine):
            self.back(h, i, self.dark)
