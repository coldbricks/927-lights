"""Logitech Litra Glow, the light on top of a screen. White only: 20 to 250 lumens, 2700 to 6500 kelvin.

HID++ over USB (046D:C900, usage page 0xFF43). A message is 11 FF 04 <what>: 01, 31 and 81 read on or off, brightness and color; 1C, 4C and 9C set them.
Logitech's own program reads the light after every change. Two programs at once is more than it can take, so an answer gets lost now and then, and then the question is asked again.
"""
import time
import hid
from lights.clock import nap
from lights.outputs import Output, forget, remember, stays_dark

VID, PID, PAGE = 0x046D, 0xC900, 0xFF43
DIM, BRIGHT, WARM, COLD = 20, 250, 2700, 6500
READ, SET = dict(on=0x01, lumen=0x31, kelvin=0x81), dict(on=0x1C, lumen=0x4C, kelvin=0x9C)


class Litra(Output):
    period = 1 / 10                                         # one change at a time, ten a second

    def open(self):
        for d in hid.enumerate(VID, PID):
            if d["usage_page"] == PAGE:
                h = hid.device()
                h.open_path(d["path"])
                break
        else:
            raise OSError("no Litra Glow on USB")
        try:
            self.before = remember("litra", self.read(h))
            self.shown, self.told = self.read(h), time.monotonic()
        except Exception:
            h.close()
            raise
        return h

    def ask(self, h, what, *value):
        for _ in range(4):
            if h.write(bytes((0x11, 0xFF, 0x04, what, *value, *[0] * (16 - len(value))))) < 0:
                raise OSError("the Litra Glow did not take it")
            end = time.monotonic() + .25
            while time.monotonic() < end:
                r = bytes(h.read(20, 50))
                if r[:4] == bytes((0x11, 0xFF, 0x04, what)):
                    self.seen = time.time()
                    return r[4:]
        raise OSError("the Litra Glow does not answer")

    def read(self, h):
        """What it really shows."""
        a = {k: self.ask(h, what) for k, what in READ.items()}
        return dict(on=a["on"][0], lumen=int.from_bytes(a["lumen"][:2], "big"), kelvin=int.from_bytes(a["kelvin"][:2], "big"))

    def set(self, h, k, v):
        self.ask(h, SET[k], *((v,) if k == "on" else v.to_bytes(2, "big")))
        self.shown[k] = v

    def write(self, h, frame):
        """frame: (level 0..1, kelvin). Below a hundredth it is off: this light cannot go darker than 20 lumens."""
        level, kelvin = frame
        now, want = self.shown, dict(on=int(level >= .01), lumen=round(DIM + (BRIGHT - DIM) * min(level, 1)), kelvin=int(min(max(round(kelvin / 100) * 100, WARM), COLD)))
        if want["on"] != now["on"]:
            k = "on"
        elif want["on"] and want["lumen"] != now["lumen"]:
            k = "lumen"
        elif want["on"] and abs(want["kelvin"] - now["kelvin"]) > 100:
            k = "kelvin"
        else:
            if time.monotonic() - self.told > 2:            # nothing to do: look at the light itself
                self.told, self.shown = time.monotonic(), self.read(h)
            return False
        self.told = time.monotonic()
        self.set(h, k, want[k])
        return True

    def release(self, h):
        was = self.before
        for _ in range(3):
            if self.dark:                                   # you switched it off
                self.set(h, "on", 0)
                if not self.read(h)["on"]:
                    return stays_dark("litra")
                continue
            if not was["on"]:
                self.set(h, "on", 0)
            self.set(h, "lumen", was["lumen"])
            self.set(h, "kelvin", was["kelvin"])
            if was["on"]:
                self.set(h, "on", 1)
            nap(.15)
            if self.read(h) == was:
                forget("litra")
                return
