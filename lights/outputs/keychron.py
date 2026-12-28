"""A Keychron keyboard, every key its own color, on the firmware it comes with. Made on a Q6 Max (ANSI, firmware v1.1.1).

Keychron's firmware is open source, and its own web page, Keychron Launcher, sets colors over a raw USB channel (usage page 0xFF60, 32 bytes a message). The commands used here:

  07 03 <what> <value>            lighting: 1 brightness, 2 effect, 3 speed, 4 hue and saturation. 08 reads them back
  A8 09 / 0A <first> <count> ...  read or set the color of up to nine keys: hue, saturation, value
  A8 0C / 0D <first> <count> ...  read or set the group of up to 28 keys: 0 or 1
  A8 0E / 0F <group> 0 1 ...      read or set what a group does

Only the keyboard's memory changes, never its flash: nothing wears out, and unplugging it brings its own lighting back. USB only, because over Bluetooth this channel does not exist.

What it can and cannot show. The firmware takes hue and saturation from every key, but one brightness for the whole board. So the keys are split in two groups: one shows its colors, the other plays an effect
that is dark until a key is pressed. That gives true black next to full color, and the brightness of the whole board follows the picture. A single key that is dimmer than its neighbor is not possible.
Two traps: brightness goes back to the saved one whenever the effect changes, so it has to be set a moment later; and the firmware rounds down, so 191 reads back as 190.
One brightness for all also means that a few flickering keys would make the whole board flash. The guard at the end keeps that to three times a second, like everything else here.
"""
import time
import hid
import numpy as np
from lights.clock import nap
from lights.outputs import Output, forget, remember
from lights.room import BOARD, OneLevel, to_hs  # noqa: F401

VID, PAGE, USAGE = 0x3434, 0xFF60, 0x61
SET, GET, RGB = 0x07, 0x08, 0xA8
BRIGHTNESS, EFFECT, SPEED, COLOR = 1, 2, 3, 4
PER_KEY, TWO_GROUPS, ON_PRESS = 23, 24, 18                  # effect numbers
KEYCHRON_RGB = 0x80                                         # the bit a board sets when it knows these commands
N, BLOCK, SPAN = len(BOARD), 9, 28


class Keychron(Output):
    period = 1 / 60                                         # the board itself draws a new picture every 16 ms
    range = 0.0, 1.0, 1.0                                   # darkest and brightest, and the master. The board has one brightness for all keys, so its darkest is what the lit ones keep

    def open(self):
        for d in hid.enumerate(VID):
            if d["usage_page"] == PAGE and d["usage"] == USAGE:
                h = hid.device()
                h.open_path(d["path"])
                break
        else:
            raise OSError("no Keychron on USB (Bluetooth is not enough for this)")
        try:
            if not self.ask(h, 0xA2)[2] & KEYCHRON_RGB:
                raise OSError("this Keychron's firmware has no per-key lighting. Keychron Launcher can update it")
            if (n := self.ask(h, RGB, 5)[3]) != N:
                raise OSError(f"this Keychron has {n} lights, and the only map here is for the Q6 Max with {N}")
            self.before = remember("keychron", self.read(h))
            self.lit, self.picture = np.zeros(N, bool), OneLevel(N)
            self.groups(h, self.lit)                        # dark first
            for group, what in ((0, PER_KEY), (1, ON_PRESS)):
                self.ask(h, RGB, 15, group, 0, 1, what, 0, 0, 255, 0x88, 0x13, 0, 0)
                for n in range(1, 5):
                    self.ask(h, RGB, 15, group, n, 1, *[0] * 8)
            self.ask(h, RGB, 8, 0)
            self.put(h, EFFECT, TWO_GROUPS)
            nap(.08)                                 # it has to draw once before it takes a brightness
            self.level, self.color, self.dirty = -1, np.zeros((N, 2), np.uint8), np.ones(N, bool)
            self.drew = time.perf_counter()
            self.answered = self.told = time.monotonic()
            self.seen = time.time()
        except Exception:
            h.close()
            raise
        return h

    def ask(self, h, *say, same=2):
        """One question, one answer. Keychron Launcher or VIA may be talking to the board as well, and Windows hands every answer to everybody: only the one that starts like the question counts."""
        for _ in range(3):
            while h.read(32, 1):
                pass                                        # old answers
            self.tell(h, *say)
            end = time.perf_counter() + .5
            while (left := end - time.perf_counter()) > 0:
                r = bytes(h.read(32, max(int(left * 1000), 1)))
                if len(r) == 32 and r.startswith(bytes(say[:same])):
                    return r
        raise OSError("the Keychron does not answer")

    @staticmethod
    def tell(h, *say):
        if h.write(bytes((0, *say, *[0] * (32 - len(say))))) < 0:
            raise OSError(h.error() or "the Keychron did not take it")

    def put(self, h, what, *value):
        self.ask(h, SET, 3, what, *value, same=3 + len(value))

    def get(self, h, what):
        return self.ask(h, GET, 3, what, same=3)[3:5]

    def read(self, h):
        """Everything we are about to change."""
        return dict(leds=[b for i in range(0, N, BLOCK) for b in self.ask(h, RGB, 9, i, BLOCK)[3:3 + 3 * BLOCK]], groups=[b for i in range(0, N, SPAN) for b in self.ask(h, RGB, 12, i, min(SPAN, N - i))[3:3 + min(SPAN, N - i)]],
                    does=[list(self.ask(h, RGB, 14, group, n, 1)[3:11]) for group in (0, 1) for n in range(5)], type=self.ask(h, RGB, 7)[3], color=list(self.get(h, COLOR)),
                    bright=self.get(h, BRIGHTNESS)[0], effect=self.get(h, EFFECT)[0], speed=self.get(h, SPEED)[0])

    def groups(self, h, lit, before=None):
        sent = 0
        for i in range(0, N, SPAN):
            part = lit[i:i + SPAN]
            if before is None or (part != before[i:i + SPAN]).any():
                self.tell(h, RGB, 13, i, len(part), *(1 - part.astype(int)).tolist())
                sent += 1
        return sent

    def write(self, h, frame):
        """frame: (108, 3) light, 0..1."""
        now = time.perf_counter()
        lit, color, level = self.picture(frame, now - self.drew)
        low, high, gain = self.range
        level = round(255 * gain * (low + (high - low) * level / 255)) if lit.any() else level
        self.drew, sent = now, 0
        self.dirty |= (np.abs(color.astype(int) - self.color) > 1).any(1)
        need = self.dirty & lit                             # a dark key needs no color yet
        for i in range(0, N, BLOCK):                        # colors first, so a key never comes on in its old one
            if need[i:i + BLOCK].any():
                part = np.column_stack([color[i:i + BLOCK], np.full(BLOCK, 255, np.uint8)])
                self.tell(h, RGB, 10, i, BLOCK, *part.ravel().tolist())
                self.color[i:i + BLOCK], self.dirty[i:i + BLOCK] = color[i:i + BLOCK], False
                sent += 1
        sent += self.groups(h, lit, self.lit)
        self.lit = lit
        if level != self.level:
            self.tell(h, SET, 3, BRIGHTNESS, level)
            self.level, sent = level, sent + 1
        if sent:
            self.told = time.monotonic()
        elif time.monotonic() - self.told > 1:              # a picture that stands still: ask something, so we notice when the board is gone
            self.tell(h, GET, 3, BRIGHTNESS)
            self.told = time.monotonic()
        while self.heard(h):
            self.answered, self.seen = time.monotonic(), time.time()
        if time.monotonic() - self.answered > 3:
            raise OSError("the Keychron stopped answering")
        return sent > 0

    @staticmethod
    def heard(h):
        h.set_nonblocking(1)
        try:
            return bool(h.read(32))
        finally:
            h.set_nonblocking(0)

    def release(self, h):
        was = self.before
        for i in range(0, N, BLOCK):
            self.ask(h, RGB, 10, i, BLOCK, *was["leds"][3 * i:3 * (i + BLOCK)])
        for i in range(0, N, SPAN):
            part = was["groups"][i:i + SPAN]
            self.ask(h, RGB, 13, i, len(part), *part)
        for k, does in enumerate(was["does"]):
            self.ask(h, RGB, 15, k // 5, k % 5, 1, *does)
        self.ask(h, RGB, 8, was["type"])
        self.put(h, EFFECT, was["effect"])
        nap(.08)
        self.put(h, SPEED, was["speed"])
        self.put(h, COLOR, *was["color"])
        self.put(h, BRIGHTNESS, min(was["bright"] + 1, 255))         # it rounds down
        if self.same(self.read(h), was):
            forget("keychron")

    @staticmethod
    def same(now, was):
        return all(now[k] == was[k] for k in was if k != "bright") and abs(now["bright"] - was["bright"]) <= 1
