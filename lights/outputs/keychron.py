"""A Keychron keyboard, every key its own color and its own brightness, on the firmware it comes with. Made on a Q6 Max (ANSI, firmware v1.1.1 of April 30, 2025).

Keychron's firmware is open source, and its own web page, Keychron Launcher, sets colors over a raw USB channel (usage page 0xFF60, 32 bytes a message). The commands used here:

  A1                              version and date of the firmware
  07 03 <what> <value>            lighting: 1 brightness, 2 effect (0 switches the light off), 3 speed, 4 hue and saturation. 08 reads them back
  A8 09 / 0A <first> <count> ...  read or set the color of up to nine keys: hue, saturation, value
  A8 0C / 0D <first> <count> ...  read or set the group of up to 28 keys: 0 or 1
  A8 0E / 0F <group> 0 1 ...      read or set what a group does
  A7 0B                           read after how many seconds without a key the light goes off when the keyboard is not on its cable

Only the keyboard's memory changes, never its flash: nothing wears out, and switching it off and on brings its own lighting back. USB only, because over Bluetooth this channel does not exist.

There are two kinds of firmware, and they do different things with the same message.
  single   The one on the keyboard here, measured with a camera: every key shows its own value, and the brightness of the board counts for nothing.
  shared   The source Keychron published on May 30, 2025, a month younger: the value of a key counts for nothing, and all keys share the brightness of the board. There the keys are split in two groups. One shows
           its colors, the other plays an effect that is dark until a key is pressed. So a key is lit or black, and the board gets brighter and darker as a whole. Written after the source, not seen on a real one yet.

Traps: when an effect starts, the board takes brightness, speed and color from its flash again, so ours have to come a moment later. It rounds down, so 191 reads back as 190.
And with the switch at its back on Bluetooth or 2.4 GHz it turns its light off after ten minutes without a key, whatever we send, even with the cable plugged in. On CABLE it never does.
"""
import ctypes
import re
import time
import hid
import numpy as np
from lights.clock import nap
from lights.levels import Range
from lights.outputs import Output, asleep, forget, remember, sleeps
from lights.room import BOARD, VALUE, OneLevel, Steady, to_hsv

VID, PID, PAGE, USAGE = 0x3434, 0x0860, 0xFF60, 0x61
SET, GET, RGB = 0x07, 0x08, 0xA8
BRIGHTNESS, EFFECT, SPEED, COLOR = 1, 2, 3, 4
PER_KEY, TWO_GROUPS, ON_PRESS = 23, 24, 18                  # effect numbers
KEYCHRON_RGB = 0x80                                         # the bit a board sets when it knows these commands
SHARED_SINCE = "2025-05-30"                                 # firmware built from this day on: one brightness for all keys
N, BLOCK, SPAN = len(BOARD), 9, 28


def on_air():
    """Is the keyboard connected over Bluetooth right now? Windows knows. Then the switch at its back is not on CABLE, even with the cable plugged in."""
    if not hasattr(ctypes, "WinDLL"):
        return False
    cm, size, u = ctypes.WinDLL("cfgmgr32"), ctypes.c_ulong(), ctypes.byref
    cm.CM_Get_Device_ID_List_SizeW(u(size), "BTHLEDEVICE", 0x101)              # 0x101: of this kind, and there
    names = ctypes.create_unicode_buffer(max(size.value, 1))
    cm.CM_Get_Device_ID_ListW("BTHLEDEVICE", names, size, 0x101)
    connected = (ctypes.c_byte * 20)(*bytes.fromhex("2663DA83 A697 8840 9453A1923F573B29 0F000000"))                 # DEVPKEY_Device_IsConnected, from Windows' own devpkey.h
    for name in names[:].split("\0"):
        if f"VID&02{VID:04X}_PID&{PID:04X}" in name.upper():
            node, kind, yes, n = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_byte(), ctypes.c_ulong(1)
            if not cm.CM_Locate_DevNodeW(u(node), name, 0) and not cm.CM_Get_Parent(u(node), node, 0) and not cm.CM_Get_DevNode_PropertyW(node, u(connected), u(kind), u(yes), u(n), 0) and yes.value:
                return True
    return False


class Keychron(Output):
    period = 1 / 60                                         # the board itself draws a new picture every 16 ms
    range = 0.0, 1.0, 1.0                                   # darkest and brightest, and the master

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
            built = re.search(rb"\d{4}-\d\d-\d\d", self.ask(h, 0xA1, same=1))
            self.single = bool(built) and built[0].decode() < SHARED_SINCE
            now = self.read(h)
            if asleep("keychron") and now["effect"]:
                forget("keychron")                          # the last show left its light off, and you switched it on again since: what it does now counts
            self.before = remember("keychron", now)
            (self.start_single if self.single else self.start_shared)(h)
            self.drew = time.perf_counter()
            self.answered = self.told = time.monotonic()
            self.looked, self.hint, self.seen = 0.0, "", time.time()
        except Exception:
            h.close()
            raise
        return h

    # ---- the wire ----------------------------------------------------------------------------------------------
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

    @staticmethod
    def heard(h):
        h.set_nonblocking(1)
        try:
            return bool(h.read(32))
        finally:
            h.set_nonblocking(0)

    def put(self, h, what, *value):
        self.ask(h, SET, 3, what, *value, same=3 + len(value))

    def get(self, h, what):
        return self.ask(h, GET, 3, what, same=3)[3:5]

    def read(self, h):
        """Everything we are about to change."""
        return dict(leds=[b for i in range(0, N, BLOCK) for b in self.ask(h, RGB, 9, i, BLOCK)[3:3 + 3 * BLOCK]], groups=[b for i in range(0, N, SPAN) for b in self.ask(h, RGB, 12, i, min(SPAN, N - i))[3:3 + min(SPAN, N - i)]],
                    does=[list(self.ask(h, RGB, 14, group, n, 1)[3:11]) for group in (0, 1) for n in range(5)], type=self.ask(h, RGB, 7)[3], color=list(self.get(h, COLOR)),
                    bright=self.get(h, BRIGHTNESS)[0], effect=self.get(h, EFFECT)[0], speed=self.get(h, SPEED)[0])

    # ---- a brightness for every key ------------------------------------------------------------------------------
    def start_single(self, h):
        self.hsv, self.steady, self.spread = np.zeros((N, 3), np.uint8), Steady(N), Range()
        for i in range(0, N, BLOCK):                        # dark first
            self.ask(h, RGB, 10, i, BLOCK, *[0] * 3 * BLOCK)
        self.ask(h, RGB, 8, 0)                              # plain colors, no breathing
        self.put(h, EFFECT, PER_KEY)

    def paint_single(self, h, frame, real):
        low, high, gain = self.range
        new, sent = to_hsv(self.spread(self.steady(frame, real), low, high) * gain), 0
        black = new[:, 2] == 0
        new[black, :2] = self.hsv[black, :2]                # black has no color, so there is nothing to send
        moved = (np.abs(new.astype(int) - self.hsv) > (1, 1, 0)).any(1)
        for i in range(0, N, BLOCK):
            if moved[i:i + BLOCK].any():
                self.tell(h, RGB, 10, i, BLOCK, *new[i:i + BLOCK].ravel().tolist())
                self.hsv[i:i + BLOCK] = new[i:i + BLOCK]
                sent += 1
        return sent

    # ---- one brightness for all of them ----------------------------------------------------------------------------
    def start_shared(self, h):
        self.lit, self.picture = np.zeros(N, bool), OneLevel(N)
        self.groups(h, self.lit)                            # dark first
        for group, what in ((0, PER_KEY), (1, ON_PRESS)):
            self.ask(h, RGB, 15, group, 0, 1, what, 0, 0, 255, 0x88, 0x13, 0, 0)
            for n in range(1, 5):
                self.ask(h, RGB, 15, group, n, 1, *[0] * 8)
        self.ask(h, RGB, 8, 0)
        self.put(h, EFFECT, TWO_GROUPS)
        nap(.08)                                            # it has to draw once before it takes a brightness
        self.level, self.color, self.dirty = -1, np.zeros((N, 2), np.uint8), np.ones(N, bool)

    def groups(self, h, lit, before=None):
        sent = 0
        for i in range(0, N, SPAN):
            part = lit[i:i + SPAN]
            if before is None or (part != before[i:i + SPAN]).any():
                self.tell(h, RGB, 13, i, len(part), *(1 - part.astype(int)).tolist())
                sent += 1
        return sent

    def paint_shared(self, h, frame, real):
        lit, color, level = self.picture(frame, real)
        low, high, gain = self.range
        level, sent = VALUE[round(255 * gain * min(low + (high - low) * level / 255, 1))] if lit.any() else 0, 0
        level = min(int(level) + 1, 255) if level else 0    # it rounds down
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
        return sent

    # ---- both -------------------------------------------------------------------------------------------------------
    def write(self, h, frame):
        """frame: (108, 3) light, 0..1."""
        now = time.perf_counter()
        real, self.drew = now - self.drew, now
        sent = (self.paint_single if self.single else self.paint_shared)(h, frame, real)
        now = time.monotonic()
        if sent:
            self.told = now
        elif now - self.told > 1:                           # a picture that stands still: ask something, so we notice when the board is gone
            self.tell(h, GET, 3, EFFECT)
            self.told = now
        while self.heard(h):
            self.answered, self.seen = time.monotonic(), time.time()
        if time.monotonic() - self.answered > 3:
            raise OSError("the Keychron stopped answering")
        if now - self.looked > 5:
            self.looked, air = now, on_air()
            if air and not self.hint:
                self.hint = f"it is on Bluetooth, so its light goes off after {int.from_bytes(self.ask(h, 0xA7, 0x0B)[3:5], 'little') // 60} minutes without a key. Put the switch at its back on CABLE"
            elif not air:
                self.hint = ""
        return sent > 0

    def release(self, h):
        """Its own effect first: everything after that happens behind it, and nobody sees a half-restored board."""
        was = self.before
        self.put(h, EFFECT, was["effect"])
        if self.dark:
            self.put(h, EFFECT, 0)                          # off again before it has drawn a single picture. Its own light switch (Fn and Tab) brings its own light back, and so does the next show
        for i in range(0, N, BLOCK):
            self.ask(h, RGB, 10, i, BLOCK, *was["leds"][3 * i:3 * (i + BLOCK)])
        for i in range(0, N, SPAN):
            part = was["groups"][i:i + SPAN]
            self.ask(h, RGB, 13, i, len(part), *part)
        for k, does in enumerate(was["does"]):
            self.ask(h, RGB, 15, k // 5, k % 5, 1, *does)
        self.ask(h, RGB, 8, was["type"])
        if self.dark:
            sleeps("keychron")
            return
        nap(.08)
        self.put(h, SPEED, was["speed"])
        self.put(h, COLOR, *was["color"])
        self.put(h, BRIGHTNESS, min(was["bright"] + 1, 255))
        if self.same(self.read(h), was):
            forget("keychron")

    @staticmethod
    def same(now, was):
        """Is it back? A board whose light is off takes no brightness, speed or color, so those do not count then."""
        live = ("speed", "color") if was["effect"] else ()
        return all(now[k] == was[k] for k in ("leds", "groups", "does", "type", "effect", *live)) and (not live or abs(now["bright"] - was["bright"]) <= 1)
