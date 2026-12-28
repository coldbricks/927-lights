"""The laptop itself: a ROG Strix SCAR 18 (G835). Keys, light bar and logo are one USB device, the lid is another."""
import struct
import sys
import time
import winreg
import hid
import numpy as np
from lights.geometry import LID_N
from lights.outputs import Output
from lights.pace import LID_HZ, Turns

VID, KB_PID, LID_PID = 0x0B05, 0x19B6, 0x193B


def model():
    """What Windows calls this PC."""
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\BIOS") as k:
            return str(winreg.QueryValueEx(k, "SystemProductName")[0])
    except OSError:                                 # a PC somebody built himself does not always have a name
        return "PC without a name"


def ours():
    """Is this the laptop the layout is made for? Other ROG laptops use the same USB IDs for other lids and other keys, so on those nothing may be touched."""
    return "--any-laptop" in sys.argv or "G835" in model() and "--no-laptop" not in sys.argv


class Nobody:
    """The laptop's own lights on any other PC. There are none, and the lights around it play anyway."""
    fps, error, frame = 0, "", None

    def start(self):
        pass

    def stop(self):
        pass


def _open(pid, page):
    if not ours():
        raise OSError(f"this is a {model()} and the layout is made for a G835, so its lights were left alone")
    for d in hid.enumerate(VID, pid):
        if d["usage_page"] == page:
            h = hid.device()
            h.open_path(d["path"])
            return h
    raise OSError(f"light controller {pid:04x} not found")


def _feature(h, data):
    if h.send_feature_report(bytes(data)) < 0:
        raise OSError(h.error() or "HID write failed")


class Keyboard(Turns, Output):
    """Standard Windows LampArray: keys, logo and light bar."""

    def open(self):
        h = _open(KB_PID, 0x59)
        _feature(h, [6, 0])                         # we drive the lamps
        self.nothing_shown()
        return h

    def release(self, h):
        _feature(h, [6, 1])                         # hand them back to the firmware

    def write(self, h, frame):
        ids = self.pick(frame)
        for s in range(0, len(ids), 8):
            chunk = ids[s:s + 8]
            b = bytearray(51)
            b[0], b[1], b[2] = 4, len(chunk), s + 8 >= len(ids)
            for k, i in enumerate(chunk):
                struct.pack_into("<H", b, 3 + 2 * k, int(i))
                b[19 + 4 * k:23 + 4 * k] = bytes((*frame[i].tolist(), 255))
            _feature(h, b)
        self.sent(ids, frame)
        self.seen = time.time()


class Lid(Output):
    """AniMe Vision: 810 white LEDs, sent as 490 + 320, then a flush."""
    period = 1 / LID_HZ
    RECLAIM = 5.0

    @staticmethod
    def packet(*head, data=b""):
        b = bytearray(640)
        b[0] = 0x5E
        b[1:1 + len(head)] = bytes(head)
        b[1 + len(head):1 + len(head) + len(data)] = data
        return b

    def open(self):
        h = _open(LID_PID, 0xFF31)
        _feature(h, self.packet(*b"ASUS Tech.Inc."))
        self.claim(h)
        return h

    def claim(self, h):
        _feature(h, self.packet(0xC3, 0x01, 0x00))  # display on
        _feature(h, self.packet(0xC0, 0x04, 3))     # full range; brightness is done in software
        _feature(h, self.packet(0xC4, 0x01, 0x80))  # built-in animation off, or it plays over our frames
        self.claimed = time.monotonic()

    def write(self, h, frame):
        if time.monotonic() - self.claimed > self.RECLAIM:      # Armoury Crate turns its own animation back on
            self.claim(h)
        raw = frame.tobytes()
        _feature(h, self.packet(0xC0, 0x02, *struct.pack("<HH", 1, 490), data=raw[:490]))
        _feature(h, self.packet(0xC0, 0x02, *struct.pack("<HH", 491, 320), data=raw[490:]))
        _feature(h, self.packet(0xC0, 0x03))
        self.seen = time.time()

    def release(self, h):
        self.write(h, np.zeros(LID_N, np.uint8))
        _feature(h, self.packet(0xC4, 0x01, 0x00))  # ASUS built-in animation back on
