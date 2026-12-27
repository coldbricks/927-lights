"""HID writers for the two light controllers. Each runs on its own thread and always sends the newest frame."""
import struct
import sys
import threading
import time
import winreg
import hid
import numpy as np
from geometry import N, LID_N

VID, KB_PID, LID_PID = 0x0B05, 0x19B6, 0x193B
KB_PER_TICK = 48        # measured: 48 lamps in 6 packets = ~104 updates/s, all 117 = ~50/s


def model():
    """What Windows calls this laptop."""
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\BIOS") as k:
        return str(winreg.QueryValueEx(k, "SystemProductName")[0])


def _open(pid, page):
    if "G835" not in model() and "--any-laptop" not in sys.argv:        # other ROG laptops use the same USB IDs for other lids and other keys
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


class Writer(threading.Thread):
    """Reopens by itself after sleep, unplug or a write error."""
    period = 0.01

    def __init__(self):
        super().__init__(daemon=True)
        self.frame = None
        self.fps = 0.0
        self.error = ""
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            h = None
            try:
                h = self.open()
                self.error = ""
                count, mark, due = 0, time.perf_counter(), time.perf_counter()
                while not self._halt.is_set():
                    if self.frame is not None:
                        self.write(h, self.frame)
                        count += 1
                    now = time.perf_counter()
                    if now - mark >= 1:
                        self.fps, count, mark = count / (now - mark), 0, now
                    due = max(due + self.period, now)
                    time.sleep(max(0, due - now))
            except (OSError, ValueError) as e:
                self.error, self.fps = str(e), 0.0
            finally:
                if h is not None:
                    try:
                        self.release(h)
                    except (OSError, ValueError):
                        pass
                    h.close()
            self._halt.wait(1.0)

    def stop(self):
        self._halt.set()
        self.join(3)


class Keyboard(Writer):
    """Standard Windows LampArray: keys, logo and light bar."""

    def open(self):
        h = _open(KB_PID, 0x59)
        _feature(h, [6, 0])                         # we drive the lamps
        self.shown = np.full((N, 3), -255, np.int16)
        self.age = np.zeros(N, np.float32)
        return h

    def release(self, h):
        _feature(h, [6, 1])                         # hand them back to the firmware

    def pick(self, frame):
        """The lamps that need it most; waiting raises priority so none is starved."""
        diff = np.abs(frame.astype(np.int16) - self.shown).max(1)
        stale = diff > 0
        self.age = np.where(stale, self.age + 1, 0)
        ids = np.argsort(-(diff + 3 * self.age) * stale)[:KB_PER_TICK]
        return ids[stale[ids]]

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
        self.shown[ids] = frame[ids]
        self.age[ids] = 0


class Lid(Writer):
    """AniMe Vision: 810 white LEDs, sent as 490 + 320, then a flush."""
    period = 1 / 60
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

    def release(self, h):
        self.write(h, np.zeros(LID_N, np.uint8))
        _feature(h, self.packet(0xC4, 0x01, 0x00))  # ASUS built-in animation back on
