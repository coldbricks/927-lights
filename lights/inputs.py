"""Live inputs: which keys are down (position only, never stored) and what is playing."""
import ctypes
import threading
import time
import warnings
from collections import deque
import numpy as np
from ctypes import wintypes
from lights.clock import nap
from lights.geometry import USAGE, VK, IS_KEY

BANDS = 24


class Keys:
    """Polls key state. Keeps only the lamp number of each new press, for drawing."""

    def __init__(self):
        self.get = ctypes.windll.user32.GetAsyncKeyState
        self.get.restype = ctypes.c_short
        self.map = [(int(i), VK[int(USAGE[i])]) for i in np.flatnonzero(IS_KEY) if int(USAGE[i]) in VK]
        self.down = {i: True for i, _ in self.map}  # ignore whatever is held at startup
        self.held = set()
        self.armed = False

    def off_pressed(self):
        """Ctrl+Alt+A, ignoring the press that started us."""
        down = all(self.get(vk) & 0x8000 for vk in (0x11, 0x12, 0x41))
        self.armed |= not down
        return down and self.armed

    def poll(self):
        hits = []
        for i, vk in self.map:
            is_down = bool(self.get(vk) & 0x8000)
            if is_down and not self.down[i]:
                hits.append(i)
            self.down[i] = is_down
        self.held = {i for i, d in self.down.items() if d}
        return hits


def pointer():
    """Where the mouse is across all screens, 0..1 each way. Asked only while a scene that looks at it is showing; never kept."""
    user, p = ctypes.windll.user32, wintypes.POINT()
    if not user.GetCursorPos(ctypes.byref(p)):
        return None                                     # locked screen
    x, y, w, h = (user.GetSystemMetrics(n) for n in (76, 77, 78, 79))
    return min(max((p.x - x) / max(w - 1, 1), 0.0), 1.0), min(max((p.y - y) / max(h - 1, 1), 0.0), 1.0)


class Analyzer:
    """Spectrum bands plus real bass hits. No tempo guess anywhere."""
    RATE, SIZE, HOP = 48000, 2048, 480

    def __init__(self):
        self.buf = np.zeros(self.SIZE, np.float32)
        self.win = np.hanning(self.SIZE).astype(np.float32)
        f = np.fft.rfftfreq(self.SIZE, 1 / self.RATE)
        edges = np.geomspace(40, 14000, BANDS + 1)
        self.idx = [np.flatnonzero((f >= a) & (f < b)) if ((f >= a) & (f < b)).any()
                    else np.array([np.abs(f - (a * b) ** .5).argmin()]) for a, b in zip(edges, edges[1:])]
        self.low = np.flatnonzero((f >= 30) & (f < 140))
        self.bands = np.zeros(BANDS, np.float32)
        self.peak = 1e-3
        self.prev_low = 0.0
        self.flux = deque(maxlen=60)
        self.since = 1.0
        self.kicks = 0
        self.kick_power = 0.0
        self.level = 0.0

    def feed(self, mono):
        self.buf = np.roll(self.buf, -len(mono))
        self.buf[-len(mono):] = mono
        dt = len(mono) / self.RATE
        self.level = float(np.sqrt(np.mean(mono ** 2)))
        spec = np.abs(np.fft.rfft(self.buf * self.win)) / (self.SIZE / 4)
        raw = np.array([spec[i].max() for i in self.idx], np.float32) * np.geomspace(1, 7, BANDS)
        self.peak = max(float(raw.max()), self.peak * .5 ** (dt / 4), 2e-3)     # auto gain, 4 s half-life
        target = np.clip(1 + 20 * np.log10(raw / self.peak + 1e-6) / 42, 0, 1)
        self.bands = np.where(target > self.bands, target, self.bands * np.exp(-dt / .16)).astype(np.float32)

        low = float(np.sqrt((spec[self.low] ** 2).sum()))
        rise = max(0.0, low - self.prev_low)
        self.prev_low = low
        self.since += dt
        past = np.array(self.flux) if len(self.flux) > 8 else np.array([1.0])
        if rise > past.mean() + 2.2 * past.std() and rise > .06 * self.peak and rise > 1e-3 and self.since > .11:
            self.kick_power = float(np.clip(low / self.peak, .35, 1))
            self.kicks += 1
            self.since = 0.0
        self.flux.append(rise)


class Audio(threading.Thread):
    """Listens to what the speakers play (never the microphone), and only while a scene asks for it."""

    def __init__(self):
        super().__init__(daemon=True)
        self.wanted = threading.Event()
        self.an = Analyzer()
        self.error = ""

    def run(self):
        import soundcard as sc
        warnings.filterwarnings("ignore", category=sc.SoundcardRuntimeWarning)
        while True:
            self.wanted.wait()
            try:
                spk = sc.default_speaker()
                mic = sc.get_microphone(spk.id, include_loopback=True)
                with mic.recorder(self.an.RATE, channels=2, blocksize=self.an.HOP) as rec:
                    self.error, check = "", time.monotonic()
                    while self.wanted.is_set():
                        self.an.feed(rec.record(self.an.HOP).mean(1).astype(np.float32))
                        if time.monotonic() - check > 3:        # follow a headphone / speaker switch
                            check = time.monotonic()
                            if sc.default_speaker().id != spk.id:
                                break
            except Exception as e:                              # device vanished: say so, retry
                self.error = f"audio: {e}"
                nap(1)
