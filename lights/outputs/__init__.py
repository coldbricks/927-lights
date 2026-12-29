"""Where the light goes: the laptop itself, a Keychron, Govee lights, Aputure and amaran lights, a Litra Glow.

Every kind of light runs on its own thread, so one that is asleep, unplugged or slow never holds up another.
"""
import json
import threading
import time
from pathlib import Path
from lights.clock import nap


class Output(threading.Thread):
    """Always sends the newest frame. Reopens by itself after sleep, unplug or an error, and hands everything back when it stops."""
    period = .01                                            # seconds between two frames, at most this fast

    def __init__(self):
        super().__init__(daemon=True)
        self.frame = None
        self.fps = 0.0
        self.error = ""
        self.hint = ""                                      # it plays, but there is something you should know
        self.seen = 0.0                                     # when the device itself last answered (time.time), not when we last sent
        self.lights = {}                                    # id -> dict(name, seen, ...), for outputs that are many lights
        self.dark, self.blacked = False, set()              # does it end in the dark, and which of its lights are dark because you switched them off
        self._halt = threading.Event()

    def open(self):
        raise NotImplementedError

    def write(self, h, frame):
        raise NotImplementedError

    def release(self, h):
        """Put everything back the way it was."""

    def close(self, h):
        h.close()

    def put_back(self):
        """After a crash: hand back what an earlier run could not."""
        h = self.open()
        try:
            self.release(h)
        finally:
            self.close(h)

    def run(self):
        while not self._halt.is_set():
            h = None
            try:
                h = self.open()
                self.error, self.seen = "", time.time()
                count, mark, due = 0, time.perf_counter(), time.perf_counter()
                while not self._halt.is_set():
                    if self.frame is not None:
                        count += self.write(h, self.frame) is not False         # False: nothing had changed, so nothing was sent
                    now = time.perf_counter()
                    if now - mark >= 1:
                        self.fps, count, mark = count / (now - mark), 0, now
                    due = max(due + self.period, now)
                    nap(max(0, due - now))
            except Exception as e:                          # whatever it was: say it, wait, try again
                self.error, self.fps = str(e) or type(e).__name__, 0.0
            finally:
                if h is not None:
                    try:
                        self.release(h)
                    except Exception:
                        pass
                    self.close(h)
            self._halt.wait(1.0)

    def leave(self, dark=False):
        """Stop soon. Does not wait. dark: you switched it off, so its lamps go dark instead of back to what they were."""
        self.dark = self.dark or dark
        self._halt.set()

    def stop(self, wait=6):
        self.leave()
        if self.is_alive():
            self.join(wait)


# ---- how it was before ------------------------------------------------------------------------------------
# On disk, so that a crash or a power cut cannot leave somebody's lights in the middle of a show.
BEFORE = Path(__file__).parents[2] / "before.json"
_lock = threading.Lock()


def _read():
    try:
        return json.loads(BEFORE.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}


def remember(name, state):
    """How a light was before we touched it. If an earlier run never got to put it back, that older state is the true one."""
    with _lock:
        d = _read()
        d.setdefault(name, state).pop("dark", None)
        BEFORE.write_text(json.dumps(d), encoding="utf8")
        return d[name]


def forget(name):
    """It is back the way it was."""
    with _lock:
        d = _read()
        if d.pop(name, None) is not None:
            BEFORE.write_text(json.dumps(d), encoding="utf8") if d else BEFORE.unlink(missing_ok=True)


def stays_dark(name):
    """You switched it off, so it is dark and stays that way. How it was is only kept for the case that it plays again."""
    with _lock:
        d = _read()
        if name in d:
            d[name]["dark"] = True
            BEFORE.write_text(json.dumps(d), encoding="utf8")


def sleeps(name):
    """A keyboard that ended in the dark. How it was stays on disk until the next show, because a keyboard comes back with its light."""
    with _lock:
        d = _read()
        d[name]["dark"] = "asleep"
        BEFORE.write_text(json.dumps(d), encoding="utf8")


def asleep(name):
    """How a keyboard was before it went to sleep, or None."""
    was = _read().get(name, {})
    return {k: v for k, v in was.items() if k != "dark"} if was.get("dark") == "asleep" else None


def forget_dark():
    """The show is over. What you switched off stays off."""
    for name, was in _read().items():
        if was.get("dark") is True:
            forget(name)


def waiting(kind=""):
    """Which lights still wait to be put back, after a crash: {name: how it was}. With a kind, only those, and by their own id."""
    return {name[len(kind):].strip(): was for name, was in sorted(_read().items()) if name.startswith(kind) and not was.get("dark")}
