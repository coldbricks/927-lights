"""How fast the laptop's own lamps can really change. The engine and the web page both go by this, so the page shows what the laptop shows."""
import numpy as np
from lights.geometry import N, LID_N

# Measured on a G835: 48 lamps in 6 packets go out about 104 times a second, all 117 at once only about 50 times. The lid takes 60 pictures a second.
AT_ONCE, KEYS_HZ, LID_HZ = 48, 104, 60


class Turns:
    """Which lamps get the next trip over USB: the ones that are most wrong. Waiting raises priority, so none is starved."""

    def nothing_shown(self):
        self.shown = np.full((N, 3), -255, np.int16)
        self.age = np.zeros(N, np.float32)

    def pick(self, frame):
        diff = np.abs(frame.astype(np.int16) - self.shown).max(1)
        stale = diff > 0
        self.age = np.where(stale, self.age + 1, 0)
        ids = np.argsort(-(diff + 3 * self.age) * stale)[:AT_ONCE]
        return ids[stale[ids]]

    def sent(self, ids, frame):
        self.shown[ids] = frame[ids]
        self.age[ids] = 0


class Pretend(Turns):
    """The laptop's lamps without the laptop: takes pictures at any pace and says what the real lamps would show by now."""

    def __init__(self):
        self.nothing_shown()
        self.shown[:] = 0
        self.lid, self.keys_due, self.lid_due = np.zeros(LID_N, np.uint8), 0.0, 1.0

    def step(self, frame, lid, dt):
        self.keys_due += dt * KEYS_HZ
        while self.keys_due >= 1:
            self.sent(self.pick(frame), frame)
            self.keys_due -= 1
        self.lid_due += dt * LID_HZ
        if self.lid_due >= .999:                            # a screen with 60 pictures a second shows every one of them
            self.lid, self.lid_due = lid, max(self.lid_due - 1, 0) % 1
        return self.shown.astype(np.uint8), self.lid
