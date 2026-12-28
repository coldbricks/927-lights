"""What every show has in common.

A show is a small class. step(c) returns (lamps, lid): lamps is (117, 3) RGB, lid is (15, 68) white, both 0..1.
"""
import math
import numpy as np
from lights.brush import CYAN, WHITE, gauss, paint
from lights.geometry import LW, U, X, Y


class Scene:
    name = tag = ""
    accent = CYAN
    audio = False           # needs the speaker listener
    hears = False           # plays by itself, and follows the music when there is some
    needs = ()              # feeds it uses, by name
    likes = ()              # feeds that make it more exact, but it plays fine without them
    keys = game = False     # reads key presses / is playable
    solo = False            # draws its own key presses, so no rings on top
    gentle = False          # a key press warms the board there and cools again, instead of throwing a ring
    mouse = False           # wants to know where the pointer is
    wild = False            # may flash as fast as the music does
    can_level = False       # has a real up and down, and can draw the lid level with the laptop (c.level) instead of along the banner
    punch = 1.0             # per light: how far it may go past the KEYS brightness slider (strobes). An (117, 1) array, set in step
    private = False         # only plays when it is picked: never comes up by itself, not even when the lights start
    info = ""               # one line for the panel

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def step(self, c):
        raise NotImplementedError


class KeyRings:
    """Rings from each key press, drawn over any scene. Over a gentle one: a spot that warms up and cools again."""

    def __init__(self):
        self.live = []

    def apply(self, c, out, lid, color, gentle=False):
        self.live = [r for r in self.live if c.t - r[1] < (4 if gentle else 1.4) and c.t >= r[1]] + [(i, c.t) for i in c.hits]
        self.live = self.live[-14:]
        for i, t0 in self.live:
            a = c.t - t0
            if gentle:
                warm = gauss(np.hypot(X - X[i], (Y - Y[i]) * 1.2), 17 + 5 * a) * min(a / .15, 1) * math.exp(-a / .9)
                out = out + (1 - np.clip(out, 0, 1)) * paint(warm * .6, color)
                continue
            d = np.hypot(X - X[i], (Y - Y[i]) * 1.25)
            ring = gauss(d - a * 300, 15) * math.exp(-a / .38)
            out = out + paint(ring * 1.1, color) + paint(gauss(d, 9) * math.exp(-a / .16), WHITE)
            u0 = float(np.clip((X[i] - 36) / 330, 0, 1)) * (LW - 1)
            lid = lid + gauss(np.abs(U - u0) - a * 62, 1.6) * math.exp(-a / .4) * .8
        return out, lid
