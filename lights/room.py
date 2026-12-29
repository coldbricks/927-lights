"""The room around the laptop, painted out of the same picture. Only arithmetic in here; what talks to the lights is in outputs/.

A second keyboard   gets the picture of the laptop's keys, place for place.
Lights around you   The laptop's light bar is a ring. The room is the same ring, only bigger: a lamp on your right shows what the right side of the keyboard and the bar do.
Lights at the sky   What points at the ceiling is the sky over the picture: the far edge of the board, and whatever flashes.
The light on you    A white lamp on the screen takes the brightness of the whole picture, and is as warm or as cold as its colors.
"""
import json
import math
import numpy as np
from lights import levels
from lights.geometry import HERE, IS_BAR, IS_KEY, N, USAGE, X, Y
from lights.pixels import Guard

LUMA, DARK = np.array([.2126, .7152, .0722]), np.zeros(3)

# ---- a Keychron Q6 Max: 108 keys on 429 x 119 mm ------------------------------------------------------------------
BOARD = np.array(json.loads((HERE / "data" / "keychron_q6_max.json").read_text(encoding="utf8"))["leds"], float)          # x mm, y mm, width, height, key code
_ROWS = np.array([78.0, 94, 113, 131, 151, 171])            # where its six rows are on the laptop


def _board():
    """(108, 117): how much of every lamp of the laptop is in every key of the Keychron."""
    keys = np.flatnonzero(IS_KEY)
    row = np.array([np.abs(_ROWS - y).argmin() for y in Y[keys]])
    pad = X[keys] > 312                                     # the laptop's number pad and the four keys above it
    left, right = keys[~pad], keys[pad]
    lx, rx = (X[left].min(), X[left].max()), (X[right].min(), X[right].max())
    bx, by = BOARD[:, 0], np.rint((BOARD[:, 1] - 9.5) / 19.05 - .13).astype(int)
    num = bx > 350
    x = np.where(num, np.interp(bx, (bx[num].min(), bx[num].max()), rx), np.interp(bx, (9.5, 276.2, 352.4), (*lx, rx[0])))
    w = np.zeros((len(BOARD), N))
    for i in range(len(BOARD)):
        near = np.hypot((X[keys] - x[i]) / 9, (Y[keys] - np.interp(by[i], range(6), _ROWS)) / 8)
        q = np.exp(-near ** 2)
        w[i, keys] = np.where(q >= q.max() * .25, q, 0)
        same = np.where(USAGE[keys] == BOARD[i, 4], near, 99) if BOARD[i, 4] else [99]
        if min(same) < 3:                                   # the same key in about the same place: exactly the same light
            w[i] = 0
            w[i, keys[np.argmin(same)]] = 1
    return w / w.sum(1, keepdims=True)


TO_BOARD = _board()


def to_hs(rgb):
    """(n, 3) light to the firmware's own hue and saturation, 0..255. The exact reverse of hsv_to_rgb in QMK's color.c."""
    c = np.asarray(rgb, float)
    top, low = c.max(1), c.min(1)
    span = top - low
    r, g, b = c.T
    with np.errstate(divide="ignore", invalid="ignore"):
        wheel = np.where(top == r, (g - b) / span % 6, np.where(top == g, (b - r) / span + 2, (r - g) / span + 4))
        sat = np.where(span > 0, 255.9 - 256 * low / top, 0)
    return np.stack([np.rint(42.5 * np.where(span > 0, wheel, 0)) % 255, np.clip(sat, 0, 255)], 1).astype(np.uint8)


_L = np.arange(256) / 2.55
CURVE = np.ceil(255 * np.where(_L <= 8, _L / 902.3, ((_L + 16) / 116) ** 3) - 1e-9).astype(int)              # the value of a key -> how much light it really gives, 0..255. The CIE 1931 curve in QMK's led_tables.c, all 256 steps of it
VALUE = np.abs(np.arange(256)[:, None] - CURVE).argmin(1).astype(np.uint8)                                 # and the other way
_NEAR = np.array([(0, 0), *((h, s) for h in (-1, 0, 1) for s in (-1, 0, 1) if h or s)])[:, None]


def shown(hsv):
    """(..., 3) hue, saturation and value to the red, green and blue, 0..255, a board makes of them: hsv_to_rgb in QMK's color.c, in whole numbers like there."""
    h, s, v = np.moveaxis(np.asarray(hsv, int), -1, 0)
    v, part = CURVE[v], h * 6 // 255
    rest = (h * 2 - part * 85) * 3
    p, q, t = v * (255 - s) >> 8, v * (255 - (s * rest >> 8)) >> 8, v * (255 - (s * (255 - rest) >> 8)) >> 8
    return np.where(s[..., None] == 0, v[..., None], np.stack([np.choose(part % 6, c) for c in ((v, q, p, p, t, v), (t, v, v, q, p, p), (p, p, t, v, v, q))], -1))


def to_hsv(light):
    """(n, 3) light, 0..1, to the hue, saturation and value of every key. The board rounds down everywhere, and in the dark a color has only a few steps left: so try the nine nearest, and take what comes out best."""
    want = np.rint(255 * np.clip(light, 0, 1)).astype(int)
    hs = (to_hs(want).astype(int) + _NEAR) % (255, 256)
    tries = np.concatenate([hs, np.broadcast_to(VALUE[want.max(1)][:, None], (len(_NEAR), len(want), 1))], -1)
    best = ((shown(tries) - want) ** 2).sum(-1).argmin(0)
    return tries[best, np.arange(len(want))].astype(np.uint8)


class Steady:
    """A second keyboard with a brightness for every key gets the picture as it is. Only the flash limit is its own: as a whole it never comes up more than three times in a second."""

    def __init__(self, n):
        self.guard = Guard(np.ones(n))

    def __call__(self, frame, real):
        """frame: (n, 3) light, 0..1."""
        frame = np.asarray(frame, float)
        top = frame.max(1)
        return frame * (self.guard(top, real).sum() / max(top.sum(), 1e-9))


class OneLevel:
    """What a keyboard can show when every key has its own hue and saturation, but all of them share one brightness: which keys are lit, their colors, and how much light the board gives."""
    LIT, DARK, FORGET = .30, .18, .5                        # a key comes on above this share of the brightest one, and goes out below that. Seconds until a key that was outshone comes back

    def __init__(self, n):
        self.lit, self.floor, self.guard = np.zeros(n, bool), np.zeros(n), Guard(np.ones(n))

    def __call__(self, frame, real):
        """frame: (n, 3) light, 0..1."""
        light = np.asarray(frame, float).max(1)
        top = float(np.partition(light, -3)[-3])            # the third brightest: one spark does not set the pace for the whole board
        need = np.where(self.lit, self.DARK, self.LIT) * top
        self.floor *= np.exp(-real / self.FORGET)           # a dim key next to a flash stays dark for a moment. Otherwise it would blink with every flash
        self.lit = (light > np.maximum(need, self.floor)) & (light > .004)
        self.floor = np.where(light < need, np.maximum(self.floor, self.LIT * top), self.floor)
        safe = self.guard(self.lit * min(top, 1.0), real)   # as bright as the board will really look
        return self.lit, to_hs(frame), int(round(255 * safe.max()))


# ---- the lights in the room ---------------------------------------------------------------------------------------
def angle(x, y):
    """Direction seen from the middle of the laptop: 0 is straight ahead, 90 is right, 180 is behind you."""
    return np.degrees(np.arctan2(np.asarray(x, float) - 200, 145 - np.asarray(y, float))) % 360


_BAR, _KEYS = np.flatnonzero(IS_BAR), np.flatnonzero(IS_KEY)
_FAR = np.where(IS_KEY, np.exp(-((Y - 78).clip(0) / 45) ** 2), 0) + np.where(IS_BAR & (Y < 145), 1.5, 0)          # the sky: the far edge of the board


_UP = np.stack([_FAR, IS_KEY * 1.0])


def _around(a):
    """How much every lamp counts for a light in direction a."""
    off = lambda x, y: (angle(x, y) - a + 180) % 360 - 180
    w = np.zeros(N)
    w[_BAR] = np.exp(-(off(X[_BAR], Y[_BAR]) / 42) ** 2)
    w[_BAR] *= .6 / max(w[_BAR].sum(), 1e-6)
    k = np.exp(-(off(X[_KEYS], (Y[_KEYS] - 122) * 2.2 + 145) / 50) ** 2)
    w[_KEYS] = k * (.4 / max(k.sum(), 1e-6))
    return w


def vivid(light, w):
    """One color for many lamps. The bright ones decide which color it is; how much of the board is lit decides how bright. A plain average would be gray."""
    lum = light @ LUMA
    k = w * lum
    total = k.sum(-1)
    color = (k @ light) / np.maximum(total, 1e-9)[..., None]
    mean, top = total / np.maximum(w.sum(-1), 1e-9), (k @ lum) / np.maximum(total, 1e-9)
    return color * np.sqrt(mean / np.maximum(top, 1e-9))[..., None]


class Calm:
    """Guard, one for every light: none of them comes up more than three times in a second. A lamp beside you lights a whole wall, so each one counts by itself."""
    SWING, MOST, SPAN = Guard.SWING, Guard.MOST, 1.005

    def __init__(self, n):
        self.t, self.up, self.low, self.high, self.rises = 0.0, np.zeros(n, bool), np.ones(n), np.zeros(n), np.full((n, self.MOST), -9.0)

    def __call__(self, light, real):
        """light: (n, 3), 0..1. Only a fourth flash inside a second is held down."""
        self.t += real
        now = light @ LUMA
        self.high = np.where(self.up, np.maximum(self.high, now), self.high)
        fell = self.up & (now < self.high - self.SWING)
        self.low = np.where(fell, now, np.where(self.up, self.low, np.minimum(self.low, now)))
        self.up = self.up & ~fell
        rose = ~self.up & (now > self.low + self.SWING)
        full = rose & (self.t - self.rises[:, 0] < self.SPAN)          # the third last rise is less than a second old
        new = rose & ~full
        self.rises[new] = np.column_stack([self.rises[new][:, 1:], np.full(new.sum(), self.t)])
        self.up, self.high = self.up | new, np.where(new, now, self.high)
        return light * np.where(full, (self.low + self.SWING * .9) / np.maximum(now, 1e-9), 1)[:, None]


class Room:
    """Keeps the pace: light comes up fast and goes down softly, and no lamp flashes more than three times in a second."""
    RISE, FALL, SKY_RISE, SKY_FALL = .03, .22, .08, .45

    def __init__(self):
        self.angles, self.w = (), np.zeros((0, N))
        self.ring, self.sky = np.zeros((0, 3)), np.zeros((2, 3))
        self.calm = Calm(0), Calm(2)

    def place(self, angles):
        """Where the lights are, in degrees around the laptop."""
        angles = tuple(float(a) for a in angles)
        if angles != self.angles:
            new = len(angles) != len(self.angles)
            self.angles, self.w = angles, np.array([_around(a) for a in angles]).reshape(-1, N)
            if new:
                self.ring, self.calm = np.zeros((len(angles), 3)), (Calm(len(angles)), self.calm[1])

    @staticmethod
    def follow(old, new, real, rise, fall):
        return old + (new - old) * np.where(new > old, 1 - math.exp(-real / rise), 1 - math.exp(-real / fall))

    def step(self, light, real, contrast=(1, 1, 1)):
        """light: (117, 3) linear, 0..1. contrast: of the ring, the sky and the light on you. Gives ((lights, 3), (3,), (3,)), linear: those three."""
        light = np.clip(light, 0, 1)
        if len(self.w):
            self.ring = self.calm[0](self.follow(self.ring, levels.steeper(vivid(light, self.w), contrast[0]), real, self.RISE, self.FALL), real)
        self.sky = self.calm[1](self.follow(self.sky, levels.steeper(vivid(light, _UP), np.array(contrast[1:])[:, None]), real, self.SKY_RISE, self.SKY_FALL), real)
        return self.ring, *self.sky


def to_hsi(rgb):
    """Hue 0..360, saturation 0..100 and intensity 0..1 of one linear color."""
    r, g, b = (float(v) for v in rgb)
    top, low = max(r, g, b), min(r, g, b)
    if top < 1e-4:
        return 0.0, 0.0, 0.0
    d = top - low
    h = 0.0 if d < 1e-6 else (g - b) / d % 6 if top == r else (b - r) / d + 2 if top == g else (r - g) / d + 4
    return 60 * h % 360, 100 * d / top, top


def to_white(rgb):
    """The same for a lamp that is only white: how bright, 0..1, and how warm, in kelvin."""
    r, _, b = (float(v) for v in rgb)
    return float(np.dot(rgb, LUMA)), 2700 + 3800 * (b / (r + b) if r + b > 1e-4 else .5)
