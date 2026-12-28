"""Drawing tools: a 5x7 sign font, lettering, soft shapes, sparks, pictures that turn, hues, and the world map."""
from functools import lru_cache
import math
import numpy as np
from PIL import Image, ImageDraw
from lights.geometry import HERE, IS_KEY, LID_MASK, LW, LH, X, Y, U, V
from lights.lidtext import FONTS, font_at

# Space to Z, five columns each, lowest bit on top: the lettering every highway sign and ticker uses.
_DOTS = """0000000000 00005F0000 0007000700 147F147F14 242A7F2A12 2313086462 3649562050 0008070300 001C224100 0041221C00
2A1C7F1C2A 08083E0808 0050300000 0808080808 0000606000 2010080402 3E5149453E 00427F4000 4261514946 2141454B31 1814127F10
2745454539 3C4A494930 0171090503 3649494936 064949291E 0036360000 0056360000 0814224100 1414141414 0041221408 0201510906
324979413E 7E1111117E 7F49494936 3E41414122 7F4141221C 7F49494941 7F09090901 3E4149497A 7F0808087F 00417F4100 2040413F01
7F08142241 7F40404040 7F020C027F 7F0408107F 3E4141413E 7F09090906 3E4151215E 7F09192946 4649494931 01017F0101 3F4040403F
1F2040201F 3F4038403F 6314081463 0708700807 6151494543"""
_FONT = {chr(32 + n): np.array([[b >> r & 1 for b in bytes.fromhex(h)] for r in range(7)], float) for n, h in enumerate(_DOTS.split())}


# ---- letters --------------------------------------------------------------------------------------------------
# The light tells the story. A show may only write what it cannot do without: live numbers, flights, scores. Captions are for whoever switches them on.
# What you type yourself is not a caption and always shows.
LETTERS = dict(none=0, need=1, all=2)
allowed = [LETTERS["need"]]
hidden = [0]                                                # how many captions were left out, for the engine and the tests


def may(need):
    """Is this text shown right now?"""
    if allowed[0] > (0 if need else 1):
        return True
    hidden[0] += 1
    return False


def captions():
    """Are captions on? For a show that does something else without them."""
    return allowed[0] > 1


def shown(img, need=False):
    """For lettering that was made somewhere else."""
    return img if may(need) else np.zeros_like(img)


def sign(text, need=False):
    """Text as a (7, width) dot-matrix picture, or the same size and dark when it is not wanted. Do not draw on the result, it is shared."""
    img = _sign(text)
    return img if may(need) else np.zeros_like(img)


@lru_cache(600)
def _sign(text):
    parts = []
    for ch in text.upper():
        g = _FONT.get(ch, _FONT["?"])
        ink = np.flatnonzero(g.max(0))
        parts += [g[:, ink[0]:ink[-1] + 1] if len(ink) else np.zeros((7, 3)), np.zeros((7, 1))]
    return np.hstack(parts[:-1]) if parts else np.zeros((7, 1))


def stamp(lid, img, u, v, gain=1.0):
    """Lay a small picture on the lid with its top left corner at (u, v). Whatever hangs over the edge is cut off."""
    u, v, (h, w) = round(u), round(v), img.shape
    a, b, c, d = max(u, 0), min(u + w, LW), max(v, 0), min(v + h, LH)
    if a < b and c < d:
        lid[c:d, a:b] = np.maximum(lid[c:d, a:b], img[c - v:d - v, a - u:b - u] * gain)
    return lid


def lines(*rows, gain=1.0, need=False):
    """One or two lines of sign lettering, centered. A long single line sits higher, where the lid is wider."""
    lid = np.zeros((LH, LW))
    for n, text in enumerate(rows):
        img = sign(text, need)
        stamp(lid, img, (LW - img.shape[1]) / 2, 8 * n if len(rows) > 1 else 4 if img.shape[1] < 48 else 1, gain)
    return lid


def word(text, font="impact", rows=11, need=False):
    """Lettering for logos and big moments, in its own font whatever the panel says. (15, width). Do not draw on it, it is shared."""
    img = _word(text, font, rows)
    return img if may(need) else np.zeros_like(img)


@lru_cache(300)
def _word(text, font, rows):
    while True:
        f = font_at(font, rows)
        im = Image.new("L", (int(f.getlength(text)) + 14, LH), 0)
        ImageDraw.Draw(im).text((7, round((LH - rows) / 2) - f.getbbox("H")[1]), text, fill=255, font=f)
        g = np.asarray(im, float) / 255
        ink = np.flatnonzero(g.max(0) > .05)
        g = g[:, ink[0]:ink[-1] + 1] if len(ink) else np.zeros((LH, 1))
        if font in FONTS or rows <= 6 or (g.shape[1] <= LW and (stamp(np.zeros((LH, LW)), g, (LW - g.shape[1]) / 2, 0) * ~LID_MASK).sum() <= .02 * g.sum()):
            return g
        rows -= .5                                          # not the font it was made for: smaller, until all of it is on the lid


def big(text, font="impact", rows=11, gain=1.0, du=0, dv=0, need=False):
    """One word in the middle of the lid."""
    img = word(text, font, rows, need)
    return stamp(np.zeros((LH, LW)), img, (LW - img.shape[1]) / 2 + du, dv, gain)


def pose(img, u, v, angle=0.0, pivot=(0, 0), size=1.0):
    """A picture set down with its pivot point at (u, v) and turned around it. Angle in radians; for a nose on the right, + is nose up."""
    c, s, x, y = math.cos(angle) / size, math.sin(angle) / size, U - u, V - v
    h, w = img.shape
    col, row = np.clip(pivot[0] + x * c - y * s, -1, w) + 1, np.clip(pivot[1] + x * s + y * c, -1, h) + 1
    g = np.pad(img, ((1, 2), (1, 2)))
    i, j = col.astype(int), row.astype(int)
    a, b = col - i, row - j
    soft = (g[j, i] * (1 - a) + g[j, i + 1] * a) * (1 - b) + (g[j + 1, i] * (1 - a) + g[j + 1, i + 1] * a) * b
    return np.clip(soft * 1.5 - .25, 0, 1) if angle else soft


def span(t, a, b):
    """How far t has come on the way from a to b, 0..1."""
    return min(max((t - a) / (b - a), 0.0), 1.0)


def ease(k):
    """Soft start, soft stop."""
    k = np.clip(k, 0, 1)
    return k * k * (3 - 2 * k)


def disc(d, r, soft=1.0):
    """1 within r, 0 outside, with a soft rim."""
    return np.clip((r - d) / soft + .5, 0, 1)


def hue(h):
    """The pure color at each point of the wheel, 0..1."""
    return np.clip(np.abs((np.asarray(h, float)[..., None] * 6 + (0., 4., 2.)) % 6 - 3) - 1, 0, 1)


def to_line(px, py, x0, y0, x1, y1):
    """For every light: distance to a straight line, and how far along it the nearest point is."""
    dx, dy = x1 - x0, y1 - y0
    k = np.clip(((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
    return np.hypot(px - x0 - k * dx, py - y0 - k * dy), k


def art(*rows):
    """A small picture typed out in characters: # is bright, + is half, - is faint."""
    return np.array([[{"#": 1.0, "+": .5, "-": .2}.get(ch, 0.0) for ch in row] for row in rows])


_ECHO = np.exp(-((U.ravel()[:, None] - (X - 27) / 349 * 67) / 3.2) ** 2 - ((V.ravel()[:, None] - (Y - 70) / 108 * 14) / 2.4) ** 2) * IS_KEY
_ECHO /= _ECHO.sum(1, keepdims=True)


def echo(lamps):
    """The light of the keys, as the lid would show it. This is what plays there while a caption is left out."""
    return (_ECHO @ (lamps @ (.30, .55, .15))).reshape(LH, LW)


class Sparks:
    """Little lights with speed, weight and a short life. On the keys x and y are mm, on the lid they are dots."""

    def __init__(self, most=220):
        self.most, self.s = most, np.zeros((0, 9))          # x y vx vy age life r g b

    def add(self, n, x, y, vx, vy, life, color=(1, 1, 1)):
        new = np.zeros((n, 9))
        for k, q in ((0, x), (1, y), (2, vx), (3, vy), (5, life)):
            new[:, k] = q
        new[:, 6:] = color
        self.s = np.vstack([self.s, new])[-self.most:]

    def step(self, dt, weight=0.0, drag=0.0):
        s = self.s
        if len(s):
            s[:, 3] += weight * dt
            s[:, 2:4] *= math.exp(-drag * dt)
            s[:, :2] += s[:, 2:4] * dt
            s[:, 4] += dt
            self.s = s[s[:, 4] < s[:, 5]]
        return self

    def keys(self, width=10.0):
        s = self.s
        if not len(s):
            return np.zeros((len(X), 3))
        near = np.exp(-((X[:, None] - s[:, 0]) ** 2 + (Y[:, None] - s[:, 1]) ** 2) / width ** 2) * (1 - s[:, 4] / s[:, 5])
        return near @ s[:, 6:] * IS_KEY[:, None]

    def lid(self):
        s = self.s
        u, v = np.rint(s[:, 0]).astype(int), np.rint(s[:, 1]).astype(int)
        ok = (u >= 0) & (u < LW) & (v >= 0) & (v < LH)
        return np.bincount(v[ok] * LW + u[ok], ((1 - s[:, 4] / s[:, 5]) * s[:, 6:].max(1))[ok], LH * LW).reshape(LH, LW)


_SPOTX, _SPOTY = np.meshgrid(np.arange(20, 384, 4.0), np.arange(56, 186, 4.0))
_NEAREST = np.where(IS_KEY, np.hypot(_SPOTX[..., None] - X, _SPOTY[..., None] - Y), 1e9).argmin(-1)


def key_at(x, y):
    """The key nearest to each point on the board, mm."""
    row, col = _NEAREST.shape
    return _NEAREST[np.clip((np.asarray(y) - 54) / 4, 0, row - 1).astype(int), np.clip((np.asarray(x) - 18) / 4, 0, col - 1).astype(int)]


# ---- the world: cut in the empty Pacific, so the slanted ends of the lid cost only water ----------
WEST, NORTH, SOUTH = -144.0, 78.0, -52.0
_LAND = np.asarray(Image.open(HERE / "data" / "world.png"), float) / 255          # Natural Earth, 1 degree per dot


def lid_spot(lon, lat):
    return (np.asarray(lon) - WEST) % 360 / 360 * LW - .5, (NORTH - np.asarray(lat)) / (NORTH - SOUTH) * LH - .5


def key_spot(lon, lat):
    return 27 + (np.asarray(lon) - WEST) % 360 / 360 * 349, 70 + (NORTH - np.asarray(lat)) / (NORTH - SOUTH) * 108


def _land(lon, lat, wide, tall):
    a, b = np.meshgrid(np.linspace(-.45, .45, 8), np.linspace(-.45, .45, 8))
    row = np.clip(90 - (lat[..., None] + tall * b.ravel()), 0, 179).astype(int)
    return _LAND[row, (lon[..., None] + wide * a.ravel() + 180).astype(int) % 360].mean(-1)


LID_LON, LID_LAT = WEST + (U + .5) / LW * 360, NORTH - (V + .5) / LH * (NORTH - SOUTH)
KEY_LON, KEY_LAT = WEST + (X - 27) / 349 * 360, NORTH - (Y - 70) / 108 * (NORTH - SOUTH)
LID_LAND, KEY_LAND = _land(LID_LON, LID_LAT, 360 / LW, (NORTH - SOUTH) / LH), _land(KEY_LON, KEY_LAT, 19, 21)


class Guard:
    """Whatever a scene does, at whatever speed, the whole picture never flashes more than 3 times in a second."""
    SWING, MOST = .1, 3

    def __init__(self, seen):
        self.share = seen / seen.sum()                      # which lights exist
        self.t, self.rises, self.up, self.low, self.high = 0.0, [], False, 1.0, 0.0

    def __call__(self, picture, real):
        """picture is 0..1. A normal one comes back untouched; only a 4th flash inside a second is held down."""
        self.t += real
        now = float((picture * self.share).sum())
        if self.up:
            self.high = max(self.high, now)
            if now < self.high - self.SWING:
                self.up, self.low = False, now
            return picture
        self.low = min(self.low, now)
        if now > self.low + self.SWING:
            self.rises = [t for t in self.rises if self.t - t < 1.005]
            if len(self.rises) >= self.MOST:
                return picture * ((self.low + self.SWING * .9) / now)
            self.up, self.high = True, now
            self.rises.append(self.t)
        return picture
