"""Everything about words on the lid: fonts, size, effects and motion. The lid is 68 x 15 white LEDs."""
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from lights.brush import noise
from lights.geometry import LW, LH, U, V

_DIR = Path("C:/Windows/Fonts")
# id: (label, file, name of a bold variation if it has one, CSS family for the panel)
FONTS = {k: v for k, v in dict(
    highway=("HIGHWAY", "bahnschrift.ttf", "Bold", "Bahnschrift"),
    impact=("IMPACT", "impact.ttf", None, "Impact"),
    black=("BLACK", "seguibl.ttf", None, "Segoe UI Black"),
    cockpit=("COCKPIT", "OCRAEXT.TTF", None, "OCR A Extended"),
    terminal=("TERMINAL", "CascadiaMono.ttf", "Bold", "Cascadia Mono"),
    agency=("AGENCY", "AGENCYB.TTF", None, "Agency FB"),
    stencil=("STENCIL", "STENCIL.TTF", None, "Stencil"),
    slab=("SLAB", "ROCKEB.TTF", None, "Rockwell Extra Bold"),
    broadway=("BROADWAY", "BROADW.TTF", None, "Broadway"),
    bauhaus=("BAUHAUS", "BAUHS93.TTF", None, "Bauhaus 93"),
    showcard=("SHOWCARD", "SHOWG.TTF", None, "Showcard Gothic"),
    comic=("COMIC", "comicbd.ttf", None, "Comic Sans MS"),
).items() if (_DIR / v[1]).exists()} or dict(basic=("BASIC", None, None, "sans-serif"))
EFFECTS = ("shine", "solid", "outline", "negative", "wave", "breathe", "scanline", "glitch", "burn")
MOTIONS = dict(left="SCROLL LEFT", right="SCROLL RIGHT", bounce="BOUNCE", words="WORD BY WORD", still="HOLD STILL")
STYLE = dict(font=next(iter(FONTS)), size=12.0, tspeed=20.0, fx="shine", motion="left", spacing=0.0, weight=0.0,
             slant=False, sharp=False, caps=True)
RANGES = dict(size=(6, 15), tspeed=(4, 70), spacing=(0, 6), weight=(0, 1))
STAND_IN = dict.fromkeys(("agency", "impact"), ("bahnschrift.ttf", "Bold Condensed"))               # Agency comes with Office. Without it, this one is about as narrow, and every Windows has it
TIGHT = ("impact", "agency")                        # letters that need one more column between them
GAP = 46                                            # blank columns between two passes
now = dict(STYLE)                                   # the style in use; the engine keeps it current
_images, _fonts = {}, {}


def use(state):
    for k in STYLE:
        now[k] = state[k]


def font_at(name, rows):
    """The font sized so its capitals are `rows` LEDs tall, which makes every font match."""
    if (name, rows) not in _fonts:
        _, file, bold, _ = FONTS.get(name) or ("", *(STAND_IN[name] if name in STAND_IN and (_DIR / STAND_IN[name][0]).exists() else next(iter(FONTS.values()))[1:3]), "")

        def load(px):
            if not file:
                return ImageFont.load_default(px)
            f = ImageFont.truetype(str(_DIR / file), px)
            if bold:
                f.set_variation_by_name(bold)
            return f
        box = load(200).getbbox("H")
        _fonts[name, rows] = load(max(4, rows * 200 / (box[3] - box[1])))
    return _fonts[name, rows]


def text_image(text, rows):
    """Text as a (15, width) picture in the current font. Cached, since it is drawn every frame."""
    key = (text, rows, now["font"], now["spacing"], now["weight"], now["slant"], now["sharp"])
    if key not in _images:
        if len(_images) > 80:
            _images.clear()
        font, gap, pad = font_at(now["font"], rows), round(now["spacing"]) + (now["font"] in TIGHT), 6
        top = font.getbbox("H")[1]
        x, spots = 0, []
        for part in (text if gap else [text]):
            spots.append((x, part))
            x += round(font.getlength(part)) + gap
        im = Image.new("L", (max(int(x), 1) + 2 * pad, LH), 0)
        for x, part in spots:
            ImageDraw.Draw(im).text((pad + x, round((LH - rows) / 2) - top), part, fill=255, font=font)
        g = np.asarray(im, float) / 255
        if now["slant"]:
            g = np.stack([np.interp(np.arange(g.shape[1]) - .28 * (7 - r), np.arange(g.shape[1]), g[r]) for r in range(LH)])
        if now["weight"]:
            g = np.maximum(g, np.pad(g, ((0, 0), (1, 0)))[:, :-1] * now["weight"])
        if now["sharp"]:
            g = (g > .42) * 1.0
        ink = np.flatnonzero(g.max(0) > .05)
        _images[key] = g[:, ink[0]:ink[-1] + 1] if len(ink) else np.zeros((LH, 1))
    return _images[key]


def fitted(text, rows, width=54):
    """The text at this height, or smaller if that is what it takes to fit."""
    rows = float(rows)
    while (img := text_image(text, rows)).shape[1] > width and rows > 6:
        rows -= .5
    return img


def put(lid, img, u, gain=1.0):
    """Paste a text picture with its left side at u (fractions slide smoothly)."""
    i, f = math.floor(u), u - math.floor(u)
    for shift, k in ((i, 1 - f), (i + 1, f)):
        a, b = max(shift, 0), min(shift + img.shape[1], LW)
        if a < b and k:
            lid[:, a:b] += img[:, a - shift:b - shift] * k * gain
    return lid


def centered(text, rows=12, gain=1.0):
    img = fitted(text, rows)
    return put(np.zeros((LH, LW)), img, round((LW - img.shape[1]) / 2), gain)


def _grow(g):
    p = np.pad(g, 1)
    return np.maximum.reduce([p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])


class Words:
    """Moves text across the lid and dresses it up, following the current style."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.t, self.live, self.look = 0.0, None, None
        self.burst, self.tear = 1.0, np.zeros(LH)
        self.clear()

    def clear(self):
        self.passes, self.k, self.word, self.shown = [], 0.0, 0, 0.0

    def draw(self, dt, text, live=True):
        look = (live, now["motion"], now["font"], now["size"], now["spacing"], now["weight"], now["slant"], now["sharp"])
        if look != self.look:                       # restyled, or a feed came or went: start over with the new look
            self.look = look
            self.clear()
        self.t += dt
        g = np.clip(self.move(dt, text if text.strip() else " "), 0, 1)
        return getattr(self, now["fx"])(g)

    def move(self, dt, text):
        lid, rows, how, speed = np.zeros((LH, LW)), now["size"], now["motion"], now["tspeed"]
        if how == "words":
            words = [w for w in text.split() if any(ch.isalnum() for ch in w)] or [text]
            word = words[self.word % len(words)]
            self.shown += dt
            if self.shown > (.35 + .09 * len(word)) * 20 / speed + .15:
                self.word, self.shown = (self.word + 1) % len(words), 0.0
            img = fitted(word, rows)
            return put(lid, img, round((LW - img.shape[1]) / 2), min(1, (self.shown + .02) / .08))
        if how == "still" and (img := fitted(text, rows)).shape[1] <= 54:
            return put(lid, img, round((LW - img.shape[1]) / 2))
        if how == "bounce":
            img = text_image(text, rows)
            ends = sorted((8, LW - 8 - img.shape[1]))
            self.k += dt * speed / max(ends[1] - ends[0], 6)
            return put(lid, img, ends[1] - (ends[1] - ends[0]) * (.5 - .5 * math.cos(self.k * 2)))
        # Scrolling. Each pass keeps the words it started with; the next one picks up any change.
        self.passes = [[img, p + speed * dt] for img, p in self.passes if p < LW + img.shape[1]]
        if not self.passes or self.passes[-1][1] > self.passes[-1][0].shape[1] + GAP:
            self.passes.append([text_image(text, rows), 0.0])
        for img, p in self.passes:
            put(lid, img, p - img.shape[1] if how == "right" else LW - p)
        return lid

    # ---- effects: each takes the plain words (0..1) and returns the lid
    def solid(self, g):
        return g

    def shine(self, g):
        s = np.exp(-((((U + V * .8 - self.t * 44) % 130 - 30) / 5) ** 2))
        return g * (.75 + .5 * s) + .10 * s

    def outline(self, g):
        return np.clip(_grow(g) - g, 0, 1)

    def negative(self, g):
        return .8 * (1 - g)

    def wave(self, g):
        y = np.clip(V - 1.7 * np.sin(U * .16 - self.t * 4), 0, LH - 1.001)
        i = y.astype(int)
        return np.take_along_axis(g, i, 0) * (1 - y + i) + np.take_along_axis(g, i + 1, 0) * (y - i)

    def breathe(self, g):
        return g * (.25 + .75 * (.5 + .5 * math.sin(self.t * 2.2)))

    def scanline(self, g):
        return g * (.30 + .70 * ((V - self.t * 7) % 3 < 1.6))

    def glitch(self, g):
        if self.t > self.burst:
            self.burst = self.t + self.rng.choice([.05, .07, .6, 1.4, 2.6])
            hit = self.rng.random() < .6
            self.tear = np.repeat(self.rng.integers(-5, 6, 5), 3) * (self.rng.random(LH) < .55) * hit
        cols = np.clip(U + self.tear[:, None], 0, LW - 1).astype(int)
        return np.take_along_axis(g, cols, 1) * np.where(np.abs(self.tear) > 3, .55, 1)[:, None]

    def burn(self, g):
        heat = noise(U / 3.2, V / 3 + self.t * 5, self.t * 1.4)
        fire = np.clip(heat * 1.5 - .55 - (LH - 1 - V) * .045, 0, 1)
        return np.maximum(g * (.70 + .30 * heat), fire * .55 * (1 - np.clip(_grow(g) * 1.2, 0, 1)))
