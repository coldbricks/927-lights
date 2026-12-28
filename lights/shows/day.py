"""Low key: one ordinary day, from a snow day at 5:45 a.m. to the red-eye at four the next morning. Ten lights everybody knows and nobody ever looks at.

What is real about them:
  Math test     Look up at a clock and its first second takes too long. That is real (chronostasis): the eye jumps, and the brain fills the gap with what it sees next.
  Copy room     PC LOAD LETTER is what a LaserJet says when the paper cassette is out of letter-size paper.
  Fire alarm    Strobes flash once or twice a second and all at the same instant (NFPA 72). The horn is "temporal three": half a second on, half off, three times, then a second
                and a half of nothing.
  Phantom jam   Twenty-four cars on one road that wraps over three rows of keys. Each driver only watches the one ahead (the Intelligent Driver Model of Treiber, Hennecke and
                Helbing). One of them taps the brakes, and the jam that makes rolls backward, against the traffic. In Japan 22 real cars on a ring road did the same thing.
  Motel pool    Every wave bends the light a little; where the rays cross it is bright. Worked out from the curve of the water, not painted.
  Dial-up       The keys are a waterfall display, 0 to 3,700 Hz from left to right: dial tone, touch tones, ringing, the 2,100 Hz answer tone that flips over every 450 ms,
                300-baud chatter, test tones with four gaps in them, and then all of it at once. When it connects, the speaker goes quiet.
  Popcorn       The plate goes around once in ten seconds, and the pops come in a bell curve: a few, a lot, a few.
  Laundromat    In a drum half a meter wide clothes stick to the wall above 60 turns a minute. Any slower and they fall off near the top, which is what washes them.
  Red-eye       A right-hand window seat, so the light on the wing tip is green, and the strobe next to it flashes twice.
Sources: Yarrow and others, Nature 414 (2001); Wikipedia "PC LOAD LETTER", "Fire alarm notification appliance" and "Answer tone"; ScienceDaily, March 4, 2008 (the ring road);
Oona Raisanen, "The sound of the dialup, pictured" (windytan.com, 2012), for the order of the tones; a US patent on microwave turntables (ten seconds a turn on 60 Hz).

The logo on the lid has a job in every one of them: the street light, the light on the copier, a brake light, the neon sign.
POPCORN reads the space bar: stop it at 0:01, before it beeps. The slow ones let a key press warm the board (gentle).
"""
from functools import lru_cache
import math
import numpy as np
from lights.geometry import IS_BAR, IS_FRONT, IS_KEY, IS_LOGO, LH, LU, LV, LW, N, RISE, STEP, U, V, X, Y, lid_edges, lid_grid, lid_spot_level
from lights.lidtext import put
from lights.pixels import Sparks, art, big, disc, ease, lines, pose, shown, sign, span, stamp, to_line, word
from lights.brush import fbm, gauss, noise, paint, ramp, rgb, TAU
from lights.shows.base import Scene
from lights.shows.aircraft import PUNCH, cover, over
from lights.shows.mind import LETTER
from lights.shows.more import LAMP
from lights.shows.night import Glow

NOTHING = np.zeros((LH, LW))
DIGIT = {"0": LAMP[0x62]} | {str(n): LAMP[0x58 + n] for n in range(1, 10)}             # the number pad
FACE = np.hypot(U - 33.5, V - 7)


def near(px, py, wide, squash=1.0):
    """How much of a light at (px, py) reaches every lamp. px and py may be lists: one column for each light."""
    px, py = np.atleast_1d(px), np.atleast_1d(py)
    return gauss(np.hypot(X[:, None] - px, (Y[:, None] - py) * squash), wide)


def clock(hour, minute, second=None):
    """A wall clock, as big as the lid allows."""
    lid = .46 * gauss(FACE - 6.9, .6)
    for k in range(12):
        a = k * TAU / 12
        lid = np.maximum(lid, (.8 if k % 3 == 0 else .4) * gauss(np.hypot(U - 33.5 - 5.6 * math.sin(a), V - 7 + 5.6 * math.cos(a)), .6))
    hands = [((hour + minute / 60) / 12, 3.4, .8, 1.0), (minute / 60, 5.2, .65, 1.0)] + ([(second / 60, 6.0, .5, .5)] if second is not None else [])
    for turn, long, wide, bright in hands:
        d, _ = to_line(U, V, 33.5, 7, 33.5 + long * math.sin(TAU * turn), 7 - long * math.cos(TAU * turn))
        lid = np.maximum(lid, bright * gauss(d, wide))
    return lid


# ---- 5:45 a.m. --------------------------------------------------------------------------------------------
class SnowDay(Glow):
    """Dark, snow on the glass, a plow goes by, and the list of closed schools crawls past. You came in one letter too late, so you wait for the whole alphabet."""
    name, tag, accent, LOOP, can_level = "SNOW DAY 5:45AM", "still dark, snow on the glass, and you wait for your school to come up", rgb("#9CC8FF"), 92.0, True
    CRAWL = "    ".join(("MAPLE HOLLOW CLOSED", "NORTH FORK 2 HR DELAY", "OTTER CREEK CLOSED", "PINE GROVE CLOSED", "QUARRY ROAD CLOSED", "STONE MILL 2 HR DELAY", "WILLOW BEND CLOSED",
                         "ASH HILL CLOSED", "BEAR SWAMP CLOSED", "CEDAR LAKE 2 HR DELAY", "FROG HOLLOW CLOSED", "YOUR SCHOOL"))
    COLD, LAMPLIT = rgb("#C4DCFF"), rgb("#FFC078")

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.x, self.y, self.close, self.turn = r.uniform(8, 396, 52), r.uniform(0, 1, 52), r.uniform(0, 1, 52), r.uniform(0, TAU, 52)
        self.u, self.v = r.uniform(0, 67, 26), r.uniform(0, 1, 26)
        self.lu, self.lv = r.uniform(0, 67, 80), r.uniform(0, 1, 80)                       # level, there is three times as much sky, and the banner is a window in it

    def draw(self, t, c):
        t %= self.LOOP
        y, x = 44 + (self.y + t * (.045 + .075 * self.close)) % 1 * 150, self.x + 9 * np.sin(t * .45 + self.turn)
        flake = np.clip((near(x, y, 6 + 5 * self.close) * (.20 + .60 * self.close)).sum(1), 0, 1)[:, None]
        lamp = gauss(np.hypot(X - 322, (Y - 64) * 1.15), 64)                               # the street light, and the snow in it
        out = paint(.055 + .08 * fbm(X / 70, Y / 50, t / 20), rgb("#2C5CFF")) + paint(.42 * lamp, rgb("#FF7A1E"))
        out = out * (1 - flake) + flake * (self.COLD + lamp[:, None] * (self.LAMPLIT - self.COLD))
        deep = (5 + 31 * span(t, 0, 84)) * (.65 + .7 * noise(X / 55, 3, 1))                # it piles up on the sill
        out = cover(out, np.clip((Y - 184 + deep) / 9, 0, 1), rgb("#8FB4FF") * .56)
        for start in (13, 47):                                                             # the plow
            q = (t - start) / 9
            if 0 < q < 1:
                px, power = -70 + 540 * q, math.sin(math.pi * q) ** .8
                sweep = np.exp(3.2 * (np.cos(np.arctan2(215 - Y, X - px) - TAU * .85 * t) - 1)) * np.exp(-np.abs(X - px) / 170)
                out = cover(cover(out, .85 * power * sweep, rgb("#FF7200")), .30 * power * gauss(X - px - 110, 60) * np.clip((Y - 30) / 140, 0, 1), rgb("#FFF0D8"))
        since = t - 66
        if since > 0:                                                                      # YES
            out = over(np.clip(out, 0, 1), paint(math.exp(-since / 1.1) * gauss(np.hypot(X - 201, Y - 122) - 190 * since, 46), rgb("#FFB43C")))
        out[IS_LOGO] = rgb("#FF7A1E") * (.50 + .10 * noise(t * .7, 3, 3))                      # the logo is the street light
        bed = 1 - .74 * ease((t - 79) / 5) * (1 - ease((t - 89) / 3))
        self.info = "a quarter to six" if t < 5 else "the plow" if any(0 < t - s < 9 for s in (13, 47)) else "you just missed your letter" if t < 26 else "come on, come on" if t < 62 else \
            "..." if t < 66 else "CLOSED. Go back to bed" if t < 80 else "back to sleep"
        fu, fv, tall, top = (self.lu, self.lv, 48, -17) if c.level else (self.u, self.v, 17, -1)
        v, u = (fv + t * (.05 + .05 * (fv * 7 % 1)) * 17 / tall) % 1 * tall + top, fu + 2.2 * np.sin(t * .5 + fv * 40)
        gu, gv = lid_grid(c.level)
        snow = (gauss(np.hypot(gu[..., None] - u, gv[..., None] - v), .62) * (.22 + .4 * (fu * 3 % 1))).max(-1)
        if t < 5:
            lid = np.maximum(snow, big("5:45", "highway", 11, .85 * span(t, 0, .6) * (1 - ease((t - 4.2) / .7))))
        elif t < 66:
            text = word(self.CRAWL, "highway", 9)
            stop = 34 + word("YOUR SCHOOL", "highway", 9).shape[1] / 2 - text.shape[1]
            lid = put(.8 * snow, text, 68 + (stop - 68) * span(t, 5, 63.5), .85 if t < 64 else .85 * (.45 + .55 * (t * 2 % 1 < .5)))
        else:
            lid = np.maximum(snow * (.4 + .6 * span(t, 78, 82)), big("CLOSED", "impact", 13, 1 - ease((t - 77) / 3), dv=-15 * (1 - ease((t - 66) / .3))))
        return out * bed, lid


# ---- 10:20 a.m. -------------------------------------------------------------------------------------------
@lru_cache(None)
def _written(text):
    """A line of handwriting for the lid, and where every character ends."""
    parts, ends = [], []
    for ch in text:
        g = shown(np.vstack([art("##.", "..#", ".#.", "###"), np.zeros((3, 3))])) if ch == "\u00b2" else sign(ch)
        parts += [g, np.zeros((7, 1))]
        ends.append(sum(p.shape[1] for p in parts))
    return np.hstack(parts[:-1]), ends


class MathTest(Glow):
    """Every key is a desk with a white sheet on it. They hand them in one after another, one tube is dying, and you are the X."""
    name, tag, accent, LOOP = "HIGH SCHOOL MATH TEST", "10:20 a.m.: solve for X, under a dying tube, while everybody else gets up and leaves", rgb("#F4FFD8"), 92.0
    ROOM = (np.array([59., 153, 247, 341]), np.array([78., 122, 166]))
    ON = dict(LETTER) | {"=": LAMP[0x2E], "-": LAMP[0x2D], "+": LAMP[0x2E], "(": LAMP[0x26], ")": LAMP[0x27], "\u00b2": LAMP[0x1F]}
    LINES = ((4.5, 8.5, "X\u00b2-5X+6=0"), (18.5, 10.5, "(X-2)(X+3)"), (40, 8, "X=2 OR 3"))       # when, how long it takes, what
    LOOKS = ((0, 4.5, 10, 20), (15, 18.5, 10, 31), (36, 40, 10, 44), (54, 58.5, 10, 55))           # every time you look, the hands have hardly moved
    PLANE = art("#..........", "##...##....", "###..###...", ".##########", "....####...", ".....##....")

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        w = np.stack([gauss(X - x, 62) * gauss(Y - y, 30) for y in self.ROOM[1] for x in self.ROOM[0]], 1) + 1e-6
        self.under, self.bad = w / w.sum(1, keepdims=True), int(r.choice((1, 2, 5, 6)))
        keys = r.permutation(np.flatnonzero(IS_KEY & (np.arange(N) != LETTER["X"])))
        self.leave = np.full(N, 76.5) + (166 - Y) / 60                                     # the last ones wait for the bell
        self.leave[keys[:-9]] = 19 + 53 * np.linspace(0, 1, len(keys) - 9) ** .72
        self.leave[LETTER["X"]] = 79.6

    def draw(self, t, c):
        t %= self.LOOP
        tube = np.ones(12)
        tube[self.bad] = .06 + .94 * (noise(t * 2.4, 1, 4) > .44) * (noise(t * .31, 9, 2) < .60) * (.82 + .18 * noise(t * 17, 5, 1))
        for row in range(3):                                                               # the last one out turns off the lights
            tube[4 * row:4 * row + 4] *= 1 - ease((t - 82.4 - .5 * row) / .15) + ease((t - 90.6) / 1.2)
        light = self.under @ tube
        here = 1 - ease((t - self.leave) / 1.1) + ease((t - 90) / 1.6)
        sheet = np.clip(here, 0, 1) * (.92 + .08 * noise(np.arange(N) * 7.3, 0, t * 4))
        out = paint(light * .13, rgb("#A85A20")) * (1 - sheet[:, None]) + paint(light * .74 * sheet, rgb("#ECFFE8"))
        out = over(np.clip(out, 0, 1), paint(.16 * gauss(X - 20, 70) * (1 - .4 * light), rgb("#FFC884")))            # a window, far away
        for start, long, text in self.LINES:                                               # the keys of what you write light up in pencil yellow
            img, ends = _written(text)
            for ch, end in zip(text, ends):
                a = t - start - long * end / img.shape[1]
                if 0 < a < 1.3 and ch in self.ON:
                    out = cover(out, np.where(np.arange(N) == self.ON[ch], 1 - a / 1.3, 0), rgb("#FFB000"))
        out = cover(out, np.where((np.arange(N) == LETTER["X"]) | IS_LOGO, .75 * (t < 80), 0), rgb("#FFB000") * (.7 + .3 * math.sin(t * 1.7)))
        gone = int((self.leave[IS_KEY] < t).sum())
        look = next((k for k in self.LOOKS if k[0] <= t < k[1]), None)
        paper = .06 * (np.abs(V - 9) < .5) + .06 * (np.abs(V - 13) < .5)
        if look:
            a = t - look[0]
            sec = 23 + (0 if a < 1.7 else 1 + int(a - 1.7))                                # the first second takes forever
            late = look[3] == 55 and a > 2.7
            self.info = "that second took forever" if a < 1.7 else "five minutes left" if look[3] == 55 else f"{look[2]}:{look[3]}. Still"
            return out, clock(look[2], look[3] + late, sec if not late else 0) * span(a, 0, .12)
        if t < 54:
            start, long, text = [k for k in self.LINES if k[0] <= t][-1]
            img, ends = _written(text)
            if "+3" in text and t > 32.2:                                                  # wrong sign. Rub it out
                img = _written("(X-2)(X-3)")[0]
            shown = img * (np.arange(img.shape[1]) < img.shape[1] * span(t, start, start + long))
            at, writing = img.shape[1] * span(t, start, start + long), t < start + long
            if "+3" in text and 30.6 < t < 32.8:
                a, b = ends[6], ends[7]
                shown = shown.copy()
                shown[:, a:b] *= noise(np.arange(b - a) * 1.7, 2, t * 14) * (1 - span(t, 30.8, 32)) if t < 32.2 else np.arange(b - a) < (b - a) * span(t, 32.2, 32.8)
                at, writing = (a + b) / 2 + 2 * math.sin(t * 16), True
            left = (LW - img.shape[1]) // 2
            lid = stamp(paper.copy(), shown, left, 1, .92)
            if writing:                                                                    # the pencil
                u, v = left + at, 4 + 2.6 * math.sin(t * 13)
                d, _ = to_line(U, V, u, v, u + 11, v + 9)
                lid = np.maximum(lid, np.maximum(.42 * gauss(d, .9), gauss(np.hypot(U - u, V - v), .9)))
            self.info = f"{gone} of them are done already" if gone and t % 14 > 7 else "wrong sign. Rub it out" if 30 < t < 33 else "solve for X" if t < 40 else "two or three. Both"
        elif t < 74.5:                                                                     # done, and four minutes to spare
            a = t - 58.5
            q = ease(span(a, 9.5, 14.5)) * span(a, 9.5, 14.5)
            img = self.PLANE * (np.arange(11) < 11 * span(a, .8, 7.5))
            lid = np.maximum(pose(img, 18 + 62 * q, 7 - 9 * q, .30 * q, (5, 3)), paper * (1 - q))
            if a < 7.5:
                u, v = 13 + 11 * span(a, .8, 7.5), 6.5 + 2.6 * math.sin(t * 13)
                lid = np.maximum(lid, np.maximum(.42 * gauss(to_line(U, V, u, v, u + 11, v + 9)[0], .9), gauss(np.hypot(U - u, V - v), .9)))
            self.info = "done. Now draw a plane on it" if a < 8 else "cleared for takeoff"
        elif t < 80:
            lid, self.info = lines("PENCILS", "DOWN", gain=.95), "pencils down"
        else:
            lid = big("B+", "comic", 12, .95 * span(t, 84, 84.4) * (1 - span(t, 87.2, 87.6))) if t < 87.6 else lines("NICE", "PLANE", gain=.9 * (1 - span(t, 91, 92)))
            self.info = "the last one out gets the lights" if t < 84 else "B plus. Nice plane"
        return out, lid


# ---- 1 p.m. -----------------------------------------------------------------------------------------------
@lru_cache(None)
def _sheets():
    """What people put on the glass."""
    r = np.random.default_rng(6)
    page = np.zeros((LH, LW))
    for v in range(1, 14, 2):
        page[v] = np.repeat(r.random(17) > (.22 if v > 1 else .5), 4) * (.8 if v > 1 else 1) * (np.arange(LW) % 4 < 3)
    hand = np.maximum(disc(np.hypot((U - 27) / 1.25, V - 7.6), 5.2, 1.2), .8 * disc(np.abs(V - 7.6), 3.1, 1) * (U < 25))
    for u, v, a, b in ((30, 3.4, 45, 1.6), (32, 6.0, 50, 5.2), (32, 8.8, 49, 9.2), (30, 11.4, 43, 13.0), (24, 3.6, 33, -.8)):
        hand = np.maximum(hand, disc(to_line(U, V, u, v, a, b)[0], 1.25, .9))
    head = disc(np.hypot((U - 33.5) / 1.75, V - 7.2), 7.6, 1.5) * .62
    for u in (25.5, 41.5):
        head = np.maximum(head * (1 - .9 * gauss(np.hypot((U - u) / 1.7, V - 4.2), 1.5)), .95 * gauss(np.hypot((U - u - (4 if u < 33 else -4) * 0) / 1.6, V - 9.8), 2.0))
    head = np.maximum(head, gauss(np.hypot(U - 33.5, V - 7), 2.1)) * (1 - .9 * gauss(np.hypot((U - 33.5) / 2.2, V - 12), 1.1))
    cat = disc(np.hypot((U - 33.5) / 1.35, V - 8.6), 5.9, 1.2) * .7
    for way in (-1, 1):
        x = (U - 33.5) * way
        cat = np.maximum(cat, .85 * ((x > 2.2) & (x < 8.4) & (V > 7.5 - 1.25 * (x - 1.6)) & (V > -1 + 1.9 * (x - 5.6)) & (V < 7)))
        cat = cat * (1 - .95 * gauss(np.hypot((x - 3.4) / 1.1, V - 7.6), 1.25))
        for v in (9.4, 11.4):
            cat = np.maximum(cat, .55 * gauss(to_line(x, V, 7, 10.4, 15, v)[0], .5))
    cat = cat * (1 - .8 * gauss(np.hypot((U - 33.5) / 1.3, V - 10.6), 1.0))
    return dict(page=page, hand=hand, face=np.clip(head, 0, 1), cat=np.clip(cat, 0, 1))


class CopyRoom(Scene):
    """The lamp slides under the glass, ten times. The seventh time it does not come back."""
    name, tag, accent = "COPY ROOM 1PM", "the light slides under the glass, again and again. Then: PC LOAD LETTER", rgb("#C8FFD8")
    SHEETS = ("page", "page", "hand", "page", "face", "page", "cat", "hand", "face", "page")
    EACH, SCAN, BACK, STUCK, JAM = 3.5, 2.0, .8, 1.05, 12.5
    LOOP = 1.5 + EACH * len(SHEETS) + JAM + 4.5

    def __init__(self, seed=None):
        super().__init__(seed)
        self.t = 0.0

    def where(self, t):
        """Which copy, how far into it, and the seconds since it got stuck (or None)."""
        t -= 1.5
        jam = 6 * self.EACH + self.STUCK
        stuck = t - jam if jam <= t < jam + self.JAM else None
        t = jam if stuck is not None else t - self.JAM if t >= jam + self.JAM else t
        return int(max(t, 0) // self.EACH), t % self.EACH if t >= 0 else self.EACH - .01, stuck

    def step(self, c):
        self.t = (self.t + c.dt) % self.LOOP
        n, a, stuck = self.where(self.t)
        over_ = n >= len(self.SHEETS)
        if a < self.SCAN:
            q, lamp = a / self.SCAN, ease(a / .12)
        else:
            q, lamp = 1 - ease((a - self.SCAN) / self.BACK), .10 + .9 * math.exp(-(a - self.SCAN) / .10)
        kicked = stuck - (self.JAM - 1.3) if stuck is not None else -1
        jolt = 7 * math.sin(kicked * 46) * math.exp(-kicked / .22) if kicked > 0 else 0.0
        if stuck is not None:
            lamp = .30 * math.exp(-stuck / 1.2) + .05 if kicked < 0 else .3 + .7 * (noise(self.t * 9, 0, 1) > .45)
        if over_ or self.t < 1.5:
            q, lamp = 0.0, .06
        x = 12 + 380 * q + jolt
        core, halo = gauss(X - x, 12) * lamp, np.exp(-np.abs(X - x) / 46) * lamp
        out = paint(.016 + .016 * noise(X / 60, Y / 50, self.t / 7), rgb("#7090FF")) + paint(.42 * halo, rgb("#50FF9A"))
        out = cover(out, core, rgb("#F0FFE8"))
        self.punch = 1 + .5 * core[:, None] * IS_KEY[:, None]
        state = np.zeros(N)
        if stuck is not None:
            state[LAMP[0x58]] = .15 + .85 * (.5 - .5 * math.cos(TAU * .8 * stuck))
            out = cover(over(np.clip(out, 0, 1), paint(.10 * near(367, 159, 60)[:, 0] * state[LAMP[0x58]], rgb("#FF7A00"))), state, rgb("#FF8A00"))
        elif not over_:
            state[DIGIT[str((n + 1) % 10)]] = .9
            out = cover(out, state, rgb("#28FF60"))
        out[IS_LOGO] = rgb("#FF8A00") * state.max() if stuck is not None else rgb("#28FF60") * (.30 + .5 * lamp)       # ready, busy, or not happy
        self.info = "PC LOAD LETTER. What does that even mean" if stuck is not None and kicked < 0 else "somebody kicks it" if stuck is not None else "done. Nobody picks them up" if over_ else \
            f"copy {n + 1} of {len(self.SHEETS)}" + dict(page="", hand=": a hand, every time", face=": Friday, somebody's face", cat=": whose cat is this")[self.SHEETS[n]]
        col = 67 - 67 * q                                                                  # they see it from behind
        img = _sheets()[self.SHEETS[min(n, 9)]]
        if stuck is not None and stuck > 1.3:
            show = .35 + .65 * (stuck * .8 % 1 < .62) if kicked < 0 else 1.0
            return out, np.roll(lines("PC LOAD", "LETTER", gain=show), round(jolt / 3), 1)
        if over_ or self.t < 1.5:
            return out, .10 * _sheets()["page"] * (1 - span(self.t, 1.2, 1.5)) * over_
        if a < self.SCAN:
            lid = img * (U >= col) * (.55 + .45 * np.exp(-(U - col) / 14)) + lamp * gauss(U - col, 1.5)
        else:                                                                              # and out it comes
            slide = ease((a - self.SCAN - .25) / .85) * 72
            lid = stamp(NOTHING.copy(), img, -slide, 0, .62)
        return out, np.clip(lid, 0, 1)


# ---- 3 p.m. -----------------------------------------------------------------------------------------------
class FireAlarm(Scene):
    """Sun on the desks, one minute to go, and then every strobe in the building at once. Everybody walks out slowly, happy."""
    name, tag, accent = "FIRE ALARM 3PM", "every strobe in the building at the same instant, once a second. Nobody runs, everybody is happy", rgb("#FF2A18")
    LOOP, GO, STOP = 74.0, 7.0, 53.0
    UNITS = np.array([[62., 60], [182, 60], [302, 60], [372, 122], [110, 176], [262, 176]])
    SHIRTS = np.array([rgb(h) for h in ("#FF5038", "#3C7CFF", "#FFC83C", "#40D880", "#D8D8E8", "#B060FF")])
    KID = (art(".##.", ".##.", "####", ".##.", ".##.", "#..#"), art(".##.", ".##.", "####", ".##.", ".##.", ".##."))

    def __init__(self, seed=None):
        super().__init__(seed)
        r, n = self.rng, 34
        self.t, self.hot = 0.0, near(self.UNITS[:, 0], self.UNITS[:, 1], 21).max(1)
        self.halo = near(self.UNITS[:, 0], self.UNITS[:, 1], 40).max(1)
        self.px, self.py, self.shirt = r.uniform(60, 376, n), r.choice((78., 94, 151, 169), n), self.SHIRTS[r.integers(0, 6, n)]
        self.off = self.GO + 1.4 + np.sort(r.uniform(0, 21, n))
        self.off = self.off[np.argsort(np.argsort(self.px + r.uniform(-90, 90, n)))]       # the ones by the door go first
        self.gait = r.uniform(0, 1, n)

    def kids(self, t):
        """Where everybody is: out to the hallway in the middle, and along it to the exit on the left."""
        a = np.maximum(t - self.off, 0)
        first = np.abs(122 - self.py) / 34
        y = self.py + np.sign(122 - self.py) * np.minimum(a, first) * 34
        return self.px - np.maximum(a - first, 0) * 40, y, a

    def step(self, c):
        self.t = (self.t + c.dt) % self.LOOP
        t, ring = self.t, self.GO <= self.t < self.STOP
        a = (t - self.GO) % 1.0
        flash = math.exp(-a / .055) if ring else 0.0
        horn = float(ease(a / .03) * (1 - ease((a - .5) / .04))) if ring and (t - self.GO) % 4 < 3 else 0.0
        sun = 1 - ease((t - self.GO) / .4) + ease((t - 57) / 5)
        shafts = gauss((X + .75 * Y + 3 * math.sin(t / 9)) % 104 - 52, 24) * (.75 + .25 * noise(X / 14, Y / 14, t / 2.5))
        out = paint(sun * (.10 + .62 * shafts), rgb("#FFB24A")) + paint(.045 + .02 * noise(X / 50, Y / 50, t / 5), rgb("#7C98FF"))
        x, y, walk = self.kids(t)
        there = (x > 6) * (1 - ease((t - self.STOP - 1) / 2))
        body = near(x, y, 8.5, 1.0) * there * (.62 + .38 * flash) * (1 if ring else .5 + .5 * (t > self.GO))
        out = over(np.clip(out, 0, 1), np.clip(body @ self.shirt, 0, 1))
        out = np.maximum(out, paint(.85 * horn * self.halo * .75 + .10 * horn, rgb("#FF1408")))
        out = over(out, paint(np.clip(flash * (self.hot + .84 + .22 * self.halo), 0, 1), rgb("#F2F6FF")))
        door = np.where(IS_BAR, X < 200, False) | (np.arange(N) == LAMP[0x29])
        out[door] = np.maximum(out[door], rgb("#00FF48") * .62)
        far = IS_BAR & (X > 200)
        trucks = ease((t - 33) / 3) * (1 - ease((t - 56) / 3))
        spin = max(math.cos(TAU * 1.15 * t), 0) ** 3
        out[far] = np.maximum(out[far] * (1 - trucks), trucks * (rgb("#FF1000") * spin + rgb("#FFFFFF") * .5 * max(-math.cos(TAU * 1.15 * t), 0) ** 6))
        out = over(np.clip(out, 0, 1), paint(trucks * .30 * spin * gauss(X - 392, 60) * IS_KEY, rgb("#FF1000")))
        self.punch = 1 + (PUNCH - 1) * flash * IS_KEY[:, None]
        if t < self.GO:
            self.info = "one more minute"
            return out, clock(2, 59, 53 + int(t)) * span(t, 0, .4)
        if ring:
            left = int((x > 6).sum())
            self.info = "nobody runs" if t < 16 else f"{left} still inside" if left else "the trucks are here" if t > 34 else "everybody is out"
            if t < 19:                                                                     # FIRE: dark letters in the flash, lit by the horn in between
                text = big("FIRE", "impact", 13)
                return out, np.clip(flash * (1 - text) + text * (.24 + .60 * horn) * (1 - flash), 0, 1)
            lid = .10 + .90 * flash * (.55 + .45 * gauss(V - 3, 6))                        # you only see them when it flashes
            for k in range(7):
                u = 72 + k * 13.5 - (t - 19) * 5.6 + 3 * self.gait[k]
                if -5 < u < 70:
                    kid = self.KID[int((t * 2.1 + self.gait[k]) * 2) % 2]
                    lid = lid * (1 - .96 * stamp(NOTHING.copy(), kid, u, 8 - (t * 4.2 + self.gait[k] * 9) % 1.4 // 1))
            sign_ = big("EXIT", "highway", 9, 1.0) if t > 41 else None
            return out, np.clip(lid if sign_ is None else np.maximum(lid * .6, sign_ * (.45 + .55 * horn)), 0, 1)
        self.info = "all clear" if t < 60 else "somebody burned popcorn in the teachers' lounge"
        if t < 60:
            return out, lines("ALL", "CLEAR", gain=.9 * span(t, 53.8, 54.6) * (1 - span(t, 59.4, 60)))
        text = word("SOMEBODY BURNED THE POPCORN", "highway", 9)
        return out, put(NOTHING.copy(), text, 68 - (t - 60) * (68 + text.shape[1]) / 13.6, .9)


# ---- 5:15 p.m. --------------------------------------------------------------------------------------------
class Road:
    """Cars that only watch the one ahead. 460 m of road, 1,152 mm of keys: three rows, and the end of one is the beginning of the next."""
    LONG, WANT, TIME, PUSH, BRAKE, SPACE, CAR = 460.0, 30.0, 1.5, .7, 2.5, 2.0, 5.0

    def __init__(self, cars, want=None):
        self.want = want or self.WANT
        self.x, self.a = np.arange(cars) * self.LONG / cars, np.zeros(cars)
        slow, fast = 0.0, self.want
        for _ in range(50):                                                                # the speed at which nobody has to do anything
            v = (slow + fast) / 2
            slow, fast = (v, fast) if 1 - (v / self.want) ** 4 > ((self.SPACE + v * self.TIME) / (self.LONG / cars - self.CAR)) ** 2 else (slow, v)
        self.v = np.full(cars, slow)

    def step(self, dt, tap=False, limit=None):
        for _ in range(max(math.ceil(dt / .06), 1)):
            d, v = dt / max(math.ceil(dt / .06), 1), self.v
            gap = (np.roll(self.x, -1) - self.x) % self.LONG - self.CAR
            need = self.SPACE + np.maximum(v * self.TIME + v * (v - np.roll(v, -1)) / (2 * math.sqrt(self.PUSH * self.BRAKE)), 0)
            self.a = self.PUSH * (1 - (v / (self.want if limit is None else limit)) ** 4 - (need / np.maximum(gap, .5)) ** 2)
            if tap:
                self.a[0] = -3.5
            self.v = np.maximum(v + self.a * d, 0)
            self.x = (self.x + self.v * d) % self.LONG


class PhantomJam(Scene):
    """The near lanes are yours: red. Nobody crashed. Somebody tapped the brakes, and the stop rolls backward for miles."""
    name, tag, accent = "PHANTOM JAM 5:15PM", "nobody crashed. One guy tapped his brakes, and the jam rolls backward for miles", rgb("#FF3018")
    LOOP, FAST, TAP, ROWS, BACK = 86.0, 5.0, 9.0, (131., 151, 169), (113., 94, 78)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.t = 0.0
        self.start()

    def start(self):
        self.near, self.far = Road(24), Road(13, 24.0)
        self.near.x = self.near.x + self.rng.uniform(0, 460)
        self.past, self.wait, self.jam, self.back, self.t, self.went, self.track = np.zeros((LH, LW)), 0.0, None, 0.0, 0.0, 0.0, []

    @staticmethod
    def lay(road, rows, way):
        """Road meters as millimeters on the keys."""
        s = road.x / road.LONG * 3
        k = s.astype(int) % 3
        return (12 + (s % 1) * 382) if way > 0 else (394 - (s % 1) * 382), np.asarray(rows)[k]

    def step(self, c):
        self.t += c.dt
        if self.t > self.LOOP:
            self.start()
        t, road = self.t, self.near
        busy = ease(t / 2.5) * (1 - ease((t - 80) / 5))
        road.step(c.dt * self.FAST, self.TAP < t < self.TAP + .5)
        x, y = self.lay(road, self.ROWS, 1)
        stuck = road.v < 2.0
        if stuck.sum() > 1:                                                                # where the jam is. Its cars stand still: it moves because some join behind and some leave in front
            at = np.exp(2j * math.pi * road.x[stuck] / road.LONG).mean()
            self.went += np.angle(at / self.jam) / TAU * road.LONG if self.jam is not None else 0.0
            self.jam = at
            if not self.track or t - self.track[-1][0] > .25:                              # so its speed takes a few seconds of watching
                self.track = self.track[-24:] + [(t, self.went)]
                self.back = (self.track[0][1] - self.went) / max((t - self.track[0][0]) * self.FAST, 1e-6) if len(self.track) > 12 else 0.0
        else:
            self.jam, self.back, self.track = None, 0.0, []
        look = 7.0 if stuck.sum() > 2 else None                                            # and the other side slows down to look
        self.far.step(c.dt * self.FAST, False, look)
        brake = np.clip((-road.a - .25) / .6, 0, 1) + stuck
        shape = np.abs(Y[:, None] - y) < 9
        red = gauss(X[:, None] - x, 9.5) * shape * (.24 + .76 * np.clip(brake, 0, 1))
        fx, fy = self.lay(self.far, self.BACK, -1)
        ahead = fx - X[:, None]                                                            # white ones come toward you: a lamp, and light on the road in front of it
        white = (gauss(ahead, 8) * .85 + (ahead > 0) * np.exp(-np.maximum(ahead, 0) / 20) * .26) * (np.abs(Y[:, None] - fy) < 9)
        dusk = 1 - .75 * span(t, 0, 80)
        out = paint(.030 * np.ones(N), rgb("#4050FF")) + paint(np.where(Y < 70, .34 * dusk, 0) * IS_KEY, rgb("#FF5A1E")) + paint(np.where(Y < 70, .10, 0) * IS_KEY, rgb("#8030FF"))
        out = np.maximum(out, busy * paint(np.clip(red.max(1), 0, 1), rgb("#FF0C04")))
        out = np.maximum(out, busy * paint(np.clip(white.max(1), 0, 1), rgb("#FFF0D0")))
        out[IS_BAR] = np.where(Y[IS_BAR][:, None] < 145, rgb("#FF5A1E") * .55 * dusk + rgb("#5020FF") * .16, rgb("#FF0C04") * (.14 + .5 * busy * stuck.sum() / 24))
        out[IS_LOGO] = rgb("#FF0C04") * (.22 + .70 * busy * float(ease((stuck.sum() - .5) / 3)))      # a brake light
        self.punch = 1 + .35 * np.clip(red.max(1), 0, 1)[:, None] * IS_KEY[:, None]
        self.info = "everybody goes with the flow" if t < self.TAP else "one guy taps his brakes" if t < self.TAP + 2.2 else "seven o'clock. Gone" if t > 80 else \
            f"{int(stuck.sum())} cars standing still, and nobody crashed" if stuck.sum() > 1 and t % 12 < 6 else f"the jam rolls backward at {self.back * 2.237:.0f} mph" if self.back > .5 else "the one behind brakes harder"
        # the lid: the sign over the road, or what an engineer sees: the road across, the last seconds downward
        self.wait -= c.dt
        if self.wait <= 0:
            self.wait += .26
            row = np.full(LW, .035)
            u = np.rint(road.x / road.LONG * 67).astype(int) % LW
            row[u] = .34 + .66 * np.clip(brake, 0, 1)
            self.past = np.vstack([row, self.past[:-1]])
        q = t % 21
        say = float(ease((q - 1) / .5) * (1 - ease((q - 6) / .5))) if t > 14 else 0.0
        board = lines("EXIT 44", f"{(20, 38, 55)[min(int(t // 21), 2)]} MIN", gain=1.0) if t < 79 else NOTHING
        return out, np.clip(busy * self.past * (1 - say) + board * say, 0, 1)


# ---- 9 p.m. -----------------------------------------------------------------------------------------------
class MotelPool(Glow):
    """Light under the water, and a neon sign with one bad letter over it. Once somebody jumps in."""
    name, tag, accent, LOOP = "MOTEL POOL 9PM", "turquoise water light, a neon sign with one bad letter, and somebody jumps in", rgb("#20F0E0"), 88.0
    WATER = [(0, (0, .035, .10)), (.25, (0, .16, .27)), (.5, (0, .46, .50)), (.75, (.10, .86, .74)), (1, (.72, 1, .92))]
    JUMP, AT = 46.0, (268.0, 128.0)

    def __init__(self, seed=None):
        super().__init__(seed)
        r, n = self.rng, 13
        long = np.geomspace(46, 150, n)                                                    # wavelengths in mm; a millimeter stands for a centimeter
        way = r.uniform(0, TAU, n)
        self.k = TAU / long * np.array([np.cos(way), np.sin(way)])
        self.w = .42 * np.sqrt(9.81 * TAU / (long / 100))                                  # deep water: long waves are faster
        self.h, self.p = .24 / (TAU / long) ** 2 * (long / 90) ** .35, r.uniform(0, TAU, n)
        spots = [(dx, dy) for dx in (-5.5, 0, 5.5) for dy in (-5, 5)]
        self.kx, self.ky = (np.concatenate([q + d[i] for d in spots]) for i, q in enumerate((X, Y)))      # six points on every key
        self.lx, self.ly = U.ravel() * 8.4, 40 + V.ravel() * 10.0

    def light(self, x, y, t, splash):
        """1 over how much the surface spreads the rays: bright lines where they cross."""
        cos = np.cos(x[:, None] * self.k[0] + y[:, None] * self.k[1] - self.w * t + self.p) * self.h
        a, b, d = -(cos @ self.k[0] ** 2), -(cos @ self.k[1] ** 2), -(cos @ (self.k[0] * self.k[1]))
        if splash > 0:                                                                     # the ring somebody makes when he jumps in
            dx, dy = x - self.AT[0], y - self.AT[1]
            r = np.hypot(dx, dy) + 1e-6
            for k, speed, power in ((.105, 62, 1.6), (.17, 44, 1.2)):
                bend = -power * math.exp(-splash / 5.5) * np.exp(-((r - speed * splash) / (30 + 9 * splash)) ** 2) * np.cos(k * r - k * speed * 1.5 * splash)
                a, b, d = a + bend * (dx / r) ** 2, b + bend * (dy / r) ** 2, d + bend * dx * dy / r ** 2
        return 1 / np.maximum(np.abs((1 - a) * (1 - b) - d * d), .16)

    def draw(self, t, c):
        t %= self.LOOP
        splash = t - self.JUMP
        k = self.light(self.kx, self.ky, t, splash).reshape(6, N).mean(0)
        lamp = .62 + .55 * np.exp(-np.hypot(X - 36, (Y - 122) * .9) / 150)                 # the lamp is in the wall on the left
        out = ramp(np.clip(.20 + .27 * k * lamp, 0, 1), self.WATER)
        bad = .12 + .88 * (noise(t * 2.1, 4, 1) > .42) * (noise(t * .4, 2, 7) < .68)
        full = ease((t - 60) / .15) * (1 - ease((t - 86) / 1.5))                           # somebody took the last room
        wob = X + 9 * np.sin(Y / 9 + t * 1.3) + 5 * np.sin(Y / 5.3 - t * 2.1)
        neon = (gauss(wob - 122, 26) + gauss(wob - 201, 22) * bad + gauss(wob - 280, 26)) * np.exp(-(Y - 58) / 30) * IS_KEY
        out = cover(np.clip(out, 0, 1), .86 * np.clip(neon, 0, 1), rgb("#FF1450"))
        if 0 < splash < 1.2:
            out = over(np.clip(out, 0, 1), paint(math.exp(-splash / .28) * near(*self.AT, 34)[:, 0], rgb("#E8FFFF")))
        out[IS_BAR] = np.where(Y[IS_BAR][:, None] < 145, rgb("#FF1450") * (.34 + .16 * bad), rgb("#10D8D0") * (.34 + .10 * math.sin(t * .9)))
        out[IS_LOGO] = rgb("#FF1450") * (.40 + .45 * bad)                                      # the logo is part of the sign
        self.info = "the ice machine hums" if t < 20 else "one letter is dying" if t < 45 else "somebody jumps in" if t < 53 else "and it is quiet again" if t < 60 else "no vacancy"
        water = np.clip(.02 + .30 * (self.light(self.lx, self.ly, t, splash).reshape(LH, LW) - .55), 0, 1)
        sign_ = ease((t - 6) / 1) * (1 - ease((t - 24) / 2)) + ease((t - 60) / .3) * (1 - ease((t - 82) / 2))
        text = word("VACANCY", "highway", 9)
        left = (LW - text.shape[1]) // 2
        tube = text * np.where((np.arange(text.shape[1]) > text.shape[1] * .42) & (np.arange(text.shape[1]) < text.shape[1] * .575), bad, 1.0)
        lit = stamp(NOTHING.copy(), tube, left, 0, .95) if t < 40 or full < .5 or t % 5 > 1.7 else big("NO", "highway", 11, .95)
        return out, np.clip(water * (1 - .86 * sign_) + lit * sign_, 0, 1)


# ---- 1998 -------------------------------------------------------------------------------------------------
@lru_cache(None)
def _sunset():
    """What you are waiting for: a palm tree, 68 by 15, a row every two seconds."""
    sky = .10 + .24 * np.exp(-np.hypot((U - 23) / 2.2, V - 8) / 5)
    img = np.where(V < 9.5, np.maximum(sky, disc(np.hypot(U - 23, (V - 8.6) * 1.05), 5.2, 1)), .10 + .55 * gauss(U - 23, 5 + V) * (np.sin(U * 1.9 + V * 2.3) > -.2))
    trunk = to_line(U, V, 47, 14.5, 44.5, 4)[0]
    palm = disc(trunk, 1.0, .8)
    for a, b in ((36, 5.5), (38.5, 1.5), (44, -1), (50.5, 1.2), (53, 5.8)):
        palm = np.maximum(palm, disc(to_line(U, V, 44.5, 3.8, a, b)[0], .95, .8))
    return np.clip(img * (1 - palm), 0, 1)


class DialUp(Scene):
    """The whole handshake, tone by tone, on a waterfall display: low notes on the left, and the last second flows toward you."""
    name, tag, accent = "DIAL-UP 1998", "the modem handshake as light, tone by tone. Mom is asleep, and one picture is loading", rgb("#30D8FF")
    LOOP, NUMBER, PER = 56.0, "5550199", 3700 / 349
    HZ = (X - 27) * PER
    AGO = np.clip((Y - 60) / 109, 0, 1) * 1.1
    PAIR = {ch: (row, col) for row, chars in ((697, "123"), (770, "456"), (852, "789"), (941, "*0#")) for ch, col in zip(chars, (1209, 1336, 1477))}
    FALL = [(0, (0, 0, .012)), (.16, (0, .012, .20)), (.40, (0, .30, .62)), (.62, (.04, .86, .42)), (.80, (1, .84, 0)), (1, (1, .16, .02))]
    WHEN = dict(dial=1.8, ring=4.4, answer=7.6, chat=8.8, probe=11.6, comb=12.6, train=14.1, online=20.2, mom=47.0, lost=50.2)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.t = 0.0

    @staticmethod
    def tone(f, at, wide=120):
        return gauss(f - at, wide)

    def heard(self, f, t):
        """What is on the line: how loud at f hertz, t seconds in. Works on lists of either."""
        f, t = np.broadcast_arrays(np.asarray(f, float), np.asarray(t, float))
        w, s = self.WHEN, np.zeros(f.shape)

        def put_(a, b, level):
            nonlocal s
            s = np.where((t >= a) & (t < b), np.maximum(s, level), s)
        bit = lambda rate, n: noise(np.floor(t * rate) * 1.37, n, 2) > .5
        put_(.3, w["dial"], .85 * np.maximum(self.tone(f, 350), self.tone(f, 440)))
        for n, ch in enumerate(self.NUMBER):
            low, high = self.PAIR[ch]
            put_(w["dial"] + .1 + .33 * n, w["dial"] + .31 + .33 * n, np.maximum(self.tone(f, low), self.tone(f, high)))
        put_(w["ring"], w["ring"] + 2, .8 * np.maximum(self.tone(f, 440), self.tone(f, 480)))
        put_(w["answer"] - .06, w["answer"], .55)
        flip = np.clip(1 - ((t - w["answer"]) % .45) / .05, 0, 1)                          # every 450 ms the tone turns over, and you hear a snap
        put_(w["answer"], w["probe"] - .6, np.maximum(self.tone(f, 2100, 130) * (.88 + .12 * np.cos(TAU * 15 * t)), .5 * flip * self.tone(f, 2100, 700)))
        put_(w["chat"], w["probe"] - .3, .92 * self.tone(f, np.where(bit(42, 1), 980, 1180)))
        put_(w["chat"] + 1.1, w["probe"], .92 * self.tone(f, np.where(bit(42, 5), 1650, 1850)))
        put_(w["probe"] + .1, w["comb"], .85 * np.maximum(self.tone(f, 1200, 170), self.tone(f, 2400, 170)) * (.7 + .3 * bit(30, 3)))
        gaps = np.max([gauss(f - g, 85) for g in (900, 1200, 1800, 2400)], 0)
        put_(w["comb"], w["train"] - .1, .80 * (f < 3700) * (1 - .97 * gaps))
        band = np.clip((f - 150) / 200, 0, 1) * np.clip((3650 - f) / 250, 0, 1)
        rough = noise(f / 70, 3, 0) * .2 + .8 * noise(f / 95 + 40, np.floor(t * 48) * 1.7, 1)
        put_(w["train"], w["train"] + 3, band * (.42 + .52 * rough))
        put_(w["train"] + 3, w["online"], band * (.60 + .46 * rough))
        burst = np.clip(1.9 * noise(t * 1.7, 8, 3) - .5, 0, 1)
        put_(w["online"], w["mom"], band * (.10 + .24 * burst * rough + .60 * np.exp(-np.maximum(t - w["online"], 0) / .25)))
        talk = np.max([gauss(t - w["mom"] - a, .10) for a in (.35, .62, 1.75, 2.05)], 0)
        put_(w["mom"], w["lost"], np.maximum(band * .30 * rough, talk * np.maximum(self.tone(f, 520, 260), .6 * self.tone(f, 1500, 200))))
        put_(w["mom"], w["mom"] + .07, .9)
        put_(w["lost"] - .7, w["lost"], band * (.65 + .5 * rough))
        put_(w["lost"] + 2.2, 99, .8 * np.maximum(self.tone(f, 350), self.tone(f, 440)))
        return s

    def scope(self, t):
        """The same thing on an oscilloscope."""
        u, w = np.arange(LW, dtype=float), self.WHEN
        wave = lambda hz: np.sin(TAU * (u / LW * hz / 230 - t * 2.3))
        if t < w["probe"]:
            y = .8 * wave(2100) if t < w["chat"] else .45 * wave(2100) + .5 * wave(980 if noise(math.floor(t * 42) * 1.37, 1, 2) > .5 else 1180)
        elif t < w["comb"]:
            y = .5 * wave(1200) + .4 * wave(2400)
        elif t < w["train"]:
            y = sum(np.cos(TAU * (u / LW * n / 1.5) + n * n * .7 + t * 5) for n in range(1, 13)) / 5
        else:
            y = 2.3 * (noise(u / 1.25, 0, t * 26) - .5) * (1.0 if t > w["train"] + 3 else .72)
        y = 7 + 5.6 * np.clip(y, -1.15, 1.15)
        side = np.maximum(np.abs(np.diff(y, prepend=y[:1])), np.abs(np.diff(y, append=y[-1:]))) / 2
        return np.exp(-(np.maximum(np.abs(V - y) - side, 0) / .75) ** 2) * (1 / (1 + .12 * side))

    def step(self, c):
        self.t = (self.t + c.dt) % self.LOOP
        t, w = self.t, self.WHEN
        out = ramp(self.heard(self.HZ, np.maximum(t - self.AGO, 0)), self.FALL)
        k = (t - w["dial"] - .1) / .33
        typed = self.NUMBER[:max(int(k) + 1, 0)]
        if 0 <= k < len(self.NUMBER) and k % 1 < .75:
            out = cover(out, np.where(np.arange(N) == DIGIT[self.NUMBER[int(k)]], 1.0, 0), rgb("#F4F8FF"))
        up = w["online"] < t < w["lost"]                                                   # the little red lamps on the modem
        out[IS_BAR] = rgb("#FF1604") * np.where(IS_FRONT[IS_BAR], .62 if up else .10 + .5 * (t < w["lost"] and self.heard(2100, t) > .3), .30 + .5 * (up and noise(t * 9, 1, 1) > .5))[:, None]
        if t < w["ring"]:
            text = ("ATDT" if t > .5 else "ATDT"[:int(t * 8)]) + typed
            img = sign(text[-8:] or " ")
            lid = stamp(NOTHING.copy(), img, 9, 4, .9)
            lid = np.maximum(lid, .9 * (np.abs(U - 11.5 - img.shape[1]) < 1.6) * (V >= 4) * (V <= 10) * (t * 2.2 % 1 < .6))
            self.info = "the volume is all the way down. It never helps" if t < w["dial"] else f"dialing {typed}"
        elif t < w["answer"]:
            on = t < w["ring"] + 2
            lid, self.info = big("RING", "terminal", 10, .95 if on else .25), "please do not be busy"
        elif t < w["online"]:
            lid = self.scope(t)
            self.info = "2,100 Hz: hello, I am a modem" if t < w["chat"] else "300 baud: what can you do?" if t < w["probe"] else "test tones: how good is this wire?" if t < w["train"] else "KSSSHHHHHHH"
        elif t < w["online"] + 1.9:
            lid, self.info = lines("CONNECT", "46667"), "connected, and the speaker goes quiet"
        elif t < w["lost"]:
            row, img = min((t - w["online"] - 1.9) / 1.95, 12.6), _sunset()
            lid = img * (V < int(row)) + img * (V == int(row)) * (U < 67 * (row % 1)) + .8 * (V == int(row)) * (np.abs(U - 67 * (row % 1)) < 1)
            if t > w["mom"]:
                lid = np.roll(lid, int(9 * noise(t * 13, 0, 0)) - 4, 1) * (.4 + .6 * noise(V, 1, t * 20))
            self.info = "Mom picked up the phone" if t > w["mom"] else f"palmtree.jpg, {int(row / 15 * 100)}%"
        else:
            lid, self.info = lines("NO", "CARRIER", gain=.35 + .6 * ((t - w["lost"]) * 1.1 % 1 < .6)), "Mom picked up the phone"
        return out, np.clip(lid, 0, 1)


# ---- 1 a.m. -----------------------------------------------------------------------------------------------
class Popcorn(Scene):
    """A dark kitchen, one warm window, and everybody is asleep. Stop it at 0:01, before it beeps: the number pad counts down, the space bar opens the door."""
    name, tag, accent, can_level = "POPCORN 1AM", "everybody is asleep. Hit the space bar at 0:01, before it beeps", rgb("#FFC060"), True
    keys = solo = True
    START, OPEN = 40.0, (LAMP[0x2C], LAMP[0x28], LAMP[0x58])
    GLASS = disc(np.maximum(np.abs(X - 166) / 142, np.abs(Y - 124) / 54), 1, .10) * IS_KEY

    def __init__(self, seed=None):
        super().__init__(seed)
        self.round, self.hands, self.fly = -1, 0.0, Sparks(60)
        self.begin()

    def begin(self):
        self.round += 1
        self.left, self.door, self.beep, self.pops, self.hot, self.clock = self.START, None, None, 0, [], 0.0

    def step(self, c):
        dt = c.dt
        self.clock, self.hands = self.clock + dt, max(self.hands - c.real, 0)
        if c.hits:
            self.hands = 50.0                                                              # somebody is here: nobody else will stop it for you
        opened = any(i in self.OPEN for i in c.hits)
        if self.door is None and self.beep is None:
            self.left -= dt
            nobody = self.hands <= 0 and self.round % 3 != 2                               # left alone it makes it two times out of three
            if self.left <= 0:
                self.left, self.beep = 0.0, 0.0
            elif opened or nobody and self.left < .55:
                self.door = 0.0
            rate = 5.2 * math.exp(-((self.left - 15) / 7.5) ** 2 / 2)
            for _ in range(self.rng.poisson(rate * dt)):
                self.pops += 1
                a, r = self.rng.uniform(0, TAU), self.rng.uniform(0, 34)
                self.hot = self.hot[-7:] + [[166 + 1.5 * r * math.cos(a), 126 + .8 * r * math.sin(a), 0.0]]
                u = self.rng.uniform(14, 53, 2)
                self.fly.add(2, u, lid_edges(u)[1] if c.level else 14.5, self.rng.normal(0, 8, 2), self.rng.uniform(-41, -27, 2), 1.5)      # from the lower edge, wherever that is
        elif self.door is not None:
            self.door += dt
        else:
            self.beep += dt
            if opened:
                self.door, self.beep = 0.0, None
        if (self.door or 0) > 7.5 or (self.beep or 0) > 9:
            self.begin()
        for h in self.hot:
            h[2] += dt
        run, open_ = self.door is None and self.beep is None, ease((self.door or 0) / .22) * (1 - ease(((self.door or 0) - 5.6) / 1.6))
        puff = float(ease(self.pops / 75))
        a = TAU * self.clock / 10
        px, py = (X - 166) * math.cos(a) + (Y - 126) * 1.25 * math.sin(a), -(X - 166) * math.sin(a) + (Y - 126) * 1.25 * math.cos(a)
        bag = disc(np.hypot(px / (46 + 40 * puff), py / (25 + 24 * puff)), 1, .3) * self.GLASS
        shade = .60 + .30 * np.cos(np.arctan2(Y - 126, X - 166) - a * 2)
        warm = self.GLASS * (.40 + .03 * math.sin(self.clock * 7)) * run
        out = paint(.018 + .022 * noise(X / 60, Y / 60, self.clock / 9), rgb("#3058FF")) + paint(warm, rgb("#FFA030"))
        out = cover(out, bag * run * .9, rgb("#FFC878")[None] * shade[:, None])
        flash = np.zeros(N)
        for x, y, age in self.hot:
            flash = np.maximum(flash, math.exp(-age / .075) * near(x, y, 13)[:, 0] * (age < .5))
        out = cover(out, flash * run, rgb("#FFF6DC"))
        pad = IS_KEY & (X > 308)
        out[pad] = np.maximum(out[pad], rgb("#20FF70") * np.where(Y[pad] < 85, .46, .10)[:, None])
        if run and self.left <= 9:                                                         # the last nine seconds count down on the number pad
            out[LAMP[0x58 + max(math.ceil(self.left), 1)]] = rgb("#D8FFE8")
        out = over(np.clip(out, 0, 1), paint(open_ * .80 * np.exp(-np.hypot(X - 166, Y - 124) / 260), rgb("#FFB04C")))
        out[IS_BAR] = rgb("#FFA040") * (.20 * run + .75 * open_) * np.where(IS_FRONT[IS_BAR], 1, .35)[:, None] + rgb("#3058FF") * .05
        out[IS_LOGO] = rgb("#FFA030") * (.42 * run + .85 * open_)
        if self.beep is not None:                                                          # and now everybody is up
            b = self.beep
            on = float(b < 3 and b % 1 < .42)
            out = over(np.clip(out, 0, 1), paint(on * (.62 + .3 * pad), rgb("#C8FFE0")))
            hall = ease((b - 3.5) / .12)
            out = over(np.clip(out, 0, 1), paint(hall * .85 * np.exp(-np.maximum(392 - X, 0) / 120), rgb("#FFD8A0")))
        self.punch = 1 + .45 * flash[:, None] * IS_KEY[:, None]
        left = math.ceil(self.left) if self.beep is None else 0
        self.info = "BEEP" if self.beep is not None and self.beep < 3 else "now everybody is up" if self.beep is not None else \
            ("0:01. Nobody woke up" if self.left <= 1 else f"0:{left:02d} left. Half of it did not pop" if self.left > 12 else f"0:{left:02d}, close enough") if self.door is not None else \
            "nothing yet" if self.pops < 2 else "space bar at 0:01" if self.left < 9 else f"{self.pops} pops"
        self.fly.step(dt, 58)
        s = self.fly.s
        lid = NOTHING.copy()
        if len(s):
            gu, gv = lid_grid(c.level)
            lid = (gauss(np.hypot(gu[..., None] - s[:, 0], gv[..., None] - s[:, 1]), 1.15) * .80).max(-1)
        if self.beep is not None:
            text = big("BEEP", "impact", 13) if self.beep < 3 else big("0:00", "highway", 12, .7)
            on = self.beep < 3 and self.beep % 1 < .42
            return out, (1 - text if on else text * (.4 if self.beep < 3 else 1))
        text = big(f"0:{left:02d}", "highway", 12)
        return out, np.maximum(lid * (1 - text), text * (1.0 if self.door is None else .75 + .25 * math.cos(self.door * 2.4)))


# ---- 2 a.m. -----------------------------------------------------------------------------------------------
class Drums:
    """Clothes in drums half a meter wide: the wall carries them up, and they fall off when gravity wins. a is the angle from the top, clockwise."""
    R, G = .25, 9.81

    def __init__(self, drums, each, rng):
        self.a = rng.uniform(.35, .65, (drums, each)) * TAU
        self.on = np.ones((drums, each), bool)
        self.p, self.v = np.zeros((2, drums, each)), np.zeros((2, drums, each))
        self.set()

    def set(self):
        self.p = np.where(self.on, self.R * np.array([np.sin(self.a), -np.cos(self.a)]), self.p)

    def step(self, w, dt):
        """w: how fast each drum turns, in radians a second."""
        for _ in range(max(math.ceil(dt / .012), 1)):
            d, w_ = dt / max(math.ceil(dt / .012), 1), np.asarray(w, float)[:, None]
            slip = np.where(w_ < .5, np.sin(self.a) * 5 * d, 0)                            # standing still, they slide down to the bottom
            self.a = np.where(self.on, (self.a + w_ * d + slip) % TAU, self.a)
            falls = self.on & (self.G * np.cos(self.a) > w_ ** 2 * self.R)
            self.v = np.where(falls, w_ * self.R * np.array([np.cos(self.a), np.sin(self.a)]), self.v)
            self.on = self.on & ~falls
            self.set()
            free = ~self.on
            self.v[1] += self.G * d * free
            self.p = self.p + self.v * d * free
            r = np.hypot(*self.p)
            hit = free & (r >= self.R) & ((self.p * self.v).sum(0) > 0)
            self.a = np.where(hit, np.arctan2(self.p[0], -self.p[1]) % TAU, self.a)
            self.on = self.on | hit
        self.set()


class Laundromat(Glow):
    """Three washers in front of you, three dryers and a broken one on the lid. One after another a washer takes off."""
    name, tag, accent, LOOP, can_level = "LAUNDROMAT 2AM", "round windows full of tumbling color, and one of them takes off into the spin", rgb("#60C8FF"), 78.0, True
    AT = np.array([84., 201, 318])
    LOADS = [("#1030FF", "#2850FF", "#0818A0", "#3C60D8", "#FF1420", "#1838C0"), ("#FFFFFF", "#FFE8D0", "#FFFFFF", "#FF9AB8", "#E8F0FF", "#FFFFFF"), ("#FFD000", "#00D860", "#FF6A00", "#B020FF", "#00C8E0", "#FF2C6A")]
    TIMES, RPM = (0, 2, 36, 41, 44, 51, 57, 62, 66, 78), (0, 46, 46, 84, 84, 900, 900, 90, 0, 0)
    THINGS = (art("##.", ".##", ".##"), art("#.##.#", "######", ".####.", ".####."), art("####", "####", "####"))

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.wash, self.dry = Drums(3, 6, r), Drums(3, 3, r)
        self.color = np.array([[rgb(h) for h in load] for load in self.LOADS])
        self.spin, self.own = r.uniform(0, TAU, (3, 3)), r.uniform(-3, 3, (3, 3))
        self.r = np.hypot(X[:, None] - self.AT, (Y[:, None] - 122) * 1.02)

    def rpm(self, t):
        return np.array([np.interp((t + 26 * k) % self.LOOP, self.TIMES, self.RPM) for k in (1, 0, 2)])

    def draw(self, t, c):
        rpm = self.rpm(t)
        self.wash.step(rpm * TAU / 60, self.dt)
        self.dry.step(np.array([48., 47, 49]) * TAU / 60, self.dt)
        hum = .94 + .06 * noise(t * 3, 0, 0)
        out = paint((.050 + .040 * (self.r.min(1) > 60)) * hum * np.ones(N), rgb("#C8E4FF"))
        for k in range(3):
            inside, blur = disc(self.r[:, k], 53, 8) * IS_KEY, float(ease((rpm[k] - 130) / 260))
            px, py = self.AT[k] + self.wash.p[0, k] / .25 * 39, 122 + self.wash.p[1, k] / .25 * 39
            w = near(px, py, 16) * (1 - blur)
            cloth = np.clip(w.max(1), 0, 1)[:, None] * (w ** 4 @ self.color[k]) / np.maximum((w ** 4).sum(1), 1e-9)[:, None]
            q = (np.arctan2(Y - 122, X - self.AT[k]) / TAU * 6 - t * 7.5) % 6
            i, f = q.astype(int) % 6, (q % 1)[:, None]
            ring = blur * gauss(self.r[:, k] - 40, 15)[:, None] * (self.color[k][i] * (1 - f) + self.color[k][(i + 1) % 6] * f)
            wet = float(rpm[k] < 60) * np.clip((Y - 134 - 5 * np.sin(X / 13 + t * 3)) / 14, 0, 1) * .30 * (rpm[k] > 5)
            drum = np.maximum(cloth, ring)
            drum = over(np.clip(drum, 0, 1), paint(wet * (.7 + .5 * noise(X / 11, Y / 11, t * 2)), rgb("#30B8FF")))
            out = out * (1 - inside[:, None]) + inside[:, None] * (drum + .012)
            rim = gauss(self.r[:, k] - 60, 5.5) * (.24 + .20 * blur) * IS_KEY
            out = over(np.clip(out, 0, 1), paint(rim, rgb("#E8F4FF")))
            lamp = (np.abs(X - self.AT[k]) < 12) & (Y < 70)
            out[lamp] = rgb("#28FF50") * .7 if 5 < rpm[k] < 100 else rgb("#FF2010") * .9 if rpm[k] >= 100 else rgb("#FF9000") * (.35 + .35 * math.sin(t * 2.2))
        fast = float(ease((rpm.max() - 130) / 260))
        out[IS_BAR] = rgb("#A8D8FF") * (.20 * hum) + rgb("#FF2010") * .30 * fast
        out[IS_LOGO] = rgb("#C8E4FF") * .30 * hum * (1 - fast) + self.color[int(rpm.argmax()), int(t * 1.2) % 6] * .85 * fast
        self.spin += self.own * self.dt
        lid = NOTHING.copy()
        gu, gv = lid_grid(c.level)
        for k, u in enumerate((11.5, 26.5, 41.5, 56.0)):
            mu, mv = lid_spot_level(u, 6.6) if c.level else (u, 6.6)
            r = np.hypot(gu - mu, gv - mv)
            lid = np.maximum(lid, .40 * gauss(r - 6.6, .65))
            if k == 3:                                                                     # a paper sign: out of order
                lid = np.maximum(lid, .50 * (np.abs(gu - mu) < 3.6) * (np.abs(gv - mv) < 2.6) * (1 - .8 * (np.abs(np.abs(gv - mv) - 1) < .5) * (np.abs(gu - mu) < 2.6)))
                continue
            glow = .10 * disc(r, 5.9, 1)
            for j, thing in enumerate(self.THINGS):
                x, y = self.dry.p[:, k, j] / .25 * 3.9
                if c.level:                                                                # down is down: the same fall, measured along the banner
                    x, y = (x * STEP + y * STEP / RISE) / 2, (y * STEP / RISE - x * STEP) / 2
                h, w = thing.shape
                glow = np.maximum(glow, pose(thing, u + x, 6.6 + y, float(self.spin[k, j]), ((w - 1) / 2, (h - 1) / 2)) * (1.0, .72, .5)[j] * disc(r, 6.0, 1))
            lid = np.maximum(lid, glow)
        self.info = f"machine {int(rpm.argmax()) + 1}: {rpm.max():.0f} turns a minute, and it starts to walk" if fast > .2 else "one sock is missing. It is always one" if t % 26 < 9 else "faster than 60 a minute and they stick to the wall" if 60 < rpm.max() < 130 else "nobody here but you"
        return out, lid


# ---- 4 a.m. -----------------------------------------------------------------------------------------------
class RedEye(Scene):
    """Window seat, right-hand side. The strobe lights up the cloud, the wing tip is green, and after an hour the edge of the world turns red."""
    name, tag, accent = "RED-EYE 4AM", "window seat. The strobe lights up the cloud, everybody is asleep, and then the sun", rgb("#FF8A50")
    gentle, LOOP, LINE, can_level = True, 112.0, 116.0, True
    DAWN = [(0, (0, 0, 0)), (.25, (.34, .015, .03)), (.5, (.92, .16, .02)), (.75, (1, .46, .06)), (1, (1, .80, .36))]

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.t, self.star, self.frame = 0.0, r.random(N) * (Y < 112) * IS_KEY, 0
        stars = (gauss(np.hypot(U[..., None] - r.uniform(0, 67, 30), V[..., None] - r.uniform(0, 8, 30)), .5) * r.uniform(.25, .9, 30)).max(-1)
        more = (gauss(np.hypot(LU[..., None] - r.uniform(0, 45, 46), LV[..., None] - r.uniform(-16, 8, 46)), .5) * r.uniform(.25, .9, 46)).max(-1)
        self.view = {}
        for level in (False, True):                                                        # level, the wing is over the horizon, and the sun comes up between it and the clouds
            (gu, gv), (tu, tv), sag = lid_grid(level), (14.0, -6.2) if level else (14.0, 6.35), .37 if level else .05
            out = np.maximum(gu - tu - 1, 0)
            wing = np.maximum(disc(np.abs(gv - tv - .05 - sag * out) - .3 - (.055 if level else .030) * out, .5, .8) * (gu > tu), disc(to_line(gu, gv, tu + 1.5, tv + .25, tu - 2, tv - 5)[0], .75, .8))
            burst = np.hypot(gu - tu + .5, gv - tv + .55)
            self.view[level] = more if level else stars, wing, 1.5 * gauss(burst, 2.4), .55 * np.exp(-burst / 13)
        self.reach, self.belly = near(376, 112, 104, 1.15)[:, 0], near(70, 184, 86)[:, 0]

    def still(self, t, dawn, level):
        """Everything that hurries nowhere: sky, cloud and sun. Drawn every third frame."""
        tex = fbm((X + 15 * t) / 52, Y / 27, t / 34)
        cloud = np.clip((Y - self.LINE) / 10 + (tex - .5) * 1.4, 0, 1)
        high = np.clip((self.LINE - Y) / 58, 0, 1)
        sky = ramp(np.clip(dawn * 1.25 * np.exp(-high * (3.2 - 1.5 * dawn)) * (1 - .32 * np.abs(X - 130) / 240), 0, 1), self.DAWN)
        sky = sky + paint(.030 + dawn * .30 * high, rgb("#2C58FF"))
        sky = over(np.clip(sky, 0, 1), paint(.55 * (self.star > .80) * (.6 + .4 * np.sin(t * 2.3 + self.star * 90)) * (1 - span(dawn, .1, .5)), rgb("#DCE8FF")))
        low = paint(.06 + .27 * tex, rgb("#5C84FF")) * (1 - .5 * dawn) + ramp(np.clip(dawn * (.20 + .95 * tex ** 1.4) * np.exp(-(Y - self.LINE) / 70), 0, 1), self.DAWN)
        (gu, gv), (stars, wing, _, _) = lid_grid(level), self.view[level]
        u = gu - 1.9 * t
        deck = np.clip((gv - 10.8 + 2.2 * (fbm(u / 11, 0, t / 40) - .5)) / 1.2, 0, 1)
        su, size, up = (36, 3.3, 12.0 - 4.2 * ease((t - 70) / 30)) if level else (38, 4.3, 11.5 - 6.0 * ease((t - 70) / 30))
        lid = np.maximum(stars * (1 - span(dawn, .1, .5)), dawn * .62 * np.exp(-np.hypot((gu - su) / 3.4, gv - 10) / 9)) + disc(np.hypot(gu - su, (gv - up) * 1.05), size, 1) * span(t, 70, 76)
        lid = lid * (1 - deck) + deck * (.05 + .16 * fbm(u / 7, gv / 3, t / 30) + .30 * dawn)
        lid = lid * (1 - .96 * wing) + .30 * wing * (1 - .92 * dawn)
        return np.clip(sky * (1 - cloud[:, None]) + low * cloud[:, None], 0, 1), tex, cloud, lid

    def step(self, c):
        self.t = (self.t + c.dt) % self.LOOP
        t = self.t
        dawn = float(ease((t - 50) / 48))
        level = bool(c.level)
        if self.frame % 3 == 0:
            self.seen = self.still(t, dawn, level)
        self.frame += 1
        out, tex, cloud, lid = self.seen
        _, _, burst, wide = self.view[level]
        a = t % 1.1
        flash = min(math.exp(-a / .035) + (math.exp(-(a - .13) / .035) if a >= .13 else 0), 1)        # twice, quickly
        red = math.exp(-((t + .55) % 1.1) / .13)
        out = over(out, paint(np.clip(flash * self.reach * (.30 + tex) * (cloud * .8 + .2) * (1 - .45 * dawn), 0, 1), rgb("#EEF4FF")))
        out = over(out, paint(.34 * red * self.belly * tex * (1 - .5 * dawn), rgb("#FF1808")))
        out[LAMP[0x4A]] = np.maximum(out[LAMP[0x4A]], rgb("#00FF60") * .55)
        out[IS_LOGO] = rgb("#F0F4FF") * .50 * (1 - dawn) + rgb("#FF8A30") * .80 * dawn          # an airline's logo light
        cabin = rgb("#3414FF") * .20 * (1 - dawn) + rgb("#FF9A40") * .55 * dawn
        out[IS_BAR] = cabin + rgb("#EEF4FF") * .55 * flash * (X[IS_BAR] > 200)[:, None] * (1 - .5 * dawn)
        shade = ease((t - 103) / 3.2) * (1 - ease((t - 110.4) / 1.6))                       # somebody pulls the shade down
        out = out * (1 - (IS_KEY * np.clip((44 + 150 * shade - Y) / 8, 0, 1))[:, None] * .985)
        self.info = "everybody is asleep but you" if t < 22 else "the strobe finds a cloud" if t < 40 else "a red line. You are the only one who sees it" if t < 66 else "sunrise, from the right side of the airplane" if t < 103 else "somebody pulls down the shade"
        lid = np.maximum(lid, np.clip(flash * (burst + wide * (1 - .6 * dawn)), 0, 1))
        return out, np.clip(lid, 0, 1) * (1 - np.clip(20 * shade - V - 1, 0, 1) * .98)

DAY = (SnowDay, MathTest, CopyRoom, FireAlarm, PhantomJam, MotelPool, DialUp, Popcorn, Laundromat, RedEye)
