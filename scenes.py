"""The animations. Every scene paints the keyboard, light bar and lid from one shared clock.

step(c) returns (lamps, lid): lamps is (117, 3) RGB, lid is (15, 68) white, both 0..1.
"""
import math
import numpy as np
from geometry import N, X, Y, U, V, LU, LV, LW, LH, IS_KEY, IS_BAR, IS_LOGO, IS_FRONT, IS_REAR, lid_edges
from inputs import BANDS
from lidtext import Words

TAU = 2 * math.pi
CX, CY = 201.0, 122.0                       # middle of the key field, mm
DX, DY = X - CX, (Y - CY) * 1.55            # stretched so circles fill the wide board
R, ANG = np.hypot(DX, DY), np.arctan2(DY, DX) % TAU
SIDE = np.where(X > 200, 1.0, 0.0)          # light bar: which end


def rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


GOLD, AMBER, CYAN, RED, GREEN = map(rgb, ("#FFB52E", "#FF8A00", "#38D6FF", "#FF1026", "#10FF50"))
ICE, WHITE, WARM, VIOLET, PINK = map(rgb, ("#BFEFFF", "#FFFFFF", "#FFD9A0", "#7A1CFF", "#FF1C8C"))


def paint(a, color):
    return np.asarray(a, np.float32)[..., None] * color


def ramp(v, stops):
    """Color ramp: stops are (position, color)."""
    p = [s[0] for s in stops]
    return np.stack([np.interp(v, p, [s[1][k] for s in stops]) for k in range(3)], -1).astype(np.float32)


def gauss(d, w):
    return np.exp(-(d / w) ** 2)


_LAT = np.random.default_rng(18).random((32, 32, 32)).ravel()


def noise(x, y, z):
    """Smooth 3-D value noise, 0..1. z is one number, which keeps it cheap."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    i, j, k = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = x - i, y - j, z - k
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    i, j, k = i.astype(np.int64), j.astype(np.int64), k.astype(np.int64)
    a0, a1, b0, b1, c0, c1 = (i & 31) << 10, (i + 1 & 31) << 10, (j & 31) << 5, (j + 1 & 31) << 5, k & 31, k + 1 & 31

    def face(c):
        p, q = _LAT.take(a0 + b0 + c), _LAT.take(a0 + b1 + c)
        p += (_LAT.take(a1 + b0 + c) - p) * fx
        q += (_LAT.take(a1 + b1 + c) - q) * fx
        return p + (q - p) * fy
    lo = face(c0)
    return lo + (face(c1) - lo) * fz


def fbm(x, y, z):
    return .55 * noise(x, y, z) + .3 * noise(x * 2.1 + 7, y * 2.1 + 3, z * 1.7) + .15 * noise(x * 4.3, y * 4.3 + 11, z * 2.6)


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


class Approach(Scene):
    """ALSF-2 approach lights with the rabbit, PAPI on the light bar, and landing traffic."""
    name, tag, accent = "CAT III", "approach lights + rabbit", ICE
    THR, PERIOD = 236.0, 13.0

    def step(self, c):
        t, thr = c.t, self.THR
        yc, app = np.abs(Y - 122), (X < thr - 8) & IS_KEY
        run = (X > thr + 8) & IS_KEY
        out = paint(np.full(N, .035), rgb("#1030FF"))
        bar = gauss((X - 48) % 38 - 19, 10)
        out += paint(app * (yc < 14) * (.12 + .4 * bar), WARM)                      # centerline bars
        out += paint(app * gauss(X - 150, 9) * .6, WARM)                            # 1000 ft bar
        out += paint(app * (X > 162) * (yc > 20) * (yc < 50) * .6, RED)             # side rows
        out += paint(IS_KEY * gauss(X - thr, 11), GREEN)                            # threshold
        edge = run * (yc > 42)
        out += paint(edge * .5, WHITE)
        out += paint(run * (yc < 14) * (.25 + .3 * gauss((X - 260) % 34 - 17, 8)),
                     WHITE)
        out += paint(run * (X > 345) * (yc <= 42) * .5, RED)                        # runway end

        ph = (t * 1.6) % 1                                                          # the rabbit
        pos = 30 + (thr - 30) * min(ph / .62, 1.0)
        on = 1.0 if ph < .62 else math.exp(-(ph - .62) * 14)
        tail = np.where(X <= pos, np.exp(-(pos - X) / 26), np.exp(-(X - pos) / 6))
        out += paint(app * (yc < 14) * tail * on * 1.4, ICE)

        out += paint(IS_FRONT * (1 - SIDE) * .85, WHITE) + paint(IS_FRONT * SIDE * .85, RED)     # on glidepath
        out += paint(IS_REAR * (.08 + .8 * (1 - on if ph > .62 else ph)), ICE)
        out += paint(IS_LOGO * .7, GREEN)

        T, W = 34.0, 7.0                                                            # lid, same picture
        vc = np.abs(V - W)
        lid = .22 * gauss((U % 4) - 1, .8) * (vc < 2.5) * (U < T - 1)
        lid += .5 * (np.abs(U - 19) < 1) * (vc < 6) + .32 * (U > 21) * (U < T - 1) * (vc > 3.5) * (vc < 6) * (U % 3 < 1)
        lid += .85 * (np.abs(U - T) < 1)
        lid += (U > T + 1) * (.4 * (vc > 6.5) * (U % 3 < 1) + .4 * (vc < .5) * (U % 4 < 2))
        lpos = T * min(ph / .62, 1.0)
        lid += gauss(vc, 3) * np.where(U <= lpos, np.exp(-(lpos - U) / 4), np.exp(-(U - lpos) / 1.0)) * on * (U < T)

        k = (t % self.PERIOD) / 6.0                                                 # traffic, every 13 s
        if k < 1:
            px, pu = 10 + 390 * k ** .85, -8 + 84 * k ** .85
            beacon = 1.0 if (t * 1.2) % 1 < .12 else 0.0
            out *= 1 - .75 * (IS_KEY * gauss(X - px, 34))[:, None]
            out += paint(IS_KEY * gauss(X - px - 8, 14) * gauss(Y - 122, 16) * 1.5, WHITE)
            out += paint(IS_KEY * gauss(X - px + 10, 13) * gauss(Y - 80, 13) * 1.2, RED)      # left wing
            out += paint(IS_KEY * gauss(X - px + 10, 13) * gauss(Y - 166, 13) * 1.2, GREEN)   # right wing
            out += paint(IS_KEY * gauss(X - px + 26, 12) * beacon, RED)
            du, dv = U - pu, np.abs(V - W)
            plane = (dv < 1.2) & (np.abs(du) < 7) | (np.abs(du + .55 * dv - 1) < 1.5) & (dv < 7) | (np.abs(du + 6) < 1.1) & (dv < 3.2)
            lid = np.where(np.hypot(du, dv) < 9, lid * .15, lid)
            lid = np.maximum(lid, plane * 1.0)
            lid += .55 * (du > 7) * (du < 20) * (dv < 1 + (du - 7) * .3) * np.exp(-(du - 7) / 6)
        return out, lid


class Radar(Scene):
    """Phosphor sweep. Targets light when the beam paints them, then fade. One squawks 7700."""
    name, tag, accent = "APPROACH CONTROL", "radar sweep, live targets", GREEN
    RPS = 1 / 3.6

    def __init__(self, seed=None):
        super().__init__(seed)
        a = self.rng.uniform(0, TAU, 6)
        self.p = np.stack([self.rng.uniform(-150, 150, 6), self.rng.uniform(-60, 60, 6)], 1)
        self.v = np.stack([np.cos(a), np.sin(a) * .5], 1) * self.rng.uniform(5, 10, 6)[:, None]

    def step(self, c):
        self.p += self.v * c.dt
        self.p = (self.p + [175, 80]) % [350, 160] - [175, 80]
        beam = (c.t * self.RPS * TAU) % TAU
        behind = (beam - ANG) % TAU
        phos = np.exp(-behind / 1.15)
        rings = gauss((R % 62) - 31, 7)
        out = paint(IS_KEY * (.03 + .06 * rings + .75 * phos), rgb("#08FF46"))
        out += paint(IS_KEY * gauss(behind * np.maximum(R, 25), 14) * .7, rgb("#C8FFD8"))
        out += paint(IS_BAR * np.exp(-behind / .7), rgb("#08FF46")) + paint(IS_LOGO * .4, GREEN)
        out += paint(IS_KEY * gauss(R, 11) * .5, WHITE)

        lb = (c.t * self.RPS * LW) % LW                     # lid: azimuth unrolled along the strip
        lbeh = (lb - U) % LW
        lid = .5 * np.exp(-lbeh / 9) + .6 * (lbeh < 1.2) + .14 * (V > 13) * (U % 6 < 1) + .05 * (V % 5 == 2) * (U % 3 < 1)
        for n, (x, y) in enumerate(self.p):
            a = math.atan2(y, x) % TAU
            seen = (beam - a) % TAU
            fade = math.exp(-seen / 2.6)
            near = IS_KEY * gauss(np.hypot(DX - x, DY - y), 14)
            if n == 0:
                blink = 1.0 if (c.t * 1.5) % 1 < .55 else .25
                out = out * (1 - near[:, None]) + paint(near * 1.2 * blink, RED)
            else:
                out = out * (1 - near[:, None] * fade) + paint(near * fade * 1.2, AMBER)
            u, v = a / TAU * LW, 2 + min(math.hypot(x, y) / 170, 1) * 10
            box = np.maximum(np.abs((U - u + LW / 2) % LW - LW / 2), np.abs(V - v))
            lid = np.maximum(lid, (box < 1.3) * fade * 1.2)
            if n == 0:
                lid = np.maximum(lid, (np.abs(box - 3) < .6) * (.9 if (c.t * 1.5) % 1 < .55 else .2))
        return out, lid


class Inferno(Scene):
    """Fire climbing the keys, embers on the bar, flames along the lid."""
    name, tag, accent, can_level = "INFERNO", "real rising flame", AMBER, True
    HIGH = (LH - 1 - V) / (LH - 1), (lid_edges(LU)[1] - LV) / (LH - 1)              # how far above the lower edge: along the banner, and straight up
    HEAT = [(0, (0, 0, 0)), (.18, (.16, 0, 0)), (.38, (.8, .05, 0)), (.6, (1, .3, 0)), (.82, (1, .66, .06)), (1, (1, .95, .6))]

    def step(self, c):
        t = c.t
        h = (175 - Y) / 115                                 # 0 at the space bar, 1 at the top row
        sway = .5 * (noise(Y / 40, 0, t * .8) - .5)
        flare = .8 + .55 * noise(X / 70, 3, t * .7)
        heat = 2.0 * fbm(X / 42 + sway, Y / 42 + t * 2.6, t * .5) * flare - .1 - .85 * np.clip(h, 0, 1) ** 1.1
        heat = np.where(IS_KEY, heat, .3 + .55 * noise(X / 20, Y / 30, t * 3))
        heat = np.where(IS_LOGO, .55 + .3 * noise(1, 2, t * 5), heat)
        out = ramp(np.clip(heat, 0, 1), self.HEAT)
        u, v = (LU, LV) if c.level else (U, V)
        lheat = 2.1 * fbm(u / 7 + .4 * np.sin(v * .5 + t * 2), v / 6 + t * 3.2, t * .6) * (.75 + .6 * noise(u / 11, 5, t * .8)) - .12 - .95 * self.HIGH[c.level]
        return out, np.clip(lheat, 0, 1) ** 1.25


class Warp(Scene):
    """Cruise, charge, jump, tunnel, drop out. Loops every 14 s."""
    name, tag, accent = "HYPERSPACE", "cruise, charge, jump", CYAN
    CYCLE = 14.0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.d = 0.0
        self.h = np.random.default_rng(5).random(256)
        self.lane = (ANG / TAU * 34).astype(int)
        self.arm = np.abs(U - 33.5)

    def step(self, c):
        k = c.t % self.CYCLE
        if k < 5:
            speed, sharp, mode = .28, 7.0, 0.0
        elif k < 7:
            q = (k - 5) / 2
            speed, sharp, mode = .28 * (1 - q) ** 2 + .02, 7 + 6 * q, 0.0
        elif k < 12.6:
            q = min((k - 7) / .5, 1)
            speed, sharp, mode = 2.6 * q, 1.7, q
        else:
            q = (k - 12.6) / 1.4
            speed, sharp, mode = 2.6 * (1 - q) ** 3 + .28, 1.7 + 5.3 * q, (1 - q) ** 2
        self.d += speed * c.dt
        jump = math.exp(-(k - 7) / .22) if k >= 7 else 0.0
        drop = math.exp(-(k - 12.6) / .3) if k >= 12.6 else 0.0
        charge = max(0.0, (k - 5) / 2) if k < 7 else 0.0

        ph = (self.d * (.7 + .6 * self.h[self.lane]) - R / 170 + self.h[self.lane + 40]) % 1
        star = (1 - ph) ** sharp * np.clip(R / 60, .25, 1.2)
        swirl = noise(ANG / TAU * 8, R / 60 - self.d * 1.5, c.t * .4)
        tunnel = ramp(swirl, [(0, (0, .02, .25)), (.45, (.05, .2, 1)), (.7, (.2, .75, 1)), (1, (.95, .9, 1))])
        out = paint(star * (1 - .4 * mode), ICE) + tunnel * mode * .65 + paint(np.full(N, .03), rgb("#2030FF"))
        out += paint(gauss(R, 20 + 150 * charge ** 3) * charge ** 2 * .9, rgb("#4A7CFF"))
        out += paint(gauss(R - (k - 7) * 420, 60) * (k >= 7) * jump ** .4 if k >= 7 else np.zeros(N), WHITE) + paint(np.full(N, drop * .45), ICE)
        bar = .12 + .7 * charge ** 2 + mode * (.45 + .4 * noise(X / 30, Y / 30, c.t * 6)) + jump + drop
        out = np.where(IS_BAR[:, None], paint(np.clip(bar, 0, 1), rgb("#3A78FF") * (1 - jump) + WHITE * jump), out)

        row = V.astype(int)
        lane = row * 2 + (U > 33.5)
        lph = (self.d * (.8 + .7 * self.h[lane + 90]) * 1.15 - self.arm / 30 + self.h[lane + 130]) % 1
        lph2 = (self.d * (.6 + .5 * self.h[lane + 30]) - self.arm / 40 + self.h[lane + 170]) % 1
        lid = ((1 - lph) ** (sharp * 1.8) + .6 * (1 - lph2) ** (sharp * 2.4)) * np.clip(self.arm / 9, .1, 1)
        lid += gauss(self.arm, 1 + 9 * charge ** 2) * gauss(V - 7, 1 + 5 * charge) * charge
        if k >= 7:
            lid += gauss(self.arm - (k - 7) * 70, 5) * jump ** .3 + drop * .5
        return out, lid


def fork(r, start, end, rough, levels):
    """A jagged path: keep splitting each piece and pushing its middle sideways."""
    p = np.array([start, end], float)
    for _ in range(levels):
        d = p[1:] - p[:-1]
        side = np.stack([-d[:, 1], d[:, 0]], 1)
        mid = (p[1:] + p[:-1]) / 2 + side * r.normal(0, rough, (len(d), 1))
        q = np.empty((len(p) + len(mid), 2))
        q[::2], q[1::2] = p, mid
        p = q
    return p


def trace(px, py, path):
    """For every light: distance to the path, and how far along it (0..1) the nearest point is."""
    a, d = path[:-1], path[1:] - path[:-1]
    rx, ry = px[..., None] - a[:, 0], py[..., None] - a[:, 1]
    k = np.clip((rx * d[:, 0] + ry * d[:, 1]) / ((d ** 2).sum(1) + 1e-9), 0, 1)
    dist = np.hypot(rx - k * d[:, 0], ry - k * d[:, 1])
    j = dist.argmin(-1)[..., None]
    return np.take_along_axis(dist, j, -1)[..., 0], (j[..., 0] + np.take_along_axis(k, j, -1)[..., 0]) / len(a)


def lightning(r, px, py, start, end, width, arms, reach):
    """One bolt with random branches: brightness of every light, and when the growing tip gets there."""
    main = fork(r, start, end, .17, 4)
    dist, along = trace(px, py, main)
    lum, way = gauss(dist, width), math.atan2(end[1] - start[1], end[0] - start[0])
    for _ in range(arms):
        n = int(r.integers(1, len(main) - 2))
        turn, size = way + r.choice([-1, 1]) * r.uniform(.35, 1.15), reach * r.uniform(.35, 1.1)
        tip = main[n] + size * np.array([math.cos(turn), math.sin(turn)])
        dist, late = trace(px, py, fork(r, main[n], tip, .2, 3))
        arm = r.uniform(.3, .75) * gauss(dist, width * .85)
        along = np.where(arm > lum, n / len(main) + .4 * late, along)
        lum = np.maximum(lum, arm)
    return lum, np.clip(along, 0, 1)


class Storm(Scene):
    """A storm that keeps its own schedule: long quiet, sudden bursts, and no two bolts alike."""
    name, tag, accent, can_level = "SUPERCELL", "real storm timing, no two alike", VIOLET, True
    KINDS = dict(ground=.50, crawler=.22, far=.18, monster=.10)
    TINTS = (VIOLET, rgb("#6FA8FF"), rgb("#8A7CFF"), rgb("#C58CFF"))

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.wait, self.t0, self.flick, self.flick0 = r.uniform(.8, 2.5), -99.0, r.uniform(3, 6), -99.0
        self.kb = self.kb_when = self.kb_after = np.zeros(N)
        self.lid = self.lid_when = self.lid_after = np.zeros((LH, LW))
        self.lead, self.strokes, self.power, self.thunder, self.sky, self.lsky, self.tint = .1, [], 0.0, 1.0, np.zeros(N), self.lid, VIOLET
        self.fx, self.fpulse = 0.0, []
        self.frame, self.cloud, self.base, self.lcloud = 0, None, None, None

    def gap(self):
        """Seconds to the next bolt. Often the same cell fires again soon; otherwise anything up to 45 s."""
        r = self.rng
        return r.uniform(1.6, 4) if r.random() < .3 else float(np.clip(r.lognormal(math.log(11), .7), 3, 45))

    def strike(self, t, kind=None, level=False):
        r = self.rng
        kind = kind or str(r.choice(list(self.KINDS), p=list(self.KINDS.values())))
        self.t0, self.wait, self.tint = t, self.gap(), self.TINTS[r.integers(len(self.TINTS))]
        x, left = r.uniform(50, 350), r.random() < .5
        u = (x - 36) / 331 * 60 + 4
        if kind == "crawler":                           # runs sideways through the cloud, slowly enough to follow
            ends = ((15, r.uniform(80, 165)), (390, r.uniform(80, 165)))
            lends = ((0, r.uniform(2, 12)), (67, r.uniform(2, 12)))
            kb = lightning(r, X, Y, *(ends if left else ends[::-1]), 9, int(r.integers(4, 8)), 80)
            lid = lightning(r, U, V, *(lends if left else lends[::-1]), .8, int(r.integers(5, 10)), 11)
            self.lead, self.power, self.thunder, wide = r.uniform(.3, .65), r.uniform(.6, .9), r.uniform(.8, 2), 170
        else:
            big, far = kind == "monster", kind == "far"
            lean = r.uniform(-90, 90) * (.4 if far else 1)
            kb = lightning(r, X, Y, (x, 50), (x + lean, 120 if far else 182), 6 if far else 13 if big else 9, 8 if big else int(r.integers(0, 5)), 110 if big else 60)
            start, end, lu, lv = (u, -1), (u + r.uniform(-16, 16), 15), U, V
            if level:                                   # straight down, from the banner's upper edge to its lower one
                u = 14 + (u - 4) * .6
                foot = u + r.uniform(-5, 9)
                start, end, lu, lv = (u, lid_edges(u)[0] - 1), (foot, lid_edges(foot)[1] + 1), LU, LV
            lid = lightning(r, lu, lv, start, end, .7 if far else .95, int(r.integers(1, 4)) if far else int(r.integers(2, 7)), 10)
            if big:                                     # and the whole lid rips open too
                more = lightning(r, U, V, (0 if left else 67, r.uniform(2, 12)), (67 if left else 0, r.uniform(2, 12)), .9, 9, 13)
                lid = np.where(more[0] > lid[0], more, lid)
            self.lead = r.uniform(.07, .2)
            self.power = r.uniform(.3, .5) if far else 1.0 if big else r.uniform(.65, 1)
            self.thunder, wide = (r.uniform(2.2, 4.5) if far else r.uniform(.15, 1.2)), (60 if far else 400 if big else r.uniform(80, 180))
        self.kb, self.kb_when = kb[0] * IS_KEY, kb[1]
        self.lid, self.lid_when = lid
        self.sky, self.lsky = .3 * gauss(X - x, wide), gauss((LU if level and kind != "crawler" else U) - u, wide / 5.5)
        at, self.strokes = self.lead, []                # one to five return strokes down the same channel
        for n in range(int(r.choice([1, 2, 3, 4, 5], p=[.25, .3, .25, .13, .07]))):
            self.strokes.append((at, 1.0 if n == 0 else r.uniform(.45, .95)))
            at += r.uniform(.05, .3)

    def step(self, c):
        t, r = c.t, self.rng
        self.wait -= c.real                             # real seconds, whatever the speed slider says
        if self.wait <= 0:
            self.strike(t, level=c.level)
        if t >= self.flick:                             # faint flicker deep in the cloud, on its own clock
            self.flick0, self.flick, self.fx = t, t + r.uniform(2.5, 14), r.uniform(30, 370)
            self.fpulse = [(float(s), r.uniform(.3, 1)) for s in np.cumsum(r.uniform(.12, .5, r.integers(1, 5)))]
        a = t - self.t0
        # The channel flickers with every stroke. The sky pulses only once, so the whole board never strobes.
        flash = max([p * math.exp(-(a - s) / .07) for s, p in self.strokes if a >= s] + [0.0]) * self.power
        sky = self.power * math.exp(-(a - self.lead) / .16) if a >= self.lead else 0.0
        tip = np.clip(a / self.lead, 0, 1) * 1.15
        level = max(flash, .45 * self.power if a < self.lead else 0.0)
        kb = self.kb * np.clip((tip - self.kb_when) / .1, 0, 1) * level
        lid = self.lid * np.clip((tip - self.lid_when) / .1, 0, 1) * level
        fade = math.exp(-c.dt / .5)
        self.kb_after, self.lid_after = np.maximum(self.kb_after * fade, kb), np.maximum(self.lid_after * fade, lid)

        if self.frame % 3 == 0:                         # clouds drift slowly: a third of the frames is plenty
            self.cloud = fbm(X / 80 + t * .16, Y / 60, t * .12)
            self.base = ramp(np.clip(self.cloud * 1.7 - .45, 0, 1), [(0, (.01, .01, .05)), (.5, (.07, .03, .32)), (1, (.18, .16, .75))])
        lu, lv = (LU, LV) if c.level else (U, V)
        if self.frame % 3 == 1 or self.lcloud is None:
            self.lcloud = np.clip(fbm(lu / 13 + t * .35, lv / 6, t * .2) * 1.6 - .62, 0, 1) * .32
        self.frame += 1
        cloud, out, lcloud = self.cloud, self.base, self.lcloud
        b = t - self.flick0
        deep = max([p * math.exp(-(b - s) / .09) for s, p in self.fpulse if b >= s] + [0.0]) if b < 3 else 0.0
        if deep > .01:
            out = out + paint(.22 * deep * gauss(X - self.fx, 48) * cloud, ICE)
            lcloud = lcloud * (1 + 2.5 * deep * gauss(lu - 4 - (self.fx - 36) / 5.5, 9))
        out = out + paint(self.sky * sky, rgb("#8A7CFF")) + paint(kb * 1.3, WHITE) + paint(self.kb_after * .85, self.tint)
        late = a - self.lead - self.thunder             # light first, thunder after: the farther, the later
        rumble = self.power * min(late / .25, 1) * math.exp(-late / 1.4) if 0 < late < 9 else 0.0
        bar = .05 + sky * (.4 + .6 * gauss(self.sky - .3, .15)) + .65 * rumble * noise(X / 25, Y / 40, t * 7)
        out = np.where(IS_BAR[:, None], paint(np.clip(bar, 0, 1), rgb("#9C8CFF")), out)
        return out, lcloud * (1 + 2.2 * sky * self.lsky) + 1.15 * lid + .5 * self.lid_after


class Boom(Scene):
    """Plays whatever the speakers play. Bass hits throw a shock ring; no tempo guess."""
    name, tag, accent, audio, wild = "BOOM", "listens to your music", PINK, True, True
    STOPS = [(0, tuple(GOLD)), (.35, tuple(AMBER)), (.65, tuple(PINK)), (1, tuple(VIOLET))]

    def __init__(self, seed=None):
        super().__init__(seed)
        self.cap, self.seen, self.rings, self.kick, self.quiet = np.zeros(BANDS), None, [], 0.0, 9.0
        self.col = np.clip((X - 36) / 330, 0, 1) * (BANDS - 1)
        rows = np.array([169, 151, 131, 113, 94, 78, 60])
        self.row = np.abs(Y[:, None] - rows[None]).argmin(1)

    def step(self, c):
        an, t = c.audio, c.t
        if self.seen is None:
            self.seen = an.kicks
        if an.kicks != self.seen:
            self.seen = an.kicks
            self.kick = an.kick_power
            self.rings = (self.rings + [(t, an.kick_power)])[-5:]
        else:
            self.kick *= math.exp(-c.dt / .2)
        self.quiet = 0.0 if an.level > 1e-4 else self.quiet + c.dt
        live = 1 - min(max(self.quiet - 1, 0), 1)
        b = an.bands * live
        self.cap = np.maximum(b, self.cap - c.dt * .55)
        band = np.arange(BANDS)
        lev, cap = np.interp(self.col, band, b) * 7, np.interp(self.col, band, self.cap) * 7
        fill = np.clip(lev - self.row + .3, 0, 1)
        out = ramp(self.row / 6, self.STOPS) * (IS_KEY * fill)[:, None]
        out += paint(IS_KEY * gauss(cap - self.row - .5, .55) * (cap > .5) * .8, ICE)
        out += paint(np.full(N, .05 + .35 * self.kick), rgb("#5A00C8"))
        for t0, p in self.rings:
            a = t - t0
            out += paint(IS_KEY * gauss(np.hypot(X - CX, (Y - 172) * 1.3) - a * 520, 26) * math.exp(-a / .28) * p * 1.3, WHITE)
        out = np.where((IS_BAR | IS_LOGO)[:, None], paint(np.full(N, min(.06 + 1.1 * self.kick, 1)), PINK), out)

        arm = np.abs(U - 33.5)                               # bass in the middle, highs at the tips
        lh = np.interp(arm / 33.5 * (BANDS - 1), band, b) * 7.6 + .4 * live
        lid = np.clip(lh - np.abs(V - 7) + .5, 0, 1) * (.55 + .45 * self.kick)
        for t0, p in self.rings:
            lid += gauss(np.hypot(U - 33.5, (V - 7) * 1.4) - (t - t0) * 95, 2.6) * math.exp(-(t - t0) / .3) * p
        idle = (1 - live) * (.5 + .5 * math.sin(t * 1.3))
        out += paint((.25 * idle + .08 * (1 - live)) * gauss(np.sin(X / 60 - t * 1.4), .6), VIOLET)
        lid += (1 - live) * .5 * gauss(V - 7 - 4 * np.sin(U / 8 - t * 1.6), 1.0)
        return out, lid


class Shock(Scene):
    """Typing sets it off: rings, heat that builds under your fingers, and pulses down the lid."""
    name, tag, accent, keys = "SHOCKWAVE", "driven by your typing", PINK, True

    def __init__(self, seed=None):
        super().__init__(seed)
        self.heat, self.rate = np.zeros(N), 0.0
        self.near = gauss(np.hypot(X[:, None] - X[None], (Y[:, None] - Y[None]) * 1.1), 20)

    def step(self, c):
        for i in c.hits:
            self.heat += self.near[i] * .42
            self.rate += .11
        self.heat = np.clip(self.heat * math.exp(-c.dt / 1.5), 0, 1.25)
        self.rate = min(self.rate * math.exp(-c.dt / 1.6), 1.0)
        base = .10 + .10 * noise(X / 90 + c.t * .25, Y / 70, c.t * .2)
        out = paint(base, rgb("#3A10FF"))
        out += ramp(self.heat, [(0, (0, 0, 0)), (.25, (.45, 0, .75)), (.55, (1, .05, .45)), (.85, (1, .5, .05)), (1.25, (1, 1, .85))]) * IS_KEY[:, None]
        out = np.where((IS_BAR | IS_LOGO)[:, None], paint(np.full(N, .1 + .9 * self.rate), PINK), out)
        wave = 1 + 5.5 * self.rate
        lid = gauss(V - 7 - wave * np.sin(U / 4.2 - c.t * 5) * noise(U / 9, 1, c.t * 1.5), 1.0) * (.35 + .65 * self.rate)
        return out, lid

    rings = True


class Bricks(Scene):
    """Gold brickwork under frost, with your words marching across the lid."""
    name, tag, accent = "COLDBRICKS", "gold, frost, lid ticker", GOLD

    def __init__(self, seed=None):
        super().__init__(seed)
        self.words = Words()
        self.brick = .5 + .5 * np.random.default_rng(3).random(N)

    def step(self, c):
        t = c.t
        warm = self.brick * (.32 + .22 * np.sin(t * .9 + self.brick * 40))
        out = ramp(warm, [(0, (.16, .08, .01)), (.35, (.74, .44, .06)), (.7, (1, .78, .22))])
        s = (X + (Y - 60) * .9 - t * 210) % 760                                      # frost line sweeping through
        out += paint(gauss(s - 120, 20) * 1.1, ICE) + paint(np.where(s < 120, np.exp(-(120 - s) / 60), 0) * .5, CYAN)
        out += paint((noise(X / 6, Y / 6, t * 2.2) > .88) * .5, WARM)
        out = np.where((IS_BAR | IS_LOGO)[:, None], paint(.35 + .6 * gauss(((X + Y) - t * 210) % 760 - 160, 90), GOLD), out)

        return out, self.words.draw(c.dt, c.text)


from scenes_more import MORE  # noqa: E402  (these all use the tools above)
from scenes_mind import MIND  # noqa: E402
from scenes_epic import EPIC, MUSIC  # noqa: E402
from scenes_world import LIVE, PLAY  # noqa: E402
from scenes_ash import ASH  # noqa: E402
from scenes_teams import TEAMS  # noqa: E402
from scenes_party import PARTY  # noqa: E402
from scenes_film import DAD, FILMS, GLOW  # noqa: E402
from scenes_lights import LIGHTS  # noqa: E402
from scenes_night import NIGHT  # noqa: E402
from scenes_stage import STAGE  # noqa: E402
from scenes_house import HOUSE  # noqa: E402
from scenes_day import DAY  # noqa: E402
from scenes_signal import SIGNALS  # noqa: E402
from scenes_body import BODY  # noqa: E402
from scenes_finally import FINALLY  # noqa: E402


def _ids(classes):
    return {s.__name__.lower(): s for s in classes}


# The panel shows them in this order under these headings, and Ctrl+Alt+N walks through them the same way.
GROUPS = {
    "TOWERS AND RADIO": _ids(SIGNALS),
    "HEART, BRAIN, NERVES AND BAD DECISIONS": _ids(BODY),
    "FROM FINALLY, JUST THE GOOD ONES": _ids(FINALLY),
    "LOW KEY, ONE ORDINARY DAY": _ids(DAY),
    "BEFORE THE CROWD, ONE DAY IN AN EMPTY ARENA": _ids(HOUSE),
    "THE ARENA": _ids(STAGE),
    "NIGHT LIGHTS, SLOW AND WARM": _ids(NIGHT),
    "AIRCRAFT LIGHTS": _ids(LIGHTS),
    "CLASSIC CARS": _ids(DAD),
    "PURE LIGHT": _ids(GLOW),
    "RENDERED ON AN RTX 5090": _ids(FILMS),
    "ASH AIRFOIL": _ids(ASH),
    "TEAMS + AIRLINES": _ids(TEAMS),
    "FULL SEND": _ids(PARTY),
    "IT REACTS TO YOU": _ids(MIND),
    "BIG SHOWS": _ids(EPIC),
    "YOUR MUSIC DRIVES IT": _ids(MUSIC),
    "THE REAL WORLD, LIVE": _ids(LIVE),
    "GAMES": _ids(PLAY),
    "SHOWS": _ids((Approach, Radar, Inferno, Warp, Storm, Boom, Shock, Bricks)) | {k: MORE[k] for k in ("finally1", "grid", "hole", "deepsea")},
    "LIVE": {k: MORE[k] for k in ("traffic", "tape", "redline", "kitt")},
    "PLAY": {k: MORE[k] for k in ("snake", "pong")}}
SCENES = {k: s for group in GROUPS.values() for k, s in group.items()}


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
