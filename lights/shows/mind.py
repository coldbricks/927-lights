"""Third batch, part one: scenes that react to your typing, your mouse, or your own eyes."""
import math
import numpy as np
from lights.geometry import N, X, Y, U, V, LU, LV, LW, LH, LID_MASK, USAGE, IS_KEY, IS_BAR, IS_LOGO
from lights.lidtext import _grow, centered
from lights.pixels import disc, ease, hue, lines, shown, sign, span, stamp
from lights.brush import CX, CY, CYAN, fbm, gauss, GOLD, GREEN, ICE, noise, paint, PINK, ramp, RED, rgb, TAU, VIOLET, WARM, WHITE
from lights.shows.base import Scene
from lights.shows.more import EDGE, BLANK, KX, KY, LAMP, edge

LETTER = {chr(65 + n): LAMP[4 + n] for n in range(26)} | {"1234567890"[n]: LAMP[0x1E + n] for n in range(10)} | {" ": LAMP[0x2C]}
ENTER, ERASE = LAMP[0x28], LAMP[0x2A]


def away(i):
    """Distance of every light from one key."""
    return np.hypot(X - X[i], Y - Y[i])


class Alive(Scene):
    """Two eyes on the keys and two on the lid. They follow the mouse, glance at your fingers, doze off, and wake with a start."""
    name, tag, accent, keys, solo, mouse = "ALIVE", "watches your mouse, dozes off, wakes up", CYAN, True, True, True
    CALM, BUSY, WILD, SLEEPY = rgb("#18CCFF"), rgb("#FFA818"), rgb("#FF2A08"), rgb("#6A3CFF")
    ON_KEYS = [((X - mx) / 64, (Y - 122) / 54, side) for mx, side in ((112, 1), (290, -1))]
    ON_LID = [((U - mu) / 8.4, (V - 7) / 7.3, side) for mu, side in ((21, 1), (46, -1))]

    def __init__(self, seed=None):
        super().__init__(seed)
        self.gx = self.gy = self.rate = self.jump = self.spin = self.dizzy = self.idle = 0.0
        self.aim, self.look, self.typed, self.still = (0.0, 0.0), (0.0, 0.0), 9.0, 9.0
        self.was, self.way, self.hop, self.blink, self.shut, self.open, self.beat = None, None, 0.0, 2.0, 9.0, 0.0, 0.0

    def eye(self, ex, ey, side, gx, gy, soft, t):
        """One eye in its own units, 1 = half its width. Returns white, iris, pupil and glint."""
        top = 1.12 * self.open - .55 * max(self.rate - .55, 0) * np.clip(ex * side + 1, 0, 2)    # brows come down toward the nose
        shown = disc(np.hypot(ex, ey), 1, soft) * disc(-ey, top, soft) * disc(ey, .16 + .84 * self.open, soft)
        ix, iy = ex - gx * .44, ey - gy * .40
        d = np.hypot(ix, iy)
        hole = disc(d, self.size, soft)
        if self.dizzy > 0:
            hole = disc(d, .62, soft) * np.clip(.5 + 1.5 * np.sin(np.arctan2(iy, ix) * side + d * 11 - t * 10), 0, 1)
        return shown, shown * disc(d, .60, soft), shown * hole, shown * disc(np.hypot(ix + .20, iy + .24), .15, soft)

    def step(self, c):
        t, dt, r = c.t, c.real, self.rng
        m, moved = c.mouse, False
        if m and self.was:
            dx, dy = m[0] - self.was[0], m[1] - self.was[1]
            moved = abs(dx) + abs(dy) > .002
            if moved:                                       # stir the mouse in circles and it gets dizzy
                way = math.atan2(dy, dx)
                if self.way is not None:
                    self.spin += (way - self.way + math.pi) % TAU - math.pi
                self.way = way
        self.was = m
        self.spin *= math.exp(-dt / 1.3)
        self.dizzy = 3.5 if abs(self.spin) > 13 else self.dizzy - dt
        if c.hits:
            i = c.hits[-1]
            self.look, self.typed = ((X[i] - CX) / 170, (Y[i] - CY) / 48), 0.0
        self.rate = min((self.rate + .10 * len(c.hits)) * math.exp(-dt / 1.6), 1.2)
        self.typed, self.still = self.typed + dt, 0.0 if moved else self.still + dt
        if moved or c.hits:
            if self.idle > 24:
                self.jump = 1.0                             # caught sleeping
            self.idle = 0.0
        self.idle += dt
        self.jump = max(0.0, self.jump - dt / .9)

        self.hop -= dt
        if self.typed < .7:
            self.aim = self.look
        elif m and self.still < 5:
            self.aim = (m[0] * 2 - 1, m[1] * 2 - 1)
        elif self.hop <= 0:                                 # nothing to follow: look around the room
            self.aim, self.hop = (r.uniform(-1, 1), r.uniform(-.7, .7)), r.uniform(.5, 3.2)
        k, shake = 1 - math.exp(-dt / .045), .25 * self.jump * math.sin(t * 60)
        self.gx, self.gy = self.gx + (self.aim[0] - self.gx) * k, self.gy + (self.aim[1] - self.gy) * k
        self.blink -= dt
        self.shut += dt
        if self.blink <= 0:
            self.shut, self.blink = 0.0, .34 if r.random() < .2 else r.uniform(2, 6.5)
        lids = 1 - math.exp(-((self.shut - .09) / .06) ** 2)
        tired = ease(span(self.idle, 15, 21)) * .55 + ease(span(self.idle, 23, 25)) * .45
        goal = (1 - tired) * lids * (1 - .22 * min(self.rate, 1)) + .3 * self.jump
        self.open += (goal - self.open) * (1 - math.exp(-dt / .025))
        self.size = .27 + .03 * math.sin(t * .9) - .12 * self.jump + .07 * tired

        busy, wild = span(self.rate, .15, .5), span(self.rate, .6, 1)
        mood = (self.CALM * (1 - busy) + self.BUSY * busy) * (1 - wild) + self.WILD * wild
        mood = mood * (1 - tired) + self.SLEEPY * tired
        self.beat += dt / (5.0 if tired > .9 else 1.0 - .5 * min(self.rate, 1))
        ph = self.beat % 1
        pulse = .5 - .5 * math.cos(ph * TAU) if tired > .9 else gauss(ph - .1, .06) + .6 * gauss(ph - .36, .07)
        out = paint(.035 + .16 * pulse * gauss(X - CX, 42), mood)
        for ex, ey, side in self.ON_KEYS:
            white, iris, hole, glint = self.eye(ex, ey, side, self.gx + shake, self.gy, .30, t)
            out *= (1 - white)[:, None]
            out += paint((white - iris) * .62, rgb("#A8C8FF")) + paint(iris * (1 - hole) * 1.0, mood) + paint(glint * .9, WHITE)
        out = edge(out, .12 + .7 * pulse, mood)

        lid = BLANK.copy()
        for ex, ey, side in self.ON_LID:                    # the lid faces the other way, so left and right swap
            white, iris, hole, glint = self.eye(ex, ey, side, -self.gx - shake, self.gy, .15, t)
            lid += np.maximum((white - .72 * iris) * (1 - hole) * .85, glint)
        if tired > .95:
            for n in range(3):
                a = (t / 3.2 + n / 3) % 1
                stamp(lid, sign("Z") if a > .4 else sign("Z")[1:6:2, ::2], 31 + 4 * math.sin(a * 7 + n) + 3 * a, 9 - 11 * a, math.sin(a * math.pi))
        self.info = "asleep. Move the mouse" if tired > .95 else "dizzy" if self.dizzy > 0 else "watching you type" if self.typed < 1 else "watching"
        return out, lid


class Plasma(Scene):
    """Tendrils wander over the glass. Hold a key and they all come to your finger."""
    name, tag, accent, keys, solo = "PLASMA GLOBE", "hold a key and the lightning comes to you", VIOLET, True, True
    ARMS, BEND = 8, np.linspace(0, 1, 10)
    AT = np.flatnonzero(LID_MASK)
    LX, LY = 27 + U.ravel()[AT] * 5.2, 66 + V.ravel()[AT] * 8.0         # the lid as a second pane of the same globe
    LX, LY = LX.astype(np.float32), LY.astype(np.float32)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.ang = np.arange(self.ARMS) / self.ARMS * TAU + self.rng.uniform(0, .5, self.ARMS)
        self.tip = np.stack([CX + 165 * np.cos(self.ang), CY + 55 * np.sin(self.ang)], 1)
        self.recent, self.odd, self.held, self.lid = [], False, np.zeros(self.ARMS), BLANK

    @staticmethod
    def glow(px, py, path, power, width):
        """Brightness from every tendril: a sharp core and a wide halo."""
        a, d = path[:, :-1], path[:, 1:] - path[:, :-1]
        rx, ry = px[:, None, None] - a[None, ..., 0], py[:, None, None] - a[None, ..., 1]
        k = np.clip((rx * d[..., 0] + ry * d[..., 1]) / ((d ** 2).sum(-1) + 1e-6), 0, 1)
        dist = np.sqrt(((rx - k * d[..., 0]) ** 2 + (ry - k * d[..., 1]) ** 2).min(-1))
        core, halo = np.exp(-(dist / width) ** 2) * power, np.exp(-dist / (width * 1.7)) * power
        return core.max(1), .6 * halo.max(1) + .15 * halo.sum(1)

    def step(self, c):
        t = c.t
        self.recent = [(i, t0) for i, t0 in self.recent if t - t0 < .5] + [(i, t) for i in c.hits if IS_KEY[i]]
        fingers = [i for i in c.held if IS_KEY[i]] or [i for i, _ in self.recent]
        self.ang += (noise(np.arange(self.ARMS) * 3.7, 0, t * .25) - .5) * c.dt * 1.6
        reach = .86 + .22 * noise(np.arange(self.ARMS) * 5.1, 9, t * .6)
        goal = np.stack([CX + 172 * np.cos(self.ang) * reach, CY + 58 * np.sin(self.ang) * reach], 1)
        caught = np.zeros(self.ARMS)
        if fingers:
            for n in range(self.ARMS - 1):                  # one always stays free
                i = fingers[n % len(fingers)]
                goal[n], caught[n] = (X[i], Y[i]), 1
        self.tip += (goal - self.tip) * (1 - np.exp(-c.dt / np.where(caught, .03, .12)))[:, None]
        self.held += (caught - self.held) * (1 - math.exp(-c.dt / .08))

        s, ids = self.BEND, np.arange(self.ARMS)[:, None]
        way = self.tip - (CX, CY)
        size = np.hypot(*way.T)[:, None] + 1
        side = np.stack([-way[:, 1], way[:, 0]], 1)[:, None] / size[..., None]
        bow = np.sin(math.pi * s) ** .7 * (.8 * (size + 45) * (noise(s * 2.2 + ids * 7.3, ids * 1.7, t * 1.1) - .5) + 34 * (noise(s * 9 + ids * 3.1, ids * 2.9, t * 6) - .5))
        path = ((CX, CY) + way[:, None] * s[None, :, None] + side * bow[..., None]).astype(np.float32)
        power = (.55 + .45 * noise(ids[:, 0] * 4.4, 3, t * 7) + .5 * self.held).astype(np.float32)
        core, halo = self.glow(X.astype(np.float32), Y.astype(np.float32), path, power, 8.5)
        hub = np.hypot(X - CX, Y - CY)
        out = paint(IS_KEY * (.03 + .05 * gauss(hub, 120)), rgb("#3A00FF")) + paint(IS_KEY * np.clip(halo, 0, 1.3) * .60, rgb("#7A08FF"))
        out += paint(IS_KEY * np.clip(core, 0, 1.2) * .9, rgb("#FF8AF0")) + paint(gauss(hub, 17) * (.9 + .1 * math.sin(t * 9)), ICE)
        for n in range(self.ARMS):                          # a hot spot where each one meets the glass
            out += paint(IS_KEY * gauss(np.hypot(X - self.tip[n, 0], Y - self.tip[n, 1]), 12) * (.35 + .5 * self.held[n]) * power[n], PINK)
        for i, t0 in self.recent:
            out += paint(IS_KEY * gauss(away(i) - (t - t0) * 260, 12) * math.exp(-(t - t0) / .12) * .8, WHITE)
        out = edge(out, .12 + .35 * float(noise(t * 5, 2, 0)) + .5 * self.held.mean(), rgb("#A020FF"))
        self.odd = not self.odd
        if self.odd:                                        # the lid runs at 60, so every second frame will do
            core, halo = self.glow(self.LX, self.LY, path, power, 5.2)
            self.lid = np.zeros(LH * LW)
            self.lid[self.AT] = 1.1 * np.clip(core, 0, 1) + .22 * np.clip(halo, 0, 1) + gauss(np.hypot(self.LX - CX, self.LY - CY), 13)
            self.lid = self.lid.reshape(LH, LW)
        self.info = "it found your finger" if fingers else "hold down any key"
        return out, self.lid


class Quantum(Scene):
    """The real wave equation. Color is phase, brightness is probability. Press a key to look, and it collapses there."""
    name, tag, accent, keys, solo = "QUANTUM", "a real wave function: touch a key to collapse it", rgb("#B040FF"), True, True
    GW, GH, CELL, X0, Y0 = 48, 18, 7.8, 14.0, 52.0
    WAVE = TAU / 13                                         # one wave every 13 cells, about five keys

    def __init__(self, seed=None):
        super().__init__(seed)
        self.gx, self.gy = np.meshgrid(np.arange(self.GW), np.arange(self.GH))
        kx, ky = np.fft.fftfreq(self.GW) * TAU, np.fft.fftfreq(self.GH) * TAU
        self.fly = np.exp(-.5j * (kx[None] ** 2 + ky[:, None] ** 2) * .23)
        rim = np.minimum(np.minimum(self.gx, self.GW - 1 - self.gx), np.minimum(self.gy, self.GH - 1 - self.gy))
        self.wall = np.exp(-1j * .23 * 2.4 * np.exp(-rim / .8))          # the edge of the board reflects it
        fx, fy = np.clip((X - self.X0) / self.CELL, 0, self.GW - 1.01), np.clip((Y - self.Y0) / self.CELL, 0, self.GH - 1.01)
        i, j, a, b = fx.astype(int), fy.astype(int), fx % 1, fy % 1
        self.spots = [(j, i, (1 - a) * (1 - b)), (j, i + 1, a * (1 - b)), (j + 1, i, (1 - a) * b), (j + 1, i + 1, a * b)]
        self.dots, self.owed, self.late, self.seen, self.age = np.zeros((LH, LW)), 0.0, 0.0, 9.0, 0.0
        self.old, self.flash = np.zeros((N, 3)), -9.0
        self.land(120, 122, 0.0)

    def land(self, x, y, t):
        """The particle is here now, heading somewhere new."""
        i, j, way = (x - self.X0) / self.CELL, (y - self.Y0) / self.CELL, self.rng.uniform(0, TAU)
        push = self.WAVE * (math.cos(way) * self.gx + .6 * math.sin(way) * self.gy)
        psi = np.exp(-((self.gx - i) ** 2 + (self.gy - j) ** 2) / 11 + 1j * push)
        self.psi, self.spot, self.flash = psi / np.sqrt((np.abs(psi) ** 2).sum()), (x, y), t
        self.wait = self.rng.uniform(4.5, 6.5)

    def step(self, c):
        t = c.t
        hit = [i for i in c.hits if IS_KEY[i]]
        self.wait -= c.dt
        if hit or self.wait <= 0:
            self.old = self.show()
            if hit:
                self.land(X[hit[-1]], Y[hit[-1]], t)
                self.seen = 0.0
            else:                                           # nobody looked: nature picks, with the true odds
                p = (np.abs(self.psi) ** 2 * ((self.gy > 2) & (self.gy < self.GH - 2))).ravel()
                n = int(self.rng.choice(len(p), p=p / p.sum()))
                self.land(self.X0 + n % self.GW * self.CELL, self.Y0 + n // self.GW * self.CELL, t)
        self.late = min(self.late + c.dt, .03)
        while self.late >= .01 - 1e-9:
            self.late -= .01
            self.psi = np.fft.ifft2(np.fft.fft2(self.psi * self.wall) * self.fly)
        a, out = t - self.flash, self.show()
        d = np.hypot(X - self.spot[0], Y - self.spot[1])
        if a < .22:                                         # everything rushes in to where it was found
            out = np.where((d < 420 * (1 - a / .22))[:, None], self.old * (1 - a / .3), out)
        out += paint(IS_KEY * gauss(d - 330 * max(0, 1 - a / .22), 26) * (a < .24) * .5, ICE) + paint(gauss(d, 15) * math.exp(-a / .16) * 1.2, WHITE)
        out = edge(out, .12 + .8 * math.exp(-a / .4), self.accent)

        # The lid is the two-slit experiment, one dot at a time. Nobody watching: stripes. Press keys (you looked): two plain bands.
        self.seen, self.age = self.seen + c.real, (self.age + c.dt) % 34
        looked = self.seen < 4
        self.dots *= math.exp(-c.dt / (1.2 if self.age > 31 or looked and self.seen < .6 else 14))
        self.owed += c.dt * (4 + 90 * min(self.age / 9, 1) ** 2) * (self.age < 31) * (3 if looked else 1)
        u = np.arange(LW) - 33.5
        odds = gauss(u - 11, 5) + gauss(u + 11, 5) if looked else np.cos(math.pi * u / 8.4) ** 2 * gauss(u, 27)
        while self.owed >= 1:
            self.owed -= 1
            self.dots[int(np.clip(self.rng.normal(7, 4.2), 0, 14)), int(self.rng.choice(LW, p=odds / odds.sum()))] += .55
        self.dots = np.minimum(self.dots, 1.3)
        self.info = "you looked, so the stripes on the lid are gone" if looked else "press any key to measure it"
        return out, self.dots.copy()

    def show(self):
        z = sum(self.psi[j, i] * w for j, i, w in self.spots)
        size = np.abs(z)
        lit = np.clip(size / (.55 * size.max() + .35 * np.sqrt((size ** 2).mean()) + 1e-9), 0, 1) ** 1.25
        return (hue(np.angle(z) / TAU) * .85 + .1) * (IS_KEY * (.02 + lit))[:, None]


class Liquid(Scene):
    """A real fluid: pressure, swirls and all. Every key squirts ink into it."""
    name, tag, accent, keys, solo = "LIQUID", "a real fluid, every key squirts ink", rgb("#10E0C8"), True, True
    GW, GH, CELL, X0, Y0, DT = 64, 24, 5.9, 12.0, 48.0, .02

    def __init__(self, seed=None):
        super().__init__(seed)
        self.gx, self.gy = np.meshgrid(np.arange(self.GW, dtype=np.float32), np.arange(self.GH, dtype=np.float32))
        self.kx, self.ky = np.fft.rfftfreq(self.GW)[None] * TAU, np.fft.fftfreq(self.GH)[:, None] * TAU
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.k2[0, 0] = 1
        self.rest = self.gx / 8 + .5 * np.sin(self.gy / 6)  # untouched marble: gentle lines, one every 8 cells
        self.q = np.zeros((6, self.GH, self.GW), np.float32)            # speed x, speed y, red, green, blue, marble
        self.q[5] = self.rest
        self.jets, self.due, self.turn, self.shown, self.last = [], 0.0, self.rng.random(), None, None
        for n in range(3):                                  # start with some ink already in the water
            self.q[2:5] += (hue(self.turn + n / 3)[:, None, None] * 1.5 * np.clip(noise(self.gx / 11 + n * 9, self.gy / 8, n * 5.5) * 2.4 - 1.1, 0, 1)).astype(np.float32)
        self.on_keys = self.lookup((X - self.X0) / self.CELL, (Y - self.Y0) / self.CELL)
        self.on_lid = self.lookup(U / 67 * (self.GW - 1.01), 2 + V / 14 * (self.GH - 5))

    def lookup(self, px, py):
        """Where to read the grid for points between its cells: four places and their weights."""
        i, j = np.floor(px).astype(int), np.floor(py).astype(int)
        a, b = (px - i).astype(np.float32), (py - j).astype(np.float32)
        i0, i1, j0, j1 = i % self.GW, (i + 1) % self.GW, j % self.GH * self.GW, (j + 1) % self.GH * self.GW
        return (j0 + i0, (1 - a) * (1 - b)), (j0 + i1, a * (1 - b)), (j1 + i0, (1 - a) * b), (j1 + i1, a * b)

    @staticmethod
    def read(q, at):
        f = q.reshape(len(q), -1)
        return sum(f[:, spot] * w for spot, w in at)

    def push(self, x, y, vx, vy, ink, wide):
        g = np.exp(-((self.gx - x) ** 2 + (self.gy - y) ** 2) / wide)
        self.q[0] += vx * g
        self.q[1] += vy * g
        self.q[2:5] += ink[:, None, None] * g

    def flow(self, t):
        q, dt = self.q, self.DT
        for n, (fx, fy) in enumerate(((.31, .53), (.43, .37))):         # two slow spoons keep it moving
            a, b = t * fx + n * 2, t * fy + n
            self.push(31.5 + 25 * math.sin(a), 11.5 + 7.5 * math.sin(b), 2.6 * math.cos(a), 1.6 * math.cos(b), hue(t * .045 + n * .45) * .15, 9)
        for jet in self.jets:
            self.push(*jet[1:])
        self.jets = [j for j in self.jets if t - j[0] < .16]
        fast = np.sqrt((q[:2] ** 2).sum(0).max())
        if fast > 60:                                       # a speed limit, for people who lean on the keyboard
            q[:2] *= 60 / fast
        u, v = q[0], q[1]
        curl = (np.roll(v, -1, 1) - np.roll(v, 1, 1) - np.roll(u, -1, 0) + np.roll(u, 1, 0)) / 2
        size = np.abs(curl)
        nx, ny = np.roll(size, -1, 1) - np.roll(size, 1, 1), np.roll(size, -1, 0) - np.roll(size, 1, 0)
        long = np.sqrt(nx * nx + ny * ny) + 1e-3            # put back the small swirls a coarse grid loses
        u += .32 * ny / long * curl
        v -= .32 * nx / long * curl
        fu, fv = np.fft.rfft2(u), np.fft.rfft2(v)           # no piling up: remove whatever would compress it
        div = (self.kx * fu + self.ky * fv) / self.k2
        calm = np.exp(-self.k2 * .02) * .994
        q[0], q[1] = np.fft.irfft2((fu - self.kx * div) * calm, s=u.shape), np.fft.irfft2((fv - self.ky * div) * calm, s=u.shape)
        q[:] = self.read(q, self.lookup(self.gx - q[0] * dt, self.gy - q[1] * dt))
        q[2:5] *= .9925
        q[5] += (self.rest - q[5]) * .016

    def step(self, c):
        t = c.t
        for i in c.hits:
            if IS_KEY[i]:
                self.turn = (self.turn + .382) % 1          # each squirt goes a new way in a new color
                a = self.turn * TAU
                self.jets.append((t, (X[i] - self.X0) / self.CELL, (Y[i] - self.Y0) / self.CELL, 13 * math.cos(a), 10 * math.sin(a), hue(self.turn * 3) * .55, 6))
        self.due += c.dt
        if self.due >= self.DT or self.shown is None:
            self.due = min(max(self.due - self.DT, 0), self.DT)
            self.flow(t)
            ink = self.read(self.q[2:5], self.on_keys)
            ink = 1 - np.exp(-1.7 * np.maximum(ink - .7 * ink.min(0), 0))
            marble, glow = self.read(self.q[5:], self.on_lid)[0], self.read(self.q[2:5], self.on_lid).max(0)
            lid = (.5 + .5 * np.sin(marble * TAU)) ** 2 * (.45 + .7 * np.clip(glow, 0, 1))
            self.last, self.shown = self.shown, (ink.T.astype(float), lid.astype(float))
            now = self.shown if self.last is None else [(a + b) / 2 for a, b in zip(self.last, self.shown)]
        else:
            now = self.shown
        out = now[0] + paint(IS_KEY * .02, rgb("#2040FF"))
        self.info = "type to squirt ink"
        return out, now[1]


def turned(roll, pitch, yaw):
    """Which way an airplane at this attitude points: columns are its right wing, belly and nose, in x east, y down, z north."""
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a), math.sin(a)) for a in (roll, pitch, yaw))
    return np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])


def spin(w):
    """Rotation by the vector w: its direction is the axis, its length the angle."""
    a = float(np.sqrt((w ** 2).sum())) + 1e-12
    x, y, z = w / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


class Horizon(Scene):
    """The keyboard is the attitude ball. The mouse is the yoke. Leave it alone and it flies a show."""
    name, tag, accent, mouse, can_level = "ATTITUDE", "your mouse banks the whole keyboard", rgb("#3A9BFF"), True, True
    SKY = [(-90, (.05, .02, 0)), (-50, (.30, .10, .005)), (-12, (.80, .36, .04)), (-.5, (1, .66, .28)), (.5, (.62, .88, 1)), (14, (.06, .46, 1)), (50, (0, .10, .80)), (90, (0, .01, .28))]
    SHOW = ((2.0, 0, 0, "level"), (1.3, 50, 0, "rolling in"), (4.5, 0, 15, "steep turn"), (1.3, -50, 0, "rolling out"), (1.0, 0, 0, "level"),
            (2.6, 138.5, 0, "aileron roll"), (1.2, 0, 0, "level"), (5.5, 0, 65.5, "loop"), (1.2, 0, 0, "level"),
            (2.8, 0, 65, "half loop"), (1.2, 150, 0, "roll upright"), (1.5, 0, 0, "level"), (3.4, 106, 53, "barrel roll"), (1.5, 0, 0, "level"))
    BODY = np.array([LAMP[k] for k in (0x07, 0x09, 0x0A, 0x0E, 0x34, 0x28, 0x5C)])      # D F G K ' Enter 4: the little airplane

    def __init__(self, seed=None):
        super().__init__(seed)
        def rays(x, y):
            d = np.stack([x, y, np.ones_like(x)], -1)
            return d / np.sqrt((d ** 2).sum(-1, keepdims=True))
        self.kb, self.top = rays((X - CX) / 150, (Y - CY) / 118), [rays((u - 33.5) / 44, (v - 7) / 44) for u, v in ((U, V), (LU, LV))]
        self.m, self.yaw, self.bank, self.climb = np.eye(3), 0.0, 0.0, 0.0
        self.still, self.was, self.leg, self.k, self.sun = 9.0, None, 0, 0.0, np.array([.45, -.34, .82])

    def step(self, c):
        m, dt = c.mouse, c.dt
        self.still = 0.0 if m and self.was and abs(m[0] - self.was[0]) + abs(m[1] - self.was[1]) > .002 else self.still + c.real
        self.was = m
        if m and self.still < 6:                            # hand flying
            k = 1 - math.exp(-dt / .14)
            self.bank += ((m[0] - .5) * 2.6 - self.bank) * k
            self.climb += ((.5 - m[1]) * 1.3 - self.climb) * k
            self.yaw += math.sin(self.bank) * .55 * dt
            goal, self.leg, self.k, note = turned(self.bank, self.climb, self.yaw), 0, 0.0, "you have the controls"
            catch = 9.0
        else:                                               # the show: roll and pull rates, just like the real thing
            secs, roll, pull, note = self.SHOW[self.leg]
            self.m = self.m @ spin(np.radians([pull, 0, roll]) * min(dt, secs - self.k + 1e-9))
            self.k += dt
            if self.k >= secs:
                self.leg, self.k = (self.leg + 1) % len(self.SHOW), 0.0
            nose = self.m[:, 2]
            self.yaw = math.atan2(nose[0], nose[2])
            goal, catch = turned(0, 0, self.yaw), 1.6 if note == "level" else 0.0
            self.bank, self.climb = math.atan2(self.m[1, 0], self.m[1, 1]), math.asin(max(-1, min(1, -nose[1])))
        if catch:                                           # turn toward the goal by the shortest way, at a sane rate
            r = self.m.T @ goal
            w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2
            s, a = math.sqrt((w ** 2).sum()), math.acos(max(-1, min(1, (np.trace(r) - 1) / 2)))
            axis = w / s if s > 1e-3 else np.array([0, 0, 1.0])
            self.m = self.m @ spin(axis * min(a, a * min(catch * 4 * dt, 1) + .2 * dt))
        u, _, v = np.linalg.svd(self.m)
        self.m = u @ v                                      # rounding never adds up

        d = self.kb @ self.m.T
        up, side = np.degrees(np.arcsin(np.clip(-d[:, 1], -1, 1))), np.degrees(np.arctan2(d[:, 0], d[:, 2]))
        grid = np.maximum(gauss((up + 15) % 30 - 15, 3.2), gauss((side + 15) % 30 - 15, 3.4) * (np.abs(up) < 70))
        out = ramp(up, self.SKY)
        out = out * (1 - .55 * grid * (up < -4) - .25 * grid * (up > 4))[:, None]
        out += paint(gauss(up, 3.4) * .9, WHITE) + paint(gauss(np.degrees(np.arccos(np.clip(d @ self.sun, -1, 1))), 9) * 1.4, rgb("#FFE890"))
        out = np.clip(out, 0, 1)
        out[self.BODY] = GOLD
        out = np.where(EDGE[:, None], np.where((X < 200)[:, None], RED, GREEN) * (.9 if c.t * 1.1 % 1 < .5 else .5), out)

        d, (u, v) = self.top[c.level] @ self.m.T, (LU, LV) if c.level else (U, V)       # the lid: a head-up display flying the same airplane
        up, side = np.degrees(np.arcsin(np.clip(-d[..., 1], -1, 1))), np.degrees(np.arctan2(d[..., 0], d[..., 2]))
        lid = gauss(up, 1.0) + .13 * (up < 0) + .5 * gauss((side + 10) % 20 - 10, .8) * (np.abs(up) < 3)
        near = np.abs(u - 33.5) < 15
        lid += .62 * gauss((up + 5) % 10 - 5, .75) * (np.abs(up) > 4) * near * ((up > 0) | (u % 3 < 1.5))
        ring = np.hypot(u - 33.5, v - 7)
        lid = np.where(ring < 4, lid * .35, lid)
        lid = np.maximum(lid, np.maximum(gauss(ring - 2, .75), (np.abs(v - 7) < .5) * (np.abs(u - 33.5) > 2.5) * (np.abs(u - 33.5) < 7)))
        roll, pitch = math.degrees(math.atan2(self.m[1, 0], self.m[1, 1])), math.degrees(math.asin(max(-1, min(1, -self.m[1, 2]))))
        self.info = f"{note}, bank {abs(roll):.0f} {'left' if roll < 0 else 'right'}, pitch {pitch:+.0f}"
        return out, lid


class Burner(Scene):
    """Two engines on the keys, the plume on the lid. How fast you type is how far the throttle is open."""
    name, tag, accent, keys, solo = "AFTERBURNER", "type faster, get more thrust", rgb("#FF6A10"), True, True
    HEAT = [(0, (.03, 0, .01)), (.25, (.45, .02, 0)), (.5, (1, .24, 0)), (.75, (1, .66, .16)), (1, (1, .95, .85))]
    RINGS = [np.hypot((X - mx) / 58, (Y - 122) / 53) for mx in (112, 290)]

    def __init__(self, seed=None):
        super().__init__(seed)
        self.power, self.rate, self.idle, self.lit, self.run = 0.0, 0.0, 99.0, -9.0, 0.0

    def step(self, c):
        t, n = c.t, sum(bool(IS_KEY[i]) for i in c.hits)
        self.idle = 0.0 if n else self.idle + c.real
        self.rate = min((self.rate + .085 * n) * math.exp(-c.real / 1.1), .95)
        if self.idle > 8:                                   # nobody typing: a catapult shot every 13 s
            k = t % 13
            goal = .12 + .33 * ease(span(k, 2, 3.5)) + .6 * ease(span(k, 4.4, 5.4)) - .93 * ease(span(k, 10, 11.6))
        else:
            goal = .12 + 1.05 * self.rate
        was, goal = self.power, min(max(goal, .1), 1.05)
        self.power += (goal - self.power) * (1 - math.exp(-c.real / (.22 if goal > self.power else .5)))
        p, burn = self.power, ease(span(self.power, .5, 1))
        if was < .55 <= p:
            self.lit = t                                    # light-off
        boom = math.exp(-(t - self.lit) / .25) if t >= self.lit else 0.0
        self.run += c.dt * (1 + 9 * p)

        out = np.zeros((N, 3))
        for n, rr in enumerate(self.RINGS):
            wide = .50 + .34 * burn - .16 * span(p, .12, .5) * (1 - burn)          # nozzles close at military power, open in burner
            swirl = noise((X + n * 90) / 18, Y / 18 - self.run * 1.7, t * 5)
            core = disc(rr, wide, .35) * (.25 + .95 * p) * (.72 + .5 * swirl)
            flame = ramp(np.clip(core, 0, 1), self.HEAT) * disc(rr, wide + .12, .4)[:, None]
            out += flame + paint(gauss(rr - wide - .12, .16) * (.10 + .75 * burn) * (.6 + .6 * swirl), rgb("#5A28FF"))
            out += paint(gauss(rr - 1.0, .13) * (.10 + .25 * p), rgb("#7088A0"))                  # the steel ring around it
            out += paint(gauss((rr - self.run * .22) % 1 - .5, .10) * (rr > 1.05) * np.exp(-(rr - 1) * 1.4) * burn * .8, rgb("#FF5A10"))
        out = out * IS_KEY[:, None] + paint(IS_KEY * boom * .55, rgb("#FFC060"))
        out = edge(out, .08 + .75 * p * (.75 + .5 * float(noise(t * 9, 1, 0))) + boom, rgb("#FF7A20") * (1 - burn * .3) + rgb("#6040FF") * burn * .5)

        x, v = U - 8, np.abs(V - 7)                         # the lid: shock diamonds in the plume
        long = 5 + 17 * span(p, .1, .55) + 40 * burn
        wob = noise(U / 5 - self.run * 2.6, V / 4, t * 6)
        half = (1.6 + 3.8 * burn) * np.clip(1.08 - x / long, 0, 1) ** .55 * (.8 + .45 * wob)
        body = (x > 0) * (x < long) * np.clip(half - v + .6, 0, 1)
        gap = 9.5 + 1.5 * burn
        k = (x - 2) % gap / gap
        diamond = np.clip(1.25 - np.abs(k - .5) * 3.6 - v / (2.2 + 2.4 * burn), 0, 1) * np.exp(-x / 42) * (x > 0) * (x < long)
        lid = body * (.28 + .22 * wob) * (.6 + .5 * p) + diamond * (.35 + .9 * burn) * (.85 + .3 * wob)
        lid += .5 * (x < 0) * (x > -5) * (v < 5.2 - .35 * (x + 5)) * (U % 2 == 0) + (np.abs(x) < .6) * (v < 3.6) * (.35 + .65 * p)
        lid += (x > 0) * boom * gauss(v, 3) * .5
        self.info = f"throttle {min(p, 1):.0%}" + (", in burner" if burn > .3 else "") + ("  (demo: start typing)" if self.idle > 8 else "")
        return out, lid


class Wall(Scene):
    """Colored bulbs, one for each letter, and something that uses them to talk. Press Enter and it answers."""
    name, tag, accent, keys, solo = "THE WALL", "the letters talk to you. Enter asks it a question", RED, True, True
    SAYS = ("RUN", "HELLO YOU", "BEHIND YOU", "WHO TYPED THAT", "NOT ALONE", "KEEP TYPING", "IT IS IN THE LID")
    ANSWERS = ("YES", "NO", "NEVER", "ASK AGAIN", "SEND IT", "OBVIOUSLY", "NOT TONIGHT", "WRONG QUESTION", "DO IT", "RUN")
    COLORS = [rgb(h) for h in ("#FF1010", "#FFA000", "#1040FF", "#08E030", "#FF20A0")]
    LETTERS = np.array(sorted(i for ch, i in LETTER.items() if ch != " "))

    def __init__(self, seed=None):
        super().__init__(seed)
        self.bulb = np.zeros((N, 3))
        for n, i in enumerate(sorted(self.LETTERS, key=lambda i: (Y[i], X[i]))):
            self.bulb[i] = self.COLORS[n * 3 % 5]
        self.is_bulb = np.isin(np.arange(N), self.LETTERS) * 1.0
        self.phase, self.k, self.text, self.at, self.heat, self.turn = "glow", 0.0, "", 0, np.zeros(N), 0
        self.char, self.calm = "", 5.0

    def go(self, phase):
        self.phase, self.k = phase, 0.0

    def step(self, c):
        t, r = c.t, self.rng
        self.k += c.dt
        if ENTER in c.hits and self.phase != "spell":
            self.text, self.calm = str(r.choice(self.ANSWERS)), 9.0
            self.go("dim")
        elif self.phase == "glow" and self.k > self.calm:
            self.text = (c.text.upper() if self.turn % 3 == 1 else self.SAYS[self.turn // 3 * 2 % 7 if self.turn % 3 == 0 else (self.turn // 3 * 2 + 1) % 7])
            self.turn, self.calm = self.turn + 1, r.uniform(6, 11)
            self.go("dim")
        elif self.phase == "dim" and self.k > 1.1:
            self.at = -1
            self.go("spell")
            self.k = 9.0
        elif self.phase == "spell" and self.k > (.38 if self.char == " " else .62):
            self.at += 1
            if self.at >= len(self.text):
                self.char = ""
                self.go("red")
            else:
                self.char, self.k = self.text[self.at], 0.0
        elif self.phase == "red" and self.k > 4.6:
            self.go("glow")

        self.heat *= math.exp(-c.dt / .22)
        base, red = 0.0, 0.0
        if self.phase == "spell":
            if self.char.strip() and self.char in LETTER and self.k < .46:
                self.heat[LETTER[self.char]] = 1.0
        elif self.phase == "red":
            red = min(self.k / .5, 1) * (1 - span(self.k, 4.0, 4.6))
        else:
            sag = 1.0 if self.phase == "glow" else (1 - ease(span(self.k, .5, 1))) * (.55 + .45 * float(noise(t * 13, 5, 0)))
            base = sag * min(1, self.k / 1.2 if self.phase == "glow" else 1)
        twinkle = .52 + .48 * noise(X / 9, Y / 9, t * .8)
        out = self.bulb * (self.is_bulb * twinkle * base + self.heat * 1.15)[:, None] + paint(IS_KEY * .02 * (1 - red), rgb("#20FF60"))
        for i in np.flatnonzero(self.heat > .05):           # the lit bulb throws its color on the wall
            out += paint(IS_KEY * gauss(away(i), 24) * .30 * self.heat[i], self.bulb[i]) + paint(gauss(away(i), 6) * .35 * self.heat[i], WARM)
        beat = (.5 + .5 * math.sin(self.k * TAU * 1.1 - 1.5)) if red else 0.0
        out += paint(IS_KEY * red * (.10 + .45 * beat * (.5 + .8 * noise(X / 40, Y / 40, t * 1.5))), RED)
        out = edge(out, .06 + .8 * red * beat + .25 * base, RED)

        ash = np.clip(noise(U / 1.5 + t * .7, V / 1.5 - t * 1.1, t * .35) * 6 - 5.05, 0, 1)
        lid = .6 * ash
        if self.phase == "spell" and self.char.strip():
            jump = int(r.integers(-1, 2)) if r.random() < .12 else 0
            word = np.roll(shown(centered(self.char, 13)), jump, 1)
            lid = lid * (1 - np.clip(_grow(word) * 2, 0, 1)) + word * min(1, 2.6 - 2.6 * self.k / .62)
        if red:                                             # what was behind it all along
            du, dv = U - 33.5, V - 7.0
            d, a, wide = np.hypot(du, dv), np.arctan2(dv, du) + math.pi / 2, ease(span(self.k, .5, 1.6))
            leaf = np.abs(np.cos(2.5 * a)) ** .55 * (2.6 + 5.2 * wide)
            head = np.clip(1.4 - np.abs(d - leaf) * 1.1, 0, 1) + .32 * (d < leaf) * (np.sin(d * 4.2) > .1) * wide
            arm = 7.0 + 3.2 * np.sin(np.abs(du) / 9.5) - 5.5 * span(self.k, 1, 2.4) * np.clip((np.abs(du) - 14) / 14, 0, 1)
            arms = np.clip(1.5 - np.abs(V - arm), 0, 1) * (np.abs(du) > 7) * (np.abs(du) < 8 + 19 * wide)
            claw = (np.abs(du) > 24) * (np.abs(du) < 31) * (np.abs((V - arm + 3.5) % 3.5 - 1.7) < .55) * (np.abs(V - arm) < 5.5) * (wide > .95)
            lid = lid + np.maximum(head, np.maximum(arms * .75, claw * .9)) * red * (.75 + .25 * beat)
        self.info = "press Enter to ask it something" if self.phase == "glow" else "it is saying something"
        return out, lid


class Trick(Scene):
    """Nothing here moves or changes color at the end. Your own eyes do that part."""
    name, tag, accent = "MIND TRICK", "stare at the white H key for 20 seconds", WHITE
    LOOP, SPOT = 76.0, LAMP[0x0B]
    ROW = np.array([78, 94, 113, 131, 151, 169])

    def __init__(self, seed=None):
        super().__init__(seed)
        stripe = np.abs(Y[:, None] - self.ROW).argmin(1)
        corner = (X < 160) & (stripe < 3)
        self.ghost = np.where((stripe % 2 == 0)[:, None], np.array([0, 1.0, .95]), np.zeros(3))       # the colors your eye will turn around
        self.ghost = np.where(corner[:, None], np.array([1.0, .72, 0]), self.ghost) * IS_KEY[:, None]
        dx, dy = X - X[self.SPOT], (Y - Y[self.SPOT]) * 1.25
        self.r, self.a = np.hypot(dx, dy), np.arctan2(dy, dx)
        self.lr, self.la = np.hypot(U - 33.5, V - 7), np.arctan2(V - 7, U - 33.5)
        face = disc(np.abs(self.lr - 6.3), .9) + disc(np.hypot(np.abs(U - 33.5) - 2.6, V - 5), 1.1) + disc(np.abs(np.hypot(U - 33.5, V - 6.6) - 3.6), .7) * (V > 8)
        self.face = np.clip(1 - face, 0, 1) * (self.lr < 16)

    def step(self, c):
        k = c.t % self.LOOP
        if k < 36:                                          # trick one: a flag that is not there
            stare, fade = k < 22, ease(span(k, 0, 1.5))
            if stare:
                out, lid = self.ghost * fade, self.face * fade * .95
                self.info = f"stare at the white H and do not move your eyes: {22 - k:.0f}"
            else:
                out, lid = paint(IS_KEY * .42 * (1 - ease(span(k, 34, 36))), WHITE), np.full((LH, LW), .16)
                self.info = "keep looking at H. The keys are plain white. What do you see?"
        else:                                               # trick two: keys that seem to crawl while standing still
            k -= 36
            stare, shift = k < 24, min(k, 24.0) * 1.35
            swirl = .5 + .5 * np.sin(self.r / 17 + self.a * 2 + shift * TAU)
            soft = .5 if stare else .38
            out = paint(IS_KEY * (.5 + (swirl - .5) * 2 * soft) * .85 * ease(span(k, 0, 1)) * (1 - ease(span(k, 38, 40))), rgb("#D8E4FF"))
            lid = (.5 + (np.sin(self.lr / 1.25 + self.la * 2 + shift * TAU)) * soft) * .8
            self.info = f"stare at the red H: {24 - k:.0f}" if stare else "it has stopped. Your eyes have not"
        spot = WHITE if k < 36 and c.t % self.LOOP < 36 else RED
        out[self.SPOT] = spot
        return edge(out, .05, ICE), lid


MIND = (Alive, Plasma, Quantum, Liquid, Burner, Horizon, Wall, Trick)
