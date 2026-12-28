"""Fourth batch, part one: the house brand."""
import cmath
import math
import numpy as np
from lights.geometry import X, Y, U, V, LW, LH, IS_KEY
from lights.pixels import Sparks, art, big, captions, disc, ease, hue, lines, pose, span
from lights.brush import AMBER, CX, CY, CYAN, fbm, gauss, GOLD, GREEN, ICE, noise, paint, PINK, ramp, RED, rgb, TAU, VIOLET, WARM, WHITE
from lights.shows.base import Scene
from lights.shows.mind import ENTER, LETTER
from lights.shows.more import EDGE, LAMP, edge

FIRE = [(0, (.03, 0, .015)), (.22, (.34, .015, 0)), (.45, (.95, .16, 0)), (.68, (1, .50, .03)), (.86, (1, .80, .30)), (1, (1, .97, .82))]
ESC, SPACE, DELETE = LAMP[0x29], LAMP[0x2C], LAMP[0x4C]
# An airliner from the side, nose to the right.
JET = art("##............................",
          "###...........................",
          ".###..........................",
          ".#########################....",
          "###+#+#+#+#+#+#+#+#+#+#+###...",
          ".###########################..",
          "....#####################.....",
          "...........#######............",
          ".........####..##.............")


class Ash(Scene):
    """A wing made of embers in a wind tunnel. The airflow is the exact answer for air without friction (Joukowski, 1910). Pull too hard and it stalls, burns, and leaves its name."""
    name, tag, accent, mouse = "ASH AIRFOIL", "a burning wing in a real airflow. Mouse up = pull. Too far = stall", rgb("#FF5A10"), True
    LOOP, STALL = 32.0, 15.0
    MU = complex(-.09, .07)
    RAD = abs(1 - MU)
    BETA = math.asin(MU.imag / RAD)
    KZ, LZ = (X - 188) / 62 - 1j * (Y - 124) / 62, (U - 33) / 9.2 - 1j * (V - 7) / 9.2       # the lights, in half half-chords
    ASHKEYS = [LETTER[ch] for ch in "ASH"]

    def __init__(self, seed=None):
        super().__init__(seed)
        self.part, self.k, self.a, self.over, self.run, self.still, self.was = "tunnel", 0.0, 0.0, 0.0, 0.0, 9.0, None
        self.kb, self.top = Sparks(150), Sparks(120)

    @classmethod
    def flow(cls, z, a):
        """At angle of attack a (radians), for every point: how far along its streamline, which streamline, how fast, and whether it is wing."""
        z = z * cmath.exp(1j * a)                           # the wing's own frame
        root = np.sqrt(z * z - 4)
        p, q = (z + root) / 2 - cls.MU, (z - root) / 2 - cls.MU
        s = np.where(np.abs(p) >= np.abs(q), p, q)          # back to the circle the wing was bent from
        wing = np.abs(s) < cls.RAD
        r = np.where(wing, s / np.maximum(np.abs(s), 1e-9) * cls.RAD, s) * cmath.exp(-1j * a)
        spin = 2 * cls.RAD * math.sin(a + cls.BETA)         # Kutta: air leaves the trailing edge smoothly
        w = r + cls.RAD ** 2 / r + 1j * spin * np.log(-r / cls.RAD)
        speed = np.abs(1 - cls.RAD ** 2 / r ** 2 + 1j * spin / r) / np.maximum(np.abs(1 - 1 / (s + cls.MU) ** 2), .12)
        return w.real, w.imag, np.minimum(speed, 3), wing

    @staticmethod
    def torn(z, a, much):
        """Where the air has let go of the wing: a widening wedge behind the leading edge."""
        x, y = z.real + 1.95 * math.cos(a), z.imag - 1.95 * math.sin(a)
        return much * np.clip(x / .7, 0, 1) * np.clip(1.25 - np.abs(y + x * math.sin(a) * .42) / (.22 + .24 * np.maximum(x, 0)), 0, 1)

    def pull(self, c):
        """The angle of attack: yours if the mouse moves, otherwise a slow pull into the stall."""
        m = c.mouse
        moved = m is not None and self.was is not None and abs(m[0] - self.was[0]) + abs(m[1] - self.was[1]) > .002
        self.still, self.was = 0.0 if moved else self.still + c.real, m
        self.hand = m is not None and self.still < 5
        goal = -4 + 28 * (1 - m[1]) if self.hand else 4 + 4 * math.sin(self.k * .9) + 17 * ease(span(self.k, 8.5, 11.5))
        self.a += (goal - self.a) * (1 - math.exp(-c.dt / .28))
        self.over = self.over + c.dt if self.a > self.STALL else max(self.over - 2 * c.dt, 0)

    def step(self, c):
        t, r = c.t, self.rng
        self.k += c.dt
        if self.part == "tunnel":
            self.pull(c)
            if self.over > 2.6:
                self.part, self.k = "burn", 0.0
        elif self.part == "burn" and self.k > 3.6:
            self.part, self.k = "name", 0.0
        elif self.part == "name" and self.k > 13:
            self.part, self.k, self.a, self.over, self.still = "tunnel", 0.0, 0.0, 0.0, 9.0
        self.run += c.dt * 2.3
        a, k = math.radians(self.a), self.k
        lost = ease(span(self.a, 13.5, 18)) if self.part == "tunnel" else 1.0
        gone = {"tunnel": 0.0, "burn": span(k, 0, 3.2), "name": 1.0}[self.part]
        come = ease(span(k, 0, 1.2)) if self.part == "tunnel" else 1.0
        self.kb.step(c.dt, -40, .6), self.top.step(c.dt, -3, .5)
        lid = np.zeros((LH, LW))
        fire = np.clip(1.15 * fbm(X / 34, Y / 26 + t * 2.4, t * 1.1) - .30 + .0052 * (Y - 100), 0, 1)       # a bed of fire on the keys
        if gone < 1:
            along, line, fast, wing = self.flow(self.KZ, a)
            streak = noise(along * 1.25 - self.run * 1.5, line * 3.1 + 40, t * .4)
            heat = .06 + .36 * (fast - .55) + 1.0 * (streak - .42) * (.55 + .45 * fast)
            loose = self.torn(self.KZ, a, lost)
            heat = heat * (1 - loose) + loose * (1.5 * fbm(X / 30 - t * 1.4, Y / 22, t * 3.2) - .28)
            out = ramp(np.clip(heat, 0, 1) * come, FIRE)
            edge_ = gone * 1.35 - .15 - (.42 * noise(X / 26, Y / 22, 7) + .58 * (1 - np.clip((X - 60) / 260, 0, 1)))
            body = wing * np.clip(-edge_ / .12 + .5, 0, 1) if gone else wing * 1.0
            out = out * (1 - body)[:, None] + paint(body * (.86 + .14 * streak), (1, .95, .80))
            if gone:
                out = out * (1 - gone) + ramp(fire, FIRE) * gone + paint(gauss(edge_, .16) * wing, (1, .75, .25))

            along, line, fast, wing = self.flow(self.LZ, a)
            gap = .30
            lane = np.floor(line / gap + .5)
            smoke = gauss(line / gap - lane, .30) * np.clip(2.6 * noise(along * .85 - self.run * 1.5, lane * 7.3 + 60, 0) - .55, 0, 1) * (.30 + .42 * fast)
            loose = self.torn(self.LZ, a, lost)
            smoke = smoke * (1 - loose) + loose * np.clip(2.5 * fbm(U / 5 - t * 5, V / 2.6, t * 3.4) - 1.05, 0, 1) * .8
            edge_ = gone * 1.35 - .15 - (.42 * noise(U / 4, V / 3, 7) + .58 * (1 - np.clip((U - 14) / 38, 0, 1)))
            left = np.clip(-edge_ / .12 + .5, 0, 1) if gone else 1.0
            lid = np.where(wing, left * (.80 + .20 * noise(U / 3, V / 3, t * 3)) + gauss(edge_, .12) * (gone > 0), smoke * (1 - gone)) * come
            if gone and r.random() < c.dt * 60:             # what burns blows away
                hot = np.argwhere(wing & (np.abs(edge_) < .14))
                if len(hot):
                    v, u = hot[r.integers(len(hot), size=3)].T
                    self.top.add(3, u, v, r.uniform(10, 34, 3), r.uniform(-7, 3, 3), r.uniform(.5, 1.4, 3))
                    self.kb.add(3, 40 + u * 5.2, 66 + v * 8, r.uniform(60, 190, 3), r.uniform(-60, 20, 3), r.uniform(.5, 1.3, 3), (1, .62, .22))
            if self.part == "tunnel" and lost > .5 and t % .9 < .42:
                lid = lid * .2 + big("STALL", "highway", 11)
        else:                                               # the name, burned in
            first, second, both = span(k, .1, 1.1) * (1 - span(k, 3.2, 3.8)), span(k, 3.7, 4.7) * (1 - span(k, 7.0, 7.6)), span(k, 7.6, 8.8) * (1 - span(k, 12.2, 13))
            flame = np.clip(noise(U / 3.2, V / 3 + t * 5, t * 1.4) * 1.5 - .52 - (LH - 1 - V) * .035, 0, 1) * .55
            for n, (g, on) in enumerate(((big("ASH", "impact", 15), first), (big("AIRFOIL", "agency", 13), second), (lines("ASH", "AIRFOIL"), both))):
                if on:
                    cut = on * 1.3 - .12 - noise(U / 4.5, V / 3.2, n * 5)
                    lid = np.maximum(lid, g * np.clip(cut / .14 + .5, 0, 1) * (.80 + .20 * noise(U / 3, V / 3 + t * 4, t)) + g * gauss(cut, .12))
            near = np.maximum.reduce([np.roll(lid, s, 1) for s in (-1, 0, 1)])
            lid = np.maximum(lid, flame * (1 - np.clip(near * 1.4, 0, 1)) * ease(span(k, 0, .8)) * (1 - span(k, 12.4, 13)))
            glow = .75 + .25 * noise(t * 3, 0, 0)
            out = ramp(fire * (.80 + .20 * math.sin(t * 1.7)), FIRE) * (1 - .55 * ease(span(k, 12, 13)))
            keys = [(ease(span(k, .15 + .3 * n, .5 + .3 * n)) * (1 - span(k, 12, 13)), np.hypot(X - X[i], Y - Y[i])) for n, i in enumerate(self.ASHKEYS)]
            for lit, d in keys:                             # clear the fire around all three first: A and S are neighbors
                out = out * (1 - .88 * lit * gauss(d, 26))[:, None]
            for lit, d in keys:
                out += paint(lit * gauss(d, 9.5) * glow, WHITE) + paint(lit * gauss(d - 19, 8) * .25, AMBER)
            if r.random() < c.dt * 22:
                self.kb.add(1, r.uniform(30, 372), 176, r.uniform(-20, 20), r.uniform(-120, -60), r.uniform(.7, 1.5), (1, .70, .28))
        out = out * IS_KEY[:, None] + self.kb.keys(9)
        lid = lid + self.top.lid() * .9
        warn = self.part == "tunnel" and lost > .5
        out = edge(out, (.9 if t * 1.7 % 1 < .5 else .12) if warn else .30 + .45 * float(noise(t * 4, 3, 0)), RED if warn else rgb("#FF6A10"))
        self.info = {"burn": "burning up", "name": "Ash Airfoil"}.get(self.part) or f"angle of attack {self.a:.0f} degrees" + (", STALL" if self.a > self.STALL else ", you are flying it" if self.hand else "")
        return out, lid


class Tailstrike(Scene):
    """Takeoff in one button. Wait for ROTATE: the space bar lights up. Then hit it. Too early and the tail pays for it."""
    name, tag, accent, keys, game = "TAILSTRIKE", "takeoff: hit space when it lights up. Too early drags the tail", rgb("#FFB030"), True, True
    VR, END = 141.0, 176.0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.idle, self.streak, self.best, self.turn = 99.0, 0, 0, 0
        self.kb, self.top = Sparks(170), Sparks(140)
        self.go()

    def go(self):
        self.part, self.k, self.v, self.run, self.up, self.late = "roll", 0.0, 0.0, 0.0, 0.0, 0.0

    def rotate(self):
        self.part, self.k = ("fly" if self.v >= self.VR else "strike"), 0.0
        self.streak = self.streak + 1 if self.part == "fly" else 0
        self.best = max(self.best, self.streak)

    def step(self, c):
        t, dt, r = c.t, c.dt, self.rng
        self.idle = 0.0 if c.hits else self.idle + c.real
        demo = self.idle > 9
        self.k += dt
        if self.part == "roll":
            self.v += (24 - .062 * self.v) * dt
            pressed = SPACE in c.hits or (demo and self.v > (self.VR + 3, 118, self.VR + 6, 999)[self.turn % 4])
            if pressed and self.v > 30:
                self.rotate()
            elif self.v > self.END:
                self.part, self.k, self.streak = "over", 0.0, 0
        elif self.k > {"fly": 5.2, "strike": 5.0, "over": 4.4}[self.part]:
            self.turn += 1
            self.go()
        part, k, v = self.part, self.k, self.v
        rolling = v / 141 * (1 if part in ("roll", "fly") else max(1 - k / 3.4, 0))
        self.run += dt * 4.4 * rolling
        self.up += ((1.0 if part == "fly" else 0.0) - self.up) * (1 - math.exp(-dt / .75)) if part == "fly" else -self.up
        up = ease(self.up)
        self.kb.step(dt, 210, .4), self.top.step(dt, 34, .3)

        # keys: the view down the runway
        H = 86 + 118 * up
        near, sky = np.maximum(Y - H, 0), np.clip((H - Y) / 8 + .5, 0, 1)
        z, side = 60 / (near + 5), (X - CX) / (near + 13)
        rush = (z * 1.05 + self.run) % 1
        left = 1 - v / self.END                             # runway remaining
        lamp = ramp(np.clip(left * 4 + rush * .1, 0, 1), [(0, (1, .02, .02)), (.35, (1, .38, 0)), (.8, (1, .66, .16)), (1, (1, .74, .26))])
        fast = min(rolling, 1)
        ground = paint(np.where(np.abs(side) < 2.0, .13 + .12 * fast * noise(X / 7, z * 3 + self.run * 3, 0), 0), (.10, .22, 1)) + paint(np.where(np.abs(side) > 2.4, .10 + .30 * fast * gauss(rush - .5, .25), 0), (0, .55, 1))
        ground += lamp * (gauss(np.abs(side) - 2.05, .42) * (.25 + 1.1 * gauss(rush - .5, .22)))[:, None]
        ground += paint(gauss(side, .34) * np.clip((.56 - rush) * 9, 0, 1) * (.6 + .4 * fast), WHITE)
        ground += paint(gauss(np.abs(side) - 1.0, .22) * np.clip((.30 - rush) * 9, 0, 1) * .5 * fast, WARM)
        stars = noise(X / 9, (Y + self.run * 26 * up) / 9, 4)
        high = ramp((Y - 60) / 110, [(0, (.02, 0, .22)), (.6, (.10, .02, .55)), (1, (.40, .05, .60))]) + paint(np.clip(stars * 5 - 3.75, 0, 1), WHITE)
        cloud = np.clip(2.2 * fbm(X / 60, Y / 34 - self.run * 1.2, t * .1) - 1.15, 0, 1) * up
        out = ground * (1 - sky)[:, None] + (high + paint(cloud * .55, ICE)) * sky[:, None]
        out += paint(gauss(Y - H, 9) * .55 * (1 - up), rgb("#FF5A28"))      # the city past the far end
        shake = 0.0
        if part == "strike" and k < 2.6:                    # aluminum on concrete
            shake = 1 - k / 2.6
            n = int(r.poisson(130 * dt * shake + .2))
            if n:
                self.kb.add(n, CX + r.normal(0, 16, n), 178, r.normal(0, 150, n), r.uniform(-330, -120, n), r.uniform(.35, .95, n), np.array([[1, .82, .42], [1, .50, .10], [1, .97, .85]])[r.integers(3, size=n)])
                self.top.add(n, 21 + r.normal(0, 1.2, n), 12.5, r.uniform(-52, -14, n), r.uniform(-20, -2, n), r.uniform(.25, .8, n))
            out = out * (.55 + .45 * (1 - shake)) + paint(gauss(np.hypot(X - CX, (Y - 172) * 1.2), 48) * shake, rgb("#FF8A20"))
        if part == "over":
            out = out * (1 - .5 * span(k, .2, 1)) + paint(noise(X / 20, Y / 16, t * 3) * span(k, .2, .8) * .55, RED)
        out = out * IS_KEY[:, None] + self.kb.keys(8.5)
        good = part == "fly" and k > .4
        out = edge(out, (.95 if t * 2.2 % 1 < .5 else .1) if part in ("strike", "over") else (.2 + .8 * min(rolling, 1)) * (.35 + .65 * (self.run * .5 % 1 < .5)), RED if part in ("strike", "over") else GREEN if good else ICE)

        if part == "roll" and v >= self.VR:                 # ROTATE, on the key it is about
            out[SPACE] = WHITE

        # lid: the airplane
        nose = math.radians({"roll": 0, "over": 0}.get(part, 0) if part in ("roll", "over") else 13.5 * ease(span(k, 0, .7)) * (1 if part == "fly" else 1 - ease(span(k, 1.9, 2.8))))
        du, dv = (r.integers(-1, 2), r.integers(-1, 1)) if shake > .35 else (0, 0)
        far = ease(span(k, .7, 3.0)) if part == "fly" else 0.0
        lid = pose(JET, 33 + du + far * 46, 12.4 + dv - far * 17, nose, (12, 8.4))
        lid += (np.abs(V - 13 - far * 9) < .5) * np.where((U + self.run * 30) % 12 < 7, .75, .18)
        lid += (np.abs(V - 1) < .5) * ((U * 1.0 + self.run * 9) % 23 < 2) * .35 * (part == "roll")
        lid += self.top.lid()
        says = None
        if part == "roll":
            says = (("80 KT",) if 80 < v < 94 else ("V1",) if 131 < v < self.VR else ("ROTATE",) if v >= self.VR else None)
        elif part == "fly" and k > 1.7:
            says = ("POSITIVE", "RATE") if k < 3.1 else ("GEAR UP",) if k < 4.2 or self.streak < 2 else (f"{self.streak} IN", "A ROW")
        elif part == "strike" and k > .9:
            says = ("TAIL", "STRIKE") if k < 3.4 else ("CALL MX",)
        elif part == "over":
            says = ("OUT OF", "RUNWAY") if k > .6 else None
        if says:
            if part == "roll":                              # beside the airplane, so you still see it roll
                lid = np.maximum(lid * .30, big(says[0], "agency", 13)) if v > 80 else lid
            else:
                lid = lid * .12 + lines(*says)
        self.info = {"roll": f"{v:.0f} knots" + ("  ROTATE!" if v >= self.VR else ""), "fly": "positive rate, gear up", "strike": "you dragged the tail", "over": "ran out of runway"}[part]
        self.info += f"  ({self.streak} in a row, best {self.best})" if not demo else "  (demo: hit space at ROTATE)"
        return out, lid


class MileHigh(Scene):
    """Every key is a little more climb. At 5,280 feet you are in the club."""
    name, tag, accent, keys, solo = "MILE HIGH", "type to climb. 5,280 feet gets you in the club", rgb("#FF3CA0"), True, True
    CLUB = 5280.0
    SAYS = ((900, ("SEAT BELT", "SIGN OFF")), (2300, ("ACT", "NATURAL")), (3700, ("LAVATORY", "VACANT")), (4500, ("LAVATORY", "IN USE")))

    def __init__(self, seed=None):
        super().__init__(seed)
        self.alt, self.rate, self.idle, self.party, self.members, self.run, self.said, self.when = 0.0, 0.0, 99.0, -1.0, 0, 0.0, None, -9.0
        self.kb, self.top, self.hits = Sparks(200), Sparks(150), []

    def step(self, c):
        t, dt, r = c.t, c.dt, self.rng
        new = [i for i in c.hits if IS_KEY[i]]
        self.idle = 0.0 if new else self.idle + c.real
        demo = self.idle > 7
        self.hits = [(i, t0) for i, t0 in self.hits if t - t0 < .6] + [(i, t) for i in new]
        if self.party >= 0:
            self.party += dt
            self.rate *= math.exp(-dt / .8)
            if self.party > 12:
                self.party, self.alt, self.said = -1.0, 0.0, None
        else:
            self.rate += (330 if demo else 0) * dt / .9 + 62 * len(new)
            self.rate = min(self.rate * math.exp(-dt / .9), 900) - (0 if demo or self.idle < 1.2 else 60 * dt)
            was, self.alt = self.alt, max(self.alt + self.rate * dt, 0)
            self.rate = max(self.rate, 0) if self.alt == 0 else self.rate
            for at, text in self.SAYS:
                if was < at <= self.alt:
                    self.said, self.when = text, t
            if self.alt >= self.CLUB:
                self.party, self.alt, self.members = 0.0, self.CLUB, self.members + 1
                n = 90
                self.kb.add(n, CX, CY, r.normal(0, 260, n), r.normal(0, 150, n), r.uniform(.6, 1.6, n), hue(r.random(n)))
        a, joy = self.alt / self.CLUB, ease(span(self.party, 0, .5)) * (1 - ease(span(self.party, 11, 12))) if self.party >= 0 else 0.0
        self.run += dt * self.rate / 420
        self.kb.step(dt, 120, .7), self.top.step(dt, 9, .4)

        up = (170 - Y) / 110                                # 0 at your hands, 1 at the screen
        low = ramp(up, [(0, (.42, .66, 1)), (.5, (.10, .42, 1)), (1, (0, .16, .85))])
        dusk = ramp(up, [(0, (1, .36, .20)), (.45, (.80, .08, .62)), (1, (.16, 0, .55))])
        out = low * (1 - a) + dusk * a
        cloud = np.clip(2.6 * fbm(X / 52, Y / 26 - self.run * 1.6, t * .12) - 1.25, 0, 1)
        out = out * (1 - .8 * cloud)[:, None] + paint(cloud * .95, WHITE * (1 - a) + rgb("#FFC0D8") * a)
        land = np.clip((Y - 128 - self.alt * .10) / 14, 0, 1)
        fields = ramp(noise(X / 40, Y / 20, 3), [(.2, (.02, .22, .02)), (.55, (.10, .50, .05)), (.8, (.45, .42, .04))])
        out = out * (1 - land)[:, None] + fields * land[:, None]
        for i, t0 in self.hits:                             # thrust: a jet of light straight down from the key
            q = t - t0
            jet = gauss(X - X[i], 9) * (Y >= Y[i] - 4) * np.exp(-np.abs(Y - Y[i] - q * 220) / 26) * (1 - q / .6)
            out += paint(jet * 1.3, WARM) + paint(gauss(np.hypot(X - X[i], Y - Y[i]), 10) * (1 - q / .6), WHITE)
        lid = np.zeros((LH, LW))
        if joy:
            spin = np.arctan2((Y - CY) * 1.4, X - CX) / TAU
            beams = np.clip(np.cos((spin * 6 + t * .55) * TAU) * 1.6 - .2, 0, 1)
            disco = hue(np.hypot(X - CX, (Y - CY) * 1.4) / 330 - t * .35) * np.array([1, .55, 1])
            out = out * (1 - joy) + (disco * (.35 + .75 * beams[:, None])) * joy
            if r.random() < dt * 14:
                n = 7
                self.kb.add(n, r.uniform(40, 360), r.uniform(70, 150), r.normal(0, 90, n), r.normal(-40, 70, n), r.uniform(.4, 1.1, n), hue(r.random()))
                self.top.add(n, r.uniform(8, 60), r.uniform(1, 7), r.normal(0, 14, n), r.normal(-3, 7, n), r.uniform(.4, 1.0, n))
            page = int(self.party / 2.4) % 4
            lid = (lines("WELCOME", "ABOARD"), lines("MILE HIGH", "CLUB"), big("5,280", "highway", 13), lines("MEMBER", f"NO. {self.members}"))[page] + self.top.lid() * .7
        elif self.said and t - self.when < 2.2 and captions():
            q = t - self.when
            lid = lines(*self.said) * min(1, q * 6) * min(1, (2.2 - q) * 6)
        else:
            lid = big(f"{self.alt:,.0f}", "highway", 11, need=True)
            tape = ((V + self.alt / 26) % 3 < 1) * .6
            lid += tape * ((np.abs(U - 9 - V * .5) < 1.6) | (np.abs(U - 58 + V * .5) < 1.6))
        out = out * IS_KEY[:, None] + self.kb.keys(10)
        out = edge(out, .25 + .6 * joy * (.6 + .4 * math.sin(t * 9)) + .5 * min(max(self.rate, 0) / 500, 1), PINK if joy else rgb("#FF9A50"))
        self.info = "welcome to the club" if joy else f"{self.alt:,.0f} feet, climbing {max(self.rate, 0) * 60:,.0f} a minute" + ("  (demo: start typing)" if demo else "")
        return out, lid


ASH = (Ash, Tailstrike, MileHigh)
