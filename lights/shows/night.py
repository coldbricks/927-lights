"""Night lights. Slow glows for a dark room: nothing blinks, nothing hurries, and each one takes a minute or more to come round.

A key press warms the board there and lets it cool again; no rings (Scene.gentle).
RIG FOR RED uses the red LEDs and nothing else: the eye's night cells hardly see red, which is why ships and cockpits went red after dark.
MOONLIGHT shows the moon in tonight's real phase, worked out from both orbits: right to within ten minutes (checked against published times, tests/test_night.py).
"""
import math
import numpy as np
from lights.geometry import IS_BAR, IS_KEY, IS_LOGO, LH, LU, LV, LW, N, U, V, X, Y, lid_grid, lid_spot_level
from lights.pixels import disc, ease, hue
from lights.brush import fbm, gauss, noise, paint, ramp, rgb, TAU
from lights.shows.base import Scene

SIDES = IS_BAR | IS_LOGO
A = np.where(SIDES, np.where(X < 200, 24.0, 378.0), X)      # the light bar and the logo take the color of the nearest edge of the keys
B = np.clip(Y, 56, 176)


class Glow(Scene):
    """Drawn 33 times a second, which is plenty when nothing hurries."""
    gentle, LOOP = True, 60.0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.frame, self.seen, self.was, self.dt = 0, None, 0.0, 0.0
        self.own = self.rng.random(N)                       # every key a little different, always the same way

    def step(self, c):
        if self.seen is None or self.frame % 3 == 0:
            self.dt, self.was = min(max(c.t - self.was, 0.0), .5), c.t
            out, lid = self.draw(c.t, c)
            self.seen = np.clip(out, 0, 1), np.clip(lid, 0, 1)
        self.frame += 1
        return self.seen

    def breath(self, t, turn=0.0):
        """0 to 1 and back, once in every LOOP."""
        return .5 - .5 * math.cos(TAU * (t / self.LOOP + turn))


class Wheel(Glow):
    """Every color there is, once around in three minutes. Blue is lifted and yellow held back, so no color shouts."""
    name, tag, accent, LOOP = "SLOW WHEEL", "every color there is, once around in three minutes", rgb("#30FFC0"), 180.0

    def draw(self, t, c):
        pure = hue((t / self.LOOP + A / 1500 + (B - 113) / 1300 + .10 * noise(A / 130, B / 100, t / 23)) % 1)
        out = pure * ((.45 / (pure @ (.30, .59, .11) + .12)) ** .35 * (.58 + .22 * noise(A / 90, B / 80, t / 17 + 5)))[:, None]
        return out, .05 + .55 * ease(1.9 * fbm(U / 19 - t / 13, V / 13, t / 16) - .45)


class Embers(Glow):
    """A fire that was good three hours ago. Once in 75 seconds a slow draft goes over the coals and they remember."""
    name, tag, accent, LOOP = "EMBERS", "a fire that was good three hours ago", rgb("#FF5A10"), 75.0
    LUMPS = 30
    HEAT = [(0, (.05, 0, 0)), (.25, (.24, .008, 0)), (.5, (.72, .07, 0)), (.75, (1, .27, .015)), (1, (1, .56, .10))]

    def __init__(self, seed=None):
        super().__init__(seed)
        r, spots = self.rng, []
        while len(spots) < self.LUMPS:                      # lumps that keep their distance
            q = max(((r.uniform(-1, 68), r.uniform(-1, 15)) for _ in range(5)), key=lambda q: min((math.hypot(q[0] - a, q[1] - b) for a, b in spots), default=0))
            spots.append(q)
        self.lumps, self.wob = np.array(spots), r.uniform(0, TAU, (self.LUMPS, 2))

    def draw(self, t, c):
        at = (t % self.LOOP) / self.LOOP * 900 - 250
        draft = gauss(A + .5 * (B - 113) - at, 100)
        heat = .14 + .62 * np.clip(1.7 * fbm(A / 46, B / 38, t / 15) - .42, 0, 1) + .34 * draft + .10 * (self.own - .5) + .05 * noise(A / 9, B / 9, t / 2.2)
        lump = self.lumps + .5 * np.sin(t / 21 + self.wob)  # the lid: dark lumps, and the light coming out between them
        d = np.sort(np.hypot(U[..., None] - lump[:, 0], V[..., None] - lump[:, 1]), -1)
        warm = .30 + .60 * np.clip(1.8 * fbm(U / 15, V / 9, t / 14 + 9) - .4, 0, 1) + .55 * gauss(U - 33.5 + (at - 201) / 5.4, 15)
        return ramp(heat, self.HEAT), (np.exp(-(d[..., 1] - d[..., 0]) / 1.05) + .10) * warm


class Ruby(Glow):
    """Red LEDs only, breathing. Five pools of light, the way a cockpit from the fifties was lit."""
    name, tag, accent, LOOP = "RIG FOR RED", "pure red, so your eyes stay used to the dark", rgb("#FF0000"), 75.0
    POOLS = np.array([52, 126, 201, 276, 350])

    def draw(self, t, c):
        out = np.zeros((N, 3))
        level = .16 + .10 * self.breath(t)
        for n, x in enumerate(self.POOLS):
            level = level + (.16 + .34 * self.breath(t, -n / 5)) * gauss(np.hypot(A - x, (B - 108) * .8), 48)
        out[:, 0] = level * (.94 + .06 * self.own)
        return out, .03 + .24 * gauss(U - ((t / self.LOOP) % 1 * (LW + 30) - 15), 5.5)      # white light would spoil it: one dim swell for the others


class Cherenkov(Glow):
    """The blue at the bottom of a reactor pool: electrons going through the water faster than light can. Somebody is moving the rods, slowly."""
    name, tag, accent, LOOP = "CHERENKOV", "the blue at the bottom of a reactor pool", rgb("#1478FF"), 120.0
    WATER = [(0, (0, 0, .09)), (.22, (0, .035, .42)), (.5, (0, .20, 1)), (.78, (.05, .58, 1)), (1, (.55, .92, 1))]

    def draw(self, t, c):
        power = .34 + .66 * ease(self.breath(t))
        r = np.hypot(A - 201, (B - 113) * 1.35)
        glow = power * (.86 * gauss(r, 112) + .30 * np.exp(-r / 170)) * (.90 + .10 * self.own) * (.90 + .20 * noise(A / 30, B / 26, t / 3.5)) + .10
        d = np.hypot((U - 33.5) / 17, (V - 7) / 7.5)        # straight down through the water onto the fuel
        fuel = ((U.astype(int) + (V.astype(int) // 2 % 2)) % 3 == 0) * (V.astype(int) % 2 == 0)
        ripple = noise(U / 5 + .6 * math.sin(t / 5), V / 4, t / 3.2)                    # the surface is never quite still
        lid = power * (.95 * fuel * gauss(d, 1.15) * (.55 + .8 * ripple) + (.16 + .52 * ripple) * gauss(d, 1.15)) + .03
        self.info = f"{100 * (power - .34) / .66:.0f}% power"
        return ramp(np.clip(glow, 0, 1), self.WATER), lid


class Moon(Glow):
    """The moon goes over the lid in four minutes and lays its path on the water."""
    name, tag, accent, LOOP, can_level = "MOONLIGHT", "tonight's real moon, and its path on the water", rgb("#BCD4FF"), 240.0, True
    SEAS = ((-.30, -.32, .30), (.22, -.38, .24), (.42, -.05, .20), (-.45, .10, .28), (.05, .10, .18), (-.15, .45, .16))
    PHASES = "new moon", "waxing crescent", "first quarter", "waxing gibbous", "full moon", "waning gibbous", "last quarter", "waning crescent"

    def __init__(self, seed=None):
        super().__init__(seed)
        self.stars = (self.rng.random((LH, LW)) < .035) * self.rng.uniform(.10, .30, (LH, LW))

    @staticmethod
    def age(clock):
        """0 new, .25 first quarter, .5 full, .75 last quarter: how far the moon is ahead of the sun as seen from here. Mean orbits plus their biggest wobbles (Meeus, Astronomical Algorithms, chapters 25 and 47)."""
        T, sin = (clock / 86400 + 2440587.5 - 2451545.0) / 36525, lambda a: math.sin(math.radians(a))
        D, M, m, F = 297.8501921 + 445267.1114034 * T - .0018819 * T * T, 357.5291092 + 35999.0502909 * T, 134.9633964 + 477198.8675055 * T + .0087414 * T * T, 93.272095 + 483202.0175233 * T
        moon = (6.288774 * sin(m) + 1.274027 * sin(2 * D - m) + .658314 * sin(2 * D) + .213618 * sin(2 * m) - .185116 * sin(M) - .114332 * sin(2 * F) + .058793 * sin(2 * D - 2 * m)
                + .057066 * sin(2 * D - M - m) + .053322 * sin(2 * D + m) + .045758 * sin(2 * D - M) - .040923 * sin(M - m) - .034720 * sin(D) - .030383 * sin(M + m))
        return (D + moon - 1.914602 * sin(M) - .019993 * sin(2 * M)) / 360 % 1

    def draw(self, t, c):
        k, age = (t / self.LOOP + .22) % 1, self.age(c.clock)
        u, v, r = -4 + 75 * k, 8.4 - 3.2 * math.sin(math.pi * k), 5.0
        (gu, gv), (cu, cv) = lid_grid(c.level), lid_spot_level(u, v) if c.level else (u, v)       # level, it is a round disc and stands upright
        x, y = (gu - cu) / r, (gv - cv) / r
        d, edge = np.hypot(x, y), math.cos(TAU * age) * np.sqrt(np.clip(1 - y * y, 0, 1))
        sunny = np.clip(((x - edge) if age < .5 else (-edge - x)) * r + .5, 0, 1)
        face = 1 - .42 * np.clip(sum(gauss(np.hypot(x - a, y - b), w) for a, b, w in self.SEAS), 0, 1)
        moon = disc(d * r, r) * face * (.10 + .90 * sunny)
        lit, up = .5 - .5 * math.cos(TAU * age), ease(k / .07) * ease((1 - k) / .07)      # it rises and sets, it does not jump back
        veil = .72 + .28 * noise(U / 14 - t / 11, V / 7, t / 30)                       # thin high cloud
        lid = moon * veil * up + (self.stars * (1 - disc(d * r, r + 2)) + .16 * lit * up * np.exp(-np.maximum(d - 1, 0) * 1.6) * (d > 1)) * veil
        path = gauss(A - (376 - 349 * (u / 67)), 24 + (B - 50) * .50)                  # you see the lid from its other side
        glint = np.clip(1.9 * noise(A / 13, B / 10 - t / 8, t / 3.2) - .42, 0, 1)
        out = paint(.30 + .16 * noise(A / 70, B / 26 - t / 9, t / 14), rgb("#0B2C8C")) + paint(path * (.16 + .74 * glint) * (.35 + .65 * lit) * up, rgb("#B4CCFF"))
        self.info = f"the moon as it is tonight: {self.PHASES[round(age * 8) % 8]}, {100 * lit:.0f}% lit"
        return out, lid


class Tubes(Glow):
    """Six big ones on a shelf: four transmitting triodes with bright tungsten in the middle, and a mercury rectifier at each end, burning blue."""
    name, tag, accent, LOOP = "TUBE GLOW", "four triodes, two mercury rectifiers, everything warm", rgb("#FF7A1E"), 80.0
    AT, MERCURY = np.array([47, 109, 171, 232, 293, 347]), (0, 5)

    def draw(self, t, c):
        warm, out, lid = 1 - .75 * math.exp(-t / 5), np.zeros((N, 3)), np.zeros((LH, LW))      # they start cold
        load = [np.clip(.5 + .34 * math.sin(TAU * t / 80 + n * 1.1) + .16 * math.sin(TAU * t / 37 + n * 2.3), 0, 1) for n in range(6)]
        for n, x in enumerate(self.AT):
            d, p = np.abs(A - x), load[n] * warm
            if n in self.MERCURY:
                out += paint(gauss(d, 27) * (.28 + .60 * p), rgb("#2418FF")) + paint(gauss(d, 13) * (.10 + .34 * p), rgb("#7898FF")) + paint(gauss(d, 13) * gauss(B - 170, 14) * warm * .75, rgb("#FF5A08"))
            else:
                wire = gauss(d, 14.5) * np.clip((B - 62) / 24, .12, 1)
                out += paint(wire * warm * (.78 + .14 * p), rgb("#FF6208")) + paint(gauss(d, 26) * p ** 2 * .22, rgb("#FF1000")) + paint(gauss(d - 29, 8) * (.10 + .50 * p), rgb("#4A1CFF"))
        for n in range(5):                                  # from the back: glass, plate, and the wire inside
            u, p = 33.5 + (n - 2) * 11.6, load[n]
            x, y = np.abs(U - u), V - 7.5
            box = np.maximum(x - 1.6, 0) ** 2 + np.maximum(np.abs(y) - 3.9, 0) ** 2
            glass = gauss(np.sqrt(box) - 2.7, .62) * .20
            wire = np.maximum(gauss(x - .55 * (y + 5) / 3 - .1, .62) * (np.abs(y) < 4.6), 0)
            lid = np.maximum(lid, np.maximum(glass, wire * warm * (.62 + .3 * p)) + (box < 5) * (.03 + .16 * p * warm))
        return out, lid


class Lava(Glow):
    """Wax in warm oil. Each blob has its own minute or two for the trip up and back."""
    name, tag, accent, LOOP, can_level = "LAVA LAMP", "wax in warm oil, taking its time", rgb("#FF3C78"), 90.0, True
    OIL, WAX = [(56, (.09, 0, .30)), (176, (.30, 0, .24))], [(56, (1, .03, .42)), (113, (1, .12, .14)), (176, (1, .46, .03))]

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.each = [(x, r.uniform(62, 112), r.uniform(0, TAU), r.uniform(17, 27), r.uniform(17, 29)) for x in np.linspace(38, 364, 7)]
        self.lids = [(r.uniform(66, 120), r.uniform(0, TAU), r.uniform(29, 53), r.uniform(0, TAU), r.uniform(2.9, 4.7)) for _ in range(6)]

    def draw(self, t, c):
        wax = sum(r * r / ((A - x - 13 * math.sin(t / s + p)) ** 2 + ((B - 116 - 70 * math.sin(TAU * t / every + p)) * .95) ** 2 + 90) for x, every, p, r, s in self.each)
        wax = ease((wax - .46) / .55)
        out = ramp(B, self.OIL) * (.80 + .35 * noise(A / 60, B / 50, t / 14))[:, None] * (1 - wax)[:, None] + ramp(B, self.WAX) * (wax * .92)[:, None]
        if c.level:                                         # straight up and straight down again, wherever the banner lets you see it
            spots = [(x + 5 * math.sin(TAU * t / a + p), 9 * math.sin(TAU * t / b + q), r) for x, (a, p, b, q, r) in zip((6, 17, 28, 39, 50, 61), self.lids)]
            pool = sum(r * r / ((LU - x) ** 2 + ((LV - 7 - .693 * (x - 33.5) - y) * 1.05) ** 2 + 2) for x, y, r in spots)
        else:
            pool = sum(r * r / ((U - 33.5 - 33 * math.sin(TAU * t / a + p)) ** 2 + ((V - 7 - 5 * math.sin(TAU * t / b + q)) * 1.1) ** 2 + 2) for a, p, b, q, r in self.lids)
        return out, .05 + .72 * ease((pool - .55) / .8) * np.clip(1.12 - V / 26, 0, 1)


class Dusk(Glow):
    """One short day: the sun goes down, the blue hour, the stars, and it comes up again. Four minutes."""
    name, tag, accent, LOOP, can_level = "LAST LIGHT", "sunset, blue hour, stars and sunrise in four minutes", rgb("#FF7A3C"), 240.0, True
    # when, then four heights from the top row down to the space bar. Rose in between, or blue and orange would mix to gray
    SKY = ((0, (.10, .13, .60), (.62, .12, .40), (1, .36, .07), (1, .60, .10)), (.11, (.13, .05, .52), (.62, .05, .34), (1, .16, .10), (1, .34, .02)),
           (.24, (.06, .03, .38), (.26, .03, .46), (.66, .04, .30), (.98, .14, .08)), (.38, (.02, .03, .27), (.04, .05, .42), (.10, .06, .50), (.34, .06, .42)),
           (.52, (.012, .012, .12), (.015, .02, .17), (.02, .03, .22), (.04, .05, .30)), (.72, (.012, .015, .13), (.015, .03, .20), (.02, .06, .27), (.03, .15, .38)),
           (.84, (.03, .04, .34), (.18, .05, .48), (.66, .08, .40), (1, .22, .20)), (.93, (.07, .09, .56), (.60, .08, .44), (1, .28, .12), (1, .50, .08)),
           (1, (.10, .13, .60), (.62, .12, .40), (1, .36, .07), (1, .60, .10)))
    TIMES, COLORS = [s[0] for s in SKY], np.array([s[1:] for s in SKY])

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.stars = np.where(IS_KEY & (r.random(N) < .20), r.uniform(.25, .7, N), 0)
        spark = (r.random((LH, LW)) < .05) * r.uniform(.2, .8, (LH, LW))
        self.lstars = {level: spark * (lid_grid(level)[1] < 11) for level in (False, True)}

    def draw(self, t, c):
        k = t / self.LOOP % 1
        sky = [np.array([np.interp(k, self.TIMES, self.COLORS[:, h, n]) for n in range(3)]) for h in range(4)]
        out = ramp(B, [(60, sky[0]), (94, sky[1]), (132, sky[2]), (169, sky[3])])
        streak = np.clip(2.2 * noise(A / 105 - t / 70, B / 17, t / 60) - .8, 0, 1)      # long thin clouds
        out = out * (.80 + .34 * streak)[:, None]
        night = ease((k - .40) / .10) * (1 - ease((k - .74) / .08))
        out = out + paint(self.stars * night * (.72 + .28 * np.sin(t * TAU / 9 + self.own * 40)), rgb("#D8E4FF"))
        q = ((k + .18) % 1) / .36                           # the sun is up from .82 to 1.18
        gu, gv = lid_grid(c.level)
        rises, sets, star_at = (48, 31, (36, 2.5)) if c.level else (52, 15, (41, 4))       # level, the horizon only shows in the middle of the banner
        u, v = rises + (sets - rises) * q, 20 - 16.5 * math.sin(math.pi * min(q, 1))
        up, sea = float(q < 1), gv > 11.5
        day = up * math.sin(math.pi * min(q, 1))
        sun = up * disc(np.hypot(gu - u, gv - v), 4.3) * ~sea
        path = up * sea * gauss(gu - u, 3.5 + (gv - 11) * 1.8) * (.25 + .6 * noise(gu / 2.2, gv * 1.3, t / 1.6)) * ease(day * 3)
        after = ease((k - .10) / .08) * (1 - ease((k - .22) / .22)) * gauss(gu - sets, 17) + ease((k - .66) / .14) * (1 - ease((k - .84) / .10)) * gauss(gu - rises, 17)
        star = gauss(np.hypot(gu - star_at[0], gv - star_at[1]), 1.0) * ease((k - .22) / .06) * (1 - ease((k - .50) / .10))      # the evening star is out before all the others
        lid = sun + star + after * np.exp(-np.abs(gv - 11.5) / np.where(sea, 1.8, 3.6)) * .55 + (.30 * day * np.exp(-np.hypot(gu - u, gv - v) / 11) + .05) * ~sea + path + self.lstars[bool(c.level)] * night * (.75 + .25 * np.sin(t * TAU / 11 + U * 7))
        self.info = "golden hour" if k < .07 else "sunset" if k < .18 else "dusk" if k < .32 else "blue hour" if k < .45 else "night" if k < .74 else "first light" if k < .88 else "sunrise"
        return out, lid


class Velvet(Glow):
    """Heavy purple cloth with the light moving over its folds."""
    name, tag, accent, LOOP = "VELVET", "heavy purple cloth, and the light moving over the folds", rgb("#9A3CFF"), 100.0
    CLOTH = [(0, (.07, 0, .17)), (.35, (.24, .01, .52)), (.65, (.55, .06, .95)), (.88, (.98, .22, .82)), (1, (1, .55, .92))]

    def draw(self, t, c):
        fold = lambda x, y, s: .5 + .5 * np.sin(x / 27 + 5.2 * fbm(x / 140, y / 96, t / 34 + s) + y / 130 - TAU * t / self.LOOP * 2)
        sheen = fold(A, B, 0) ** 2.2 * (.62 + .48 * noise(A / 110 + 3, B / 90, t / 21))
        return ramp(np.clip(sheen + .10, 0, 1), self.CLOTH), .03 + .74 * fold(U * 5.2, V * 7, 4) ** 3.2 * (.5 + .6 * noise(U / 18, V / 9, t / 19))


class Tide(Glow):
    """A bay full of glowing plankton. Nothing shines until the water moves: a swell every twelve seconds, and every sixth one is big."""
    name, tag, accent, LOOP, can_level = "GLOW TIDE", "glowing plankton: only moving water shines", rgb("#20FFD0"), 72.0, True
    WATER = [(0, (0, .012, .085)), (.25, (0, .09, .36)), (.55, (0, .52, .66)), (.8, (.05, .95, .72)), (1, (.55, 1, .85))]
    EVERY, SIZE = 12.0, (.60, .70, .64, .80, .72, 1.0)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.glow, self.lglow = np.zeros(N), np.zeros((LH, LW))

    def draw(self, t, c):
        fade = math.exp(-self.dt / 3.0)
        self.glow, self.lglow = self.glow * fade, self.lglow * fade
        for n in (int(t // self.EVERY), int(t // self.EVERY) - 1):
            a = t - n * self.EVERY
            if n < 0 or a > 15:
                continue
            big = self.SIZE[n % 6]
            run = 42 + 142 * ease(a / 9) - 26 * ease((a - 9) / 5)                      # up the sand, and back a little
            front = run + 26 * (noise(A / 62, n * 3.7, 0) - .5) * 2
            foam = big * gauss(B - front, 13) * (.30 + .70 * np.clip((B - 70) / 60, 0, 1)) * (.55 + .60 * noise(A / 8, B / 8, n)) * (1 - ease((a - 10) / 4))
            self.glow = np.maximum(self.glow, foam)
            if c.level:                                     # the water line is level, and it runs down the whole banner
                lrun = -19 + 48 * ease(a / 9.5) - 5 * ease((a - 9.5) / 4.5)
                lfoam = big * gauss(LV - lrun - 2.6 * (noise(LU / 9, n * 2.9, 0) - .5) * 2, 1.9) * (.45 + .75 * noise(U / 1.6, V / 1.6, n)) * (1 - ease((a - 10) / 4))
            else:
                lrun = -4 + 19 * ease(a / 9) - 3 * ease((a - 9) / 5)
                lfoam = big * gauss(V - lrun - 3.4 * (noise(U / 11, n * 2.9, 0) - .5) * 2, 1.25) * (.4 + .6 * np.clip(V / 8, 0, 1)) * (.45 + .75 * noise(U / 1.6, V / 1.6, n)) * (1 - ease((a - 10) / 4))
            self.lglow = np.maximum(self.lglow, lfoam)
        swell = .10 + .07 * noise(A / 60, B / 22 - t / 5, t / 9)
        return ramp(np.clip(swell + self.glow, 0, 1), self.WATER), self.lglow * .95 + .03


class Fireflies(Glow):
    """A meadow in June. Each one draws a slow rising stroke of light, waits about six seconds, and does it again somewhere near."""
    name, tag, accent, LOOP, can_level = "FIREFLIES", "a meadow in June", rgb("#C8FF28"), 66.0, True
    STROKE = 1.0

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.keys_ = [[r.uniform(34, 370), r.uniform(74, 170), -r.uniform(0, 6)] for _ in range(15)]
        self.top = [[r.uniform(4, 63), r.uniform(3, 12), -r.uniform(0, 6)] for _ in range(20)]

    def swarm(self, flies, t, area, hop, rise, px, py, wide, level=False):
        """Light of all of them on every lamp. Whoever is done picks a spot nearby and a time to shine again."""
        r, out = self.rng, 0.0
        for f in flies:
            a = t - f[2]
            if a > self.STROKE or a < -9:
                f[0], f[1] = np.clip(f[0] + r.normal(0, hop[0]), *area[0]), np.clip(f[1] + r.normal(0, hop[1]), *area[1])
                f[2] = t + r.uniform(4.4, 7.4)
            elif a > 0:
                k = a / self.STROKE
                x, y = lid_spot_level(f[0], f[1]) if level else (f[0], f[1])
                out = out + math.sin(math.pi * k) ** 1.3 * gauss(np.hypot(px - x, py - y + rise * ease(k)), wide)
        return out

    def draw(self, t, c):
        wind = noise(A / 95 - t / 12, B / 60, t / 18)
        grass = ramp(B, [(56, (.008, .035, .11)), (104, (.004, .10, .075)), (176, (.01, .24, .045))]) * (.70 + .62 * wind)[:, None]
        out = grass + paint(self.swarm(self.keys_, t, ((34, 370), (74, 172)), (30, 16), 14, A, B, 13) * IS_KEY, rgb("#C4FF10"))
        lid = .035 + .05 * noise(U / 12 - t / 10, V / 8, t / 15) + .95 * self.swarm(self.top, t, ((4, 63), (3, 12)), (6, 2), 3 if c.level else 2, *lid_grid(c.level), 1.25, c.level)
        return out, lid


NIGHT = (Wheel, Embers, Ruby, Cherenkov, Moon, Tubes, Lava, Dusk, Velvet, Tide, Fireflies)
