"""Before the crowd. One day in an empty arena, in the order it happens: from the first truck to the light they leave on for the ghosts.

The screen edge of the keyboard is the stage, your palms are the back wall, and the four corners of the light bar are the exit signs, which never go off.
What is real about it:
  Load-in        Chain hoists lift a truss at 16 feet a minute. A lamp on it makes a small bright pool at first, and a wide faint one from up there.
  House lights   Metal halide: up to five minutes to warm up, and the color wanders while the salts in the lamp boil off one after another, beginning with the blue of
                 mercury alone. Switched off hot, one will not light again for five to ten minutes. (Here a minute stands for five.)
  Channel check  What an ETC desk wants to hear is "Channel 1 @ Full Check Enter", and then Next, Next, Next. This rig has 117 channels: every colored lamp in the laptop.
  Focus          One lamp at a time: find the mark, spot it down, lock it, drop in the gel, next. Cool from one side and warm from the other, the way Stanley McCandless
                 taught it in 1932.
  Power alley    Two stacks of subs, left and right, only agree down the middle. Worked out here for stacks nine meters apart: five fingers at 100 Hz, and one big one when
                 all of them move to the center.
  Soundcheck     Ninety meters to the back wall at 343 meters a second: 0.26 s there, 0.52 s there and back. Light does not have to wait, so the lamps are always first.
                 The order is the usual one: kick, snare, toms, bass, voice, everybody.
  Ghost light    A bare bulb in a wire cage near the middle of the stage, left on when nobody is in the building.
Sources: McMaster-Carr, CM Lodestar hoists (a one-ton one lifts at 8 or 16 feet a minute), Wikipedia "Metal-halide lamp" and "Ghost light (theatre)", ETC support "Channel Check in
iRFR/aRFR Console App" (the command, and Next),
University of Rochester lighting lab handout (hot spot, lock it), Joe Brusi, "The Power Alley" (fulcrum-acoustic.com), Sweetwater "How to Soundcheck Drums".

SOUNDCHECK and POWER ALLEY follow the real kicks when music plays, like the rigs in scenes_stage.py. The others are slow, and a key press warms the board (gentle).
"""
from functools import lru_cache
import math
import numpy as np
from lights.geometry import IS_BAR, IS_FRONT, IS_KEY, IS_LOGO, IS_REAR, LH, LW, N, U, V, X, Y
from lights.pixels import art, big, disc, ease, span, stamp, to_line
from lights.brush import fbm, gauss, noise, paint, ramp, rgb, TAU
from lights.shows.base import Scene
from lights.shows.aircraft import PUNCH, cover, over
from lights.shows.night import Glow
from lights.shows.stage import ACROSS, ROW, TUNGSTEN, Filament, Rig, _eights, full, rays

DEEP = np.clip((Y - 56) / 120, 0, 1)                        # 0 at the stage, 1 at the back wall
EXIT = rgb("#FF0A04")
WARM = np.array([1, .62, .24])


def exits(out, level=.30):
    """The exit signs. By law they stay on, so they are what is left when everything else is dark."""
    out = np.array(out, float)
    out[IS_BAR] = EXIT * level
    return out


def mirror(x):
    """A place on the keys as a column of the lid: the people behind it see the room the other way around."""
    return 67 - (np.asarray(x) - 27) / 349 * 67


class LoadIn(Glow):
    """The dock door goes up, forklifts, headlamps, and then the truss leaves the floor."""
    name, tag, accent, LOOP = "LOAD-IN", "6 a.m.: the dock door goes up, forklifts, headlamps, and the truss leaves the floor", rgb("#FFB060"), 84.0
    LAMPS = np.linspace(92, 352, 8)
    LIFT = art("...######.........", "...#....#...#.....", "...#....#...#.....", "...#.##.#...#.####", "...#.##.#...#.####", "...#.##.##..#.####",
               ".##########.#.####", "###########.#.####", "##################", "############......", "..##.....##.......")

    def lift(self, t, first, x1, y1):
        """One forklift: in with a case, set it down, back out. Where it is, and whether it still carries something."""
        q = (t - first) % 24
        go = ease(q / 7) * (1 - ease((q - 10) / 7))
        return 6 + (x1 - 6) * go, 116 + (y1 - 116) * ease(go * 1.5 - .3), q < 8.5, q < 17.5

    def draw(self, t, c):
        t %= self.LOOP
        door = ease((t - 2) / 9) * (1 - ease((t - 73) / 7))
        far = np.maximum(X - 16, 0)
        half = (24 + far * .16) * door + .1
        sky = door * np.clip((half - np.abs(Y - 114)) / 14 + .5, 0, 1) / (1 + (far / 150) ** 2) * (.86 + .14 * noise(X / 20, Y / 20, 3))
        d, k = to_line(X, Y, 10, 92, 330, 176)              # the sun is that low at six
        sun = door ** 2 * gauss(d, 13) * (1 - .55 * k) * (X > 20)
        out = paint(.020 + .016 * noise(X / 40, Y / 40, t / 9), rgb("#4060FF")) + paint(.62 * sky, rgb("#9CC4FF"))
        out = cover(out, .85 * sun, rgb("#FFB468"))
        busy = ease((t - 10) / 3) * (1 - ease((t - 68) / 4))
        for first, x1, y1 in ((10, 214, 92), (22, 292, 140)):
            x, y, _, here = self.lift(t, first, x1, y1)
            if here and t > first and busy > 0:
                r, a = np.hypot(X - x, Y - y), np.arctan2(Y - y, X - x)
                beam = np.exp((np.cos(a - TAU * 1.25 * t) - 1) * 3.2) * np.exp(-r / 74)       # 75 turns a minute
                out = cover(out * (1 - .7 * gauss(r, 15))[:, None], busy * np.clip(1.15 * beam + .8 * gauss(r, 10), 0, 1) * IS_KEY, rgb("#FF7A00"))
        for n in range(4):                                  # the crew, each with a headlamp
            x, y = 210 + 128 * math.sin(t / (6.1 + n) + n * 1.9), 118 + 44 * math.sin(t / (4.3 + .7 * n) + n * 2.6)
            out = over(np.clip(out, 0, 1), paint(busy * .85 * gauss(np.hypot(X - x, Y - y), 10) * IS_KEY, rgb("#E6EEFF")))
        up = .5 * span(t, 38, 49) + .5 * span(t, 53, 64)    # hold it halfway and level it
        on = ease((t - 33) / 2) * (1 - ease((t - 77) / 5))
        wide = 9 + 62 * up
        pool = (gauss(np.hypot(X[:, None] - self.LAMPS, (Y[:, None] - 126) * 1.1), wide) * (9 / wide) ** .72).sum(1)
        out = over(np.clip(out, 0, 1), paint(np.clip(on * 1.05 * pool, 0, 1) * IS_KEY, WARM))
        self.info = "the dock door goes up" if t < 12 else "first truck" if t < 33 else "truss lamps on" if t < 38 else "hold! Level it" if 49 < t < 53 else \
            "going up, 16 feet a minute" if t < 64 else "at trim" if t < 73 else "door down"

        sill = 14.6 - 15.2 * ease((t - 2) / 9)              # the lid: first you look out through the door
        a = V >= sill
        first = np.where(a, .30 + .22 * V / 14, .05 * (V % 2 == 0)) + .7 * gauss(V - sill, .7) * (sill > 0)
        for start, way in ((10, 1), (22, -1)):
            q = (t - start) / 11
            if 0 < q < 1:
                lift = self.LIFT if way > 0 else self.LIFT[:, ::-1]
                u = (-19 + 88 * q) if way > 0 else 69 - 88 * q
                body = stamp(np.zeros((LH, LW)), lift, u, 3.4)
                first = first * (1 - .94 * body)
                lamp = u + (5.5 if way > 0 else 11.5)
                first = np.maximum(first, gauss(np.hypot(U - lamp, (V - 2) * 1.2), 1.9) * max(math.cos(TAU * 1.25 * t), 0) ** 2)
        v = 12.6 - 11 * up                                  # and then you watch the truss go
        second = .42 * (np.abs(V - v) < .8) * (np.abs(U - 33.5) < 30 - .4 * v) * (.55 + .45 * ((U + np.rint(v)) % 2 < 1))
        for u in (12, 33.5, 55):
            second = np.maximum(second, .34 * (np.abs(U - u) < .6) * (V < v) * ((V + v) % 2 < 1.1))
        lamps = np.linspace(8, 59, 8)
        cone = np.exp(-((U[..., None] - lamps) / (.9 + .34 * np.maximum(V - v, 0))[..., None]) ** 2).max(-1) * (V > v) * np.exp(-np.maximum(V - v, 0) / 7)
        spot = gauss(np.hypot(U[..., None] - lamps, (V[..., None] - v - .9) * 1.1), 1.1).max(-1)
        second = np.maximum(second, on * np.maximum(spot, .55 * cone))
        mix = ease((t - 33) / 2.5) * (1 - ease((t - 80) / 3))
        return exits(out), first * (1 - mix) * (t < 60) + second * mix


class HouseLights(Glow):
    """Six banks of metal halide lamps. They strike blue, wander through green and pink, and after a minute the room is white. Then somebody throws the breakers."""
    name, tag, accent, LOOP = "HOUSE LIGHTS", "8 a.m.: old arena lamps warm up in every color but white. Then clunk, clunk, clunk", rgb("#A0D8FF"), 79.0
    BANK, COL = np.clip(ROW, 1, 6) - 1, (ACROSS * 7).astype(int)
    SALTS = [(0, (.03, .03, .20)), (.10, (.05, .10, .42)), (.30, (.07, .38, .50)), (.50, (.34, .66, .40)), (.68, (.90, .50, .46)), (.86, (1, .76, .56)), (1, (1, .92, .82))]
    OFF, STEP = 64.0, .95

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.strike = 2.5 + 1.25 * np.arange(6)[:, None] + r.uniform(0, 1.3, (6, 7))
        self.slow, self.tint = r.uniform(33, 46, (6, 7)), r.uniform(.90, 1.0, (6, 7))
        self.old = int(r.integers(1, 5)), int(r.integers(1, 6))
        # the lid: the same six banks up on the ceiling, far to near: how low, how far to the sides, and the size of a lamp
        self.at = [(v, 33.5 - w * np.linspace(-1, 1, 7), a, b) for v, w, a, b in ((13.2, 13, .5, .4), (11.5, 16.5, .8, .4), (9.5, 20, 1.1, .5), (7.0, 24, 1.5, .8), (4.0, 27.5, 1.9, 1.0), (.8, 30.5, 2.4, 1.3))]

    def lamps(self, t):
        """How warm each lamp is (0 cold, 1 white) and how much of it is on."""
        w = np.clip((t - self.strike) / self.slow, 0, 1)
        on = (t > self.strike) * 1.0
        k = self.old                                        # one of them is at the end of its life: too hot, it goes out, and has to start over
        quits = self.strike[k] + .74 * self.slow[k]
        if t > quits:
            w[k], on[k] = np.clip((t - quits - 8) / self.slow[k], 0, 1), float(t > quits + 8)
        fresh = (t - self.strike < .9) | (np.arange(42).reshape(6, 7) == k[0] * 7 + k[1]) & (0 < t - quits - 8) & (t - quits - 8 < .9)
        on = np.where(fresh, on * (.35 + .65 * (noise(np.arange(42.).reshape(6, 7) * 3.7, 0, t * 9) > .5)), on)
        off = t - self.OFF - self.STEP * np.arange(6)[:, None]
        return w, np.where(off > 0, .13 * np.exp(-np.maximum(off, 0) / .7), on), quits

    def draw(self, t, c):
        t %= self.LOOP
        w, on, quits = self.lamps(t)
        light = ramp(w, self.SALTS) * (on * self.tint)[..., None]
        out = light[self.BANK, self.COL] * (.66 + .34 * gauss((ACROSS * 7) % 1 - .5, .42))[:, None]
        spill = light.mean((0, 1))
        out = out + spill * .10 * (1 - out)
        lid = np.zeros((LH, LW))
        lum = (light @ (.30, .50, .20)) ** .8
        for (v, us, a, b), row in zip(self.at, lum):
            for u, l in zip(us, row):
                if l > .004:
                    lid = np.maximum(lid, l * disc(np.maximum(np.abs(U - u) / a, np.abs(V - v) / b), 1, .7))
        lid = lid + .05 * lum.mean()
        n = int((t - self.OFF) // self.STEP) + 1
        self.info = "somebody finds the breakers" if t < 2.5 else "mercury first: blue" if t < 14 else "clunk" if 0 < n <= 6 else "only the exit signs" if n > 6 else \
            "one old lamp went out again, and it is too hot to light" if quits < t < quits + 8 else "the salts boil off, one color after another" if t < 46 else "flat, white, and ugly: work light"
        return exits(np.clip(out, 0, 1), .30), lid


class Channels(Scene):
    """Channel check: one lamp after another, all 117. Two of them never answer. Press a key and that channel goes to full."""
    name, tag, accent = "CHANNEL CHECK", "10 a.m.: every lamp in this laptop, one at a time. Press a key to call it", rgb("#FFC070")
    keys = solo = gentle = True
    LOOP = 88.0
    ORDER = np.concatenate([np.flatnonzero(IS_KEY)[np.lexsort((X[IS_KEY], ROW[IS_KEY]))], np.flatnonzero(IS_BAR)[np.lexsort((X[IS_BAR], Y[IS_BAR]))], np.flatnonzero(IS_LOGO)])
    NUMBER = np.argsort(ORDER) + 1
    NEAR = gauss(np.hypot(X[:, None] - X, (Y[:, None] - Y) * 1.1), 21) * (IS_KEY[:, None] & IS_KEY) * (1 - np.eye(N))

    def __init__(self, seed=None):
        super().__init__(seed)
        self.lamps, self.touch, self.shown, self.lit = Filament(N, .075, .30), np.zeros(N), 0, 0.0
        self.plan()

    def plan(self):
        r = self.rng
        self.t, self.dead = 0.0, np.sort(r.choice(np.arange(18, 98), 2, replace=False))
        gap = np.clip(r.normal(.55, .045, N), .45, .68)     # somebody's thumb on Next
        gap[self.dead] += 2.4
        self.at = 1.6 + np.concatenate([[0], np.cumsum(gap)])
        self.all = self.at[-1] + 1.3

    def step(self, c):
        self.t += c.dt
        if self.t > self.all + 14.5:
            self.plan()
        t, drive = self.t, np.zeros(N)
        k = int(np.searchsorted(self.at, t, "right")) - 1
        up = ease((t - self.all) / 3.4) * (1 - ease((t - self.all - 8.2) / 4.6))
        if 0 <= k < N:
            a, i, number = t - self.at[k], self.ORDER[k], k + 1
            if k in self.dead:                              # nothing. Try it again: a flicker, and nothing
                drive[i] = .75 * (1.02 < a < 1.10 or 1.55 < a < 1.61)
                self.info = f"Channel {number} @ Full... nothing" if a < 1.9 else f"channel {number} is dead: somebody get a ladder"
            else:
                drive[i] = 1.0
                self.info = f"Channel {number} @ Full Check"
        else:
            number = 0
            drive[:] = up
            drive[self.ORDER[self.dead]] = up * (t > self.all + 5.2)      # somebody got a ladder
            self.info = "Channel 1 Thru 117 @ Full" if up > 0 else "one at a time, please"
        self.touch = np.maximum(self.touch - c.real, 0)
        for i in c.hits:
            self.touch[i], self.shown, self.lit = .30, int(self.NUMBER[i]), 1.1
        self.lit = max(self.lit - c.real, 0.0)
        drive = np.maximum(drive, self.touch > 0)
        held = [i for i in c.held if i < N]
        drive[held] = 1.0
        if self.lit > 0 and self.shown:
            number, self.info = self.shown, f"Channel {self.shown} @ Full"
        heat = self.lamps.step(drive, c.dt)
        glow = np.minimum(self.NEAR @ (heat ** 1.5), 1)
        out = over(ramp(heat, TUNGSTEN), paint(.20 * glow, rgb("#FF6A14"))) + paint(.012 * IS_KEY, rgb("#3050FF"))
        self.punch = 1 + .6 * np.clip((heat - .8) / .2, 0, 1)[:, None] * IS_KEY[:, None] * (up == 0)
        lid = _eights()[1] * heat[self.ORDER].mean() ** 1.4
        if number:
            lamp = heat[self.ORDER[number - 1]]
            lid = np.maximum(lid, big(str(number), "highway", 12, .42 + .58 * lamp if number - 1 not in self.dead or k != number - 1 else .22 + .2 * (t * 2 % 1 < .5) + .5 * lamp))
        return out, lid


class Focus(Rig):
    """Eight lamps, one at a time, moved by hand: swing it over, spot it down, lock it, drop in the gel, next. Then all eight together."""
    name, tag, accent, LOOP, hears, gentle = "FOCUS CALL", "1 p.m.: one lamp at a time, by hand, onto one person's shoulders. Lock it. Next", rgb("#FFE0A8"), 72.0, False, True
    HOMES = np.array([52., 95., 137., 180., 350., 307., 265., 222.])      # in the order they get to them
    MARKS = np.array([140., 215., 285., 340., 262., 187., 117., 62.])
    GELS = [("steel blue", "#1E78FF"), ("Congo blue", "#2600FF"), ("steel blue", "#1E78FF"), ("Congo blue", "#2600FF"), ("deep amber", "#FF4A00"), ("straw", "#FFA420"),
            ("deep amber", "#FF4A00"), ("straw", "#FFA420")]
    EACH, FLOOR = 7.2, 146.0
    HAND = [(0, .52), (.55, .52), (1.05, -.20), (1.6, -.20), (1.95, .09), (2.5, .09), (2.75, -.035), (3.2, -.035), (3.45, 0)]
    MAN = art(".##.", ".##.", "####", "####", ".##.", ".##.", ".##.")
    WAVE = art("...#", ".###", ".##.", "###.", "###.", ".##.", ".##.", ".##.")

    def __init__(self, seed=None):
        super().__init__(seed)
        self.lamps, self.t, self.side = Filament(8, .10, .30), 0.0, self.rng.choice((-1, 1), 8)
        self.true = np.arctan2(self.MARKS - self.HOMES, self.FLOOR - 38)
        self.tone = np.array([rgb(h) for _, h in self.GELS])

    def step(self, c):
        self.t = (self.t + c.dt) % self.LOOP
        t, (air, lair) = self.t, self.air(c.t)
        n, a = int(t // self.EACH), t % self.EACH
        end = t - 8 * self.EACH                             # after the eighth: all of them
        drive, ang, wide, gel = np.zeros(8), self.true.copy(), np.full(8, 8.5), np.ones(8)
        if end < 0:
            p, q = zip(*self.HAND)
            j = int(np.searchsorted(p, a, "right")) - 1     # pull, stop, look, pull back a little
            off = q[j] if j + 1 >= len(p) else q[j] + (q[j + 1] - q[j]) * float(ease((a - p[j]) / (p[j + 1] - p[j])))
            shake = .016 * (noise(c.t * 3.1, 0, 5) - .5) * 2 * (a < 4.3)
            drive[n], ang[n] = float(.25 < a < 6.1), self.true[n] + self.side[n] * off + shake
            wide[n], gel[n] = 30 - 21.5 * ease((a - 3.4) / 1.0), ease((a - 4.95) / .22)
            say = "swing it over" if a < 1.6 else "a hair back" if a < 3.4 else "spot it down" if a < 4.4 else "lock it" if a < 4.95 else f"{self.GELS[n][0]}, please" if a < 6.1 else "next"
            self.info = f"lamp {n + 1}: {say}"
        else:
            drive[:4], drive[4:] = 1.4 < end < 4.4 or 7.6 < end < 11.4, 4.4 < end < 11.4
            self.info = "let me see the cool side" if end < 4.4 else "now the warm side" if end < 7.6 else "and all of them" if end < 11.4 else "save it"
        heat = self.lamps.step(drive, c.dt)
        level = heat ** 1.5 * (.46 + .54 * (30 - wide) / 21.5)
        white = ramp(heat, TUNGSTEN)
        white = white / np.maximum(white.max(1, keepdims=True), .3)
        color = white * (1 - gel[:, None]) + self.tone * gel[:, None]
        beam = rays(X, Y, self.HOMES, 38, ang, wide, .03) * level
        down = np.clip(1 - (Y - self.FLOOR - 4) / 26, 0, 1)
        mark = gauss(np.hypot(X[:, None] - self.HOMES - np.tan(ang) * (self.FLOOR - 38), (Y[:, None] - self.FLOOR) * 1.15), 6 + wide) * level
        lens = gauss(np.hypot(X[:, None] - self.HOMES, (Y[:, None] - 60) * .9), 11) * level
        glow = np.maximum(np.maximum(beam * (.86 * air * down)[:, None], 1.05 * mark), lens)
        out = paint(.020 + .022 * self.haze, rgb("#2038FF")) + full(np.clip(glow, 0, 1) @ color)
        x = np.interp(a, (6.1, 7.2), (self.HOMES[min(n, 7)], self.HOMES[min(n + 1, 7)])) if end < 0 else self.HOMES[7] + 60 * span(end, 0, 3)
        out = over(np.clip(out, 0, 1), paint(.55 * gauss(np.hypot(X - x - 9, (Y - 60) * .8), 9) * IS_KEY * (end < 3), rgb("#DCE6FF")))      # the one on the truss wears a headlamp
        self.punch = 1 + .5 * np.clip(glow.max(1), 0, 1)[:, None] * IS_KEY[:, None]

        lu, la = mirror(self.HOMES), -np.arctan(np.tan(ang) * 67 / 349 * (self.FLOOR - 38) / 10.5)      # it hits the shoulders, and the floor behind
        up = rays(U, V, lu, 0, la, .7 + (wide - 8.5) / 9, .05) * level
        lid = np.maximum(.16 * (V < .5), .46 * (up * lair[..., None]).max(-1)) + .10 * (V == 14)
        at = np.interp(a, (5.4, 7.1), (self.MARKS[min(n, 7)], self.MARKS[min(n + 1, 7)])) if end < 0 else self.MARKS[7] - 60 * span(end, .5, 3)
        man = self.WAVE if end < 0 and 4.4 < a < 5.4 else self.MAN
        u, walks = float(mirror(at)) - 1.5, end < 0 and a > 5.4 or .5 < end < 3
        body = stamp(np.zeros((LH, LW)), man, u, 15 - len(man) - (walks and t * 6 % 1 < .5))
        lit = float(np.clip(up[10, int(np.clip(round(u + 1), 0, 67))].max() * 1.6, 0, 1)) if end < 3 else 0
        lid = lid * (1 - body) + body * (.24 + .76 * lit) * (1 - span(end, 2, 3))
        return exits(out, .26), np.clip(lid, 0, 1)


class PowerAlley(Rig):
    """What two stacks of subs do to a room, tone by tone. Then they all move to the middle."""
    name, tag, accent, BPM, LOOP = "POWER ALLEY", "3 p.m.: tones through the subs. This is where the bass goes, and where it does not", rgb("#FF4020"), 96, 70.0
    TONES, EACH, WIDE, METER = (100, 80, 63, 50, 40, 31.5, 63, 63, 63, 100), 7.0, 9.0, 6.0        # hertz, seconds, meters between the stacks, mm on the keys for a meter
    LOUD = [(0, (.004, 0, .035)), (.28, (.07, 0, .30)), (.50, (.50, 0, .20)), (.74, (1, .09, .0)), (1, (1, .56, .08))]
    SX, SY = X[:, None] + np.repeat([-6., 0, 6], 3), Y[:, None] + np.tile([-6., 0, 6], 3)         # nine points on every key, so a thin finger is not missed

    def __init__(self, seed=None):
        super().__init__(seed)
        self.t, self.hz = 0.0, 100.0

    def fingers(self, wide):
        """How many directions the two stacks agree on."""
        return 2 * int(wide * self.hz / 343) + 1

    @staticmethod
    def agree(px, py, half, wave):
        """0 where the two cancel, 1 where they add up."""
        return np.cos(np.pi * (np.hypot(px + half, py) - np.hypot(px - half, py)) / wave) ** 2

    def step(self, c):
        self.t = (self.t + c.dt) % self.LOOP
        b, _ = self.beat, self.beat.step(c)
        t, n, a = self.t, int(self.t // self.EACH) % 10, self.t % self.EACH
        self.hz = self.TONES[n - 1] * (self.TONES[n] / self.TONES[n - 1]) ** float(ease(a / 1.5))
        wide = self.WIDE * (1 - float(ease((t - 50) / 5.5)) + float(ease((t - 65) / 4)))
        wave, m = 343 / self.hz, self.METER
        push = .72 + .42 * b.env(.24) if b.heard else 1.0
        loud = self.agree((self.SX - 201) / m, (self.SY - 22) / m, wide / 2, wave).mean(1) ** .9
        r = np.hypot(X - 201, Y - 22)
        roll = .5 + .5 * np.cos(TAU * (r / max(wave * m, 95) - c.t * self.hz / 60))        # 60 times slower than life
        out = ramp(np.clip(loud * (.84 + .16 * roll) * push, 0, 1), self.LOUD) * (1 - .15 * DEEP)[:, None]
        stack = gauss(np.hypot(np.abs(X - 201) - wide * m / 2, (Y - 58) * .8), 13) * IS_KEY
        out = np.maximum(out, paint(stack * (.55 + .45 * roll) * push, rgb("#FFC890")))
        lp = self.agree((U - 33.5) / 1.5, (V + 1.5) / 1.5, wide / 2, wave)
        lr = np.hypot(U - 33.5, V + 1.5)
        lid = lp ** 1.5 * np.exp(-lr / 26) * (.62 + .38 * np.cos(TAU * (lr / max(wave * 1.5, 6) - c.t * self.hz / 60))) * 1.25 * push
        say = 1 - float(ease((a - 1.7) / .4)) if n not in (7, 8) else 0.0
        if say > 0:
            text = f"{self.TONES[n]:g}".replace("31.5", "31") + "HZ"
            lid = lid * (1 - .97 * say) + big(text, "highway", 11, say)
        f = self.fingers(wide)
        self.info = f"{self.hz:.0f} Hz, " + (f"stacks {wide:.0f} m apart: {f} finger{'s' if f > 1 else ''} of bass" if wide > 1 else "every sub in the middle: the same bass for everybody")
        return edge_glow(out, .30 + .50 * roll.mean() * push, rgb("#FF2408")), np.clip(lid, 0, 1)


def edge_glow(out, level, color):
    out = np.array(out, float)
    out[IS_BAR] = np.clip(level, 0, 1) * color
    return out


@lru_cache(None)
def _script():
    """One soundcheck. Hits are (when, what, how hard); words for the lid are (from, to, what)."""
    t, hits, words = .7, [], []

    def ask(text, wait=1.95):
        nonlocal t
        words.append((t, t + wait - .4, text))
        t += wait
    ask("KICK")
    for n in range(8):
        hits.append((t, "kick", 1.0 if n % 4 == 0 else .88))
        t += 1.06
    ask("SNARE")
    for n in range(6):
        hits.append((t, "snare", 1.0 if n % 2 == 0 else .85))
        t += .92
    ask("TOMS")
    for n in range(3):
        for drum in ("high", "mid", "floor"):
            hits.append((t, drum, 1.0))
            t += .42
        t += .95
    ask("BASS")
    for n in range(4):
        for k in range(4):                                  # one long note: wave after wave
            hits.append((t + .36 * k, "bass", 1.0 - .14 * k))
        t += 2.05
    t += .5
    for n in range(2):
        for word in ("CHECK", "ONE", "TWO"):
            hits.append((t, "voice", 1.0))
            words.append((t, t + .56, word))
            t += .74
        t += .7
    ask("ALL", 2.2)
    beat = 60 / 84 / 2
    for bar in range(4):
        for n, drum in ((0, "kick"), (2, "snare"), (4, "kick"), (5, "kick"), (6, "snare")) if bar < 3 else ((0, "kick"), (2, "snare"), (4, "high"), (5, "mid"), (6, "floor"), (7, "floor")):
            hits.append((t + n * beat, drum, 1.0))
        t += 8 * beat
    hits.append((t, "all", 1.25))
    return tuple(hits), tuple(words), t


class Soundcheck(Rig):
    """One drum at a time in an empty arena. The lamps hit at once; the sound rolls down the room, hits the back wall by your palms, and comes back."""
    name, tag, accent, BPM = "SOUNDCHECK", "4 p.m.: one drum at a time in an empty arena. Watch the sound hit the back wall and come back", rgb("#FF5A18"), 84
    ROOM = 90 / 343                                         # seconds from the stage to the back wall
    FIX = (ACROSS * 8).astype(int)
    #        lamps            where  color      width  hard  how much of the room rings
    DRUMS = dict(kick=(range(8), 201, "#FF2600", .17, 1.2, 1.0), snare=((2, 3, 4, 5), 201, "#CFE0FF", .085, 1.35, .45), high=((0, 1, 2), 92, "#FFA020", .11, .95, .6),
                 mid=((3, 4), 201, "#FF6A08", .13, .95, .7), floor=((5, 6, 7), 312, "#FF1E00", .17, 1.15, .9), bass=((), 201, "#7C08FF", .24, 1.35, 1.1),
                 voice=((), 201, "#FFD8A0", .06, .55, .35), all=(range(8), 201, "#FF3400", .22, 1.2, 1.5))
    HITS, WORDS, END = _script()
    LOOP = END + 6.5

    def __init__(self, seed=None):
        super().__init__(seed)
        self.lamps, self.t, self.next, self.live = Filament(8, .045, .27), 0.0, 0, []
        self.near = {x: np.hypot((X - x) * .16, (Y - 50) * 1.0) / 124 for x in (92, 201, 312)}      # how far down the room, 0..1 and a bit

    def hit(self, drum, power=1.0):
        self.live = self.live[-9:] + [[0.0, drum, power]]

    @classmethod
    def front(cls, there, back, s, wide):
        """The wave after s trips across the room: sharp in front, a trail behind it. Every second trip runs the other way."""
        k = int(s)
        d = (there if k % 2 == 0 else back) - (s - k) * 1.06
        return np.where(d > 0, gauss(d, wide * .55), np.exp(np.minimum(d, 0) / (wide * 1.7)))

    def step(self, c):
        b, beat = self.beat, self.beat.step(c)
        for h in self.live:
            h[0] += c.dt
        self.live = [h for h in self.live if h[0] < 3.4]
        if b.heard:                                         # a real band: every kick goes down the room
            self.t, self.next = 0.0, 0
            if beat:
                self.hit("kick", .55 + .45 * b.power)
        else:
            self.t += c.dt
            if self.t > self.LOOP:
                self.t, self.next = self.t - self.LOOP, 0
            while self.next < len(self.HITS) and self.HITS[self.next][0] <= self.t:
                self.hit(*self.HITS[self.next][1:])
                self.next += 1
        drive, wave, sound, ring, wall, stage, voice = np.zeros(8), np.zeros((N, 3)), np.zeros((LH, LW)), 0.0, 0.0, np.zeros(3), 0.0
        up = (67 - U) / 67 + .10 * ((V - 7) / 7) ** 2       # on the lid it climbs from the low end to the cheap seats
        for age, drum, power in self.live:
            lamps, x, color, wide, hard, rings = self.DRUMS[drum]
            if age < .12:
                drive[list(lamps)] = np.maximum(drive[list(lamps)], min(power, 1))
            s, amp, tone = age / self.ROOM, power * hard * math.exp(-2.3 * age), rgb(color)      # 60 decibels in three seconds
            wave += paint(self.front(self.near[x], 1.05 - self.near[201], s, wide) * amp, tone) * IS_KEY[:, None]
            sound = np.maximum(sound, self.front(up, 1.10 - up, s, wide * .8) * amp)
            ring += rings * power * math.exp(-age / .85) * min(age / .10, 1)
            for trip in (1, 3):                             # it is at the back wall after one trip, and after three
                if s > trip - .1:
                    wall += power * hard * math.exp(-2.3 * trip * self.ROOM - max(age - trip * self.ROOM, 0) / .13)
            stage = np.maximum(stage, tone * power * math.exp(-age / .16))
            voice = max(voice, power * math.exp(-max(age - .30, 0) / .10) if drum == "voice" else 0.0)
        heat = self.lamps.step(np.maximum(drive, .20), c.dt)
        h = heat[self.FIX]
        light = ramp(np.clip(h * (.94 + .06 * self.own), 0, 1), TUNGSTEN) * (.13 + .87 * np.exp(-(DEEP / .46) ** 1.6))[:, None]
        spot = voice * np.clip(1.35 * gauss(np.hypot(X - 201, (Y - 74) * 1.25), 21), 0, 1)
        room = paint(.016 + .020 * self.own + .105 * min(ring, 1.6), rgb("#FF1C02"))
        out = np.maximum(full(room + wave * 1.1), light)
        out = over(np.clip(out, 0, 1), paint(spot * IS_KEY, rgb("#FFE4B8")))
        out[IS_REAR] = np.maximum(ramp(np.array([heat.max()]), TUNGSTEN)[0] * .9, stage)
        out[IS_FRONT] = np.clip(EXIT * .22 + rgb("#FF4A10") * min(wall, 1.1), 0, 1)
        out[IS_LOGO] = np.clip(EXIT * .1 + rgb("#FF4A10") * min(wall, 1), 0, 1)
        self.punch = 1 + PUNCH * (np.clip((h - .72) / .28, 0, 1) * np.exp(-(DEEP / .42) ** 1.6))[:, None] * IS_KEY[:, None]

        lamp = _eights()[1]
        lid = np.maximum((.22 + .78 * lamp) * sound * 1.1, lamp * np.clip(heat.max() ** 1.9 * np.exp(-np.maximum(up - .05, 0) / .30), 0, 1)) + lamp * .10 * min(ring, 1.5)
        word = "" if b.heard else next((w for a, z, w in self.WORDS if a <= self.t < z), "")
        if word:
            lid = np.maximum(lid * .5, big(word, "highway", 11))
        t = self.t
        self.info = "your music in an empty arena: every kick goes to the back wall and comes home" if b.heard else f"{word.lower()}, please" if word and word not in ("CHECK", "ONE", "TWO") else \
            "check, one, two" if voice > .05 or word else "and stop. Listen to the room" if t > self.END + .3 else "0.26 seconds to the back wall, 0.52 there and back"
        return np.clip(out, 0, 1), np.clip(lid, 0, 1)


class HalfHour(Glow):
    """The preset. Haze is in the air, nothing moves, and the doors are still closed."""
    name, tag, accent, LOOP = "HALF HOUR", "6:30 p.m.: haze in the air, five beams standing still, doors still closed", rgb("#8060FF"), 150.0
    LOOKS = [("Congo blue and straw", "#1C00E0", "#FFB040"), ("lavender and bastard amber", "#5010C0", "#FF7A30"), ("steel blue and nothing at all", "#0038B0", "#E4ECFF"),
             ("primary red and surprise pink", "#A00008", "#FF3CA0"), ("moss green and deep amber", "#005A38", "#FF8A10")]
    HOMES, LEAN = np.array([48., 122., 201., 280., 354.]), np.array([.62, -.34, 0, .34, -.62])

    def draw(self, t, c):
        k, a = int(t / 30) % 5, t % 30
        m = float(ease((a - 21) / 9))
        two = [[rgb(h) for h in self.LOOKS[j % 5][1:]] for j in (k, k + 1)]
        wash, beam = (two[0][n] * (1 - m) + two[1][n] * m for n in (0, 1))
        self.info = self.LOOKS[k if m < .5 else (k + 1) % 5][0]
        haze, lhaze = fbm(X / 58 - t / 7, Y / 36, t / 9), fbm(U / 10 + t / 5, V / 5, t / 8)
        lean = self.LEAN + .035 * np.sin(t / 11 + np.arange(5) * 1.7)
        shaft = rays(X, Y, self.HOMES, 26, lean, 13, .035).max(1)
        dust = np.clip(noise(X / 5, Y / 5 - t * .25, t * .55) * 6 - 4.9, 0, 1)
        lit = np.clip(shaft * (.28 + 1.05 * haze) * (1.12 - .55 * DEEP) + .55 * dust * shaft, 0, 1)
        out = cover(paint(.13 + .34 * haze, wash), lit, beam)
        out[IS_BAR | IS_LOGO] = wash * .34
        up = rays(U, V, mirror(self.HOMES), -4, -lean * 1.25, 1.7, .10).max(-1)
        return out, up * np.clip(.10 + 1.25 * lhaze - .22, 0, 1) + .10 * lhaze


class GhostLight(Glow):
    """One bare bulb in a wire cage, near the middle of the stage. Everybody has gone home."""
    name, tag, accent, LOOP = "GHOST LIGHT", "1 a.m.: everybody went home. One bulb stays on, in case somebody is still here", rgb("#FFA040"), 96.0
    BULB, LBULB = (201.0, 106.0), (33.5, 4.0)
    CAME, STANDS, GONE = 38.0, 53.0, 68.0
    FIGURE = art(".++.", ".++.", "++++", "++++", ".++.", ".++.", ".--.", ".--.")

    def draw(self, t, c):
        now = t % self.LOOP
        bow = 1 - .42 * max(gauss(now - self.STANDS - 2.4, .10), gauss(now - self.STANDS - 3.1, .16), .7 * gauss(now - self.GONE, .3))      # the bulb notices
        burn = (.965 + .035 * noise(t * 1.7, 0, 2)) * bow
        dx, dy = X - self.BULB[0], (Y - self.BULB[1]) * 1.06
        r, a = np.hypot(dx, dy), np.arctan2(dy, dx)
        sway = .16 * math.sin(TAU * t / 19) + .06 * math.sin(TAU * t / 7.3)      # there is always a draft
        wire = np.exp(-(((a - sway + TAU / 16) % (TAU / 8) - TAU / 16) / .13) ** 2) * np.clip((r - 24) / 40, 0, 1)
        light = burn / (1 + (r / 40) ** 2) ** .86
        out = ramp(np.clip(light * (1 - .62 * wire), 0, 1) ** .60, TUNGSTEN) * (.35 + .65 * light ** .3)[:, None]
        came, gone = float(ease((now - self.CAME) / 3)), 1 - float(ease((now - self.GONE) / 3.5))
        here = came * gone * (now > self.CAME)
        x = 372 - 112 * float(ease((now - self.CAME) / (self.STANDS - self.CAME)))       # somebody walks in from the wings, and has no shadow
        pale = here * (.50 + .10 * math.sin(t * 1.3)) * gauss(np.hypot(X - x, (Y - 112) * .8), 17)
        out = cover(out, pale * IS_KEY, rgb("#8CB4FF"))
        self.info = "somebody is here. It has no shadow" if here > .3 else "for the ghosts, or against them. Nobody agrees"

        lu, lv = self.LBULB
        d = np.hypot(U - lu, (V - lv) * 1.1)
        cage = np.maximum((np.abs(d - 3.6) < .55) * 1.0, (d < 3.6) * ((np.abs(U - lu) > 1.4) & (np.abs(U - lu) < 2.2)) * .8)
        lid = np.maximum(disc(np.hypot(U - lu, (V - lv) * .8), 1.7, .8), .62 * np.exp(-d / 6.5)) * burn
        lid = np.where((cage > 0) & (d > 2.1), .20, lid)     # dark wire in front of the light
        k = np.arange(7)                                    # dust, going around in the warm air over the bulb
        mu, mv = lu + (5 + 1.9 * k) * np.sin(t / (5.2 + k) + k * 2.4), lv + 1.5 + (2.5 + .5 * k) * np.sin(t / (3.9 + .8 * k) + k * 1.1)
        mote = np.exp(-(((U[..., None] - mu) ** 2 + (V[..., None] - mv) ** 2) / .45)) * np.exp(-np.hypot(mu - lu, mv - lv) / 14)
        lid = np.maximum(lid, .85 * mote.max(-1) * burn)
        lid = np.maximum(lid, .50 * (np.abs(U - lu) < .6) * (V > lv + 3.4) * (V < 12.6))
        lid = np.maximum(lid, (V > 12.5) * (V < 13.5) * .62 * burn * np.exp(-np.abs(U - lu) / 13) + (V > 13.5) * .10)
        u = float(mirror(x)) - 1.5
        return exits(out, .24), np.maximum(lid, here * .95 * stamp(np.zeros((LH, LW)), self.FIGURE, u, 6))


HOUSE = LoadIn, HouseLights, Channels, Focus, PowerAlley, Soundcheck, HalfHour, GhostLight
