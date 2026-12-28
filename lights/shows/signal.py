"""Towers and radio: things that blink on a hill at night, and what they are saying.

What is real about them:
  Bald Mountain  Drawn from a photo taken at the substation in 2006: its dusk colors, its ridge, and the three towers where they stand. The FCC has them on file: the mast is
                 224.9 m (738 ft) with everything on it, the county's tower 94.5 m (310 ft). A painted mast that tall had red beacons at the top, two thirds and one third, all
                 flashing together, and steady red lights halfway between. That makes six levels, and there are six full rows of keys. The county's tower is on file with a dual
                 system: white flashes until dark, then red, and no more than two seconds to change over.
  Tower lights   30 flashes a minute, give or take three (AC 70/7460-1M). Twelve towers make 55, 56, 57 ... 66 flashes in two minutes, so they drift apart into waves and all meet
                 again at the end. Up to 200 feet a tower needs no light, which is why so many cell towers are 199.
  Graveyard cab  The light gun: flashing green is "return for landing", steady green "cleared to land", and at night the pilot answers by blinking his lights (AIM 4-3-13). The airport
                 beacon turns white and green, 24 to 30 flashes a minute. Runway lights are white, amber near the far end, green at the start and red at the stop; taxiways are blue.
                 7600 is what you dial in when your radio is dead.
  AM radio       After sunset the layer that swallows medium wave is gone, and stations come in from a thousand miles away. Frequencies, places and miles are the real ones, counted
                 from the airport chosen in the panel. The path fades in and out by itself.
  FM radio       The lid is the whole signal of an FM station, one column per kilohertz: L+R up to 15, the stereo pilot on 19, L-R from 23 to 53, the station's text on 57, and the
                 subcarrier on 67 that used to be elevator music. Stereo is the first thing you lose. Two stations on one frequency do not mix: the stronger one takes it all.
  Modulation     The same message in every way there is. In FM the sidebands are Bessel functions, and at an index of 2.405 there is nothing left on the carrier itself.
  Harmony        Notes in whole-number ratios stand still. A little off, and they beat; the closer they get, the slower the beat. In a barbershop chord, 4:5:6:7, the overtones add
                 up to a note that nobody sings.
Sources: FCC antenna structure registrations 1004249 and 1226399; FAA AC 70/7460-1K and 1M; FAA AIM 2-1 and 4-3; Wikipedia "Clear-channel station", "Capture effect", "FM broadcasting"
and "Harmonic seventh chord"; ITU-R BS.450.

AM, FM and MODULATION use your music as the program when there is some, and make up their own when there is not.
"""
from collections import deque
import math
import numpy as np
from lights.feeds import AIRPORTS
from lights.geometry import IS_BAR, IS_KEY, IS_LOGO, LH, LW, N, U, V, X, Y, lid_grid
from lights.lidtext import put
from lights.pixels import _land, big, captions, disc, ease, key_at, lines, sign, span, stamp, to_line, word
from lights.brush import gauss, noise, paint, ramp, rgb, TAU
from lights.shows.day import NOTHING, near
from lights.shows.aircraft import cover, over
from lights.shows.night import Glow
from lights.shows.stage import ROW, Beat

RED = rgb("#FF1606")
I = np.arange(N)


def bulb(t, every, on=.5, up=.11, down=.17):
    """A big filament on a flasher: it swells and it fades. Takes lists too."""
    every = np.asarray(every, float)
    a, lit = np.asarray(t, float) % every, on * every
    return (1 - np.exp(-np.minimum(a, lit) / up)) * np.where(a > lit, np.exp(-(a - lit) / down), 1.0)


def there(t, a, b, soft=.4):
    """1 between a and b, with soft ends."""
    return float(ease((t - a) / soft) * (1 - ease((t - b + soft) / soft)))


class Ear:
    """How loud the music is right now, 0..1 whatever the volume is. None in a quiet room."""

    def __init__(self):
        self.top, self.rest = 2e-3, 9.0

    def step(self, c, dt):
        now = c.audio.level if c.audio is not None else 0.0
        self.top = max(self.top * math.exp(-dt / 6), now, 2e-3)
        self.rest = 0.0 if now > 4e-3 else self.rest + dt
        return min(now / self.top, 1.0) if self.rest < 1.5 else None


# ---- the place --------------------------------------------------------------------------------------------
class BaldMountain(Glow):
    """You stand at the substation and look up. The sky is the one in the photo; then it gets dark, the photocell clicks, and the mountain starts to breathe."""
    name, tag, accent, LOOP = "BALD MOUNTAIN, BRUNSWICK, NY", "that evening in 2006, and then the lights come on. 738 feet of slow red, and later the fog", rgb("#FF2A14"), 120.0
    can_level = True
    MAST, BALL, TOWER, BIG, SMALL = 171.0, 212.0, 254.0, 60 / 28, 60 / 33                  # the two flashers are not on the same clock
    RIDGE = ((0, 1118), (150, 1095), (350, 1062), (540, 1042), (740, 1050), (900, 1057), (1080, 1074), (1240, 1081), (1420, 1096), (1850, 1100), (1950, 1094), (2050, 1080), (2140, 1055), (2212, 1062))
    SKY = [(0, rgb("#98A4C4")), (.30, rgb("#7F9BD0")), (1, rgb("#4E78C8"))]                # from the photo, horizon to top, with the gray of the camera taken out
    BLUE = [(0, rgb("#3A3C88")), (.30, rgb("#1C38A8")), (1, rgb("#0C1E78"))]

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.high = np.clip((187 - Y) / 109, 0, 1.1)
        rows = np.array([78., 94, 114, 131, 151, 169])
        self.mast = [int(key_at(self.MAST, y)) for y in rows[:5]] + [int(np.flatnonzero(IS_KEY & (Y > 165))[np.abs(X[IS_KEY & (Y > 165)] - 154).argmin()])]
        self.county = [int(key_at(259, 131)), int(key_at(249, 151)), int(key_at(250, 169))]
        self.dome = int(key_at(self.BALL, 169))
        d = lambda k: np.hypot(X - X[k], (Y - Y[k]) * 1.1)
        self.far = np.stack([d(k) for k in self.mast + [self.county[0], self.county[2]]], 1)
        self.star = r.random(N) * (Y < 120) * IS_KEY
        low = np.flatnonzero(IS_KEY & (Y > 145) & ~np.isin(I, self.mast + self.county + [self.dome]))
        self.home = r.permutation(low)[:11]                                                # somebody lives down there
        self.when = np.sort(r.uniform(16, 50, 11))
        at = lambda px: px / 2212 * 67
        self.um, self.uc, self.ub = at(1036), at(1292), at(1108)
        foot, self.top = 12.6, 12.6 - 858 / 74
        self.vs = [foot - (foot - self.top) * k / 6 for k in (6, 5, 4, 3, 2, 1)]
        self.view = {}
        for level in (False, True):                                                        # level: open sky on the left, the ridge and the towers in the middle, the valley on the right
            u, v = lid_grid(level)
            wood = np.clip(v - 13.2 + (1100 - np.interp(u / 67 * 2212, *np.array(self.RIDGE, float).T)) / 30 + .5, 0, 1)
            steel = np.maximum(gauss(u - self.um, .55) * (v > self.top), gauss(u - self.uc, .5 + .035 * np.maximum(v - 7.3, 0)) * (v > 7.3))
            steel = np.maximum(steel, gauss(u - self.ub, .5) * (v > 10.6))
            many, low = (60, -16) if level else (26, 0)
            stars = (gauss(np.hypot(u[..., None] - r.uniform(0, 67, many), v[..., None] - r.uniform(low, 9, many)), .5) * r.uniform(.12, .5, many)).max(-1)
            hu, hv = r.uniform(43, 65, 15), r.uniform(0, 1, 15)
            homes = gauss(np.hypot(u[..., None] - hu, v[..., None] - 15.5 - 9 * hv ** 1.4 - .35 * (hu - 43)), .62) * level       # Troy, more or less
            self.view[level] = u, v, wood, steel, disc(np.hypot(u - self.ub, v - 10.4), 1.15, .7), stars, homes

    def draw(self, t, c):
        t %= self.LOOP
        back = float(ease((t - 115.5) / 4.5))                                              # and it is that evening again
        night, dark = float(ease((t - 6) / 34)) * (1 - back), float(ease((t - 22) / 28)) * (1 - back)
        fog = float(ease((t - 64) / 11) * (1 - ease((t - 101) / 10)))
        sky = ramp(self.high, self.SKY) * .92 * (1 - night) + ramp(self.high, self.BLUE) * night * (1 - .88 * dark)
        cloud = .8 * (1 - night) * gauss(X - 62 - 1.5 * t, 50) * gauss(Y - 124 + 4 * np.sin(X / 23), 13) * (.6 + .6 * noise(X / 16, Y / 9, t / 9))
        sky = cover(sky, np.clip(cloud, 0, .8), rgb("#D88CB4"))                            # the pink one behind the mast
        stars = .34 * dark * (1 - fog) * (self.star > .86) * (.55 + .45 * np.sin(t * 1.7 + self.star * 80))
        out = over(np.clip(sky, 0, 1), paint(stars, rgb("#DCE6FF")))
        out = out * (1 - .90 * np.clip((Y - 158) / 8, 0, 1) * IS_KEY)[:, None]              # the woods
        for n, k in enumerate(self.mast):                                                  # orange and white, because a tower that is lit red gets painted
            out[k] = out[k] * .35 + (rgb("#FF5A24") if n % 2 == 0 else rgb("#D8DCE8")) * .42 * (1 - night)
        for k in self.county:
            out[k] = out[k] * .40
        out[self.dome] = rgb("#E8ECF4") * (.62 * (1 - night) + .10)                         # the radar ball
        lit = np.clip((t - self.when) / .3, 0, 1) * (1 - back) * (1 - np.clip((t - 70 - 1.6 * np.arange(11)) / .3, 0, 1) * (np.arange(11) % 3 > 0))
        out[self.home] = np.maximum(out[self.home], paint(.42 * lit * (1 - .55 * fog), rgb("#FF9A3C")))
        on = float(ease((t - 11) / 1.2)) * (1 - back)                                      # the photocell on the big one
        p, q = float(bulb(t, self.BIG)) * on, float(bulb(t, self.SMALL)) * (t > 28.8) * (1 - back)
        white = math.exp(-(t % 1.5) / .06) * (t < 27.6 or t > 118)                         # the county's: white until it is dark
        power = np.array([p, .40 * on, p, .40 * on, p, .40 * on, q, .8 * q])
        near_, wide = np.exp(-(self.far / 9.5) ** 2), np.exp(-self.far / (30 + 62 * fog))
        glow = 1 - np.prod(1 - np.clip(near_ * power + wide * power * (.17 + .47 * fog) * np.array([1, .3, 1, .3, 1, .3, .8, .3]), 0, 1), 1)
        mist = fog * .035 * (1 + noise(X / 50, Y / 40, t / 9))
        out = over(np.clip(out + paint(mist, rgb("#8A9AC0")), 0, 1), paint(glow, RED))
        out = over(out, paint(white * np.exp(-(self.far[:, 6] / 11) ** 2) + .25 * white * np.exp(-self.far[:, 6] / 34), rgb("#F4F8FF")))
        out[IS_BAR] = ramp(np.full(12, .5), self.SKY) * .55 * (1 - night) + rgb("#1C38A8") * .30 * night * (1 - dark) + RED * p * (.10 + .55 * fog) + RED * .03 * on
        out[IS_LOGO] = rgb("#7F9BD0") * .55 * (1 - on) + RED * (.05 * on + .95 * p)          # the logo is the light on the very top
        self.info = "2006. At the substation, looking up" if t < 11 else "the photocell clicks. 738 feet of red" if t < 27 else "dark enough: the county's tower goes from white to red" if t < 36 else \
            "28 a minute on the mast, 33 on the other one" if t < 62 else "fog" if t < 101 else "and it clears up again" if t < 115 else "that evening again"
        # the lid: the same place from farther away, to the photo's own measure
        gu, gv, wood, steel, ball, stars, homes = self.view[bool(c.level)]
        air = np.clip(.40 - .012 * gv, .22, .46) * (1 - night) + .10 * night * (1 - dark)
        cu, cv = (17 + .1 * t, -2.5) if c.level else (22 + .1 * t, 9.5)
        lid = np.maximum(air + .22 * (1 - night) * gauss((gu - cu) / 6, 1) * gauss(gv - cv, 1.3), stars * dark * (1 - fog))
        lid = lid * (1 - .97 * steel) * (1 - .97 * wood)
        lid = np.maximum(lid, ball * (.85 * (1 - night) + .12))
        lid = np.maximum(lid, .62 * (homes * np.clip((t - 16 - 2.2 * np.arange(15)) / .3, 0, 1)).max(-1) * (1 - .6 * fog) * (1 - back))
        spots = [(self.um, v, w) for v, w in zip(self.vs, (p, .38 * on, p, .38 * on, p, .38 * on))] + [(self.uc, 7.2, max(q, white)), (self.uc, 10.0, .38 * q)]
        for u, v, w in spots:
            r = np.hypot(gu - u, gv - v)
            lid = np.maximum(lid, w * np.clip(gauss(r, .85) + .60 * fog * np.exp(-r / 6.5), 0, 1))
        say = there(t, 42, 61, .6) * captions()
        if say:
            text = word("BALD MOUNTAIN, BRUNSWICK, NY", "highway", 9)
            lid = put(lid * (1 - .75 * say), text, 68 - (t - 42) * (68 + text.shape[1]) / 19, .92)
        return out, np.clip(lid, 0, 1)


# ---- twelve of them ---------------------------------------------------------------------------------------
class TowerLights(Glow):
    """A line of towers along the interstate, each with its own flasher. They drift apart, make waves, and every two minutes all of them blink at once."""
    name, tag, accent, LOOP = "TOWER LIGHTS 2AM", "twelve towers out past town, each on its own clock. Wait two minutes and they all blink at once", rgb("#FF2010"), 120.0
    COUNT, can_level = np.arange(55, 67), True

    def __init__(self, seed=None):
        super().__init__(seed)
        r, k = self.rng, np.arange(12)
        self.every, self.size = self.LOOP / self.COUNT, 1 - .045 * k
        self.at = np.array([int(key_at(x, y)) for x, y in zip(36 + 28.6 * k, 78 + 76 * (k / 11) ** .72)])
        self.mid = np.array([int(key_at(X[i], (Y[i] + 178) / 2)) for i in self.at[:6]])
        led = k % 4 == 2                                                                   # the new ones have LEDs: on is on
        self.up, self.down = np.where(led, .012, .12), np.where(led, .012, .19)
        d = lambda i: np.hypot(X[:, None] - X[i], (Y[:, None] - Y[i]) * 1.1)
        self.core, self.wide = np.exp(-(d(self.at) / 9) ** 2), np.exp(-d(self.at) / 30) * .26
        self.low = np.exp(-(d(self.mid) / 9) ** 2) * .72 + np.exp(-d(self.mid) / 24) * .12
        self.star = r.random(N) * IS_KEY * (Y < 135)
        self.view = {}
        for level in (False, True):
            u, v = lid_grid(level)
            pu = 3.5 + 5.45 * k
            pv, cu, cv = (.693 * (pu - 33.5) + 6.4, 44.5, 9.2) if level else (1.6 + 9.6 * (k / 11) ** .72, 44.5, 2.5)      # level, the masts go straight down out of the picture
            d = np.hypot(u[..., None] - pu, v[..., None] - pv)
            poles = (gauss(u[..., None] - pu, .42) * (v[..., None] > pv)).max(-1)
            cell = np.maximum(gauss(u - cu, .75) * (v > cv), (np.abs(u - cu) < 3.4) * (np.abs(v - cv - .7) < 1.7) * (np.abs(np.abs(u - cu) - 1.7) > .45))
            glow = .42 * np.exp(-np.hypot((u - 45) / 3.2, v - (22 if level else 13)) / (8 if level else 6)) + .015
            self.view[level] = np.exp(-(d / (1.05 - .03 * k)) ** 2) + np.exp(-d / 3) * .22, poles, np.clip(cell, 0, 1), glow

    def phase(self, t):
        return bulb(t, self.every, .42, self.up, self.down) * self.size

    def draw(self, t, c):
        t %= self.LOOP
        p = self.phase(t)
        together = max(1 - min(t, self.LOOP - t) / 4.5, 0)
        out = paint(.030 + .022 * (Y < 100), rgb("#1C34FF")) + paint(.17 * gauss(X - 316, 92) * np.clip((Y - 84) / 86, 0, 1) * IS_KEY, rgb("#FF7A20"))      # a town that never turns its lights off
        out = over(out, paint(.24 * (self.star > .91) * (.6 + .4 * np.sin(t * 1.9 + self.star * 70)), rgb("#C8D8FF")))
        for start, way, y in ((9, -1, 169), (31, 1, 169), (52, -1, 169), (74, -1, 169), (93, 1, 169)):                                                    # one car every now and then
            a = t - start
            if 0 < a < 9:
                x = 420 - 52 * a if way < 0 else -20 + 52 * a
                ahead = (X - x) * way
                beam = (np.abs(Y - y) < 11) * (gauss(ahead, 9) + (ahead > 0) * np.exp(-np.maximum(ahead, 0) / 42) * .45)
                out = over(out, paint(np.clip(beam, 0, 1) * .9, rgb("#FFF0D0") if way < 0 else rgb("#FF2A10")))
        red = 1 - np.prod(1 - np.clip((self.core + self.wide) * p, 0, 1), 1) * np.prod(1 - np.clip(self.low * p[:6], 0, 1), 1)
        out = over(np.clip(out, 0, 1), paint(red, RED))
        a = t - 40                                                                         # somebody at 37,000 feet
        if 0 < a < 24:
            beat = a % 1.3
            i = int(key_at(30 + 14.2 * a, 60 if 74 < 30 + 14.2 * a < 158 else 78))
            out[i] = np.maximum(out[i], rgb("#F0F4FF") * (.9 if beat < .05 or .14 < beat < .19 else .12))
        all_ = float(p.mean())
        out[IS_BAR] = np.where(X[IS_BAR][:, None] > 200, rgb("#FF7A20") * .16, rgb("#1C34FF") * .10) + RED * all_ * (.10 + .75 * together)
        out[IS_LOGO] = RED * (.05 + .95 * p[0] / self.size[0])                              # the logo is the near one
        self.info = "all twelve at once" if together > .3 else "now every other one" if abs(t - 60) < 3.5 else "now they go in threes" if min(abs(t - 40), abs(t - 80)) < 2.5 else \
            "the dark one is a cell tower. 199 feet" if 66 < t < 76 else "over 200 feet you need a light" if t > 76 and t < 80 else "everybody has his own clock"
        spots, poles, cell, glow = self.view[bool(c.level)]
        lid = np.maximum(glow * (1 - .5 * poles), .05 * poles)
        lid = np.maximum(lid, np.clip((spots * p).max(-1), 0, 1)) * (1 - .98 * cell)
        say = there(t, 66, 77, .5)
        if say:
            lid = np.maximum(lid * (1 - .8 * say * (U < 41)), stamp(NOTHING.copy(), sign("199 FT"), 8, 1, .9 * say))
        return out, np.clip(lid, 0, 1)


# ---- the tower you sit in ---------------------------------------------------------------------------------
class GraveyardCab(Glow):
    """Three in the morning, one airplane an hour. Then one comes by with a dead radio, and you get to use the light gun."""
    name, tag, accent, LOOP = "GRAVEYARD CAB 3AM", "the sky is empty, the frequency is not. And then one with a dead radio: you pick up the light gun", rgb("#39FF14"), 112.0
    GUN, SPIN = (350.0, 94.0), TAU * 12.5 / 60                                             # two lamps on one motor: 25 flashes a minute

    def __init__(self, seed=None):
        super().__init__(seed)
        field = IS_KEY & (X < 304)
        self.edge = field & ((ROW == 3) | (ROW == 5)) & (X > 55) & (X < 280)
        order = np.zeros(N)
        for row in (3, 5):
            line = np.flatnonzero(self.edge & (ROW == row))
            order[line[np.argsort(X[line])]] = np.arange(len(line)) % 2
        self.beads = np.where(order == 0, 1.0, .13)                                        # a light, a gap, a light
        self.start, self.stop = field & (ROW >= 3) & (ROW <= 5) & (X < 55), field & (ROW >= 3) & (ROW <= 5) & (X > 268)
        self.blue = IS_KEY & (((ROW == 6) & (X < 326)) | ((ROW == 2) & (X < 300)))
        self.ramp = IS_KEY & (X > 310) & (ROW > 2) & (ROW < 6)
        self.way = np.arctan2(Y - 78, X - 366)
        self.reach = np.exp(-np.hypot(X - 366, Y - 78) / 240)
        self.sky = IS_KEY & (Y < 85)

    @staticmethod
    def landing(a):
        """Seconds after touchdown to a place on the board: roll out, turn off, taxi in. Before touchdown it comes in from the left."""
        if a < 0:
            return 62 + 17 * a, 131.0
        if a < 4.8:
            return 62 + 62 * a - 6.4 * a * a, 131.0
        if a < 6.8:
            return 212.0, 131 + 38 * span(a, 4.8, 6.8)
        return 212 + 122 * span(a, 6.8, 13), 169 - 38 * span(a, 13, 15)

    def draw(self, t, c):
        t %= self.LOOP
        dawn = float(ease((t - 95) / 12) * (1 - ease((t - 109.5) / 2.5)))
        busy = max(there(t, 19, 35, 1.5), there(t, 72, 88, 1.5))                            # you turn the runway up for him, and down again
        edge = .20 + .70 * busy
        out = paint(.022 + .02 * (Y < 85), rgb("#1830FF"))
        out[self.edge] = np.where(X[self.edge][:, None] > 205, rgb("#FFB020"), rgb("#FFF4DC")) * edge * self.beads[self.edge][:, None]
        out[self.start], out[self.stop] = rgb("#10FF50") * edge, rgb("#FF1808") * edge
        out[self.blue] = rgb("#0A28FF") * (.62 + .08 * np.sin(X[self.blue] * .7))[:, None]
        out[self.ramp] = rgb("#FF8A28") * (.20 + .06 * noise(X[self.ramp] / 9, Y[self.ramp] / 9, 1))[:, None]
        turn, lamp = self.SPIN * t, 1 - dawn
        white, green = (np.exp(7 * (np.cos(self.way - turn - k) - 1)) * self.reach * lamp for k in (0, math.pi))
        out = over(np.clip(out, 0, 1), paint(.34 * white, rgb("#F0F4FF")) + paint(.40 * green, rgb("#20FF60")))
        beam = [max(math.cos(math.pi - turn - k), 0) ** 40 for k in (0, math.pi)]           # the moment it points at you
        planes = []
        for touch in (28.0, 81.0):
            if touch - 8 < t < touch + 15.5:
                x, y = self.landing(t - touch)
                planes.append((x, y, 1 - span(t, touch + 13.5, touch + 15.3), t - touch))
        if 48 < t < 73:                                                                    # around the field, because nobody answers
            a = -math.pi * .5 + (t - 48) / 25 * TAU * .88
            planes.append((200 + 178 * math.cos(a), 116 + 54 * math.sin(a), 1 - .8 * (66.4 < t % 200 < 66.8 or 67.2 < t < 67.6), None))
        for x, y, on, a in planes:
            d = np.hypot(X - x, Y - y)
            cone = (X > x) * np.exp(-np.maximum(X - x, 0) / 34) * gauss(Y - y, 11) * .55 if a is not None and a < 5 else 0
            out = over(np.clip(out, 0, 1), paint(on * np.clip(gauss(d, 10) + cone, 0, 1) * IS_KEY, rgb("#FFF8E8")))
            flash = t % 1.1
            if a is None or a < 6:
                out = over(out, paint((flash < .05 or .13 < flash < .18) * .75 * gauss(d, 20) * IS_KEY, rgb("#FFFFFF")))
        flashing, steady = 59.5 < t < 65.5, 72.5 < t < 81
        gun = float(ease((t % 1 - .02) / .06) * (1 - ease((t % 1 - .5) / .06))) if flashing else there(t, 72.5, 81, .15) if steady else 0.0
        if gun and planes:                                                                 # one narrow beam, straight at him
            x, y = planes[-1][:2]
            d, _ = to_line(X, Y, *self.GUN, max(x, -10), y)
            out = over(np.clip(out, 0, 1), paint(gun * np.clip(gauss(d, 13) + .26 * np.exp(-d / 60), 0, 1) * (IS_KEY | IS_BAR), rgb("#08FF30")))
        out = np.where(self.sky[:, None], over(np.clip(out, 0, 1), paint(dawn * (.35 + .5 * np.exp(-((X - 300) / 140) ** 2)) * np.ones(N), rgb("#FF6A3C"))), out)
        out[IS_BAR] = np.maximum(out[IS_BAR] * (gun > 0), rgb("#0A28FF") * .16 + rgb("#F0F4FF") * .30 * beam[0] * lamp + rgb("#20FF60") * .34 * beam[1] * lamp + rgb("#FF6A3C") * .5 * dawn)
        out[IS_LOGO] = rgb("#08FF30") * gun if flashing or steady else (rgb("#F0F4FF") * beam[0] + rgb("#20FF60") * beam[1]) * lamp + rgb("#0A28FF") * .12 + rgb("#FF6A3C") * .6 * dawn
        self.info = "nothing for an hour. The beacon goes around" if t < 19 else "one inbound. You turn the runway up" if t < 28 else "the mail is here" if t < 44 else \
            "somebody circles, and nobody answers. 7600: his radio is dead" if t < 59 else "flashing green: come back and land" if t < 66 else "he blinks his lights. He got it" if t < 72 else \
            "steady green: cleared to land" if t < 81 else "good job" if t < 95 else "sunrise. The beacon goes off, and your relief is late"
        minute = 8 * 60 + 2 + int(t / self.LOOP * 176)                                      # 3 a.m. in New York is 0800 in Zulu
        if flashing or steady:                                                             # the lid faces him: the lid is the gun
            lid = gun * np.exp(-(np.hypot((U - 33.5) / 2.6, V - 7) / 9) ** 4)
        elif 21 < t < 27.5:
            lid = lines("CLEARED", "TO LAND", gain=.9 * there(t, 21, 27.5))
        elif 49 < t < 58.5:
            lid = lines("NO RADIO", "7600", gain=.9 * there(t, 49, 58.5) * (.55 + .45 * (t % 1 < .6)))
        elif 97 < t < 108:
            lid = lines("RELIEF", "IS LATE", gain=.9 * there(t, 97, 108))
        else:
            lid = .62 * big(f"{minute // 60:02d}{minute % 60:02d}Z", "highway", 10)
        sweep = max(beam) * lamp
        return out, np.clip(lid + .16 * sweep * np.exp(-((U - 67 * (t * 1.7 % 1)) / 16) ** 2), 0, 1)


# ---- medium wave ------------------------------------------------------------------------------------------
class AmRadio(Glow):
    """The map is dark, and the dial walks up through the night. Every dot is a real station, and the far ones breathe in and out."""
    name, tag, accent, hears = "AM RADIO 11PM", "the sun goes down, and Nashville comes in from hundreds of miles away. Real stations, real miles", rgb("#FFA028"), True
    CITIES = ((650, "NASHVILLE", 35.998, -86.791), (700, "CINCINNATI", 39.353, -84.325), (750, "ATLANTA", 33.844, -84.253), (780, "CHICAGO", 42.042, -87.867), (810, "SCHENECTADY", 42.792, -74.012),
              (850, "DENVER", 39.506, -104.766), (870, "NEW ORLEANS", 29.837, -90.132), (1020, "PITTSBURGH", 40.559, -79.953), (1040, "DES MOINES", 41.653, -93.350), (1120, "ST. LOUIS", 38.723, -90.055),
              (1160, "SALT LAKE", 40.779, -112.100), (1200, "SAN ANTONIO", 29.502, -98.129))
    EACH, DUSK = 9.0, 12.0
    LOOP = DUSK + EACH * len(CITIES)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.ear, self.map = Ear(), IS_KEY & (Y > 86)
        lon, lat = -125 + (X - 30) / 342 * 58, 50.5 - (Y - 88) / 88 * 25.5
        self.land = np.where(self.map, np.clip(_land(lon, lat, 3.2, 4.8), 0, 1) * (lat < 49.8), 0)
        self.at = np.array([self.spot(la, lo) for _, _, la, lo in self.CITIES])
        self.far = np.hypot(X[:, None] - self.at[:, 0], (Y[:, None] - self.at[:, 1]) * 1.15)
        lamp = []
        for d in self.far.T:                                                               # a station sits on a key of its own, not between two
            lamp.append(int(np.where(self.map & ~np.isin(I, lamp), d, 9e9).argmin()))
        self.dot = np.exp(-((np.hypot(X[:, None] - X[lamp], Y[:, None] - Y[lamp]) / 8.5) ** 2)) * self.map[:, None]
        self.hiss, self.wave = np.zeros(N), np.zeros(LW)

    @staticmethod
    def spot(lat, lon):
        return 30 + (lon + 125) / 58 * 342, 88 + (50.5 - lat) / 25.5 * 88

    @staticmethod
    def miles(la, lo, here):
        a, b, d = math.radians(la), math.radians(here[0]), math.radians(lo - here[1])
        return 3958.8 * math.acos(min(math.sin(a) * math.sin(b) + math.cos(a) * math.cos(b) * math.cos(d), 1))

    def draw(self, t, c):
        t %= self.LOOP
        here = AIRPORTS[getattr(c.feeds.traffic, "airport", "ALB")]
        me = self.spot(*here)
        voice = self.ear.step(c, self.dt)
        if voice is None:                                                                  # somebody talks: words, and gaps between them
            voice = float(np.clip(1.5 * noise(t * 6.3, 1, 3) - .15, 0, 1) * (noise(t * .8, 5, 5) > .28))
        n = int((t - self.DUSK) // self.EACH) if t >= self.DUSK else -1
        a = (t - self.DUSK) % self.EACH if n >= 0 else 0.0
        line = 420 - 440 * span(t, .5, self.DUSK - .5)                                     # sunset runs from east to west
        dark = np.clip((X - line) / 46 + .5, 0, 1)
        out = paint(self.land * (.36 * (1 - dark)), rgb("#FF7A28")) + paint(self.land * (.15 * dark), rgb("#1838FF")) + paint(np.where(self.map, .022, 0), rgb("#0838FF"))
        up = np.clip((self.at[:, 0] - line) / 40, 0, 1)
        away = [self.miles(la, lo, here) for _, _, la, lo in self.CITIES]
        home = int(np.argmin(away)) if min(away) < 200 else -1                             # by day a big station reaches this far along the ground, and no farther
        quiet = np.where(np.arange(len(self.at)) == home, 1, up) * (.32 + .22 * np.array([noise(t * .5, k * 3.1, 1) for k in range(len(self.at))]))
        out = cover(np.clip(out, 0, 1), np.clip((self.dot * quiet).max(1) * 1.2, 0, 1), rgb("#FF7A08"))
        khz, tuned, fade, dist = 540.0, 0.0, 1.0, 0
        if n >= 0:
            khz, city, la, lo = self.CITIES[n]
            was = self.CITIES[n - 1][0] if n else 540
            khz = was + (khz - was) * float(ease(a / 1.5))
            dist = self.miles(la, lo, here)
            tuned = float(ease((a - 1.45) / .25) * (1 - ease((a - self.EACH + .3) / .3)))
            fade = 1.0 if dist < 120 else .30 + .70 * float(ease(1.25 * noise(t * .42, n * 2.7, 4)))      # by day this path does not exist, and at night it comes and goes
            power = tuned * fade
            r = self.far[:, n]
            ring = (.5 + .5 * np.cos((r - 78 * t) / 9)) ** 1.4 * np.exp(-r / 190) * (.45 + .55 * voice)
            out = cover(np.clip(out, 0, 1), np.clip(.95 * power * ring, 0, 1) * self.map, rgb("#FF7A08"))
            d, k = to_line(X, Y, *self.at[n], *me)                                         # up, off the sky, and down to you
            pulse = (.5 + .5 * np.cos(TAU * (k * dist / 420 - t * 1.4))) * np.sin(math.pi * np.clip(k, .06, .94))
            out = cover(out, np.clip(.9 * power * gauss(d, 9.5) * pulse, 0, 1) * self.map, rgb("#FFD890"))
            out = over(out, paint(np.clip(self.dot[:, n] * tuned * (.6 + .4 * voice), 0, 1), rgb("#FFC060")))
        rough = (1 - .86 * tuned * fade) * span(t, 3, 11)
        crash = max(noise(t * 1.7, 8, 8) - .74, 0) * 3.4 * rough                             # lightning, a few states over
        self.hiss = np.where(self.rng.random(N) > .955 - .10 * crash, self.rng.random(N), self.hiss * .55)
        out = over(np.clip(out, 0, 1), paint(self.map * self.hiss * np.clip(.13 * rough + .5 * crash, 0, .8), rgb("#D8E4FF")))
        you = np.exp(-(np.hypot(X - me[0], Y - me[1]) / 9) ** 2) * self.map
        out = over(out, paint(you * (.35 + .65 * tuned * fade * voice), rgb("#FFFFFF")))
        needle = 36 + (khz - 540) / 1160 * 330
        out[ROW == 1] = paint(.20 + .75 * gauss(X[ROW == 1] - needle, 10), rgb("#FF9A30"))                 # the dial, lit from behind
        out[ROW == 1] = cover(out[ROW == 1], gauss(X[ROW == 1] - needle, 9), RED)
        meter = np.clip((voice * tuned * fade + .16 * rough) * 6.6 - (X - 74) / 19, 0, 1)
        out[ROW == 0] = paint(.05 + .75 * meter[ROW == 0], rgb("#30FF50"))
        out[(ROW == 0) & (X > 120)] = paint(.05 + .85 * meter[(ROW == 0) & (X > 120)], rgb("#FF2A10"))
        out[IS_BAR] = rgb("#FF8A1C") * (.12 + .42 * tuned * fade * voice)
        out[IS_LOGO] = rgb("#FF8A1C") * (.22 + .75 * tuned * fade * voice)                   # the logo is the tube behind the dial
        self.wave = np.roll(self.wave, -1)
        self.wave[-1] = voice * fade
        if n < 0:
            self.info = ("daytime: nothing but hiss" if home < 0 else "daytime: one station, and it is around the corner" if away[home] < 60 else f"daytime: one station, from {away[home]:.0f} miles away") if t < 5 else "the sun goes down, and the country comes in"
            return out, lines("AM", "11 PM", gain=.85 * there(t, 6, self.DUSK, .6)) if t > 6 else .6 * self.hiss_lid(.12)
        self.info = f"{khz:.0f}. Static" if a < 1.5 else f"{khz:.0f}, {city.title()}: {dist:,.0f} miles" + (", around the corner" if dist < 120 else ", and it fades" if fade < .45 else "")
        if a < 1.5:
            return out, np.maximum(big(f"{round(khz / 10) * 10:.0f}", "highway", 11, .9), self.hiss_lid(.25))
        if a < 5.4:
            return out, np.maximum(lines(city, f"{dist:,.0f} MI", gain=.30 + .65 * fade), self.hiss_lid(.10 * (1 - fade)))
        env = .16 + .84 * self.wave                                                        # the carrier, and the voice is only its outline
        lid = np.clip(6.6 * env - np.abs(V - 7) + .5, 0, 1) * np.where((np.arange(LW) + self.frame // 3) % 3 == 0, 1.0, .34)
        return out, np.clip(lid * (.35 + .6 * fade), 0, 1)

    def hiss_lid(self, much):
        return (self.rng.random((LH, LW)) > 1 - .5 * much) * self.rng.random((LH, LW)) * .8


# ---- very high frequency ----------------------------------------------------------------------------------
class FmRadio(Glow):
    """Two hours out of town. The band is spread from left to right; first it folds into the middle, then somebody reads the hog prices over the guitar solo."""
    name, tag, accent, LOOP, hears = "FM RADIO 5AM", "the last good song leaves town, and the farm report takes its frequency. The lid is the real signal, 1 kHz a column", rgb("#28D8FF"), 104.0, True
    # where, how high on the board, color, and which part of the sound
    BAND = ((0, 169, "#FF2A10", 0, 3), (-.12, 151, "#FF8A00", 3, 6), (-.94, 122, "#10C8FF", 9, 14), (.94, 122, "#FF28B0", 10, 15), (0, 104, "#FFD040", 7, 12), (-.60, 86, "#8038FF", 12, 17),
            (.60, 86, "#28FF70", 13, 18), (.98, 78, "#FFFFFF", 18, 24), (-.98, 166, "#4060FF", 5, 9), (.98, 166, "#FF6A20", 5, 9))
    NEWS = "HOGS UP    CORN DOWN    SOYBEANS SIDEWAYS    AND NOW THE TRACTOR SWAP"

    def __init__(self, seed=None):
        super().__init__(seed)
        self.beat, self.ear, self.color = Beat(96), Ear(), np.array([rgb(b[2]) for b in self.BAND])
        self.level, self.hiss = np.zeros(len(self.BAND)), np.zeros(N)
        self.noise = np.zeros(LW)

    def step(self, c):
        self.beat.step(c)
        return super().step(c)

    def play(self, t, c):
        """How loud every instrument is: from your music, or a little song of our own."""
        if self.ear.step(c, self.dt) is not None:
            want = np.array([float(c.audio.bands[a:b].mean()) for *_, a, b in self.BAND]) ** 1.5
        else:
            n, q = self.beat.n, self.beat.part()
            want = np.array([math.exp(-q * 5) * (n % 2 == 0), .75 * math.exp(-q * 1.6), math.exp(-((q * 2) % 1) * 2.6) * (n % 4 != 3), .8 * math.exp(-((q * 2 + .5) % 1) * 3) * (n % 8 > 3),
                             .85 * noise(t * 2.3, 1, 1), .6 * noise(t * .9, 4, 1), .6 * noise(t * .9, 9, 2), .7 * math.exp(-((q * 4) % 1) * 4), .5 * math.exp(-q * 2.2) * (n % 2 == 1), .5 * math.exp(-((q + .5) % 1) * 2.5)])
        self.level = np.maximum(want, self.level * math.exp(-self.dt / .12))
        return self.level

    def signals(self, t):
        """The strength of the two stations, and whether the music still wins."""
        a, b = 1 - span(t, 22, 78), .92 * span(t, 40, 84)
        a, b = (0, 1) if t > 84 else (a, b)
        return a, b, a + .55 * (noise(t * 1.35, 2, 6) - .5) * (30 < t < 84) >= b

    def draw(self, t, c):
        t %= self.LOOP
        a, b, music = self.signals(t)
        song, fresh = self.play(t, c), float(ease(t / 1.5))
        gone = float(ease((t - 101) / 3))
        wide = float(np.clip((a - .52) / .26, 0, 1)) * music                               # stereo needs a much better signal than mono
        rough = float(np.clip(1.15 - 1.5 * max(a, b), 0, 1)) * .9 + .5 * math.exp(-abs(a - b) / .10) * (30 < t < 84)
        rough = min(rough, 1) * (1 - gone)
        out = paint(.020 * np.ones(N), rgb("#2850FF"))
        if music:
            x = 201 + np.array([p[0] for p in self.BAND]) * (22 + 146 * wide)
            y = np.array([p[1] for p in self.BAND], float)
            y = y + (118 - y) * .35 * (1 - wide)
            glow = near(x, y, 33 + 10 * wide) * (.20 + .80 * np.clip(song * 1.25, 0, 1)) * (.35 + .65 * min(a * 1.8, 1)) * fresh
            out = np.clip(1 - np.prod(1 - np.clip(glow[..., None] * self.color, 0, 1), 1), 0, 1) + out
        else:
            talk = float(np.clip(1.6 * noise(t * 5.2, 3, 3) - .2, 0, 1) * (noise(t * .6, 1, 9) > .25)) * (1 - gone)
            out = out + paint(np.exp(-(np.hypot((X - 201) / 1.5, Y - 122) / (24 + 34 * talk)) ** 2) * (.42 + .58 * talk) * (.55 + .45 * b), rgb("#B4FF20"))      # one man, one microphone, no stereo
        self.hiss = np.where(self.rng.random(N) > .93, self.rng.random(N), self.hiss * .5)
        out = over(np.clip(out, 0, 1), paint(IS_KEY * self.hiss * .55 * rough, rgb("#D8E8FF")))
        dawn = span(t, 70, 100) * (1 - gone)
        out = over(out, paint(.32 * dawn * np.clip((92 - Y) / 30, 0, 1) * IS_KEY, rgb("#FF7A50")))
        side = np.where(X[IS_BAR] < 200, song[2], song[3]) if wide > 0 else np.full(12, song[4])
        out[IS_BAR] = np.where(X[IS_BAR][:, None] < 200, rgb("#10C8FF"), rgb("#FF28B0")) * (side * .7 * fresh)[:, None] if music else rgb("#A8E030") * .25 * (1 - gone)
        out[IS_LOGO] = RED * (.95 * (wide > .05) * fresh + .03)                              # the red STEREO light. It is the first thing to go
        self.info = "full signal. Left is left, right is right" if t < 24 else "column 19 on the lid is the pilot: no pilot, no stereo" if wide > .4 else "the STEREO light starts to die" if wide > .05 else \
            ("there is the solo again" if music else "hogs are up") if 46 < t < 84 else "mono, and a lot of hiss" if t < 84 else "sunrise, and tractors for sale"
        # the lid: what leaves the transmitter, one kilohertz a column
        k = U[0]
        low = np.interp(k, [0, .6, 2, 5, 9, 14.5, 15.5], [1, .98, .8, .62, .5, .34, 0]) * (k < 15.6)
        self.noise = .6 * self.noise + .4 * self.rng.random(LW)
        live = float(np.clip(.45 + song.mean() * 1.3, 0, 1)) if music else (.35 + .6 * noise(t * 5.2, 3, 3))
        high = low * live * (.72 + .28 * self.noise)
        if music:
            f = np.abs(k - 38)
            diff = np.interp(f, [0, .7, 2, 5, 9, 14.5, 15.5], [0, .66, .6, .5, .4, .28, 0]) * (f < 15.6) * live * (.7 + .3 * self.noise[::-1]) * wide
            high = np.maximum(high, diff)
            high = np.maximum(high, np.where(k == 19, .42 * wide, 0))
            high = np.maximum(high, np.where(np.abs(k - 57) < 2.5, (.16 + .10 * self.noise) * min(a * 1.6, 1), 0))
            high = np.maximum(high, np.where(k == 67, .20 * a, 0))
        high = np.maximum(high * fresh * (1 - gone), .30 * rough * self.noise)
        lid = np.clip(high * 14.5 - V + .5, 0, 1) * (.50 + .45 * (np.abs(high * 14 - V) < 1.1))       # it hangs from the top: only that side has all 68 columns
        if not captions():
            pass                                            # the analyzer says it all
        elif t < 5.2:
            lid = lines("103.1", "STEREO", gain=.9 * there(t, .2, 5.2))
        elif 47 < t < 84 and (t * .5) % 1 < .62:
            text = lines("SOLO") if music else lines("HOGS UP")
            lid = np.maximum(lid * .25, .9 * text)
        elif t > 84:
            text = word(self.NEWS, "highway", 9)
            lid = put(lid * .22, text, 68 - (t - 84) * (68 + text.shape[1]) / 18.5, .92 * (1 - gone))
        return out, np.clip(lid, 0, 1)


# ---- how to put something on a wave -----------------------------------------------------------------------
MORSE = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.. "
                 "----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----.".split()))


def keyed(text, unit=.13):
    """Morse as (start, end) of every tone in seconds, and when every letter is through."""
    tones, done, t = [], [], 0.0
    for ch in text.upper():
        if ch not in MORSE:
            t += 4 * unit * bool(tones)
            continue
        for mark in MORSE[ch]:
            long = unit * (3 if mark == "-" else 1)
            tones.append((t, t + long))
            t += long + unit
        t += 2 * unit
        done.append((t, ch))
    return tones, done


def bessel(n, x):
    """J_n(x), straight from its integral. Exact to the last digit for the few we need."""
    a = np.arange(64) * TAU / 64
    return float(np.cos(n * a - x * np.sin(a)).mean())


class Modulation(Glow):
    """A wave runs from left to right. First it says nothing at full power. Then it learns to talk: by getting taller, by losing its carrier, by bending its own pitch."""
    name, tag, accent, hears = "MODULATION", "one carrier, and every way to make it say something. Your music does the talking", rgb("#FFB020"), True
    PARTS = ((0, "CARRIER"), (11, "AM"), (28, "DSB"), (41, "SSB"), (54, "FM"), (79, "MORSE"))
    COLOR = dict(CARRIER="#FFF0D0", AM="#FF9A10", DSB="#FFB020", SSB="#B040FF", FM="#10D8FF", MORSE="#FF1A08")
    LOOP, SPEED, BASE = 98.0, 92.0, 1.62                                                   # mm a second, and turns a second: 57 mm from crest to crest

    def __init__(self, seed=None):
        super().__init__(seed)
        self.ear, self.turn, self.fast = Ear(), 0.0, 0.0
        self.log = deque([(-9.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0)] * 2, 190)                     # when, turns, height, sign, part, pitch, turns on the lid
        self.words = "COLDBRICKS"

    def part(self, t):
        n = max(k for k, p in enumerate(self.PARTS) if p[0] <= t)
        return n, self.PARTS[n][1], t - self.PARTS[n][0]

    def draw(self, t, c):
        t %= self.LOOP
        n, kind, a = self.part(t)
        loud = self.ear.step(c, self.dt)
        say = 2 * loud - 1 if loud is not None else .62 * math.sin(TAU * .31 * t) + .38 * math.sin(TAU * .83 * t + 1)
        height, sign_, bend = 1.0, 1.0, 0.0
        if kind == "AM":
            height = .52 + .46 * say * float(ease(a / 2))
        elif kind == "DSB":
            height, sign_ = abs(say), 1.0 if say >= 0 else -1.0
        elif kind == "SSB":
            height, bend = (.30 + .70 * loud, .75) if loud is not None else (.72, .75 + .30 * math.sin(TAU * .2 * t))
        elif kind == "FM":
            bend = .92 * say * float(ease(a / 5))
        elif kind == "MORSE":
            if a < .5:
                letters = "".join(ch for ch in c.text.upper() if ch in MORSE)[:12] or "COLDBRICKS"
                self.tones, self.done = keyed(letters, min(15.0 / max(keyed(letters, 1.0)[1][-1][0], 1), .17))
            height = float(any(x <= a - 1.2 < y for x, y in getattr(self, "tones", ())))
        self.turn += (self.BASE + bend) * self.dt
        self.fast += (4.6 + 3.0 * bend) * self.dt
        if t < self.log[-1][0] - 1:                                                        # around again
            self.log = deque([(e[0] - self.LOOP, *e[1:]) for e in self.log], 190)
        self.log.append((t, self.turn, height, sign_, n, bend, self.fast))
        h = np.array(self.log).T
        then = t - np.clip(X - 24, 0, None) / self.SPEED                                   # what this key shows left the transmitter a while ago
        turn, tall, side, what, pitch = (np.interp(then, h[0], h[k]) for k in range(1, 6))
        what = h[4][np.clip(np.searchsorted(h[0], then), 0, len(h[0]) - 1)].astype(int)
        crest = .5 + .5 * np.sign(side) * np.cos(TAU * turn)
        body = np.clip((tall * 66 + 9 - np.abs(Y - 122)) / 15, 0, 1) * np.clip(tall * 5, 0, 1)
        tint = np.array([rgb(self.COLOR[p[1]]) for p in self.PARTS])[what]
        bent = what == 4
        if bent.any():                                                                     # high notes are pink, low ones are blue
            k = np.clip(.5 + pitch / 1.9, 0, 1)[:, None]
            tint = np.where(bent[:, None], (1 - k) * rgb("#0838FF") + k * rgb("#FF2AA0") + (1 - np.abs(2 * k - 1)) * rgb("#00C8C0") * .6, tint)
        other = (what == 2) & (side < 0)
        tint = np.where(other[:, None], rgb("#2060FF"), tint)
        out = paint(.018 * np.ones(N), rgb("#3040FF")) + (IS_KEY * body * crest ** 1.5)[:, None] * tint
        now = rgb(self.COLOR[kind])
        out[IS_BAR] = np.where(X[IS_BAR][:, None] < 200, now * (.10 + .55 * height * (.5 + .5 * math.cos(TAU * self.turn))), now * .12)
        out[IS_LOGO] = now * (.10 + .85 * height)                                          # the logo is the antenna
        beta = 5.3 * float(ease((a - 7) / 15)) if kind == "FM" else 0.0
        self.info = dict(CARRIER="nothing said, full power", AM="louder is taller", DSB="the carrier is gone, and it still talks", SSB="half of that is a copy. Leave it out",
                         FM="the carrier is empty: everything is in the sidebands" if abs(beta - 2.405) < .22 else "always the same height. It only bends", MORSE="on, off, and patience")[kind]
        if a < 2.2:
            return out, big(kind, "highway", 11 if len(kind) < 7 else 9, .95 * there(a, 0, 2.2, .3))
        if kind == "MORSE":
            sent = "".join(ch for when, ch in getattr(self, "done", ()) if when <= a - 1.2)
            keyline = .85 * height * gauss(V - 13, .8) * (np.abs(U - 33.5) < 16)
            return out, np.maximum(stamp(NOTHING.copy(), sign(sent[-10:]), (LW - sign(sent[-10:]).shape[1]) / 2, 2, .95) if sent else NOTHING, keyline)
        if kind == "FM" and a > 7 or kind in ("AM", "DSB", "SSB") and a > 8:                # what a spectrum analyzer shows
            if kind == "FM":
                lines_ = {k: abs(bessel(k, beta)) for k in range(-6, 7)}
            else:
                m = np.clip(.5 + .5 * say, .1, 1)
                lines_ = dict(AM={0: 1.0, -2: .5 * m, 2: .5 * m}, DSB={-2: .8 * abs(say), 2: .8 * abs(say)}, SSB={2: .8 * height})[kind]
            lid = .16 * (V == 13)
            for k, tall_ in lines_.items():
                lid = np.maximum(lid, np.clip(tall_ * 13 - (13 - V) + .5, 0, 1) * (np.abs(U - 33.5 - 4.4 * k) < 1) * (.95 if k else 1))
            return out, lid
        at = t - (67.5 - np.arange(LW + 1)) / 26
        y = 7 - 6.3 * np.interp(at, h[0], h[2]) * np.interp(at, h[0], h[3]) * np.cos(TAU * np.interp(at, h[0], h[6]))
        lo, hi = np.minimum(y[:-1], y[1:]), np.maximum(y[:-1], y[1:])
        return out, np.clip(1.1 - np.maximum(np.maximum(lo - V, V - hi), 0) * 1.1, 0, 1) * .92


# ---- in tune ----------------------------------------------------------------------------------------------
class Harmony(Glow):
    """Every voice sends out rings. As long as they are a little off, the pattern crawls and flickers; the closer they get, the slower, and then it stands still."""
    name, tag, accent, LOOP = "HARMONY", "voices drift into tune: the wobble gets slower, and slower, and stops. Then a note rings that nobody sings", rgb("#FFC040"), 99.0
    EACH, LOCK = 33.0, 17.0
    CHORDS = (((2, 3), "3:2", "a fifth"), ((4, 5, 6), "4:5:6", "a major chord"), ((4, 5, 6, 7), "4:5:6:7", "a barbershop seventh"))
    PLACE = {2: ((96, 128), (306, 128)), 3: ((66, 140), (201, 92), (336, 140)), 4: ((56, 146), (150, 92), (252, 92), (346, 146))}
    COLOR = np.array([rgb(h) for h in ("#FF2408", "#FF9A00", "#18D888", "#6A38FF")])

    def off(self, a, voice):
        """How many turns a voice is away from where it belongs. It gets there on time, and from then on it stands."""
        return -(11 + 3.0 * voice) * max(1 - a / self.LOCK, 0) ** 2 * (1 if voice % 2 else -.8) * (voice > 0)

    def draw(self, t, c):
        t %= self.LOOP
        k, a = int(t // self.EACH), t % self.EACH
        ratio, label, what = self.CHORDS[k]
        n = len(ratio)
        ring = float(ease((a - self.LOCK + .4) / 2.4) * (1 - ease((a - self.EACH + 3.6) / 2.2)))
        live = ease((a - np.arange(n) * 1.6) / 1.6) * (1 - ease((a - self.EACH + 2.0) / 1.7))
        out = np.zeros((N, 3))
        sides = np.zeros((N, 3))
        for j, (x, y) in enumerate(self.PLACE[n]):
            r = np.hypot(X - x, (Y - y) * 1.15)
            wave = 118 * ratio[0] / ratio[j]
            rings = .5 + .5 * np.cos(TAU * (r / wave - self.off(a, j)) )
            tint = self.COLOR[j if n > 2 else 3 * j]
            shape = np.exp(-(r / (138 - 14 * n)) ** 1.8)
            out = out + paint(live[j] * shape * (.07 + .93 * rings ** 2) * IS_KEY, tint)
            sides = sides + paint(live[j] * np.exp(-r / 160) * .5 * (.5 + .5 * math.cos(TAU * self.off(a, j))), tint)
        breath = .90 + .10 * math.sin(t * 1.1)
        out = over(np.clip(out * (1 - .12 * ring), 0, 1), paint(ring * breath * .20 * np.exp(-(np.hypot((X - 201) / 2.4, Y - 118) / 34) ** 2) * IS_KEY, rgb("#FFB840")))
        out[IS_BAR] = np.clip(sides[IS_BAR] + rgb("#FFC868") * .50 * ring * breath, 0, 1)
        out[IS_LOGO] = rgb("#FFE0A0") * (.05 + (.40 + .27 * k) * ring * breath)                # the logo is the note nobody sings
        beat = 2 * max(1 - a / self.LOCK, 0) / self.LOCK * (11 + 3.0 * (n - 1))
        self.info = f"a little off: {beat:.1f} beats a second" if a < self.LOCK - 3 and beat > .3 else "slower, and slower" if a < self.LOCK else f"{label}, {what}" + (". That fifth voice is nobody" if k == 2 else "")
        s = np.linspace(0, TAU, 520, endpoint=False)
        top, low = ratio[-1], ratio[0]
        g = math.gcd(top, low)
        u, v = 33.5 + 29 * np.sin(low // g * s + TAU * self.off(a, n - 1) + .9), 7 - 6.2 * np.sin(top // g * s)
        lid = np.zeros((LH, LW))
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        for di, dj, w in ((0, 0, (1 - u + i) * (1 - v + j)), (1, 0, (u - i) * (1 - v + j)), (0, 1, (1 - u + i) * (v - j)), (1, 1, (u - i) * (v - j))):
            np.add.at(lid, (np.clip(j + dj, 0, LH - 1), np.clip(i + di, 0, LW - 1)), w)
        lid = np.clip(lid * .62, 0, 1) * float(live[-1])
        say = there(a, self.LOCK + 1.2, self.LOCK + 7, .6)
        return out, np.clip(lid * (1 - .85 * say) + big(label, "highway", 11, .95 * say), 0, 1)


SIGNALS = (BaldMountain, TowerLights, GraveyardCab, AmRadio, FmRadio, Modulation, Harmony)
