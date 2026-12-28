"""The arena, and you are at the lighting desk. Ten rigs. The screen edge of the keyboard is the truss over the stage, your palms are the crowd.
The lid shows the same rig to the people on the other side of it.

What is real about them:
  Moving heads   Clay Paky Sharpy: a beam of at most 3.8 degrees, 540 degrees of pan in 2.45 s. So a head never jumps: it speeds up, travels and brakes.
  Strobes        Martin Atomic 3000: up to 30 flashes a second, and its own programs: ramp up, ramp down, random, lightning, spikes, blinder.
  Tungsten       Blinders and PAR cans. A filament takes a moment to get hot and longer to cool, and on the way down it goes amber, then red. It has
                 next to no blue in it until it is white hot, so under a blue gel it comes on last and goes out first.
  ACLs           Aircraft landing lights, 28 volts. Four in series make 112 volts, so they go straight on American mains, and when one dies all four go dark.
  Wristbands     Infrared, painted over the crowd like any other wash light. Taylor Swift, 2015: 50,000 a night, half on beats 1 and 3, half on 2 and 4.
  Pyramid        After Martin Phillips' for Daft Punk, 2006: a pyramid of LED screens in a lattice of light tubes.
117 lamps with three colors and 810 white ones make 1,161 channels: this laptop is three DMX universes.

Every rig keeps its own tempo when nothing plays. When music plays, its real kicks take over; nobody guesses a tempo (Beat, Scene.hears).
Strobes: many heads, one at a time, so it looks like thirty a second while no spot flashes more than three times a second. Whole-board hits: three a second at most.
"""
from functools import lru_cache
import math
import numpy as np
from lights.geometry import IS_BAR, IS_KEY, IS_LOGO, LH, LW, N, U, V, X, Y
from lights.pixels import Sparks, big, captions, disc, ease, hue, lines
from lights.brush import ANG, fbm, gauss, ICE, noise, paint, ramp, rgb, TAU, WARM, WHITE
from lights.shows.base import Scene
from lights.shows.aircraft import PUNCH, over
from lights.shows.mind import ENTER, ERASE, LAMP
from lights.shows.more import edge

ACROSS = np.clip((X - 27) / 349, 0, .9999)                  # 0 at the left end of the keys, 1 at the right
ROW = np.abs(Y[:, None] - np.array([60, 78, 94, 113, 131, 151, 169])).argmin(1)     # 0 is the short row on top, 6 the space bar
TUNGSTEN = [(0, (0, 0, 0)), (.18, (.10, .004, 0)), (.4, (.50, .07, 0)), (.62, (.94, .30, .02)), (.80, (1, .62, .20)), (.90, (1, .82, .50)), (1, (1, .95, .80))]
GAP = .345                                                  # real seconds between two hits of the whole rig: never more than three in a second


class Beat:
    """The clock of a show: its own tempo in a quiet room, the real kicks when music plays."""

    def __init__(self, bpm, deaf=False):
        self.every, self.deaf = 60 / bpm, deaf
        self.n, self.age, self.go, self.power, self.left = -1, 9.0, 0.0, 1.0, 0.0      # beats so far, seconds since the last one, beats as a smooth number
        self.since, self.seen, self.kick, self.heard = 9.0, None, 99.0, False

    def step(self, c):
        """True on a beat."""
        an, hit, power = None if self.deaf else c.audio, False, 1.0
        self.age, self.since, self.kick, self.go, self.left = self.age + c.dt, self.since + c.real, self.kick + c.real, self.go + c.dt / self.every, self.left - c.dt
        if an is not None:
            if self.seen is not None and an.kicks != self.seen:
                self.heard = self.heard or self.kick < 1.6      # two kicks close together: that is music, not a door
                hit, power, self.kick = self.heard, float(an.kick_power), 0.0
            self.seen = an.kicks
        self.heard = self.heard and self.kick < 2.5             # they stopped the drums: carry on alone
        if self.left <= 0:
            self.left = max(self.left + self.every, 0)
            hit = hit or not self.heard
        if not hit or self.since < GAP:
            return False
        self.n, self.age, self.since, self.power = self.n + 1, 0.0, 0.0, power
        return True

    def env(self, tau):
        """1 on the beat, dying away."""
        return self.power * math.exp(-self.age / tau)

    def part(self):
        """How far we are into this beat, 0..1."""
        return min(self.age / self.every, 1.0)


class Heads:
    """Motors. TOP is 540 degrees in 2.45 s; they reach it in a quarter of a second and brake in time."""
    TOP, PUSH = math.radians(540 / 2.45), math.radians(900)

    def __init__(self, at):
        self.at = np.array(at, float)
        self.v = np.zeros(len(self.at))

    def step(self, aim, dt):
        for _ in range(max(math.ceil(dt / .012), 1)):
            d = dt / max(math.ceil(dt / .012), 1)
            gap = aim - self.at
            want = np.sign(gap) * np.minimum(np.minimum(np.abs(gap) * 14, np.sqrt(1.6 * self.PUSH * np.abs(gap))), self.TOP)
            self.v = np.clip(self.v + np.clip(want - self.v, -self.PUSH * d, self.PUSH * d), -self.TOP, self.TOP)
            self.at = self.at + self.v * d
        return self.at


class Filament:
    """Tungsten: hot in a moment, cold in a while."""

    def __init__(self, n, up=.055, down=.24):
        self.heat, self.up, self.down = np.zeros(n), up, down

    def step(self, drive, dt):
        self.heat = self.heat + (drive - self.heat) * (1 - np.exp(-dt / np.where(np.asarray(drive) > self.heat, self.up, self.down)))
        return self.heat


def rays(px, py, x0, y0, ang, wide, spread=0.0):
    """Straight beams on every lamp: (lamps..., beams). Angle 0 goes down the board toward you, + leans right."""
    dx, dy = np.asarray(px)[..., None] - x0, np.asarray(py)[..., None] - y0
    s, c = np.sin(ang), np.cos(ang)
    along = dx * s + dy * c
    return np.exp(-((dx * c - dy * s) / (wide + spread * np.maximum(along, 0))) ** 2) * (along > -wide)


def full(out):
    """More light than a lamp has stays colored instead of going white."""
    return out / np.maximum(out.max(-1, keepdims=True), 1)


UP = 14.6 - V                                               # height above the stage floor, for beams that shoot up the lid


class Rig(Scene):
    """What all of them share: a beat, some haze in the air, and a tour stop long enough to see the whole show."""
    hears, BPM, LOOP = True, 126, 45.0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.beat, self.frame = Beat(self.BPM), 0
        self.haze, self.lhaze = np.full(N, .5), np.full((LH, LW), .5)
        self.own = self.rng.random(N)

    def air(self, t):
        """Haze drifts slowly, so a third of the frames is plenty."""
        if self.frame % 3 == 0:
            self.haze = fbm(X / 62 - t * .22, Y / 40, t * .28)
        elif self.frame % 3 == 1:
            self.lhaze = fbm(U / 11 - t * .3, V / 5, t * .3)
        self.frame += 1
        return .62 + .76 * self.haze, .62 + .76 * self.lhaze


class Beams(Rig):
    """Twelve narrow beams over the stage: fan, cross, wave, wipers, scissors, one point, a search, and the ballyhoo."""
    name, tag, accent, BPM = "BEAMS", "twelve moving heads with real motors: they travel, they never jump", rgb("#50C0FF"), 126
    HOMES, LHOMES, SIDE, I = np.linspace(30, 372, 12), np.linspace(51.5, 15.5, 12), np.linspace(-1, 1, 12), np.arange(12)      # the lid sees them from behind
    LOOKS = [(rgb(a), rgb(b)) for a, b in (("#F4F8FF", "#1830FF"), ("#FF0A28", "#FF0A28"), ("#00D8FF", "#0050FF"), ("#F4F8FF", "#F4F8FF"),
                                             ("#FF10B0", "#2020FF"), ("#FFA010", "#FF2800"), ("#10FF48", "#00B0FF"), ("#7A20FF", "#FF1880"))]
    SAID = "the fan", "crossed", "a wave", "wipers", "scissors", "everyone on one spot", "slow search", "ballyhoo"

    def __init__(self, seed=None):
        super().__init__(seed)
        self.heads, self.dice = Heads(self.SIDE * .4), self.SIDE

    def aim(self, look, go, bar):
        s, i = self.SIDE, self.I
        return (s * (.70 + .38 * math.sin(go * TAU / 16)), -s * (.95 + .30 * math.sin(go * TAU / 16)), .70 * np.sin(go * TAU / 8 + i * .55), np.full(12, .72 * math.sin(go * TAU / 8)),
                np.where(i % 2, .62, -.62) * (1 if bar % 2 else -1), np.arctan2(201 + 150 * math.sin(go * TAU / 16) - self.HOMES, 104.0),
                .55 * np.sin(go * TAU / 32 + i * 2.4), self.dice)[look]

    def step(self, c):
        b, hit, (air, lair) = self.beat, self.beat.step(c), self.air(c.t)
        look, n, p = b.n // 8 % 8, b.n, b.env(.26)
        if hit and n % 2 == 0:
            self.dice = self.rng.uniform(-1.15, 1.15, 12)
        ang = self.heads.step(self.aim(look, b.go, n // 4), c.dt)
        i = self.I
        dim = (.62 + .38 * p, .30 + .70 * (np.abs(i - 5.5).astype(int) == 5 - n % 6), .62 + .38 * np.sin(b.go * TAU / 2 - i * .55), .78 + .22 * p,
               np.where(i % 2 == n % 2, 1, .22), .72 + .28 * p, .50 + .30 * np.sin(b.go * TAU / 8 + i * 1.7), np.where((i + n) % 3 == 0, .35, 1))[look] * np.ones(12)
        a, z = self.LOOKS[look]
        color = np.where((i % 2)[:, None], z, a)
        beam = rays(X, Y, self.HOMES, 40, ang, 8.6, .022) * dim
        lens = gauss(np.hypot(X[:, None] - self.HOMES, (Y[:, None] - 58) * .8), 11) * dim
        out = (beam * (1.08 - (Y - 50)[:, None] / 330) * air[:, None] + .7 * lens) @ color
        out = full(out * 1.15) + paint((.035 + .05 * self.haze + .05 * p) * (1 - np.clip(out.max(1), 0, 1)), z * .5 + rgb("#1828FF") * .5)
        up = rays(U, UP, self.LHOMES, 0, -ang * .95, .62, .012) * dim
        lid = (up * lair[..., None]).max(-1) * 1.05 + (V == 14) * gauss((U - 15.5) % 3.27 - 1.6, 1.2) * .2
        self.info = self.SAID[look]
        return edge(out, .16 + .84 * p, a if n % 2 else z), lid


class Lasers(Rig):
    """Three watts of green and its friends, drawn in smoke."""
    name, tag, accent, BPM = "LASERS", "fans, a tunnel, liquid sky. You only see them because of the smoke", rgb("#10FF40"), 132
    R, G, B, K = rgb("#FF0A00"), rgb("#00FF20"), rgb("#1418FF"), rgb("#00F0FF")          # 638, 520 and 450 nm, and two of them together
    PLAN = 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5                # four beats each
    SAID = "the fan", "the tunnel", "liquid sky: one flat sheet of light, and smoke rolling through it", "two cannons", "the scanner draws a wave", "walls of light"

    def step(self, c):
        b, _, (air, lair) = self.beat, self.beat.step(c), self.air(c.t)
        look, n, go, p = self.PLAN[b.n // 4 % len(self.PLAN)], b.n, b.go, b.env(.22)
        gain = .74 + .26 * p
        if look == 0:
            open_, i = .30 + .70 * (.5 - .5 * math.cos(go * TAU / 16)), np.arange(13)
            ang, on = (i - 6) / 6 * 1.32 * open_ + .16 * math.sin(go * TAU / 12), np.where((i + n) % 4 == 0, .12, 1.0)
            out = paint((rays(X, Y, 201, 24, ang, 6.6, .012) * on).max(-1) * air, self.G if n // 8 % 2 == 0 else self.K)
            lid = (rays(U, V, 33.5, -2.5, -ang, .52, .012) * on).max(-1) * lair
        elif look == 1:
            swirl = 1 + .09 * np.sin(3 * ANG + go * 1.2)
            r, d = np.hypot(X - 201, (Y - 113) * 1.25) * swirl, np.hypot(U - 33.5, (V - 7) * 2.3)
            out, lid = np.zeros((N, 3)), np.zeros((LH, LW))
            for k in range(4):
                q = (go / 8 + k / 4) % 1
                out += paint(gauss(r - 12 - 205 * q ** 1.4, 8 + 7 * q) * min(q * 5, 1) * air, self.K if k % 2 else self.G)
                lid = np.maximum(lid, gauss(d - 2 - 37 * q ** 1.4, .8 + 1.0 * q) * min(q * 5, 1) * lair)
        elif look == 2:
            def sheet(x, y, thin):                          # a cut through smoke: thin bright edges, everything else dark
                q = fbm(x + go * .07, y - go * .12, go * .10)
                return np.maximum(gauss(q - .46, thin), .7 * gauss(q - .62, thin)) + .10 * np.clip(q * 3 - 1.2, 0, 1)
            out = paint(sheet(X / 80, Y / 52, .042), self.G) + paint(.75 * sheet(X / 80 + 9, Y / 52 + 4, .030), self.K)
            lid = sheet(U / 14, V / 7.5, .026)
        elif look == 3:
            i, sway = np.arange(6), .13 * math.sin(go * TAU / 8)
            ang = 1.60 + .105 * i + sway                    # up and across from the bottom corners
            out = paint((rays(X, Y, -30, 176, ang, 7, .008) * np.where((i + n) % 3 == 0, .2, 1)).max(-1) * air, self.R) \
                + paint((rays(X, Y, 432, 176, -ang, 7, .008) * np.where((i + n) % 3 == 1, .2, 1)).max(-1) * air, self.B)
            tilt = 1.34 - .16 * np.arange(4) + sway
            lid = np.maximum(rays(U, UP, 11, -1, tilt, .5, .01).max(-1), rays(U, UP, 56, -1, -tilt, .5, .01).max(-1)) * lair
        elif look == 4:
            f, lf = X / 47 + go * TAU / 4, U / 6.3 - go * TAU / 4
            out = np.zeros((N, 3))
            for s, shift in ((1, 0), (-1, .5)):
                off = np.abs(Y - 113 - s * 46 * np.sin(f)) / np.hypot(1, 46 / 47 * np.cos(f))
                out += hue((ACROSS + go / 8 + shift) % 1) * (gauss(off, 9) * air)[:, None]
            lid = np.maximum(*(gauss(np.abs(V - 7 - s * 5.6 * np.sin(lf)) / np.hypot(1, 5.6 / 6.3 * np.cos(lf)), .62) for s in (1, -1))) * lair
        else:
            at = go * 26 * (1 if n // 4 % 2 else -1)
            wall = (X - 201 + .30 * (Y - 113) - at) % 76 - 38
            out = paint(gauss(wall, 8) * air, rgb("#FF10D0") if n % 2 else rgb("#F0F4FF")) + paint(gauss((X - 201 - .30 * (Y - 113) + at) % 114 - 57, 7) * air * .8, self.B)
            lid = np.maximum(gauss((U - 33.5 + .4 * (V - 7) + at / 5.2) % 12 - 6, .62), .7 * gauss((U - 33.5 - .4 * (V - 7) - at / 5.2) % 17 - 8.5, .62)) * lair
        self.info = self.SAID[look]
        glow = full(out * gain) + paint(.03 + .04 * self.haze, self.G * .4 + self.B * .6)
        return edge(glow, .10 + .90 * p, (self.G, self.K, self.G, self.R if n % 2 else self.B, hue(go / 8 % 1), rgb("#FF10D0"))[look]), np.clip(lid * gain, 0, 1)


@lru_cache(None)
def _eights():
    """Eight blinders of eight lamps on the lid: which fixture each light belongs to, and how much of a lamp it is."""
    at = 2 + 4.267 * np.arange(16)                          # sixteen across and four down, three LEDs each, with a dark line between
    k = np.abs(U[..., None] - at).argmin(-1)
    x, y = np.abs(U - np.rint(at[k])), np.abs((V % 4) - 1)
    lamp = np.where((x > 1) | (y > 1), 0, np.where((x == 1) & (y == 1), .5, 1.0))
    return 7 - k // 2, lamp                                 # seen from the other side, so the row runs the other way


class Blinders(Rig):
    """Eight eight-lites pointed at your face. Watch the color when they go out: white, amber, red, gone."""
    name, tag, accent, BPM = "BLINDERS", "eight-lites at your face: tungsten that dies amber, then red", rgb("#FFC070"), 96
    FIX = (ACROSS * 8).astype(int)
    PLAN = "swell", "hits", "run", "hits", "halves", "swell", "open", "hits"
    SAID = dict(swell="faders coming up...", hits="on the one", run="down the line", halves="odds and evens", open="from the middle out")

    def __init__(self, seed=None):
        super().__init__(seed)
        self.lamps = Filament(8)

    def step(self, c):
        b, _, i = self.beat, self.beat.step(c), np.arange(8)
        n, plan = b.n, self.PLAN[b.n // 8 % 8]
        if plan == "swell":
            drive = np.full(8, min(((n % 8 + b.part()) / 7.4) ** 1.7, 1)) * (n % 8 < 7 or b.age < .1)
        elif plan == "hits":
            drive = np.full(8, float(n % 2 == 0 and b.age < .13))
        elif plan == "run":
            drive = (i == int(b.go * 2) % 8) * 1.0
        elif plan == "halves":
            drive = (i % 2 == n % 2) * (b.age < .20) * 1.0
        else:
            drive = (np.abs(i - 3.5).astype(int) == n % 4) * (b.age < .24) * 1.0
        heat = self.lamps.step(np.maximum(drive, .27), c.dt)    # preheat: dimmers never let them go quite cold
        h = np.clip(heat[self.FIX] * (.93 + .07 * self.own), 0, 1)
        out = ramp(h, TUNGSTEN) + paint(.035 + .10 * heat.mean() * (1 - h), rgb("#FF3A08"))
        self.punch = 1 + PUNCH * np.clip((h - .72) / .28, 0, 1)[:, None] * IS_KEY[:, None]
        fix, lamp = _eights()
        lh = heat[fix]
        self.info = self.SAID[plan]
        return edge(out, heat.mean() ** 1.6 * .95 + .03, rgb("#FFB468")), lamp * (.04 + .96 * lh ** 1.9) + (1 - lamp) * .14 * lh ** 3


class Parcans(Rig):
    """1984: a hundred cans with gels in them, chasing, and four sets of aircraft landing lights for the chorus."""
    name, tag, accent, BPM = "PAR CANS 1984", "a hundred cans with gels, and real aircraft landing lights for the chorus", rgb("#FF8A10"), 124
    COL = (ACROSS * 17).astype(int)
    GEL = (COL // 2 + ROW // 2) % 4
    GELS, LAZY = np.array([(1, 0, .015), (1, .36, 0), (0, 1, .09), (.02, .07, 1)]), np.array([1.35, 1.6, 2.0, 2.8])       # red, amber, green, blue: the bluer, the later
    PLAN = "color", "chase", "acl", "climb", "duel", "close", "acl", "chase"
    SETS, TILT = np.array([66., 156., 246., 336.]), np.array([-.32, -.11, .11, .32])
    SAID = dict(color="one color at a time", chase="the chase", climb="up the stage", duel="warm against cold", close="from the ends in", acl="aircraft landing lights, 28 volts, four in series")

    def __init__(self, seed=None):
        super().__init__(seed)
        self.cans, self.acl, self.dead, self.was = Filament(N, .06, .19), Filament(4, .05, .17), None, None

    def step(self, c):
        b, _, (air, lair) = self.beat, self.beat.step(c), self.air(c.t)
        n, s, plan = b.n, int(b.go * 2), self.PLAN[b.n // 8 % 8]
        if plan != self.was:                                # every so often a lamp burns out, and takes its three friends with it
            self.was, self.dead = plan, int(self.rng.integers(4)) if plan == "acl" and self.rng.random() < .3 else None
        col, row, gel = self.COL, ROW, self.GEL
        drive = dict(color=gel == n % 4, chase=(col + row // 2) % 4 == s % 4, climb=row == 6 - s % 7, duel=(gel < 2) == (n % 2 == 0),
                     close=np.abs(col - 8) == 8 - s % 9, acl=(gel == n // 2 % 4) * .85)[plan] * 1.0
        if plan in ("chase", "climb", "close", "color"):    # a chase runs over a wash, not over nothing
            drive = np.maximum(drive, .42 * (gel == ((n + 1) if plan == "color" else n // 8 + 1) % 4))
        heat = self.cans.step(drive, c.dt)
        on = np.zeros(4)
        if plan == "acl":
            on = np.array([1.0 if n % 8 >= 6 or k == n % 4 or k == 3 - n % 4 else 0.0 for k in range(4)])
            if self.dead is not None:
                on[self.dead] = 0
        acl = self.acl.step(on, c.dt)
        out = self.GELS[gel] * (heat ** self.LAZY[gel])[:, None] * .96 + paint(.028 + .02 * self.haze, rgb("#FF3010"))
        tilt = self.TILT[:, None] + .20 * np.sin(b.go * TAU / 16 + np.arange(4)) + np.array([.25, .08, -.08, -.25])
        beam, lid = np.zeros(N), np.zeros((LH, LW))
        for k in range(4):
            if acl[k] > .02:
                beam = np.maximum(beam, rays(X, Y, self.SETS[k], 40, tilt[:, k], 8, .03).max(-1) * acl[k] ** 1.6)
                lid = np.maximum(lid, rays(U, V, 67 - (self.SETS[k] - 27) / 349 * 67, .5, -1.25 * tilt[:, k], .50, .008).max(-1) * acl[k] ** 1.6 * lair)
        beam = np.clip(beam * (.75 + .5 * self.haze), 0, 1) * IS_KEY
        self.punch = 1 + .8 * beam[:, None]
        top = np.array([heat[(col == k) & (row < 4)].mean() for k in range(17)])[::-1]
        floor = np.array([heat[(col == k) & (row >= 4)].mean() if ((col == k) & (row >= 4)).any() else 0 for k in range(17)])[::-1]
        k = np.clip(U / 4, 0, 16).astype(int)
        for at, h in ((1.2, top), (12.8, floor)):           # the truss above, the floor cans below
            lid = np.maximum(lid, disc(np.hypot((U + .5) % 4 - 2, V - at), 1.55, .9) * (.05 + .95 * np.clip(h[k] * 1.9, 0, 1) ** 1.5))
        lid = np.maximum(lid, .10 * (np.abs(V - 1.2) < .6))
        self.info = "one lamp burned out, so all four went dark: they are wired in series" if self.dead is not None else self.SAID[plan]
        lead = self.GELS[(n if plan == "color" else n // 2) % 4]
        return edge(over(np.clip(out, 0, 1), paint(beam, rgb("#FFF2DC"))), .10 + .85 * b.env(.24), lead), np.clip(lid, 0, 1)


class Atomic(Rig):
    """Twelve 3,000-watt strobes in a dark room, on their own built-in programs. What stays for a moment is the ghost in your eye."""
    name, tag, accent, BPM = "ATOMIC STROBES", "twelve 3,000-watt strobes on their factory programs", rgb("#E8F0FF"), 126
    ZONE = np.minimum((ACROSS * 6).astype(int), 5) + 6 * (Y > 118)
    LU0, LV0 = np.array([61.5 - 11.2 * k for k in range(6)] + [50.5 - 6.8 * k for k in range(6)]), np.array([3.4] * 6 + [11.2] * 6)
    FLARE = np.stack([np.clip(1.5 * gauss(np.hypot((U - u) * .92, (V - v) * 1.15), 2.7), 0, 1) for u, v in zip(LU0, LV0)], -1)
    PLAN = "ramp up", "hit", "random", "lightning", "ramp down", "spikes", "ramp up", "blinder", "random", "pairs"
    GHOSTS = dict(zip(("ramp up", "ramp down", "hit", "random", "lightning", "spikes", "blinder", "pairs"), map(rgb, ("#5A18FF", "#5A18FF", "#8010FF", "#0838FF", "#4420FF", "#00607A", "#FF3A00", "#C00858"))))
    NEAR = {z: [y for y in range(12) if y != z and abs(z % 6 - y % 6) <= 1] for z in range(12)}

    def __init__(self, seed=None):
        super().__init__(seed)
        self.last, self.long, self.power = np.full(12, 9.0), np.full(12, .034), np.ones(12)      # each strobe: seconds since it fired, for how long, how hard
        self.due, self.queue, self.ghost, self.was, self.order, self.warm = 0.0, [], np.zeros(12), None, list(range(12)), 0.0

    def fire(self, zones, power=1.0, long=.034):
        for z in zones:
            self.last[z], self.power[z], self.long[z] = 0.0, power, long

    def ready(self, among=range(12)):
        """The ones that have rested long enough. No spot flashes more than three times in a second."""
        return [z for z in among if self.last[z] > GAP]

    def step(self, c):
        b, hit, real, r = self.beat, self.beat.step(c), c.real, self.rng
        n, plan = b.n, self.PLAN[b.n // 8 % len(self.PLAN)]
        self.last = self.last + real
        if plan != self.was:
            self.was, self.due, self.queue = plan, 0.0, []
            self.order = list(r.permutation(12)) if plan == "ramp down" else [0, 1, 2, 3, 4, 5, 11, 10, 9, 8, 7, 6]
        k = (n % 8 + b.part()) / 8
        self.due -= real
        if plan in ("ramp up", "ramp down"):                # one after the other, faster and faster: 3 flashes a second, then 26
            if self.due <= 0:
                z = self.order[0]
                if self.last[z] > GAP:
                    self.order = self.order[1:] + [z]
                    self.fire([z], .75 + .25 * k)
                self.due = 1 / (3 + 23 * (k if plan == "ramp up" else 1 - k) ** 1.6)
        elif plan == "hit":
            if hit and n % 2 == 0:
                self.fire(range(12), 1.0, .05)
        elif plan == "random" or plan == "spikes":
            if self.due <= 0 and (free := self.ready()):
                self.fire([int(r.choice(free))], 1.0, .034 if plan == "random" else .02)
                self.due = .064 + float(r.exponential(.018 if plan == "random" else .14))      # never two at once, or the room as a whole would flicker
        elif plan == "lightning":
            if self.due <= 0:
                if not self.queue:                          # a strike: one corner of the room, two to five flickers, then nothing for a while
                    z = int(r.integers(12))
                    self.queue = [z] + [int(q) for q in r.permutation(self.NEAR[z])[:int(r.integers(1, 5))]]
                z = self.queue.pop(0)
                if self.last[z] > GAP:
                    self.fire([z], float(r.uniform(.55, 1)), float(r.uniform(.02, .05)))
                self.due = float(r.uniform(.045, .11)) if self.queue else float(r.uniform(.35, 1.3))
        elif plan == "pairs":
            if hit:
                self.fire([(0, 5, 6, 11), (1, 4, 7, 10), (2, 3, 8, 9)][n % 3], 1.0, .045)
        elif hit and n % 4 == 0:                            # blinder: continuous, with the lamp's own automatic fade
            self.warm = 1.0
        self.warm *= math.exp(-real / .55)
        light = np.where(self.last < self.long, 1.0, np.exp(-(self.last - self.long).clip(0) / .016)) * self.power
        light = np.maximum(light, self.warm)
        self.ghost = np.maximum(self.ghost * math.exp(-real / .42), light)
        white = light[self.ZONE] * IS_KEY * (.94 + .06 * self.own)
        out = paint(self.ghost[self.ZONE] ** 1.5 * .62 * (.7 + .3 * self.own) + .045 + .05 * noise(X / 60, Y / 40, c.t * .4), self.GHOSTS[plan])
        self.punch = 1 + PUNCH * white[:, None]
        self.info = dict(random="random flash", hit="single flash, all twelve", pairs="four at a time", blinder="blinder, with the automatic fade").get(plan, plan)
        out = over(out, paint(white, rgb("#F2F7FF")))
        return edge(out, .04 + .55 * self.ghost.mean() + .4 * light.mean(), self.GHOSTS[plan] * .6 + WHITE * .4), np.clip((self.FLARE * (light + .10 * self.ghost)).max(-1) + .02, 0, 1)


def _heart(x, y, soft):
    """1 inside a heart about two across, point down, with a rim that is `soft` wide. Two circles and a wedge, so the notch survives on 17 keys."""
    x = np.abs(x)
    lobe = .56 - np.hypot(x - .50, y - .30)
    wedge = np.where(y < .30, (1.05 * np.clip((y + 1.06) / 1.36, 0, None) ** .82 - x) * .8 + np.minimum(y + 1.06, 0), -9)      # and nothing below the point
    return np.clip(np.maximum(lobe, wedge) / soft + .5, 0, 1)


class Wristbands(Rig):
    """Lights off, and the crowd is the show. Everybody has one, and the desk paints them like any other wash."""
    name, tag, accent, BPM = "50,000 WRISTBANDS", "the crowd is the light show", rgb("#FF50C8"), 104
    D, LD, LANG = np.hypot(X - 201, (Y - 34) * 1.1), np.hypot(U - 33.5, (V + 3) * 2.2), np.arctan2((V - 7) * 2.2, U - 33.5)
    PLAN = "rings", "halves", "wave", "heart", "spiral", "yellow", "stars"
    SAID = dict(rings="rings out from the stage", halves="half of them on one and three, the others on two and four", wave="the wave", heart="a heart, all the way across", spiral="round and round",
                yellow="and it was all yellow", stars="everyone on their own")

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.rings, self.lown, self.shade, self.lshade, self.on, self.lon = [], r.random((LH, LW)), r.uniform(.72, 1, N), r.uniform(.55, 1, (LH, LW)), np.zeros((N, 3)), np.zeros((LH, LW))

    def step(self, c):
        b, hit = self.beat, self.beat.step(c)
        n, go, plan = b.n, b.go, self.PLAN[max(b.n, 0) // 16 % len(self.PLAN)]
        self.rings = [(age + c.dt, h) for age, h in self.rings if age < 1.5]
        want, lwant = np.zeros((N, 3)), np.zeros((LH, LW))
        if plan == "rings":
            if hit:
                self.rings.append((0.0, n * .13 % 1))
            for age, h in self.rings:
                late = age - .05 * self.own
                want += hue(h) * (gauss(self.D - 20 - 300 * late, 28))[:, None]
                lwant = np.maximum(lwant, gauss(self.LD - 3 - 48 * (age - .05 * self.lown), 3.4))
        elif plan == "halves":
            a, z, e = hue(n // 8 * .21 % 1), hue((n // 8 * .21 + .45) % 1), b.env(.34)
            mine, theirs = self.own < .5, self.lown < .5
            want = np.where((mine == (n % 2 == 0))[:, None], (a if n % 2 == 0 else z) * e, 0)
            lwant = (theirs == (n % 2 == 0)) * e * .9
        elif plan == "wave":
            crest = lambda x, w: sum(gauss(x - ((go / 6 + k / 2) % 1 * 1.6 - .3), w) for k in (0, 1))      # as one leaves the hall the next is halfway
            want = hue((go / 20 + ACROSS * .35) % 1) * (crest(ACROSS, .14) + .10)[:, None]
            lwant = crest(1 - (U + .5) / 68, .11) + .06
        elif plan == "heart":
            size = 1 + .13 * b.env(.20)
            inside, linside = _heart((X - 201) / (74 * size), (120 - Y) / (60 * size), .20), _heart((U - 33.5) / (8.6 * size), (7.4 - V) / (7.2 * size), .14)
            want = paint(inside, rgb("#FF0A30")) + paint((1 - inside) * (.20 + .12 * np.sin(go * TAU / 4 + self.own * TAU)), rgb("#3010FF"))
            lwant = linside + (1 - linside) * .07 * (1 + np.sin(go * TAU / 4 + self.lown * TAU))
        elif plan == "spiral":
            turn = ANG / TAU + self.D / 330 - go / 8
            want = hue(turn % 1) * ((.5 + .5 * np.cos(turn * TAU * 2)) ** 1.6 * .95 + .05)[:, None]
            lwant = (.5 + .5 * np.cos((self.LANG / TAU + self.LD / 62 + go / 8) * TAU * 2)) ** 2.4 * .9
        elif plan == "yellow":
            up = ease((n % 16 + b.part()) / 5)
            want = paint(up * (.52 + .48 * (.5 + .5 * np.sin(go * TAU / 3 + self.own * 50)) ** 3), rgb("#FFB000"))
            lwant = up * (.30 + .70 * (.5 + .5 * np.sin(go * TAU / 3 + self.lown * 50)) ** 3)
        else:
            want = hue(self.own * 7 % 1) * ((.5 + .5 * np.sin(go * TAU / 5 + self.own * 90)) ** 7)[:, None]
            lwant = (.5 + .5 * np.sin(go * TAU / 5 + self.lown * 90)) ** 9
        k = 1 - math.exp(-c.dt / .035)                      # an LED in a rubber band: quick on, a little softer off
        self.on = np.where(want > self.on, self.on + (want - self.on) * k, self.on + (want - self.on) * (1 - math.exp(-c.dt / .11)))
        self.lon = np.where(lwant > self.lon, self.lon + (lwant - self.lon) * k, self.lon + (lwant - self.lon) * (1 - math.exp(-c.dt / .11)))
        self.info = self.SAID[plan]
        out = self.on * self.shade[:, None] + paint(np.full(N, .025), rgb("#3040FF"))
        side = self.on[IS_KEY].mean(0)
        return edge(full(out), 1.0, np.clip(side * 1.5 + .02, 0, 1)), self.lon * self.lshade


def _lattice(x, n):
    """Triangles from the top down. x and n in cells, the apex at 0: which row, which one, does it point up, and how far to the nearest tube."""
    p, q = (n + x) / 2, (n - x) / 2
    i, j, k = np.floor(p), np.floor(q), np.floor(n)
    return i, j, k, i + j == k, np.minimum(np.minimum(np.abs(p - np.rint(p)), np.abs(q - np.rint(q))) * 2, np.abs(n - np.rint(n)))


class Pyramid(Rig):
    """A pyramid of screens with somebody inside it, in a lattice of light tubes."""
    name, tag, accent, BPM = "THE PYRAMID", "a pyramid of screens in a lattice of light tubes", rgb("#FF2A18"), 123
    KI, KJ, KK, UPWARD, TUBE = _lattice((X - 201) / 33, (Y - 48) / 32.5)
    IN = IS_KEY & (KI >= 0) & (KJ >= 0) & (KK < 4)
    LX, LN = (U - 33.5) / 5.05, (V + .3) / 3.72
    LI, LJ, LK, LUPWARD, _ = _lattice(LX, LN)
    LIN = (LI >= 0) & (LJ >= 0)
    LINE = np.maximum(np.maximum(*(gauss(np.abs(p - 2 * np.rint(p / 2)) / np.hypot(1 / 5.05, 1 / 3.72), .62) for p in (LN + LX, LN - LX))), gauss(np.abs(LN - np.rint(LN)) * 3.72, .55))
    PLAN = "wake", "rise", "checker", "eye", "sides", "white", "rise", "eye"
    SAID = dict(wake="it is waking up", rise="from the floor to the top", checker="every other triangle", eye="the eye", sides="left, right", white="everything")

    def step(self, c):
        b = self.beat
        b.step(c)
        n, go, p, plan = b.n, b.go, b.env(.25), self.PLAN[b.n // 8 % 8]
        I, L = self.IN, self.LIN
        red, white, gold = rgb("#FF0800"), rgb("#FFF4EC"), rgb("#FFA008")
        r, lr = np.hypot(X - 201, (Y - 120) * 1.3), np.hypot(U - 33.5, (V - 8.6) * 1.9)
        if plan == "wake":                                  # only the tubes, a heartbeat, and a red glow inside
            face, lface = paint(I * (.10 + .55 * p * gauss(r, 60)), red), L * .32 * p * gauss(lr, 12)
        elif plan == "rise":
            up = 3 - n % 4
            face = paint(I * (self.KK == up) * (.35 + .65 * p), white if n // 4 % 2 else gold) + paint(I * (self.KK > up) * .45, red)
            lface = L * ((self.LK == up) * (.35 + .55 * p) + (self.LK > up) * .22)
        elif plan == "checker":
            on = self.UPWARD == (n % 2 == 0)
            face, lface = paint(I * on * (.45 + .55 * p), red) + paint(I * ~on * .55 * (1 - .5 * p), white), L * np.where(self.LUPWARD == (n % 2 == 0), .25 + .55 * p, .05)
        elif plan == "eye":
            q = r / 92 - go / 4
            face = hue(q % 1) * (I * (.35 + .65 * (.5 + .5 * np.cos(q * TAU * 2)) ** 1.5))[:, None]
            lface = L * (.5 + .5 * np.cos((lr / 13 - go / 2) * TAU)) ** 2 * .75
        elif plan == "sides":
            left = (self.KI < self.KJ) if n % 2 else (self.KI > self.KJ)
            lleft = (self.LI > self.LJ) if n % 2 else (self.LI < self.LJ)
            face, lface = paint(I * left * (.40 + .60 * p), rgb("#1840FF")) + paint(I * ~left * .30, red), L * np.where(lleft, .25 + .5 * p, .05)
        else:
            face, lface = paint(I * (.70 + .30 * p), white), L * (.34 + .50 * p)
        run = (np.abs(self.KI - self.KJ) + self.KK + int(go * 2)) % 5 == 0                                  # light running through the tubes outside
        lrun = (np.abs(self.LI - self.LJ) + self.LK + int(go * 2)) % 5 == 0
        tint = dict(wake=red, rise=red, checker=gold, eye=hue((go / 16) % 1), sides=rgb("#1840FF"), white=red)[plan]
        tube = IS_KEY * ~I * (.10 + .20 * gauss(self.TUBE, .30) + .52 * run)
        frame = I * gauss(np.minimum(np.abs(np.abs(X - 201) - (Y - 48) / 32.5 * 33), 40), 11) * .55         # its two long edges
        out = over(np.clip(face, 0, 1), paint(frame * (.5 + .5 * p), red)) + paint(tube, tint)
        lid = np.maximum(lface, self.LINE * np.where(L, .62 + .38 * p, .12 + .34 * lrun))
        self.info = self.SAID[plan]
        return edge(full(out), .12 + .85 * p, tint), lid


class Phones(Rig):
    """The slow one. One spotlight, one singer, and everybody's phone in the air."""
    name, tag, accent, BPM, LOOP = "PHONES UP", "the slow one: one spotlight, and ten thousand phones", rgb("#A8C8FF"), 66, 60.0

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        spot = lambda nx, ny, x, y, jx, jy: np.array([(a + r.uniform(-jx, jx), b + r.uniform(-jy, jy)) for a in np.linspace(*x, nx) for b in np.linspace(*y, ny)])
        self.keys_, self.top = spot(8, 3, (40, 364), (100, 168), 15, 8), spot(15, 5, (2, 65), (3.4, 13.4), 2.6, 1.5)
        self.each, self.leach = r.uniform(.70, 1, len(self.keys_)), r.uniform(.40, 1, len(self.top))
        self.late, self.llate = r.uniform(-.5, .5, len(self.keys_)), r.uniform(-.5, .5, len(self.top))

    def step(self, c):
        b = self.beat
        b.step(c)
        go = b.go
        chorus = ease((go % 40 - 22) / 5) * (1 - ease((go % 40 - 36) / 4))
        out_ = ease(go / 6)                                 # they come out one by one
        up = np.clip(out_ * 1.6 - (self.each - .70) * 2, 0, 1)
        sway = 15 * np.sin(go * TAU / 4 + self.late + self.keys_[:, 0] / 260)
        near = np.exp(-(((X[:, None] - self.keys_[:, 0] - sway) ** 2 + ((Y[:, None] - self.keys_[:, 1]) * 1.15) ** 2) / 10 ** 2)) * IS_KEY[:, None]
        lamp = (near / near.max(0) ** .7 * self.each * up).max(1)       # always one key fully lit, handed on to the next as it sways
        wash = .24 + .20 * noise(X / 80, Y / 60, go / 14)
        cold, gold = rgb("#0A18E0"), rgb("#FF4600")
        out = paint(wash, cold) * (1 - chorus) + paint(wash * 1.45, gold) * chorus
        x = 201 + 64 * math.sin(go * TAU / 28)
        pool = IS_KEY * np.clip(1.3 * gauss(np.hypot((X - x) * .8, (Y - 66) * 1.05), 24), 0, 1)
        shaft = IS_KEY * gauss(X - x, 34) * np.clip(1 - (Y - 66) / 90, 0, 1) * (Y > 60) * .20 * (.6 + .8 * noise(X / 30, Y / 20, go / 5))
        out = over(np.clip(out, 0, 1), paint(np.clip(pool * .95 + shaft, 0, 1), rgb("#FFD9A0")))
        lamp = np.clip(lamp * 1.15, 0, 1)
        out = out * (1 - lamp)[:, None] + paint(lamp, rgb("#DCE8FF") * (1 - chorus) + rgb("#FFF0C8") * chorus)
        lup = np.clip(ease(go / 6) * 1.6 - (self.leach - .35), 0, 1)
        lsway = 1.7 * np.sin(go * TAU / 4 + self.llate - self.top[:, 0] / 22)
        close = .55 + .05 * self.top[:, 1]                  # the front of the crowd is closer
        across, down = (np.exp(-((np.arange(n)[:, None] - at) / (.55 + .45 * close)) ** 2) for n, at in ((LW, self.top[:, 0] + lsway), (LH, self.top[:, 1])))
        lid = (down[:, None] * across * (self.leach * lup * close)).max(-1)
        self.info = "the chorus" if chorus > .4 else "everyone sways left, everyone sways right"
        side = cold * (1 - chorus) + gold * chorus
        return edge(out, .30 + .45 * chorus + .08 * math.sin(go * TAU / 4), side), np.clip(lid * 1.12 + .05 * chorus, 0, 1)


class Drop(Rig):
    """One minute of a headliner, on timecode: a verse, a build that never seems to end, one beat of nothing, and the drop."""
    name, tag, accent, BPM, LOOP, hears = "THE DROP", "one minute on timecode: verse, build, one beat of nothing, and then", rgb("#FF2060"), 128, 60.0, False
    LOOKS = [(rgb(a), rgb(b)) for a, b in (("#FF1040", "#FFFFFF"), ("#10A0FF", "#FF10B0"), ("#FF7A00", "#FF0820"), ("#20FF60", "#A020FF"))]
    HOMES, LHOMES = np.linspace(42, 360, 8), np.linspace(51, 16, 8)
    SIDE = np.linspace(-1, 1, 8)
    ZONE = np.minimum((ACROSS * 6).astype(int), 5)

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.beat = Beat(self.BPM, deaf=True)
        self.heads, self.dice, self.kb, self.top = Heads(self.SIDE * .3), self.SIDE, Sparks(260), Sparks(170)
        self.hop, self.zone, self.lamps, self.fired = np.full(6, 9.0), 0, Filament(1, .035, .20), {}
        self.tall, self.last = r.uniform(.5, 1, 14), -1

    def once(self, name, now):
        """True the first time this beat comes by."""
        if self.fired.get(name) == now:
            return False
        self.fired[name] = now
        return True

    def step(self, c):
        b, hit, r, dt = self.beat, self.beat.step(c), self.rng, c.dt
        air, lair = self.air(c.t)
        at, lap = b.go % 128, int(b.go // 128)
        build, drop = np.clip((at - 32) / 31, 0, 1) * (at < 64), at >= 64
        dark, q = 63 <= at < 64, at - 64
        tail = 1 - ease((at - 122) / 6)                     # the last bar and a half: hand it back
        p = b.env(.22)
        if hit and b.n % 2 == 0:
            self.dice = r.uniform(-1.1, 1.1, 8)
        a, z = self.LOOKS[int(q // 16) % 4] if drop else (rgb("#1830FF"), rgb("#7A18FF"))
        hot = a if drop else ramp(build, [(0, a), (.4, rgb("#E010C0")), (.8, rgb("#FF1838")), (1, rgb("#FF5030"))])

        # the hopping flash: a snare roll in light. Twice as fast every eight beats, six places taking turns
        self.hop = self.hop + c.real
        rate = 0 if at < 32 or dark else 1 if at < 40 else 2 if at < 48 else 4 if at < 56 else 8 if at < 63 else 4 if tail == 1 else 0
        if rate and int(at * rate) != self.last:
            self.last = int(at * rate)
            self.zone = (self.zone + (1 if not drop else int(r.integers(1, 6)))) % 6
            if self.hop[self.zone] > GAP:
                self.hop[self.zone] = 0.0
        flash = np.where(self.hop < .032, 1.0, np.exp(-(self.hop - .032).clip(0) / .02))

        aim = self.dice if drop and tail == 1 else self.SIDE * (.75 + .25 * math.sin(b.go * TAU / 16)) * (1 - build) + .12 * math.sin(b.go * TAU / 2) * build
        ang = self.heads.step(aim, dt)
        dim = 0.0 if dark else .45 + .15 * p if not drop and build == 0 else .55 + .45 * build if not drop else (.75 + .25 * p) * (.45 + .55 * tail)
        tint = np.where((np.arange(8) % 2)[:, None], z, a) if drop else np.tile(hot * (1 - build ** 5) + WHITE * build ** 5, (8, 1))
        beam = rays(X, Y, self.HOMES, 40, ang, 9.5, .02) * dim * air[:, None]
        base = paint((.06 + .10 * self.haze + .07 * p + .10 * build) * (not dark), hot)
        out = full(base * (1 - .5 * np.clip(beam.max(1), 0, 1))[:, None] + beam @ tint)
        if build > 0 and not dark:                          # the riser: light climbs from the crowd to the truss
            climb = np.clip((Y - (178 - 128 * build)) / 22, 0, 1)
            out = over(out, paint(IS_KEY * climb * (.10 + .50 * build ** 2), ramp(build, [(0, rgb("#7A10FF")), (.35, rgb("#FF10A0")), (.75, rgb("#FF1420")), (1, WHITE)])))
        white = flash[self.ZONE] * (.35 + .65 * (build if not drop else .55)) * IS_KEY * (Y < 140)

        if drop and self.once("boom", lap):
            k = 150
            self.kb.add(k, r.uniform(30, 372, k), 60, r.normal(0, 90, k), r.uniform(-20, 170, k), r.uniform(1.2, 3.4, k), hue(r.random(k)))
            self.top.add(100, r.uniform(4, 63, 100), 0, r.normal(0, 7, 100), r.uniform(1, 9, 100), r.uniform(1, 2.8, 100))
        if q >= 32 and self.once("more", lap):
            k = 110
            self.kb.add(k, r.uniform(30, 372, k), 60, r.normal(0, 70, k), r.uniform(0, 120, k), r.uniform(1.2, 3.2, k), hue(r.random(k)))
        self.kb.step(dt, 45, 1.3), self.top.step(dt, 4, .8)
        heat = float(self.lamps.step(np.array([1.0 if drop and tail == 1 and b.n % 2 == 0 and b.age < .07 else 0.0]), dt)[0])
        out = np.maximum(out, ramp(np.full(N, heat * .9), TUNGSTEN) * IS_KEY[:, None])

        jet, fire = np.zeros(N), np.zeros(N)
        beat16 = q % 16 if drop and tail == 1 else 99
        for start, xs, kind in ((0, (62, 155, 247, 340), "co2"), (8, (108, 201, 294), "flame"), (12, (62, 340), "flame")):
            k = (beat16 - start) * b.every
            if 0 <= k < (.95 if kind == "co2" else .75):
                h = 178 - Y
                for x in xs:
                    puff = gauss(X - x, 9 + h * (.17 if kind == "co2" else .07)) * np.clip((k * 700 - h) / 26, 0, 1) * np.clip(1.25 - k * 1.45, 0, 1) * (.55 + .55 * noise(X / 9, Y / 12 + c.t * 14, c.t * 5))
                    jet, fire = (np.maximum(jet, puff), fire) if kind == "co2" else (jet, np.maximum(fire, puff))
        jet, fire = np.clip(jet * 1.2, 0, 1) * IS_KEY, np.clip(fire * 1.5, 0, 1) * IS_KEY
        out = out * (1 - .85 * np.maximum(jet, fire))[:, None] + paint(jet * .95, ICE) + ramp(fire, [(0, (0, 0, 0)), (.3, (.7, .05, 0)), (.65, (1, .38, 0)), (1, (1, .85, .35))])
        ring = 0.0
        if 0 <= q < 3:
            s = q * b.every
            ring = gauss(np.hypot(X - 201, (Y - 60) * 1.2) - s * 430, 44) * math.exp(-s / .5) + math.exp(-s / .20)
        white = np.clip(white + ring, 0, 1) * IS_KEY
        self.punch = 1 + PUNCH * np.maximum(white, max(heat - .7, 0))[:, None]
        out = over(np.clip(out + self.kb.keys(8) * 1.1, 0, 1), paint(white, rgb("#F4F8FF")))
        if dark:
            out = paint(np.where(np.arange(N) == LAMP[0x29], .8, 0.0), rgb("#FF0000"))       # one little red light at the back of the room
        out = edge(out, 0.0 if dark else (.15 + .85 * p) * (.4 + .6 * tail) if drop else .10 + .35 * p + .4 * build, a if b.n % 2 else z)

        up = (rays(U, UP, self.LHOMES, 0, -ang * .95, .66, .012) * lair[..., None]).max(-1) * dim
        lid, jump = up, (max(math.sin(b.part() * math.pi), 0) if drop else .35 * p) * (not dark)
        lflash = flash[np.clip(5 - (U / 11.34).astype(int), 0, 5)] * gauss((U % 11.34) - 5.6, 3.4) * gauss(V - 3, 3)
        lid = np.maximum(lid, lflash * (.3 + .6 * (build if not drop else .6)))
        for k in range(14):                                 # people
            u, v = 14 + 3 * k, 13 - round(2.4 * jump * self.tall[k])
            for du, dv, g_ in ((0, 0, 1), (0, 1, .6), (-1, -1 if jump > .3 else 1, .75), (1, -1 if jump > .3 else 1, .75)):
                if 0 <= v + dv < LH:
                    lid[v + dv, u + du] = max(lid[v + dv, u + du], g_ * (.30 + .5 * jump + .2 * build)) * (not dark)
        if 60 <= at < 63 and captions():
            lid = np.maximum(lid * .25, big(str(int(63 - at)), "impact", 14) * (.35 + .65 * p))
        elif dark:
            lid = lid * 0
        elif 0 <= q < 3:
            s = q * b.every
            lid = np.maximum(np.maximum(lid, math.exp(-s / .22)), gauss(np.hypot(U - 33.5, (V - 7) * 1.6) - s * 62, 3) * math.exp(-s / .5))
        lid = np.maximum(lid, heat ** 2 * .35)
        self.info = "one beat of nothing" if dark else "THE DROP" if drop and q < 6 else "hands up" if drop else f"the build: {63 - int(at)} beats" if build > 0 else "verse"
        return out, np.clip(lid + self.top.lid(), 0, 1)


class Desk(Rig):
    """The keyboard is the lighting desk and the arena is yours. Leave it alone for a while and it runs the show by itself."""
    name, tag, accent, keys, game = "YOU RUN THE BOARD", "1-9 call the rigs, letters aim a beam, space blinds the crowd, Enter is GO", rgb("#30FF90"), True, True
    CUES = Beams, Lasers, Blinders, Parcans, Atomic, Wristbands, Pyramid, Phones, Drop
    NUMBERS = [LAMP[0x1E + n] for n in range(9)]            # 1 to 9
    COLORS = [LAMP[0x3A + n] for n in range(12)]            # F1 to F12
    PALETTE = [rgb(h) for h in ("#FFFFFF", "#FF0010", "#FF4A00", "#FFB000", "#C8FF00", "#00FF20", "#00FFA8", "#00C0FF", "#0820FF", "#7A10FF", "#FF10D0", "#FF1060")]
    SPACE, TAB, LEFT, RIGHT = LAMP[0x2C], LAMP[0x2B], LAMP[0xE1], LAMP[0xE5]
    DESK = NUMBERS + COLORS + [ENTER, ERASE, SPACE, TAB, LEFT, RIGHT]
    FIRE = sorted(set(np.flatnonzero(IS_KEY & (Y > 100)).tolist()) - set(DESK))

    def __init__(self, seed=None):
        super().__init__(seed)
        self.seed, self.rigs, self.cue, self.old, self.mix, self.called = seed, {}, 0, None, 1.0, 9.0
        self.flash, self.color, self.pick = np.zeros(N), 0, np.zeros((N, 3))
        self.blind, self.push, self.rest = Filament(1, .05, .26), 0.0, 9.0
        self.jets, self.hop, self.due, self.idle, self.black = [], np.full(12, 9.0), 0.0, 99.0, 1.0

    def rig(self, k):
        if k not in self.rigs:
            self.rigs[k] = self.CUES[k](self.seed)
        return self.rigs[k]

    def call(self, k):
        self.cue, self.mix, self.called = k % 9, 0.0, 0.0

    def step(self, c):
        b, hit, r = self.beat, self.beat.step(c), self.rng
        hits, held = [i for i in c.hits if IS_KEY[i]], set(c.held)
        self.idle = 0.0 if hits or held else self.idle + c.real
        demo = self.idle > 10
        if demo:                                            # nobody at the desk: it is on tape
            hits, held = [], set()
            if hit and b.n % 16 == 0:
                hits = [ENTER]
            elif hit and b.n % 16 in (6, 7, 14) or hit and r.random() < .25:
                hits = [int(k) for k in r.choice(self.FIRE, int(r.integers(1, 4)), replace=False)]
            elif hit and b.n % 16 == 15:
                hits = [self.SPACE]
        self.called, self.rest = self.called + c.real, self.rest + c.real
        for i in hits:
            if i in self.NUMBERS:
                self.call(self.NUMBERS.index(i))
            elif i in self.COLORS:
                self.color = self.COLORS.index(i)
            elif i == ENTER:
                self.call(self.cue + 1)
            elif i in (self.LEFT, self.RIGHT):
                self.jets = self.jets[-5:] + [(0.0, 84 if i == self.LEFT else 318)]
            elif i in self.FIRE:
                self.flash[i], self.pick[i] = 1.0, self.PALETTE[self.color]
        out, lid = self.rig(self.cue).step(c)
        out, lid, punch = np.clip(out, 0, 1), np.clip(lid, 0, 1), self.rig(self.cue).punch * np.ones((N, 1))
        if self.mix < 1 and self.old is not None:
            self.mix = min(self.mix + c.real / .3, 1)
            w = ease(self.mix)
            out, lid = self.old[0] * (1 - w) + out * w, self.old[1] * (1 - w) + lid * w
        if self.mix >= 1 or self.old is None:
            self.old, self.mix = (out, lid), 1.0

        down = [i for i in held if i in self.FIRE]          # a flash button: on while you hold it, gone when you let go
        self.flash = self.flash * math.exp(-c.dt / .16)
        for i in down:
            self.flash[i], self.pick[i] = max(self.flash[i], .92), self.PALETTE[self.color]
        for i in np.flatnonzero(self.flash > .02):
            x0 = 201 + (X[i] - 201) * .55
            ang = math.atan2(X[i] - x0, Y[i] - 40)
            beam = rays(X, Y, x0, 40, np.array([ang]), 8.5)[..., 0] * (Y < Y[i] + 8) * .8 + 1.2 * gauss(np.hypot(X - X[i], Y - Y[i]), 13)
            a = np.clip(beam * self.flash[i], 0, 1) * IS_KEY
            out = out * (1 - a)[:, None] + self.pick[i] * a[:, None]
            punch = np.maximum(punch, 1 + PUNCH * a[:, None])
            u = 67 - (x0 - 27) / 349 * 67
            lid = np.maximum(lid, rays(U, UP, u, 0, np.array([-ang * 1.4]), .8, .02)[..., 0] * self.flash[i])

        if self.SPACE in hits and self.rest > GAP:          # the blinder: hold it and it stays
            self.push, self.rest = .12, 0.0
        self.push = max(self.push - c.real, .02 if self.SPACE in held and self.push > 0 else 0.0)
        heat = float(self.blind.step(np.array([1.0 if self.push > 0 else 0.0]), c.dt)[0])
        if heat > .01:
            glow = ramp(np.full(N, heat), TUNGSTEN)
            out, punch = np.maximum(out * (1 - .6 * heat), glow), np.maximum(punch, 1 + PUNCH * max(heat - .7, 0) / .3 * IS_KEY[:, None])
            lid = np.maximum(lid, _eights()[1] * heat ** 2.1)

        self.hop, self.due = self.hop + c.real, self.due - c.real
        if self.TAB in held and self.due <= 0:              # strobes, one place at a time
            free = np.flatnonzero(self.hop > GAP)
            if len(free):
                self.hop[int(r.choice(free))] = 0.0
            self.due = .07
        shot = np.where(self.hop < .034, 1.0, np.exp(-(self.hop - .034).clip(0) / .016))
        if shot.max() > .02:
            out, lid = over(out, paint(shot[Atomic.ZONE] * IS_KEY, WHITE)), np.maximum(lid, (Atomic.FLARE * shot).max(-1))
            punch = np.maximum(punch, 1 + PUNCH * shot[Atomic.ZONE][:, None])

        self.jets = [(age + c.dt, x) for age, x in self.jets if age < 1]
        for age, x in self.jets:                            # CO2
            h = 178 - Y
            puff = IS_KEY * np.clip(1.2 * gauss(X - x, 10 + h * .20) * np.clip((age * 700 - h) / 26, 0, 1) * np.clip(1.25 - age * 1.35, 0, 1) * (.6 + .5 * noise(X / 9, Y / 12 + c.t * 14, c.t * 5)), 0, 1)
            out = out * (1 - .85 * puff)[:, None] + paint(puff * .95, ICE)
            lu = 67 - (x - 27) / 349 * 67
            lid = np.maximum(lid, gauss(U - lu, 1.2 + UP * .28) * np.clip((age * 60 - UP) / 2, 0, 1) * np.clip(1.25 - age * 1.35, 0, 1))
        self.black = max(self.black - c.real / .03, 0) if ERASE in held else min(self.black + c.real / .08, 1)
        out, lid = out * self.black, lid * self.black

        # the desk itself: its buttons glow so you can find them, whatever the arena does
        def button(i, color, level):
            out[i] = color * level
            punch[i] = 1
        for k, i in enumerate(self.NUMBERS):
            button(i, rgb("#20FF60") if k == self.cue else rgb("#FF8A00"), .95 if k == self.cue else .26)
        for k, i in enumerate(self.COLORS):
            button(i, self.PALETTE[k], .95 if k == self.color else .34)
        button(ENTER, rgb("#20FF60"), .45 + .45 * b.env(.2)), button(ERASE, rgb("#FF0000"), .5)
        self.punch = punch
        if self.called < 1.0 and self.called > .02 and not demo and captions():
            lid = lid * .2 + lines(f"CUE {self.cue + 1}")
        self.info = f"cue {self.cue + 1}: {self.CUES[self.cue].name}" + ("  (running by itself: press anything)" if demo else "  |  1-9 rigs, F-keys color, letters aim, space blinders, tab strobes, shift CO2, backspace blackout, enter GO")
        return out, lid


STAGE = (Desk, Beams, Lasers, Blinders, Parcans, Atomic, Wristbands, Pyramid, Phones, Drop)
