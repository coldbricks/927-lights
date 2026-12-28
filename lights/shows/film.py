"""Films. The GPU ray-traced or simulated them once (bake/), and every light in every frame is the average of
hundreds of rays. Playing one back costs almost nothing."""
from functools import cached_property
import math
import numpy as np
from lights.geometry import HERE, LH, LW, LID_MASK, LID_U, LID_V, LU, LV, N, U, V, X, Y
from lights.brush import gauss, paint, rgb, VIOLET
from lights.pixels import may
from lights.shows.base import Scene


class Film(Scene):
    FILE = ""

    def __init__(self, seed=None):
        super().__init__(seed)
        with np.load(HERE.parent / "films" / f"{self.FILE}.npz") as z:
            self.reel = {k: z[k] for k in z.files}
        self.keys_, self.lid_, self.fps = self.reel["keys"], self.reel["lid"], float(self.reel["fps"])

    @cached_property
    def upright(self):
        """The lid once more, shot level with the laptop: the whole 15 x 68 grid, so FLIP LID works too. Read when first wanted."""
        with np.load(HERE.parent / "films" / f"{self.FILE}_level.npz") as z:
            return {k: z[k] for k in z.files}

    def frame(self, t, level=False):
        """The film at time t, looping: keys (117, 3) and lid (15, 68), smooth between frames."""
        f = t * self.fps % len(self.keys_)
        a = int(f)
        b, w = (a + 1) % len(self.keys_), (f - a) / 255
        k, l = self.keys_, self.upright["lid"] if level else self.lid_
        l = l[a] * (1 / 255 - w) + l[b] * w
        if level:
            lid = l.reshape(LH, LW)
        else:
            lid = np.zeros((LH, LW))
            lid[LID_V, LID_U] = l
        return k[a] * (1 / 255 - w) + k[b] * w, lid

    def step(self, c):
        return self.frame(c.t, c.level)


class Lake(Film):
    name, tag, accent, FILE, LOOP, can_level = "SACANDAGA", "real sunset physics over the lake, then the Milky Way", rgb("#FF7A28"), "lake", 72, True


class Above(Film):
    """A night flight over a thunderstorm. The clouds are film; the lightning is live. Each of eight storm cells ahead was
    rendered as its own layer of light, so a flash here lights the real 3D cloud around it, and no two minutes match."""
    name, tag, accent, FILE, LOOP, can_level = "ABOVE THE STORM", "night flight over 3D clouds, live lightning inside them", VIOLET, "above", 64, True
    EDGE = np.array([.30, .20, 1.0])                        # light that bounced through a lot of cloud
    CORE = np.array([.92, .82, 1.0])

    def __init__(self, seed=None):
        super().__init__(seed)
        self.fk, self.fl, self.tilt = self.reel["flashk"], self.reel["flashl"], False
        self.now, self.at = 0.0, 0.0                        # the lightning keeps real time, whatever the speed slider does to the film
        self.wait, self.fires, self.sprites, self.quiet = .5, [], [], 14.0

    @staticmethod
    def cells(t):
        """Kilometers ahead for each of the eight layers."""
        s = np.arange(8)
        return (s + 8 * np.ceil((t + 1.2 - (s + .5) * 2) / 16) + .5) * 2 - t

    def layer(self):
        """Which picture of the flash layers belongs to this moment of the film."""
        return int(self.at * self.fps / 2) % len(self.fk)

    def fire(self, t, s, power, again=()):
        """Light goes off in cell s. Far cells look small, so the camera opens up for them: every strike gets to be seen."""
        f = self.layer()
        k, l = (self.fk[f, s] / 255.) ** 2, (self.fl[f, s] / 255.) ** 2
        l = l[LID_MASK.ravel()] if len(l) == LID_MASK.size else l       # count only what the lid can show
        self.fires.append((t, s, power * .95 / (float(np.sort(k)[-6]) + .07), power * .95 / (float(np.sort(l)[-30]) + .07), power, list(again)))

    def strike(self, t):
        r, ahead = self.rng, self.cells(self.at % 64)
        ok = [int(s) for s in np.argsort(ahead) if 2.4 < ahead[s] < 16]
        kind = r.random()
        if kind < .16 and len(ok) > 4:                      # one cell sets off the next: light runs across the whole system
            run = ok[::-1] if r.random() < .6 else ok
            for n, s in enumerate(run[:int(r.integers(4, 7))]):
                self.fire(t + n * r.uniform(.10, .17), s, r.uniform(.5, .9))
        else:
            s = ok[int(r.integers(len(ok)))]
            power = r.uniform(.25, .7) if kind < .66 else r.uniform(1.0, 1.8)
            self.fire(t, s, power, np.cumsum(r.uniform(.07, .22, int(r.integers(0, 4)))))
            if power > 1 and ahead[s] > 7 and self.quiet <= 0:                          # a red sprite, far above the cloud, a blink after the big one
                self.sprites, self.quiet = [(t + .09, s, float(r.integers(1000)))], r.uniform(22, 50)
        self.wait = r.uniform(.12, .5) if r.random() < .30 else float(np.clip(r.lognormal(math.log(1.5), .8), .45, 9))

    def step(self, c):
        if c.level != self.tilt:                            # the switch was flipped: other pictures of the same storm
            self.tilt, self.fl, self.fires, self.sprites = c.level, self.upright["flashl"] if c.level else self.reel["flashl"], [], []
        self.at, self.now = c.t, self.now + c.real
        self.wait -= c.real
        self.quiet -= c.real
        t = self.now
        if self.wait <= 0:
            self.strike(t)
        out, lid = self.frame(c.t, c.level)
        f = self.layer()
        k, l = np.zeros(N), np.zeros(self.fl.shape[-1])
        self.fires = [q for q in self.fires if t - q[0] < 1.3]
        for t0, s, gk, gl, power, again in self.fires:
            a = t - t0
            if a < 0:
                continue
            # bright at once, then it dies away; return strokes make it shiver without ever going dark in between
            e = .62 * math.exp(-a / .10) + .38 * math.exp(-a / .34) + sum(.30 * math.exp(-(a - b) / .06) for b in again if a > b)
            e *= min(a / .02, 1)
            wash = .10 * max(power - .9, 0) * e             # the big ones light the whole deck of cloud a little
            k += (self.fk[f, s] / 255.) ** 2 * gk * e + wash
            l += (self.fl[f, s] / 255.) ** 2 * gl * e + wash * .6
        if self.fires:                                      # add light to light, not number to number
            hot = np.clip(k * .85, 0, 1)[:, None] ** 1.5
            out = (1 - (1 - np.clip(out, 0, 1) ** 1.8) * np.exp(-2.6 * k[:, None] * (self.EDGE * (1 - hot) + self.CORE * hot))) ** (1 / 1.8)
            where = slice(None) if c.level else (LID_V, LID_U)
            lid[where] = (1 - (1 - lid[where] ** 1.6) * np.exp(-2.0 * (l.reshape(LH, LW) if c.level else l))) ** (1 / 1.6)
        for t0, s, who in self.sprites:
            a = t - t0
            if 0 <= a < .7:
                self.sprite(out, lid, s, a, who, c.level)
        return out, lid

    def sprite(self, out, lid, s, a, who, level=False):
        """A jellyfish of red light 80 km up. Real ones last a few hundredths of a second; this one is polite enough to wait for you."""
        fade = min(a / .03, 1) * math.exp(-a / .22)
        at = float((self.fk[0, s] * 0 + X).mean()) + (who % 100 - 50) * 1.6
        d = np.abs(X - at)
        head = gauss(d, 26) * np.clip((96 - Y) / 30, 0, 1)
        arms = gauss((X - at) % 17 - 8.5, 5) * gauss(d, 34) * np.clip((112 - Y) / 40, 0, 1) * .6
        out += paint((head + arms) * fade * 1.3, (1.0, .06, .10))
        # level, it hangs in the open sky at the left end, right above the horizon
        u, lu, lv = (19 + (at - 201) / 25, LU, LV + 9.5) if level else (33.5 + (at - 201) / 5.6, U, V)
        w = np.abs(lu - u)
        lid += (gauss(np.hypot(w, (lv - 1.5) * 1.6), 3.6) * (lv < 4) + gauss((lu - u) % 3 - 1.5, .7) * (w < 6) * (lv >= 3) * (lv < 8) * (1 - (lv - 3) / 6) * .7) * fade


class Event(Film):
    name, tag, accent, FILE, LOOP = "EVENT HORIZON", "light bent by the gravity of a black hole, worked out ray by ray. Then you fall in", rgb("#FF8A18"), "hole", 57


class Orbit(Film):
    name, tag, accent, FILE, LOOP, can_level = "ORBIT", "out the space station's window, over NASA's real city lights", rgb("#FFB040"), "orbit", 64, True


class Diamond(Film):
    name, tag, accent, FILE, LOOP = "DIAMOND", "2 billion light paths, 73 facets: the keys catch the sparkle", rgb("#C8E4FF"), "diamond", 60


class Powder(Film):
    name, tag, accent, FILE, LOOP = "COLOR BOMB", "colored powder explodes in slow motion in simulated 3D air", rgb("#FF0A78"), "powder", 60


class Jupiter(Film):
    name, tag, accent, FILE, LOOP = "JUPITER", "the Great Red Spot rolls through your rows. Lid = telescope", rgb("#FF5A18"), "jupiter", 64


class Nebula(Film):
    name, tag, accent, FILE, LOOP = "PILLARS", "a flight through a cloud where stars are being born", rgb("#FF1E78"), "nebula", 66


class Eve(Film):
    name, tag, accent, FILE, LOOP, can_level = "CHRISTMAS EVE", "a tree full of colored bulbs through a very fast lens, snow", rgb("#20FF50"), "eve", 72, True


class Koi(Film):
    name, tag, accent, FILE, LOOP = "KOI POND", "sunlight through real waves, five koi, drifting petals", rgb("#FF5020"), "koi", 72


class Totality(Film):
    name, tag, accent, FILE, LOOP = "TOTALITY", "a total eclipse: sunset on every horizon, stars at noon", rgb("#FF8A30"), "totality", 78


class Chrome(Film):
    name, tag, accent, FILE, LOOP = "LIQUID CHROME", "seven blobs of mercury in a neon-lit studio", rgb("#B8D0FF"), "chrome", 66


class Prism(Film):
    name, tag, accent, FILE, LOOP = "DARK SIDE", "a white beam, a glass prism, six colors for six rows", rgb("#8CB8FF"), "prism", 64


class Slit(Film):
    name, tag, accent, FILE, LOOP = "BEYOND THE INFINITE", "the light corridor from 2001, at full speed", rgb("#FF30A0"), "slit", 72


class Neon(Film):
    name, tag, accent, FILE, LOOP, can_level = "NEON RAIN", "neon signs mirrored in a wet street, torn up by raindrops", rgb("#FF14A0"), "neon", 60, True


class Soap(Film):
    name, tag, accent, FILE, LOOP = "OIL SLICK", "iridescent ribbons on black water; a soap bubble on the lid", rgb("#B050FF"), "soap", 66


class Cruise(Film):
    """Eight cars of the 1950s, one after the other. The panel knows what is coming. With captions on, the year and the name follow each one."""
    name, tag, accent, FILE, LOOP = "CRUISE NIGHT", "eight cars of the 1950s, from a turquoise Bel Air to the red Fury from the movies. Guess the car", rgb("#00D0C0"), "cruise", 72

    def __init__(self, seed=None):
        super().__init__(seed)
        self.words = self.keys_, self.lid_                  # the seconds after each car were filmed twice, with lettering and without
        self.bare = self.keys_.copy(), self.lid_.copy()
        gone = np.arange(len(self.keys_)) % round(9 * self.fps) >= round(6 * self.fps)
        self.bare[0][gone], self.bare[1][gone] = self.reel["bare_keys"], self.reel["bare_lid"]

    def step(self, c):
        cars, plain = self.reel["cars"], c.t % 9 >= 6 and not may(False)       # between two cars the lid may borrow the light of the keys
        self.info = f"now cruising: {cars[int(c.t % self.LOOP / self.LOOP * len(cars))]}"
        self.keys_, self.lid_ = self.bare if plain else self.words
        return super().step(c)


DAD = (Cruise,)
FILMS = (Above, Event, Lake, Orbit, Diamond, Powder, Jupiter, Nebula)
GLOW = (Eve, Koi, Totality, Chrome, Prism, Slit, Neon, Soap)
