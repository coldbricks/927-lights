"""Fourth batch, part three: full send."""
import itertools
import math
import time
import numpy as np
from lights.geometry import N, X, Y, U, V, LW, LH, IS_KEY, IS_BAR
from lights.inputs import BANDS
from lights.pixels import Sparks, art, big, captions, ease, hue, lines, pose, sign, span, stamp, word
from lights.brush import AMBER, CX, CY, CYAN, fbm, gauss, GOLD, GREEN, ICE, noise, paint, PINK, ramp, RED, rgb, TAU, WARM, WHITE
from lights.shows.base import Scene
from lights.shows.ash import SPACE
from lights.shows.mind import ENTER, LETTER
from lights.shows.more import ROWS, edge


class Combo(Scene):
    """Every key goes off like a grenade. Keep typing and it gets worse. Stop for two seconds and it is over."""
    name, tag, accent, keys, solo = "POWER MODE", "every key explodes. Keep the combo alive", rgb("#FF2A6A"), True, True
    HOLD = 2.2
    LEVELS = [(at, text, rgb(a), rgb(b)) for at, text, a, b in ((1, "", "#1040FF", "#20E0FF"), (15, "WARM UP", "#00C040", "#C8FF20"), (40, "ON FIRE", "#FF2A00", "#FFB010"),
              (80, "UNREAL", "#FF1070", "#FFA0F0"), (150, "GODLIKE", "#7A10FF", "#30F0FF"), (300, "ASH MODE", "#FF1800", "#FFF0C0"))]

    def __init__(self, seed=None):
        super().__init__(seed)
        self.idle, self.n, self.left, self.best, self.last, self.up, self.broke = 99.0, 0, 0.0, 0, -9.0, -9.0, None
        self.heat, self.shocks, self.kb, self.top = np.zeros(N), [], Sparks(260), Sparks(190)

    def step(self, c):
        t, dt, r = c.t, c.dt, self.rng
        new = [i for i in c.hits if IS_KEY[i]]
        if new and self.idle > 7:                           # you take over from the demo: your own count
            self.n = 0
        self.idle = 0.0 if new else self.idle + c.real
        demo = self.idle > 7
        if demo and t % 21 < 15 and r.random() < dt * (3 + .75 * (t % 21)):
            new = [int(r.choice(ROWS[int(r.integers(1, 5))]))]
        level = sum(self.n >= at for at, *_ in self.LEVELS[1:])
        for i in new:
            self.n, self.left, self.last = self.n + 1, self.HOLD, t
            if self.n in [at for at, *_ in self.LEVELS[1:]]:
                level, self.up = level + 1, t
            _, _, a, b = self.LEVELS[level]
            self.heat += gauss(np.hypot(X - X[i], Y - Y[i]), 15) * .9
            self.shocks = self.shocks[-9:] + [(t, i, level)]
            m, hard = 7 + 4 * level, 120 + 45 * level
            self.kb.add(m, X[i], Y[i], r.normal(0, hard, m), r.normal(-50, hard, m), r.uniform(.25, .8, m), np.stack([a, b, WHITE])[r.integers(3, size=m)])
            self.top.add(2 + level, r.uniform(20, 48, 2 + level), 12, r.normal(0, 18, 2 + level), r.uniform(-34, -12, 2 + level), r.uniform(.3, .8, 2 + level))
        self.left -= dt
        if self.n and self.left <= 0:                       # it falls apart, dot by dot
            v, u = np.nonzero(big(str(self.n), "impact", 14, need=True) > .5)
            pick = r.permutation(len(u))[:150]
            self.top.add(len(pick), u[pick], v[pick], r.normal(0, 7, len(pick)), r.uniform(-12, 2, len(pick)), r.uniform(.5, 1.2, len(pick)))
            self.best = self.best if demo else max(self.best, self.n)
            self.broke, self.n, level = (t, self.n), 0, 0
        self.kb.step(dt, 260, 1.0), self.top.step(dt, 40, .4)
        self.heat = np.minimum(self.heat, 1.5) * math.exp(-dt / .9)
        _, text, a, b = self.LEVELS[level]
        alive = min(max(self.left, 0) / self.HOLD * 1.6, 1) if self.n else 0.0
        fire = np.clip(1.25 * fbm(X / 30, Y / 24 + t * (1.6 + .5 * level), t * (1 + .3 * level)) - .82 + .17 * level + (Y - 120) * .006, 0, 1) * alive
        out = paint(.13 + .16 * noise(X / 50, Y / 40, t * .5), a) + a * (fire * (1 - fire))[:, None] * 2.4 + b * (fire ** 2)[:, None]
        out += a * np.minimum(self.heat, 1)[:, None] * .75 + b * (np.maximum(self.heat - .45, 0))[:, None] * .9
        for t0, i, lv in self.shocks:
            q = t - t0
            if q < .8:
                d = np.hypot(X - X[i], (Y - Y[i]) * 1.2)
                out += paint(gauss(d - q * (230 + 45 * lv), 11 + 1.5 * lv) * math.exp(-q / (.15 + .02 * lv)), self.LEVELS[lv][3]) + paint(gauss(d, 11) * math.exp(-q / .1), WHITE)
        punch = math.exp(-(t - self.last) / .08) if self.n else 0.0
        out = out / np.maximum(out.max(1), 1)[:, None]                              # too much light stays colored instead of going white
        out = edge(out * IS_KEY[:, None] + self.kb.keys(8.5) * .8, .15 + .5 * alive + .35 * punch, b if self.n else a)
        lid = np.zeros((LH, LW))
        if self.n:
            if t - self.up < 1.0 and captions():
                lid = np.roll(lines(*text.split()) if " " in text else big(text, "agency", 11), int(r.integers(-1, 2)) if t - self.up < .25 else 0, 1)
            else:
                lid = big(str(self.n), "impact", 14, .78 + .22 * punch, dv=-(punch > .5), need=True)
            wide = 21 * max(self.left, 0) / self.HOLD
            lid = np.maximum(lid, (V == 14) * np.clip(wide - np.abs(U - 33.5), 0, 1) * .9)
        elif self.broke and .8 < t - self.broke[0] < 4.2:
            q = t - self.broke[0]
            lid = (lines(f"{self.broke[1]} COMBO", "BROKEN") if q < 2.8 or demo else lines("BEST", f"{self.best}")) * min((q - .8) * 6, 1)
        elif not self.broke or t - self.broke[0] >= 4.2:
            lid = lines("TYPE", "FAST") * (.5 + .4 * math.sin(t * 3))
        self.info = (f"combo {self.n}" + (f", {text.lower()}" if text else "") if self.n else "start typing") + (f"  (best {self.best})" if self.best else "") + ("  (demo)" if demo else "")
        return out, lid + self.top.lid()


class Stage(Scene):
    """The main stage from the middle of the crowd. Kicks fire the rig. A long breath without one is the build, and the kick that ends it is the drop."""
    name, tag, accent, audio = "MAIN STAGE", "lasers, CO2 and a crowd. It feels the drop", rgb("#FF20D0"), True
    LOOKS = [(rgb(a), rgb(b)) for a, b in (("#00FF60", "#FF10C0"), ("#10A0FF", "#FF5A00"), ("#B020FF", "#20FFE0"), ("#FF1030", "#FFD020"))]
    HEADS = np.array([52., 126., 201., 276., 350.])
    BAND = np.clip((X - 27) / 349 * BANDS, 0, BANDS - 1).astype(int)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.seen, self.since, self.count, self.drop, self.calm, self.hop, self.swing, self.wash, self.last = None, 0.0, 0, -99.0, 9.0, 0.0, 0.0, 0.0, -9.0
        self.kb, self.top, self.jets = Sparks(240), Sparks(170), []
        self.tall = self.rng.uniform(.55, 1, 13)
        self.phone = self.rng.random(N)

    def step(self, c):
        t, dt, r, an = c.t, c.dt, self.rng, c.audio
        if self.seen is None:
            self.seen = an.kicks
        kicked, self.seen = an.kicks != self.seen, an.kicks
        self.calm = 0.0 if an.level > 1e-3 else self.calm + c.real
        on = self.calm < 1.2
        self.since += dt
        if kicked:
            power = an.kick_power
            if self.since > 1.6 and self.count > 3 and t - self.drop > 6:           # they held it back, and here it is
                self.drop = t
                n = 150
                self.kb.add(n, r.uniform(30, 372, n), 62, r.normal(0, 70, n), r.uniform(10, 150, n), r.uniform(.9, 2.6, n), hue(r.random(n)))
                self.top.add(110, r.uniform(2, 66, 110), 0, r.normal(0, 7, 110), r.uniform(1, 9, 110), r.uniform(.8, 2.4, 110))
                self.jets = [(t, x) for x in (60, 154, 248, 342)]
            self.count, self.hop, self.since = self.count + 1, power, 0.0
            if t - self.last > .36:                         # the light bar and the crowd take every kick, the whole board at most three a second
                self.wash, self.last = power, t
            if self.count % 8 == 0:
                self.jets = [(t, x) for x in ((90, 312) if self.count % 16 else (154, 248))]
        self.hop, self.wash = self.hop * math.exp(-dt / .17), self.wash * math.exp(-dt / .17)
        q = t - self.drop
        peak = ease(1 - (q - 7) / 3) if q > 7 else 1.0 if q >= 0 else 0.0
        build = ease((self.since - .9) / 3.5) if on and self.count > 3 else 0.0
        a, b = self.LOOKS[self.count // 8 % 4]
        self.swing += dt * (.55 + 1.1 * peak + 2.2 * build)
        self.kb.step(dt, 50, 1.4), self.top.step(dt, 5, .8)

        show = 1.0 if on else .55
        haze = fbm(X / 70 + t * .25, Y / 40, t * .5)
        out = paint(.10 + .22 * haze + .10 * self.wash, rgb("#4A08FF") * .6 + a * .4)
        look, beams = self.count // 4 % 4 if on else 0, np.zeros((N, 3))
        for n, x0 in enumerate(self.HEADS):                                         # five moving heads over the stage
            s, side = self.swing, (n - 2) / 2
            ang = (side * .9 + .45 * math.sin(s * 2), .8 * math.sin(s * 2 + n * 1.3), -side * .8 + .3 * math.sin(s * 3), .9 * math.sin(s * 2.4) * (1 if n % 2 else -1))[look] * (1 - .85 * build) - build * side * .75
            for off in (-.16, .16):
                d = np.abs((X - x0) * math.cos(ang + off) - (Y - 58) * math.sin(ang + off))
                beams += paint(gauss(d, 9.5) * np.clip(1.15 - (Y - 58) / 260, 0, 1), (a, b)[n % 2] * (1 - build) + WHITE * build)
        out = out * (1 - .5 * np.clip(beams.max(1), 0, 1))[:, None] + beams * ((.80 + .45 * self.wash + .25 * peak) * show)
        level = an.bands[self.BAND]                                                 # the screens above the stage
        wall = np.where(Y < 70, level > .72, np.where(Y < 86, level > .48, np.where(Y < 100, level > .24, 0)))
        out += hue((X / 500 + self.count * .06) % 1) * (wall * (.62 + .38 * self.wash) * on)[:, None]
        crowd = np.clip((Y - 138) / 16, 0, 1)
        out = out * (1 - .6 * crowd)[:, None] + paint(crowd * (.22 + (.78 * self.wash + .25 * peak) * (.5 + .5 * noise(X / 16, self.count, 0))), b)
        out += paint(crowd * (np.sin(t * 1.3 + self.phone * 40) * .5 + .5) ** 3 * (self.phone > .45) * (.15 + .85 * build) * (self.hop < .3 or build > 0), WARM)      # phones in the air
        jet = np.zeros(N)
        self.jets = [j for j in self.jets if t - j[0] < 1.0]
        for t0, x in self.jets:                                                     # CO2
            k = t - t0
            wide = 9 + (178 - Y) * .16
            jet = np.maximum(jet, gauss(X - x, wide) * np.clip((k * 620 - (178 - Y)) / 26, 0, 1) * np.clip(1.2 - k * 1.3, 0, 1) * (.6 + .4 * noise(X / 9, Y / 12 + t * 14, t * 5)))
        out = out * (1 - .8 * jet)[:, None] + paint(jet * .95, ICE)
        if 0 <= q < 1.5:
            d = np.hypot(X - CX, (Y - 70) * 1.2)
            out += paint(gauss(d - q * 420, 42) * math.exp(-q / .5) + math.exp(-q / .22) * .6, WHITE)
        out = edge(out * IS_KEY[:, None] + self.kb.keys(8.5) * 1.2, (.12 + .88 * min(self.hop * 1.3, 1)) if on else .2 + .1 * math.sin(t * 2), WHITE * build + (a if self.count % 2 else b) * (1 - build))

        # lid: the rig, the DJ, and thirteen people who paid for this
        lid = np.zeros((LH, LW))
        for n in range(5):
            u0, s, side = 14 + 10 * n, self.swing, (n - 2) / 2
            ang = (side * .9 + .45 * math.sin(s * 2), .8 * math.sin(s * 2 + n * 1.3), -side * .8 + .3 * math.sin(s * 3), .9 * math.sin(s * 2.4) * (1 if n % 2 else -1))[look] * (1 - .85 * build)
            d = np.abs((U - u0) * math.cos(ang) + (V - 9.5) * math.sin(ang))
            lid = np.maximum(lid, gauss(d, .75) * (V < 9.5) * np.clip(1.1 - (9.5 - V) / 14, 0, 1) * (.55 + .45 * self.wash + .25 * peak + .3 * build) * show)
        lid = np.maximum(lid, (np.abs(U - 33.5) < 4) * (V == 9) * .9 + (np.abs(U - 33.5) < 1.2) * (np.abs(V - 7.5) < 1) * 1.0)
        env = min(self.hop * 1.6, 1) if on else .25 + .25 * math.sin(t * 2)
        for n in range(13):
            u, v = 14 + 3.3 * n, 13 - round(2.2 * env * self.tall[n])
            up = env > .25 or build > .2
            for du, dv, g in ((0, 0, 1), (0, 1, .55), (-1, -1 if up else 1, .8), (1, -1 if up else 1, .8)):
                x, y = round(u) + du, v + dv
                if 0 <= y < LH:
                    lid[y, x] = max(lid[y, x], g * (.45 + .55 * env))
        if 0 <= q < 1.2:
            lid = np.maximum(lid, math.exp(-q / .3)) - .9 * lid * math.exp(-q / .12)
        elif build > .45 and t % 1.2 < .8:
            lid = lid * .25 + lines("HANDS UP")
        elif not on and self.calm > 3 and t % 7 < 2.6:
            lid = lid * .2 + lines("SOUND", "CHECK") * .9
        self.info = "waiting for the music: play something" if not on else "THE DROP" if 0 <= q < 3 else "here it comes..." if build > .3 else "kicks fire the rig"
        return out, lid + self.top.lid()


class Slots(Scene):
    """Three honest reels. Space pulls. The exact odds are on the panel."""
    name, tag, accent, keys, game, solo = "JACKPOT", "space pulls the lever. The real odds are on the panel", GOLD, True, True, True
    # name, how many of the 20 stops, what three of them pay, color, picture
    SYMBOLS = (("PLANE", 1, 1000, "#FFFFFF", art(".....#.....", "....###....", "....###....", "...#####...", ".#########.", "###.###.###", "#...###...#", "....###....", "..###.###..")),
               ("SEVEN", 2, 100, "#FF1020", art("#########..", "#########..", "......###..", ".....###...", "....###....", "...###.....", "...###.....", "...###.....", "...###.....")),
               ("BELL", 3, 40, "#FFB400", art(".....#.....", "...#####...", "..#######..", "..#######..", "..#######..", ".#########.", "###########", "...........", ".....#.....")),
               ("BAR", 4, 20, "#20B0FF", art("###########", "###########", "...........", "###########", "###########", "...........", "###########", "###########", "...........")),
               ("CHERRY", 4, 15, "#FF1070", art("......##...", ".....#.#...", "....#...#..", "...#....#..", ".###...###.", "#####.#####", "#####.#####", "#####.#####", ".###...###.")),
               ("LEMON", 6, 5, "#B8FF10", art("...........", "...#####...", ".#########.", "###########", "###########", "###########", ".#########.", "...#####...", "...........")))
    TINT = np.array([rgb(s[3]) for s in SYMBOLS])
    STRIP = (5, 3, 4, 5, 2, 3, 5, 1, 4, 5, 3, 0, 5, 4, 2, 5, 3, 1, 4, 2)            # one stop is one number out of 20
    SHOWN = ((5, 4, 3), (4, 4, 2), (1, 1, 5), (5, 5, 5), (2, 3, 4), (1, 1, 1))      # what the demo lands on
    FAST = 24.0

    @classmethod
    def pay(cls, a, b, c):
        """What a line of three symbols pays for one coin."""
        return cls.SYMBOLS[a][2] if a == b == c else 2 if (a, b, c).count(4) == 2 else 0

    @classmethod
    def odds(cls):
        """The exact payback and how often it pays anything: every one of the 8,000 combinations, counted."""
        pays = [cls.pay(*line) for line in itertools.product(cls.STRIP, repeat=3)]
        return sum(pays) / len(pays), sum(p > 0 for p in pays) / len(pays)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.back, self.often = self.odds()
        self.idle, self.coins, self.k, self.part, self.won, self.turn, self.demo = 99.0, 100, 0.0, "wait", 0, 0, True
        self.stop, self.start, self.ends = np.array([11., 11., 11.]), np.zeros(3), (.9, 1.45, 2.0)
        self.kb, self.top = Sparks(250), Sparks(160)

    def pull(self):
        if self.demo:
            want = self.SHOWN[self.turn % len(self.SHOWN)]
            at = [int(self.rng.choice([n for n, s in enumerate(self.STRIP) if s == w])) for w in want]
            self.turn += 1
        else:
            self.coins = (self.coins or 100) - 1
            at = self.rng.integers(20, size=3)
        line = [self.STRIP[int(n)] for n in at]
        self.ends = (.9, 1.45, 3.3 if line[0] == line[1] else 2.0)                  # two alike: the last one makes you wait
        self.stop, self.won = np.asarray(at, float), self.pay(*line)
        self.line, self.part, self.k = line, "spin", 0.0

    def where(self):
        """Reel positions now, in stops. Each runs at full speed and lands exactly on its stop."""
        if self.part != "spin":
            return self.stop
        k, ends = self.k, np.array(self.ends)
        after = np.maximum(k - ends, 0)
        return self.stop + np.where(k < ends, (ends - k) * self.FAST, .22 * np.exp(-after / .07) * np.cos(after * 40))

    def step(self, c):
        t, dt, r = c.t, c.dt, self.rng
        new = [i for i in c.hits if i in (SPACE, ENTER)]
        if new and self.demo and self.idle > 9:
            self.demo, self.part, self.coins = False, "wait", 100
        self.idle = 0.0 if c.hits else self.idle + c.real
        self.demo = self.demo or self.idle > 25
        self.k += dt
        if self.part != "spin" and (new or (self.demo and self.k > (2.2 if self.part == "wait" or not self.won else 5.5))):
            self.pull()
        elif self.part == "spin" and self.k > self.ends[2] + .25:
            self.part, self.k = "show", 0.0
            self.coins += 0 if self.demo else self.won
        self.kb.step(dt, 330, .3), self.top.step(dt, 46, .2)
        at, k, spin = self.where(), self.k, self.part == "spin"
        moving = spin & (k < np.array(self.ends))

        reel = np.where(X < 122, 0, np.where(X < 215, 1, 2))
        pos = np.floor(at[reel] - (Y - 122) / 44 + .5).astype(int) % 20             # the strips roll down through the rows
        symbol = np.array(self.STRIP)[pos]
        mid = gauss(Y - 122, 34)
        out = self.TINT[symbol] * (.20 + .80 * mid * np.where(moving[reel], .62, 1))[:, None]
        gap = np.minimum(np.abs(X - 122), np.abs(X - 215)) < 5
        out[gap] *= .25
        wait3 = spin and self.ends[2] > 2.5 and k > self.ends[1]
        if wait3:
            out = np.where((reel == 2)[:, None], out * (.75 + .25 * math.sin(k * 17)), out * .45)
        for n in range(3):                                                          # the clunk of each reel
            q = k - self.ends[n]
            if spin and 0 <= q < .4:
                out += paint((reel == n) * math.exp(-q / .07) * .8, WHITE)
        lever = (X > 311) & IS_KEY
        ball = 78 + 92 * (math.sin(min(k / .34, 1) * math.pi) if spin else 0)
        out[lever] = (paint(np.full(N, .10), GOLD) + paint(gauss(Y - ball, 13), RED) + paint(gauss(X - 334, 9) * (Y > ball) * .55, GOLD))[lever]
        glow, color = .30 + .2 * math.sin(t * 2), GOLD
        lid = np.zeros((LH, LW))
        for n in range(3):
            u = 5.5 + 11 + 17 * n - 5
            blur = (0, .33, .66) if moving[n] else (0,)
            for b in blur:
                p = at[n] + b
                base, frac = math.floor(p), p % 1
                for j in (-1, 0, 1, 2):
                    pic = self.SYMBOLS[self.STRIP[(base + j) % 20]][4]
                    stamp(lid, pic, u, 3 + (frac - j) * 11, .55 if moving[n] else 1.0 if j == 0 or (j == 1 and frac > .5) else .30)
        lid += ((np.abs(U - 25) < .5) | (np.abs(U - 42) < .5)) * .30
        lid += (np.abs(V - 7) <= 1 - np.abs(U - 7)) * 1.0 + (np.abs(V - 7) <= 1 - np.abs(U - 60)) * 1.0
        if self.part == "show" and self.won:
            big_, party = self.won >= 100, 5.2 if self.won >= 100 else 2.6
            joy = 1 - ease(span(k, party - .6, party))
            if joy:
                n = int(r.poisson(dt * (150 if big_ else 14 + self.won) * joy))
                if n:
                    self.kb.add(n, r.uniform(30, 372, n) if big_ else r.normal(CX, 60, n), 172, r.normal(0, 60, n), r.uniform(-330, -170, n), r.uniform(.7, 1.3, n), np.stack([GOLD, WARM])[r.integers(2, size=n)])
                    self.top.add(n, r.uniform(16, 52, n), 14, r.normal(0, 9, n), r.uniform(-38, -20, n), r.uniform(.6, 1.2, n))
                if big_:
                    out = out * (1 - joy) + hue((np.hypot(X - CX, Y - CY) / 260 - t * .9) % 1) * (joy * (.55 + .3 * np.sin(X / 20 + t * 9)))[:, None]
                shown = round(self.won * ease(span(k, .5, min(party - 1.2, 3))))
                if k > .5:
                    lid = (lines("JACKPOT!", f"{shown}") if big_ and k < party - .2 else lines("YOU WIN", f"{shown}")) * joy + lid * (1 - joy)
                glow, color = .55 + .4 * math.sin(k * 12), GOLD
        out = edge(out * IS_KEY[:, None] + self.kb.keys(9), glow, color)
        self.info = (f"demo: space pulls. " if self.demo else f"{self.coins} coins. ") + f"Pays back {self.back:.1%} and hits {self.often:.0%} of the time, counted exactly. No real money"
        return out, lid + self.top.lid()


class Midnight(Scene):
    """The ball drop. The countdown is real, to the second, wherever this laptop is. It rehearses while it waits."""
    name, tag, accent, keys, solo = "BALL DROP", "the real countdown to New Year. Type to launch fireworks", rgb("#FFE6A0"), True, True
    LOOP = 46.0
    DIGIT = [LETTER[str(n)] for n in range(10)]

    def __init__(self, seed=None):
        super().__init__(seed)
        self.kb, self.top, self.rockets, self.glass, self.was = Sparks(300), Sparks(200), [], self.rng.random(N), None

    def burst(self, x, y, big_=1.0):
        """One shell. On the keys and, in the same place, on the lid."""
        r, n = self.rng, int(24 * big_)
        ang, fast = r.uniform(0, TAU, n), r.normal(105 * big_, 14, n)
        color = hue(r.random()) if r.random() < .7 else GOLD
        self.kb.add(n, x, y, np.cos(ang) * fast, np.sin(ang) * fast * .8, r.uniform(.7, 1.5, n), color)
        self.top.add(n, (x - 27) / 349 * 67, (y - 60) / 9.5, np.cos(ang) * fast * .19, np.sin(ang) * fast * .075, r.uniform(.6, 1.3, n))

    def step(self, c):
        t, dt, r = c.t, c.dt, self.rng
        now = time.localtime(c.clock)
        left = time.mktime((now.tm_year + 1, 1, 1, 0, 0, 0, 0, 0, -1)) - c.clock     # by the laptop's own clock and time zone
        year, real = now.tm_year + 1, True
        if now.tm_yday == 1 and now.tm_hour < 1:                                    # it just happened
            q, year = now.tm_min * 60 + now.tm_sec + c.clock % 1, now.tm_year
        elif left <= 600:
            q = -left
        else:                                                                       # plenty of time: practice
            q, real = t % self.LOOP - 27, False
        for i in c.hits:
            if IS_KEY[i]:
                self.burst(X[i], Y[i])
        if q >= 0 and r.random() < dt * (4.2 if q < 12 or real else 0):
            self.burst(r.uniform(45, 355), r.uniform(66, 128), r.uniform(.8, 1.4))
        if self.was is not None and self.was < 0 <= q < 1:                          # midnight
            for x in (70, 135, 201, 267, 332):
                self.burst(x, r.uniform(75, 115), 1.6)
        self.was = q
        self.kb.step(dt, 62, 1.1), self.top.step(dt, 5.5, 1.1)

        # keys: the city, the pole, the ball
        fall = span(q, -10, 0)
        by = 66 + 84 * fall if q >= -10 else 66
        sky = ramp((Y - 60) / 110, [(0, (.02, .02, .42)), (1, (.42, .05, .52))])
        out = sky * (.8 + .2 * noise(X / 50, Y / 30, t * .3))[:, None]
        windows = (noise(X / 7, Y / 7, 3) > .52) * np.clip((Y - 128 - 16 * noise(X / 24, 0, 5)) / 10, 0, 1)
        out += paint(windows * (.45 + .25 * noise(X, Y, t * .4)), WARM)
        d = np.hypot(X - CX, Y - by)
        if q < 0:
            size = 48 + 12 * fall
            glint = (.5 + .5 * np.sin(self.glass * 60 + t * (4 + 5 * fall))) ** 2
            ball = np.clip((size - d) / 12, 0, 1)
            out = out * (1 - ball)[:, None] + (hue((self.glass + t * .10) % 1) * .75 + .25) * (ball * (.55 + .75 * glint))[:, None]
            out += paint(gauss(d - size, 26) * (.20 + .35 * fall), WARM)
            if q > -10:                                                             # ten keys count it down
                n, f = math.ceil(-q), 1 - (-q % 1 or 1)
                if n < 10:
                    i = self.DIGIT[n]
                    e = np.hypot(X - X[i], Y - Y[i])
                    out += paint(gauss(e, 12) * (1 - .5 * f) * 1.4 + gauss(e - f * 300, 20) * (1 - f) * .7, WHITE)
        else:
            out = out * .7 + paint(IS_KEY * math.exp(-q / .5), WHITE) + paint(np.clip(noise(X / 5, Y / 7 - t * 1.6, t) * 4 - 2.75, 0, 1) * (.8 if q < 14 or real else 0), GOLD)       # gold confetti
        out = edge(out * IS_KEY[:, None] + self.kb.keys(9.5), .25 + .5 * fall if q < 0 else .6 + .3 * math.sin(t * 5), GOLD)

        lid = np.zeros((LH, LW))
        whole = int(left)
        if q >= 0:
            lid = big(str(year), "agency", 14, need=True) if q < 4.5 or t % 9 < 4.5 or not captions() else lines("HAPPY NEW", "YEAR")
            lid = np.maximum(lid * min(q * 4, 1), math.exp(-q / .25))
        elif q >= -10:
            n, f = math.ceil(-q), 1 - (-q % 1 or 1)
            lid = big(str(n), "impact", 15, 1 - .35 * f, need=True)
            v = 1.5 + 10 * fall                                                     # and on the lid it slides down a pole on each side
            for u in (15.5, 51.5):
                lid += (np.abs(U - u) < .5) * .25 * (V < 13.5) + np.clip(2.7 - np.hypot(U - u, V - v), 0, 1) * (.65 + .35 * noise(U * 2, V * 2, t * 9))
        elif real:
            lid = big(f"{whole // 60}:{whole % 60:02d}", "highway", 13, need=True)
        elif q >= -13:
            lid = lines("REHEARSAL", "READY?")
        else:
            days = whole // 86400
            clock = f"{whole // 3600 % 24:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}"
            lid = lines(clock, f"+{days} DAY{'S' * (days != 1)}", need=True) if days else big(clock, "highway", 9, need=True)
            twinkle = np.random.default_rng(int(t * 3)).random((LH, LW)) > .988
            lid = np.maximum(lid, twinkle * .35 * (lid < .1))
        self.info = f"happy {year}" if q >= 0 and real else f"{year} is {whole // 86400} days {whole // 3600 % 24:02d}:{whole // 60 % 60:02d}:{whole % 60:02d} away" + ("" if real else "  (rehearsing)" if q >= -13 else "")
        return out, lid + self.top.lid() * .9


class Squeeze(Scene):
    """You are the tower. One runway, one button. A departure needs five seconds before the next arrival is over the numbers."""
    name, tag, accent, keys, game = "SQUEEZE PLAY", "you are the tower: space launches a departure into the gap", rgb("#30FFB0"), True, True
    ROLL, EXIT, LINE = 5.0, 2.4, 190.0                      # seconds to get airborne, to clear after landing; mm where the runway starts
    MM = 24.0                                               # one second of final approach
    PLANE = art("......##", ".....###", ".#######", "########", "...###..")

    def __init__(self, seed=None):
        super().__init__(seed)
        self.idle, self.best, self.launches = 99.0, 0, 0
        self.go()

    def go(self):
        self.eta, self.queue, self.next = [4.0], 3, 6.0
        self.landing, self.rolling, self.away, self.flown = None, None, [], None        # seconds each has been at it
        self.ops, self.lives, self.over, self.says, self.when = 0, 3, None, None, -9.0
        self.fill()

    def fill(self):
        """Traffic: about half the gaps take a departure, and only just."""
        while len(self.eta) < 7:
            tight = self.rng.random() < .45
            self.eta.append((self.eta[-1] if self.eta else 2.0) + float(self.rng.uniform(3.4, 6.4) if tight else self.rng.uniform(8.4, 11.5)))

    def fits(self):
        """Would a departure cleared right now make it out?"""
        return self.landing is None and self.rolling is None and self.queue > 0 and (not self.eta or self.eta[0] > self.ROLL)

    def tell(self, t, *rows):
        self.says, self.when = rows, t

    def step(self, c):
        t, r = c.t, self.rng
        self.idle = 0.0 if c.hits else self.idle + c.real
        demo = self.idle > 9
        dt = c.dt * (1 + min(self.ops, 60) / 90)            # it gets busier
        if self.over is not None:
            self.over += c.dt
            if self.over > 5:
                self.go()
        else:
            self.eta = [e - dt for e in self.eta]
            self.next -= dt
            if self.next < 0 and self.queue < 6:
                self.queue, self.next = self.queue + 1, 6.5
            press = SPACE in c.hits
            if demo and self.rolling is None and self.landing is None and self.queue:
                slip = self.launches % 7 == 6                                       # nobody is perfect
                press = self.eta[0] > self.ROLL + .5 or (slip and 3.4 < self.eta[0] < 4.4)
            if press:
                if self.landing is not None or self.rolling is not None:
                    self.tell(t, "RUNWAY", "IN USE")
                elif self.queue:
                    self.rolling, self.queue, self.launches = 0.0, self.queue - 1, self.launches + 1
                    self.tell(t, "CLEARED", "TAKEOFF")
            if self.eta[0] <= 0:
                self.eta.pop(0)
                if self.rolling is not None:                                        # no room: he goes around
                    self.flown, self.lives = 0.0, self.lives - 1
                    self.tell(t, "GO AROUND")
                    if self.lives == 0:
                        self.over, self.best = 0.0, max(self.best, 0 if demo else self.ops)
                else:
                    self.landing = 0.0
            self.fill()
            if self.landing is not None:
                self.landing += dt
                if self.landing > self.EXIT:
                    self.landing, self.ops = None, self.ops + 1
            if self.rolling is not None:
                self.rolling += dt
                if self.rolling > self.ROLL:
                    self.rolling, self.ops = None, self.ops + 1
                    self.away.append(0.0)
        self.away = [k + dt for k in self.away if k < 2.2]
        if self.flown is not None:
            self.flown = self.flown + dt if self.flown < 3 else None

        # keys: from above. Final comes in from the number pad, the runway is the left half
        rwy = (X < self.LINE) & (Y > 104) & (Y < 141) & IS_KEY
        out = paint(IS_KEY * (.20 + .16 * noise(X / 30, Y / 24, 2)), rgb("#00C838"))
        out[rwy] = rgb("#2038FF") * .30
        out += paint(rwy * (np.abs(Y - 122) < 12) * (X % 46 < 23) * .16, WHITE)
        rows = (np.abs(Y - 94) < 5) | (np.abs(Y - 151) < 5)
        out += paint(rows * (X < self.LINE) * (np.arange(N) % 2) * .85, WARM) + paint(gauss(X - self.LINE - 9, 7) * (Y > 88) * (Y < 160) * .85, GREEN)
        rabbit = self.LINE + 170 * (1 - t * 1.4 % 1)
        out += paint((np.abs(Y - 122) < 12) * (X > self.LINE + 12) * (.14 + .6 * gauss(X - rabbit, 11)), ICE)
        out += paint(gauss(X - self.LINE - self.ROLL * self.MM, 4.5) * (Y > 70) * IS_KEY * .40, AMBER)       # five seconds out: past this line it is too late

        def blip(x, y, color, size=13.0, gain=1.0):
            nonlocal out
            d = np.hypot(X - x, Y - y)
            out = out * (1 - .75 * gain * gauss(d, size * 1.5))[:, None] + paint(gauss(d, size) * 1.25 * gain, color) + paint(gauss(d, size * .5) * gain, WHITE)
        for n, e in enumerate(self.eta):
            if e * self.MM < 220:
                blip(self.LINE + e * self.MM, 122, rgb("#FFD060") if n else rgb("#FF8010"))
        if self.landing is not None:
            k = min(self.landing / self.EXIT, 1)
            blip(self.LINE - 128 * (1 - (1 - k) ** 2), 122 - 36 * ease(span(k, .8, 1)), rgb("#FFD060"), gain=1 - .8 * ease(span(k, .85, 1)))
        if self.rolling is not None:
            blip(self.LINE - 150 * (self.rolling / self.ROLL) ** 2, 122, rgb("#20FFD0"))
        for k in self.away:
            blip(40 - 40 * k, 122 - 22 * k, rgb("#20FFD0"), 13 + 5 * k, max(1 - k / 1.6, 0))
        if self.flown is not None:
            blip(self.LINE - 75 * self.flown, 122 - 30 * self.flown, RED, 15, max(1 - self.flown / 2.6, 0))
        for n, i in enumerate(sorted(ROWS[5], key=lambda i: X[i])[5:5 + self.queue]):                          # holding short
            out[i] = rgb("#20FFD0") * (1 if n == 0 else .55)
        help_ = self.ops < 12 and not self.over
        if help_:                                                                   # training wheels for the first dozen
            out[SPACE] = (GREEN if self.fits() else RED) * (.55 + .35 * math.sin(t * 6))
        else:
            out[SPACE] = WHITE * .12
        alarm = self.flown is not None and self.flown < 1.6
        if self.over is not None:
            out = out * .35 + paint(IS_KEY * .35 * noise(X / 40, Y / 30, t), rgb("#4060FF"))
        out = edge(out, (.9 if t * 2.2 % 1 < .5 else .1) if alarm else .35, RED if alarm else GREEN if self.fits() else AMBER)

        # lid: the same runway from the side
        lid = (V == 14) * (U > 13) * (U < 44) * .7 + (V == 14) * (U >= 44) * .25 + (V == 13) * (np.abs(U - 44) < .6) * .9
        for e in self.eta:
            if e < 7:
                stamp(lid, self.PLANE, 42 + e * 4.3, 8.4 - e * 1.75)
        if self.landing is not None:
            k = min(self.landing / self.EXIT, 1)
            stamp(lid, self.PLANE, 40 - 26 * (1 - (1 - k) ** 2), 9, 1 - ease(span(k, .8, 1)))
        if self.rolling is not None:
            stamp(lid, self.PLANE, 38 - 27 * (self.rolling / self.ROLL) ** 2, 9)
        for k in self.away:
            lid = np.maximum(lid, pose(self.PLANE, 15 - 9 * k, 11 - 6.5 * k, -.32, (4, 3)))
        if self.flown is not None:
            lid = np.maximum(lid, pose(self.PLANE, 44 - 13 * self.flown, 9 - 5 * self.flown, -.32, (4, 3)))
        if self.over is not None:
            lid = lines("SHIFT", "OVER") if self.over < 2.2 and captions() else lines(f"{self.ops} OPS", f"BEST {max(self.best, self.ops)}", need=True)
        elif self.says and captions() and t - self.when < (1.6 if len(self.says) == 1 else .9):
            lid = lid * .15 + lines(*self.says)
        else:
            stamp(lid, sign(str(self.ops), need=True), 28, 0, .8)
        self.info = f"{self.ops} operations, {self.lives} left" + ("  (demo: space launches)" if demo else f"  (best {self.best})")
        return out, lid


PARTY = (Combo, Stage, Slots, Midnight, Squeeze)
