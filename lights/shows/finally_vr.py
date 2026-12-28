"""Twelve themes out of the Finally VR player, as light. Not all of them, just the good ones. Names, slogans and colors are the ones in the app.

What is real about them:
  Backlight's Back  Your keyboard really goes dark first.
  Da Ba UI          Every key you press turns green. And then it dies.
  Bowling Alley     The number pad is the rack: one key, two, three, four, standing on its side. A 7-10 split is the top and the bottom key of the last column.
  Y2K               Nothing happens. The low estimates for the repairs start at about 300 billion dollars.
  Blackout '77      Lightning took out the lines one after another, and it was dark for a day. A lot of people in the Bronx had turntables the next morning, or so the story goes.
  Host Outage       The airplanes stay exactly where the scope had them. They just keep flying.
  UVB-76            A Russian station on 4625 kHz, on the air since the 1970s. It used to be a short pip every two seconds; since about 1990 it buzzes, some 25 times a minute, day and night, and now and
                    then a man reads a name and some numbers. Your keys do nothing here.
  Red Sprite        Red lightning 50 to 90 km up, over a storm, 5 to 30 km wide and gone in a few hundredths of a second. The first picture of one, in 1989, was an accident. Today people go out to get them.
  Green Flash       One second of green, at the last edge of the sun. It is on the keys for exactly one second.
Sources: priyom.org "The Buzzer"; Wikipedia "UVB-76", "Sprite (lightning)" and "Green flash"; NASA, Sprites94; Computerworld and the OECD on the cost of Y2K; PBS American Experience, "Blackout"; Rolling Stone on the blackout and the first DJ crews.
"""
import math
import numpy as np
from lights.geometry import IS_BAR, IS_KEY, IS_LOGO, LH, LU, LV, LW, N, U, V, X, Y
from lights.lidtext import put
from lights.pixels import art, big, captions, disc, ease, hue, key_at, lines, span, stamp, to_line, word
from lights.brush import fbm, gauss, noise, paint, ramp, rgb, TAU
from lights.shows.day import NOTHING, near
from lights.shows.aircraft import cover, over
from lights.shows.more import LAMP
from lights.shows.night import Glow
from lights.shows.signal import there
from lights.shows.stage import ROW, Beat

LAST = np.arange(N)


class Hands(Glow):
    """A slow scene that must not miss a key."""
    keys = solo = True

    def __init__(self, seed=None):
        super().__init__(seed)
        self.new = []

    def step(self, c):
        self.new += list(c.hits)
        return super().step(c)

    def hits(self):
        got, self.new = self.new, []
        return got


# ---- MUSIC ------------------------------------------------------------------------------------------------
class RollerParty(Glow):
    """Everybody goes around the same way. Whoever is in front picks the color, and it runs down the line. Then couples only. Then reverse."""
    name, tag, accent, LOOP, hears = "1996 ROLLER SKATING PARTY", "Ahha, yeah, wanna be my color? All skate, then couples only, then reverse", rgb("#FF2D95"), 98.0, True
    COLORS = np.array([rgb(h) for h in ("#FF1088", "#00D4E8", "#7A3CFF", "#FF8010", "#30FF60", "#FFE020")])

    def __init__(self, seed=None):
        super().__init__(seed)
        self.beat, r = Beat(130), self.rng
        self.lane, self.turn, self.dots = r.uniform(.74, 1.06, 10), np.arange(10) / 10, r.uniform(0, 1, (2, 16))
        self.color, self.go = np.zeros(10, int), 0.0
        self.tile = (np.floor(X / 38) + np.floor(Y / 38)) % 2

    def step(self, c):
        self.beat.step(c)
        return super().step(c)

    def draw(self, t, c):
        t %= self.LOOP
        slow, back = there(t, 44, 67, 1.6), t > 69
        self.go += self.dt * (.115 - .055 * slow) * (-1 if back else 1) * (1 - there(t, 67, 70, 1.2))
        n = self.beat.n
        lead = (n // 8) % 6
        self.color = np.array([lead if n % 8 >= k * .55 else (lead - 1) % 6 for k in range(10)])       # it is passed on from one to the next
        at = self.turn.copy()
        if slow:                                                                           # hand in hand
            at = at + slow * np.where(np.arange(10) % 2, -.062, 0)
        a = TAU * (at + self.go)
        lane = self.lane * (1 - slow) + slow * np.where(np.arange(10) % 2, .80, 1.0)
        bob, tint = self.beat.env(.20), self.COLORS[self.color]
        if slow:
            tint = tint * (1 - slow) + slow * np.array([rgb("#FF4090"), rgb("#3068FF")] * 5)
        floor = paint(.05 + .10 * self.tile * bob * (1 - slow) + .05 * slow, rgb("#5A20C0")) * IS_KEY[:, None]
        spot = (self.dots[0] * 440 + t * (24 - 14 * slow) * (1 + self.dots[1])) % 440 - 20
        ball = near(spot, 56 + 122 * self.dots[1], 7.5).max(1) * (.45 + .15 * bob)
        out = floor + paint(np.clip(ball, 0, 1) * IS_KEY, rgb("#D8E4FF"))
        way = 1 if not back else -1
        for lag, power in ((.030, .30), (.014, .55), (0, 1.0)):
            b = a - TAU * lag * way
            w = near(201 + 158 * lane * np.cos(b), 122 - 47 * lane * np.sin(b), 11)
            k = w.argmax(1)
            out = cover(np.clip(out, 0, 1), np.clip(w.max(1) * power, 0, 1) * IS_KEY, tint[k])
        out[IS_BAR] = tint[0] * (.18 + .55 * bob)
        out[IS_LOGO] = rgb("#D8E4FF") * (.30 + .65 * bob)                                   # the mirror ball
        self.info = "all skate" if t < 13 else "whoever is in front picks the color" if t < 44 else "couples only. Go ask" if t < 58 else "no? Nachos, then" if t < 67 else "reverse skate. Somebody falls"
        r = np.hypot((U - 33.5) / 1.12, V - 7)
        lon = np.arcsin(np.clip((U - 33.5) / 1.12 / np.maximum(np.sqrt(np.maximum(46 - (V - 7) ** 2, .1)), .1), -1, 1))
        tiles = noise(np.floor(lon * 3.4 + t * 1.3 * way) * 3.7, np.floor(V / 2) * 5.1, 1)
        lid = disc(r, 6.6, 1) * (.18 + .82 * (tiles > .52) * tiles)
        u, v = (self.dots[0] * 90 + t * (6 - 3 * slow) * way * (1 + self.dots[1])) % 90 - 11, 15 * self.dots[1]
        lid = np.maximum(lid, (gauss(np.hypot(U[..., None] - u, V[..., None] - v), .9)).max(-1) * .55 * (r > 7.4))
        for s, e, text in ((1, 6, ("ALL", "SKATE")), (9, 13, ("1996",)), (44.5, 50, ("COUPLES", "ONLY")), (67.5, 73, ("REVERSE", "SKATE"))):
            say = there(t, s, e, .3)
            if say:
                lid = lid * (1 - .95 * say) + say * (lines(*text, gain=.95) if len(text) > 1 else big(text[0], "broadway", 12, .95))
        return out, np.clip(lid, 0, 1)


class BacklightsBack(Glow):
    """An ordinary keyboard, a little tired. It goes out. It asks you a few questions in the dark. And then."""
    name, tag, accent, LOOP, hears = "BACKLIGHT'S BACK", "Everybody. Am I original? Am I the only theme? First it goes completely dark, though", rgb("#B62841"), 66.0, True
    OUT, BACK = 9.0, 23.0
    COLOR = np.array([rgb(h) for h in ("#FF1838", "#E8ECFF", "#5A3CFF", "#E8ECFF", "#FF1838")])
    STEPS = ((0, 0, 0, 0, 0), (1, 1, 1, 1, 1), (0, 0, 0, 0, 0), (-1, -1, -1, -1, -1), (1, -1, 1, -1, 1), (-1, 1, -1, 1, -1), (-2, -1, 0, 1, 2), (2, 1, 0, -1, -2))

    def __init__(self, seed=None):
        super().__init__(seed)
        self.beat, self.at = Beat(108), np.array([73., 137, 201, 265, 329])
        self.die = self.OUT - 3.2 * self.rng.random(N) ** 3

    def step(self, c):
        self.beat.step(c)
        return super().step(c)

    def draw(self, t, c):
        t %= self.LOOP
        plain = paint((.50 + .07 * math.sin(t * .9)) * IS_KEY, rgb("#C8D8F0"))
        ordinary = 1 - np.clip((t - self.die) / .05, 0, 1) * (1 - .5 * (noise(t * 19, 1, 1) > .62) * (t < self.OUT - .3)) if t < self.BACK else np.full(N, float(ease((t - 58) / 7)))
        out = plain * ordinary[:, None]
        lid, hit = NOTHING.copy(), self.beat.env(.18)
        if t < self.BACK:
            yeah = [s for s in (13.4, 17.4) if 0 < t - s < .8]
            if yeah:
                a = t - yeah[0]
                out = over(out, paint(.75 * math.exp(-a / .3) * near(201, 122, 70)[:, 0] * IS_KEY, rgb("#FF1838")))
            for a, b, text in ((10.3, 11.5, ("AM I",)), (11.5, 13.2, ("ORIGINAL?",)), (13.4, 14.3, ("YEAH",)), (14.6, 15.9, ("AM I THE",)), (15.9, 17.2, ("ONLY ONE?",)), (17.4, 18.3, ("YEAH",)), (18.6, 19.8, ("AM I",)), (19.8, 21.8, ("BACKLIT?",))):
                say = there(t, a, b, .15)
                if say:
                    lid = say * (big(text[0], "impact", 13) if text[0] == "YEAH" else lines(*text, gain=.9))
            out[IS_BAR], out[IS_LOGO] = rgb("#C8D8F0") * .20 * (t < self.OUT - .8), rgb("#C8D8F0") * .35 * (t < self.OUT)
            self.info = "an ordinary keyboard" if t < 5.6 else "uh oh" if t < self.OUT else "hello?" if t < 10.6 else "am I the only theme?" if t < 18.8 else "am I backlit? No"
            return out, np.clip(lid, 0, 1)
        a = t - self.BACK
        party = 1 - float(ease((t - 57) / 5))
        n = self.beat.n
        step = np.array(self.STEPS[(n // 2) % 8], float)
        self.at += (201 + 64 * (np.arange(5) - 2) + 21 * step - self.at) * min(self.dt * 9, 1)       # five of them, and they have practiced this
        jump = 9 * math.sin(math.pi * min(self.beat.part() * 1.6, 1))
        w = gauss(X[:, None] - self.at, 13) * (.35 + .65 * np.clip((Y[:, None] - 66 + jump) / 26, 0, 1))
        light = np.clip(w @ self.COLOR, 0, 1) * (.42 + .58 * hit)
        wash = paint((.10 + .13 * hit * (n % 2)) * IS_KEY, rgb("#5A2CE0"))
        out = np.maximum(out, party * (1 - (1 - light) * (1 - wash)) * IS_KEY[:, None])
        bang = math.exp(-a / .55)
        out = over(np.clip(out, 0, 1), paint(bang * np.ones(N), rgb("#FFF0F0")))
        out[IS_BAR] = np.maximum(party * rgb("#FF1838") * (.15 + .75 * hit), rgb("#FFFFFF") * bang)
        out[IS_LOGO] = np.maximum(party * rgb("#FF1838") * (.25 + .75 * hit), rgb("#C8D8F0") * .35 * (1 - party))
        self.info = "BACKLIGHT'S BACK" if a < 6 else "all five of them" if t < 57 else "and back to work"
        if a < 3.2:
            lid = lines("BACKLIGHT", "IS BACK") if a > .12 else np.ones((LH, LW))
        elif a < 6:
            lid = big("ALRIGHT", "impact", 12, .55 + .45 * hit)
        else:                                                                              # five little men
            for k, x in enumerate(self.at):
                u, up = 33.5 + (x - 201) / 6.4, jump / 6
                lid = np.maximum(lid, .95 * gauss(np.hypot(U - u, V - 3.6 + up), 1.15))
                lid = np.maximum(lid, .8 * (np.abs(U - u) < 1.2) * (V > 5 - up) * (V < 10 - up))
                arm = 1.7 * (1 if step[k] >= 0 else -1)
                lid = np.maximum(lid, .7 * gauss(to_line(U, V, u - 3, 6.4 - up + arm, u + 3, 6.4 - up - arm)[0], .7))
                for leg in (-1.4, 1.4):
                    lid = np.maximum(lid, .7 * gauss(to_line(U, V, u, 9.4 - up, u + leg, 13.4)[0], .65))
            lid = lid * party * (.55 + .45 * hit)
        return np.clip(out, 0, 1), np.clip(lid, 0, 1)


class DaBaUi(Hands):
    """Everything is blue, the house, the little window and the car. Now and then a key is green."""
    name, tag, accent, hears, LOOP = "DA BA UI", "If I were green, I would die. Press a key and see", rgb("#075BFF"), True, 72.0
    HOUSE = art("......#......", "....##.##....", "..##.....##..", "##.........##", ".#.........#.", ".#..###....#.", ".#..#.#....#.", ".#..###.##.#.", ".#......##.#.", ".#......##.#.", ".###########.")
    CAR = art("......#####......", "....##..#..##....", ".#############+..", "################.", "##.###########.##", "...##........##..")

    def __init__(self, seed=None):
        super().__init__(seed)
        self.beat, self.dead, self.next = Beat(128), {}, 5.0

    def step(self, c):
        self.beat.step(c)
        return super().step(c)

    def draw(self, t, c):
        for k in self.hits():
            if k not in self.dead or t - self.dead[k] > 1.2:
                self.dead[k] = t
        if t > self.next or t < self.next - 60:
            free = np.flatnonzero(IS_KEY & ~np.isin(LAST, list(self.dead)))
            self.dead[int(self.rng.choice(free))], self.next = t, t + float(self.rng.uniform(4.5, 8))
        self.dead = {k: a for k, a in self.dead.items() if 0 <= t - a < 6.5}
        hit = self.beat.env(.22)
        wave = fbm(X / 80 - t * .22, Y / 60, t * .20)
        out = ramp(np.clip(wave * 1.35 - .18, 0, 1), [(0, rgb("#1408A0")), (.35, rgb("#0428FF")), (.7, rgb("#0070FF")), (1, rgb("#20C8FF"))]) * (.55 + .30 * hit)
        out[IS_BAR], out[IS_LOGO] = rgb("#0428FF") * (.35 + .45 * hit), rgb("#0070FF") * (.40 + .55 * hit)
        for k, at in self.dead.items():
            a = t - at
            alive = max(1 - max(a - .35, 0) / .5, 0)
            flick = 1 if a < .35 else alive * (.35 + .65 * (math.sin(a * 60) > -.2))
            back = float(ease((a - 4.6) / 1.8))
            out[k] = out[k] * back + rgb("#10FF38") * flick * (1 - back)
            out = np.where((LAST == k)[:, None], out, out * (1 - (.75 * gauss(np.hypot(X - X[k], Y - Y[k]), 26) * math.exp(-a / .9))[:, None]))       # the others step back
        fresh = [a for a in self.dead.values() if t - a < 2.6]
        self.info = f"{len(self.dead)} of them were green. They died" if len(self.dead) > 1 and fresh else "one key was green. It died" if fresh else "blue house, blue window, blue car"
        t %= self.LOOP
        lid = stamp(NOTHING.copy(), self.HOUSE, 13, 2, .55 + .15 * hit)
        lid = np.maximum(lid, .95 * hit * (np.abs(U - 18) < 1.1) * (np.abs(V - 8) < .6))    # somebody is home
        x = -20 + (t % 24) * 5.6
        car = stamp(NOTHING.copy(), self.CAR, x, 8, .95)
        lid = np.where((U > x - 1) & (U < x + 17) & (V > 7), car, lid)
        lid = np.maximum(lid, .25 * (np.abs(V - 14) < .5))
        for a, b, text in ((2, 6, ("DA BA DEE",)), (19, 23.5, ("IF I WERE", "GREEN")), (23.8, 27.5, ("I WOULD", "DIE")), (46, 50, ("DA BA DIE",))):
            say = there(t, a, b, .25)
            if say:
                lid = lid * (1 - .95 * say) + say * lines(*text, gain=.95)
        return np.clip(out, 0, 1), np.clip(lid, 0, 1)


class GlowGlow(Hands):
    """Four snaps in the dark, and then as much color as fits. Tap a key and the hue you get runs over the whole board."""
    name, tag, accent, hears, LOOP = "GLOW-GLOW", "Wake me up. Choose hue before you go-go. Tap a key, it picks the color", rgb("#FF1694"), True, 62.0
    DAY = np.array([rgb(h) for h in ("#FF1088", "#00D8F0", "#FFF010", "#50FF20", "#FF6A00", "#A020FF")])

    def __init__(self, seed=None):
        super().__init__(seed)
        self.beat, self.flood = Beat(82), []

    def step(self, c):
        self.beat.step(c)
        return super().step(c)

    def draw(self, t, c):
        t %= self.LOOP
        for k in self.hits():
            self.flood = self.flood[-3:] + [(k, t, int(self.rng.integers(6)))]
        self.flood = [f for f in self.flood if 0 <= t - f[1] < 7]
        n, hit, q = self.beat.n, self.beat.env(.25), self.beat.part()
        if t < 7.6:                                                                        # jitterbug
            k, a = int(t // 1.9), t % 1.9
            snap = math.exp(-a / .16) + .8 * math.exp(-max(a - .73, 0) / .16) * (a > .73)
            zone = (X > 26 + 88 * k - 6) & (X < 26 + 88 * (k + 1)) & IS_KEY
            out = paint(np.where(zone, np.clip(.10 + .90 * snap, 0, 1), .012), self.DAY[k])
            out[IS_BAR], out[IS_LOGO] = self.DAY[k] * .6 * min(snap, 1), self.DAY[k] * min(.1 + .9 * snap, 1)
            self.info = "snap, snap"
            return out, lines("JITTER", "BUG", gain=float(np.clip(.15 + .85 * snap, 0, 1)))
        go = float(ease((t - 7.6) / .4) * (1 - ease((t - self.LOOP + .9) / .9)))
        swing = n + (q * 1.5 if q < .62 else .93 + (q - .62) * .18)                         # long, short, long, short
        out = np.zeros((N, 3))
        for j in range(5):                                                                 # five big blobs that cannot sit still
            x = 201 + 165 * math.sin(swing * .79 + j * 1.26)
            y = 120 + 38 * math.sin(swing * 1.57 + j * 2.1) - 12 * math.sin(math.pi * min(q * 1.7, 1))
            out = over(np.clip(out, 0, 1), paint(gauss(np.hypot((X - x) / 1.25, Y - y), 42) * (.60 + .30 * hit), self.DAY[(j + n // 4) % 6]))
        out = out * go
        for k, at, h in self.flood:
            a = t - at
            r = np.hypot(X - X[k], (Y - Y[k]) * 1.2)
            out = cover(np.clip(out, 0, 1), np.clip((a * 420 - r) / 60, 0, 1) * .88 * (1 - float(ease((a - 4.5) / 2.5))), self.DAY[h] * (.70 + .30 * hit))
        out[IS_BAR] = np.where(X[IS_BAR][:, None] < 200, self.DAY[(n // 4) % 6], self.DAY[(n // 4 + 1) % 6]) * (.25 + .60 * hit)
        out[IS_LOGO] = self.DAY[(n // 4 + 2) % 6] * (.35 + .65 * hit)
        self.info = "good choice" if self.flood and t - self.flood[-1][1] < 2 else "choose hue"
        shirt = lines("CHOOSE", "HUE") if (t - 8) % 14 < 7 else lines("GLOW", "GLOW") if (n // 2) % 2 else lines("GO", "GO")
        return np.clip(out, 0, 1), np.clip((.55 + .45 * hit) * (1 - shirt), 0, 1) * go      # black letters on a white shirt


# ---- MISC -------------------------------------------------------------------------------------------------
class BowlingAlley(Glow):
    """Black light, a glowing ball, and the number pad is the rack. Three strikes. Then the split. Then the gutter."""
    name, tag, accent, LOOP = "BOWLING ALLEY", "Cosmic. Sticky. Undefeated. The number pad is the rack, and yes, there is a 7-10 split", rgb("#B8FF00"), 78.0
    PINS = [(318, 131), (334, 114), (334, 131), (350, 94), (350, 131), (350, 151), (366, 78), (366, 94), (366, 122), (366, 159)]
    ROLLS = ((), (), (), (6, 9), (6, 9), None)                                             # what is still standing afterwards. None: gutter
    SAYS = (("STRIKE",), ("STRIKE",), ("TURKEY",), ("7-10", "SPLIT"), ("SO", "CLOSE"), ("GUTTER",))
    EACH, HIT = 13.0, 3.6

    def __init__(self, seed=None):
        super().__init__(seed)
        self.pin = np.array([int(key_at(*p)) for p in self.PINS])
        self.speck, self.hue = self.rng.random(N) * IS_KEY, self.rng.integers(0, 4, N)
        self.fly = self.rng.uniform(-1, 1, (3, 14))

    def draw(self, t, c):
        t %= self.LOOP
        n, a = int(t // self.EACH), t % self.EACH
        left, lost = self.ROLLS[n], self.ROLLS[n] is None
        rack = np.ones(10)
        if n == 4:
            rack[[k for k in range(10) if k not in self.ROLLS[3]]] = 0
        after = np.array([0.0 if not lost and k not in left else 1.0 for k in range(10)])
        carpet = np.array([rgb(h) for h in ("#FF20C0", "#20E8FF", "#FFD020", "#60FF30")])[self.hue]
        out = paint(.045 * IS_KEY, rgb("#5010FF")) + carpet * (.20 * (self.speck > .80) * ((Y < 90) | (Y > 160)) * (X < 308) * (.7 + .3 * np.sin(t * 1.3 + self.speck * 60)))[:, None]
        lane = IS_KEY & (Y > 90) & (Y < 160) & (X < 308)
        out[lane] = rgb("#8020C0") * .20
        for x, y in ((150, 131), (169, 114), (164, 151)):                                  # the arrows
            out[int(key_at(x, y))] = rgb("#FF9A20") * .55
        k = span(a, .8, self.HIT) ** .92
        bx = 24 + 294 * k
        by = 146 - 26 * ease(k * 1.05 - .05) if not lost else 146 + 24 * ease((k - .30) / .25)
        if n == 4:
            by = 146 - 24 * ease(k)
        if .8 < a < self.HIT + (.45 if lost or n == 4 else 0):
            if a > self.HIT:
                bx += 105 * (a - self.HIT)
            d = np.hypot(X - bx, Y - by)
            out = over(np.clip(out, 0, 1), paint(np.clip(.40 * np.exp(-np.maximum(bx - X, 0) / 46) * (X < bx) * gauss(Y - by, 13), 0, 1) * IS_KEY, rgb("#60FF20")))
            out = cover(out, np.clip(1.15 * gauss(d, 13.5), 0, 1) * IS_KEY, rgb("#B8FF00"))
        crash = a - self.HIT
        stand = rack * (1 if crash < 0 else after)
        if a > 10.2 and n != 3:                                                            # the machine sets them up again
            stand = np.maximum(stand, float(ease((a - 10.2) / 1.2)))
        out[self.pin] = np.maximum(out[self.pin] * .4, paint(stand * .95, rgb("#F4F0FF")))
        down = int((rack * (1 - after)).sum())
        if crash > 0 and down:
            fx = 326 + self.fly[0] * 26 + (70 * self.fly[1] - 10) * crash * 1.6
            fy = 122 + self.fly[2] * 34 + 90 * self.fly[2] * crash
            out = over(np.clip(out, 0, 1), paint(np.clip(near(fx, fy, 10).max(1) * math.exp(-crash / .50), 0, 1) * IS_KEY, rgb("#FFFFFF")))
            out = over(out, paint(math.exp(-crash / .30) * .6 * np.exp(-np.abs(X - 335) / 90), rgb("#FF60D0")))
        won = n < 3 and 0 < crash < 5.4
        if won:                                                                            # and everybody is up
            run = (X / 350 * 2 + Y / 200 - crash * 1.1) % 1
            glow = float(ease(crash / .5) * (1 - ease((crash - 4.4) / 1)))
            out = np.where(np.isin(LAST, self.pin)[:, None], out, over(np.clip(out, 0, 1), hue(run) * (.42 * glow * IS_KEY)[:, None]))
        out[IS_BAR] = rgb("#7010FF") * .35 + rgb("#B8FF00") * .5 * won * (.5 + .5 * math.sin(crash * 5))
        out[IS_LOGO] = rgb("#B8FF00") * (.30 + .65 * (won * (.5 + .5 * math.sin(crash * 5))))
        said = (("strike", "strike again", "three in a row. That is a turkey", "the seven and the ten. Nobody makes that", "right through the middle", "gutter. We do not talk about it")[n])
        self.info = said if crash > .3 else "shoes: size 10, still warm" if n == 0 else "same line, same arrow" if n < 3 else "easy now"
        if crash < .1:
            lid = .30 * ((np.abs(V - .6) < .6) | (np.abs(V - 13.4) < .6))
            for x, y in self.PINS:
                i = self.PINS.index((x, y))
                lid = np.maximum(lid, .95 * stand[i] * gauss(np.hypot(U - 43 - (x - 318) / 5.2, V - 6 - (y - 122) / 10.5), .85))
            u, v = 2 + 39 * k, 6 + (by - 122) / 5.4
            if a > .8:
                lid = np.maximum(lid, disc(np.hypot(U - u, V - v), 2.5, 1) * (1 - .9 * gauss(np.hypot(U - u - 1.1 * math.cos(t * 9), V - v - 1.1 * math.sin(t * 9)), .7)))
            return np.clip(out, 0, 1), lid
        text = self.SAYS[n]
        say = there(a, self.HIT + .1, 10.4, .2)
        blink = 1 if n > 2 else .55 + .45 * (crash * 2.2 % 1 < .6)
        return np.clip(out, 0, 1), say * blink * (big(text[0], "impact", 12) if len(text) == 1 else lines(*text))


class Ticket847(Glow):
    """A waiting room. Your number is on the keys: 8, 4, 7. They are at 843, so it cannot be long."""
    name, tag, accent, LOOP = "TICKET 847", "Please wait until your number is called. It will not be called", rgb("#39FF14"), 86.0
    CALLS = ((2, "843"), (14, "844"), (26, "845"), (39, "846"), (55, "848"), (65, "849"))

    def __init__(self, seed=None):
        super().__init__(seed)
        self.mine = [LAMP[0x25], LAMP[0x21], LAMP[0x24]]                                   # 8, 4 and 7 on the number row
        free = np.flatnonzero(IS_KEY & (ROW > 2) & (X < 304) & (LAST != LAMP[0x2C]))        # nobody sits on the space bar
        self.seat = self.rng.permutation(free)[:22]
        self.coat = np.array([rgb(h) for h in ("#8A3020", "#305080", "#806020", "#405030", "#703060", "#A05020")])[self.rng.integers(0, 6, 22)]
        self.go = np.concatenate([[2.6, 14.6, 26.6, 39.6, 55.6, 65.6], np.sort(self.rng.uniform(20, 72, 16))])

    def draw(self, t, c):
        t %= self.LOOP
        off = 1 - float(ease((t - 80) / .1)) * (1 - float(ease((t - 85) / .8)))
        hum = .94 + .06 * (noise(t * 11, 3, 3) > .2)
        out = paint((.13 + .05 * (Y < 85)) * hum * IS_KEY, rgb("#D8FFE0"))                 # fluorescent, and one of them hums
        here = 1 - np.clip((t - self.go) / 1.2, 0, 1)
        out[self.seat] = np.maximum(out[self.seat] * (1 - here[:, None]), self.coat * (.62 * here)[:, None])
        call = [k for k in self.CALLS if k[0] <= t]
        since, number = (t - call[-1][0], call[-1][1]) if call else (9.0, "843")
        ding = math.exp(-since / .5)
        board = IS_KEY & (ROW < 2)
        out = over(np.clip(out, 0, 1), paint(board * .60 * ding, rgb("#39FF14")))
        hope = there(t, 46, 55.1, 3) * (.5 + .5 * math.sin(t * 3.4))
        gone = float(ease((t - 56) / 1.5))
        for k in self.mine:
            out[k] = rgb("#FFB020") * (.62 + .38 * hope) * (1 - .45 * gone)
        out = out * off
        out[self.mine] = np.maximum(out[self.mine], np.tile(rgb("#FFB020") * .40, (3, 1)) * (1 - off))      # you are still there
        out[IS_BAR], out[IS_LOGO] = rgb("#D8FFE0") * .16 * off, rgb("#39FF14") * (.18 + .80 * ding) * off
        self.info = "you have 847. They are at 843, so it cannot be long" if t < 14 else "somebody called in sick" if t < 26 else "845. The pen is on a chain" if t < 39 else "846! You are next" if t < 55 else \
            "848" if t < 60 else "you look at your ticket. You look at the sign" if t < 73 else "closed for lunch" if t < 80 else "somebody turns off the light"
        if 73 < t:
            return out, lines("CLOSED", gain=.9 * there(t, 73, 76.4, .1)) if t < 76.4 else lines("FOR", "LUNCH", gain=.9 * there(t, 76.4, 80.1, .1) * (off == 1))
        if since < 1.5:
            return out, lines("NOW", "SERVING", gain=.9)
        return out, big(number, "highway", 13, .95 if since > 1.9 or since * 6 % 1 < .5 else .3)


class Y2k(Glow):
    """December 31, 1999, one minute to midnight. The bathtub is full of water. Everybody looks at the clock."""
    name, tag, accent, LOOP = "Y2K", "Nothing happened. That was the achievement", rgb("#2EE84E"), 62.0
    ZERO = 30.0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.fall, self.speed = self.rng.random(24), self.rng.uniform(.16, .34, 24)
        self.col = np.clip((X - 26) / 350 * 23.99, 0, 23).astype(int)
        self.wake = self.ZERO + 1.5 + 1.2 * self.rng.random(N)

    def draw(self, t, c):
        t %= self.LOOP
        fear = span(t, 8, self.ZERO) ** 2 * (t < self.ZERO)
        head = (self.fall[self.col] + t * self.speed[self.col] * (1 + .6 * fear)) % 1.35
        tail = head * 150 + 40 - Y
        rain = np.where((tail > 0) & IS_KEY, np.exp(-np.maximum(tail, 0) / 40), 0)
        shake = 1 - .75 * fear * (noise(X / 40, t * 15, 2) > .60)
        out = paint((.07 + .60 * rain) * shake * IS_KEY, rgb("#20FF48"))
        out = out + paint(np.where((tail > 0) & (tail < 17), .35, 0) * IS_KEY * shake, rgb("#C8FFD8"))
        dark = (t >= self.ZERO) * (1 - np.clip((t - self.wake) / .25, 0, 1))
        out = out * (1 - dark)[:, None]
        calm = float(ease((t - 34) / 5) * (1 - ease((t - 58) / 4)))                         # and it is just a keyboard again
        out = out * (1 - calm) + calm * paint((.34 + .05 * noise(X / 60, Y / 50, t / 3)) * IS_KEY, rgb("#58B0FF"))
        seconds = 59 - int(self.ZERO - t) if t < self.ZERO else int(t - self.ZERO)
        tick = math.exp(-((t - self.ZERO) % 1) / .12)
        out[IS_BAR] = (rgb("#FF2010") * fear * (.25 + .6 * tick) + rgb("#20FF48") * .14 * (1 - fear)) * (1 - dark[IS_KEY].max()) + rgb("#58B0FF") * .2 * calm
        out[IS_LOGO] = rgb("#20FF48") * (.25 + .70 * tick) if t < self.ZERO else rgb("#58B0FF") * .5 * calm
        self.info = "the bathtub is full of water, just in case" if t < 12 else "nobody dares to touch the elevator" if t < 21 else "here it comes" if t < self.ZERO else "..." if t < 32 else "oh" if t < 35 else \
            "nothing happened" if t < 42 else "at least 300 billion dollars, and nothing happened. That was the achievement"
        if t < self.ZERO:
            return out, lines(f"23:59:{seconds:02d}", gain=.62 + .33 * tick)
        if t < 31.7:
            return out, NOTHING.copy()
        if t < 34.4:
            return out, lines("1900" if t < 32.8 else "2000", gain=.95 if t > 32.8 else .4 + .5 * (noise(t * 17, 1, 1) > .4))
        if t < 42:
            return out, lines("NOTHING", gain=.9 * there(t, 35, 38.3)) if t < 38.3 else lines("HAPPENED", gain=.9 * there(t, 38.3, 41.6))
        text = word("THAT WAS THE ACHIEVEMENT", "highway", 9)
        return out, put(NOTHING.copy(), text, 68 - (t - 42) * (68 + text.shape[1]) / 18, .9)


class Blackout77(Glow):
    """A hot night in July. Lightning takes the lines out one by one, and the city with them. Then somebody finds a generator and two turntables."""
    name, tag, accent, LOOP, hears, can_level = "BLACKOUT '77", "The night the Bronx came away with turntables", rgb("#F2A32B"), 104.0, True, True
    STRIKES = ((9.0, 262, 420), (14.2, -10, 140), (18.6, 140, 262))
    DECK = ((112.0, 124.0), (290.0, 124.0))

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.beat = Beat(104)
        self.win = np.array([rgb(h) for h in ("#FFB040", "#FFD890", "#FF8A28", "#A8C8FF")])[r.choice(4, N, p=(.42, .25, .23, .10))]
        self.lit, self.fader, self.deck = r.uniform(.15, .75, N) * (r.random(N) > .22) * IS_KEY, 201.0, [np.hypot(X - x, Y - y) for x, y in self.DECK]
        self.angle = [np.arctan2(Y - y, X - x) for x, y in self.DECK]
        self.views = {}
        for level, (u, v) in ((False, (U, V)), (True, (LU, LV))):
            tall = 4 + 8 * noise(np.floor((u + 2) / 5) * 3.3, 1, 1) + 2.4 * np.exp(-((u - 30) / 7) ** 2)
            house = (v > 13.5 - tall) & (v < 13.6)
            pane = house & (np.floor(u) % 5 != 3) & (np.floor(v) % 2 == 0) & (noise(np.floor(u) * 7.7, np.floor(v) * 5.3, 2) > .42)
            river = (v > 14.4) * (.5 + .5 * np.sin(u * 1.9 + np.floor(v) * 2.2)) * np.exp(-(v - 14.4) / 7) * .5
            star = (noise(np.floor(u * 1.1) * 9.1, np.floor(v) * 7.7, 5) > .90) * (v < 13.5 - tall)
            self.views[level] = u, v, house, pane, river, star

    def step(self, c):
        self.beat.step(c)
        return super().step(c)

    def draw(self, t, c):
        t %= self.LOOP
        back = float(ease((t - 96.5) / .3))                                                # a day later
        on = np.ones(N)
        flash = 0.0
        for at, x0, x1 in self.STRIKES:
            a = t - at
            if a > 0:
                here = (X > x0) & (X <= x1)
                on = np.where(here, np.where(noise(X / 30, a * 9, 1) > .5, .35, 1) * (a < .55), on)
                flash = max(flash, math.exp(-a / .09) + .7 * math.exp(-max(a - .22, 0) / .07) * (a > .22))
        on = np.maximum(on, back)
        tv = 1 - .35 * (self.lit > .62) * noise(t * 5, np.arange(N) * 3.1, 1)
        out = self.win * (self.lit * on * tv)[:, None] + paint(.020 * np.ones(N), rgb("#2040C0"))
        out = over(np.clip(out, 0, 1), paint(min(flash, 1) * np.clip(1 - (Y - 56) / 190, 0, 1) * .85, rgb("#D8E0FF")))
        dark = there(t, 19.5, 96.5, 1.0)
        for start, way, y in ((20.5, 1, 151), (23.4, -1, 113), (27.5, 1, 169)):              # headlights, the only light on the street
            a = t - start
            if 0 < a < 7:
                x = -20 + 62 * a if way > 0 else 420 - 62 * a
                ahead = (X - x) * way
                out = over(out, paint((np.abs(Y - y) < 9) * np.clip(gauss(ahead, 9) + (ahead > 0) * np.exp(-np.maximum(ahead, 0) / 46) * .5, 0, 1) * .85, rgb("#FFF0C8")))
        party = there(t, 33, 96.6, 1.8)
        if party:
            hit, q = self.beat.env(.16), self.beat.part()
            cut = (self.beat.n // 4) % 2
            self.fader += ((112 if cut else 290) - self.fader) * min(self.dt * 14, 1)
            show = np.zeros((N, 3))
            for k, (r, a) in enumerate(zip(self.deck, self.angle)):
                live = 1.0 if k != cut else .45
                turn = t * TAU * 33.3 / 60 + (.8 * math.sin(q * TAU * 2) * (self.beat.n % 8 == 7) if k != cut else 0)                     # and on every eighth beat he scratches
                shine = .30 + .70 * (.5 + .5 * np.cos(2 * (a - turn))) ** 4
                show += paint(np.clip((52 - r) / 9, 0, 1) * (r > 14) * shine * live * (.45 + .35 * hit), rgb("#C8CCE8"))
                show += paint(np.clip((16 - r) / 6, 0, 1) * live, rgb("#FF3010") if k else rgb("#20A0FF"))
            crowd = ((ROW < 2) | (ROW == 6)) & IS_KEY
            bounce = (.5 + .5 * np.sin(np.arange(N) * 2.3)) > .35
            show += paint(crowd * bounce * (.12 + .55 * hit * ((np.arange(N) + self.beat.n) % 2)), rgb("#F2A32B"))
            meter = IS_KEY & (np.abs(X - 201) < 13) & (ROW > 1) & (ROW < 6)
            show[meter] = paint(np.clip((.30 + .75 * hit) * 5 - (151 - Y[meter]) / 19, 0, 1), rgb("#30FF50"))
            show = cover(np.clip(show, 0, 1), gauss(X - self.fader, 13) * (ROW == 6) * IS_KEY, rgb("#FFFFFF"))
            out = out * (1 - .92 * party) + party * np.clip(show, 0, 1) * IS_KEY[:, None]
            out[IS_BAR], out[IS_LOGO] = rgb("#F2A32B") * party * (.12 + .60 * hit), rgb("#F2A32B") * party * (.25 + .75 * hit)
        else:
            glow = float(on[IS_KEY].mean())
            out[IS_BAR], out[IS_LOGO] = rgb("#FFB040") * .24 * glow + rgb("#D8E0FF") * min(flash, 1) * .8, rgb("#FFB040") * .45 * glow + rgb("#D8E0FF") * min(flash, 1) * .5
        self.info = "a hot night in July" if t < 9 else "lightning, upstate" if t < 18.6 else "and out" if t < 26 else "the whole city. You can see the stars" if t < 33 else "somebody has a generator and two turntables" if t < 60 else \
            "in the morning everybody in the Bronx is a DJ" if t < 96.5 else "one day later"
        u, v, house, pane, river, star = self.views[bool(c.level)]
        gone = [span(t, at, at + .5) for at, _, _ in self.STRIKES]
        light = np.where(u > 45, 1 - gone[0], np.where(u < 22, 1 - gone[1], 1 - gone[2]))
        light = np.maximum(light, back)
        lid = np.maximum(pane * .85 * light, river * light) + .05 * house
        lid = np.maximum(lid, star * .55 * dark * (.6 + .4 * np.sin(t * 2 + u)))
        lid = np.where(house, lid, np.maximum(lid, min(flash, 1) * (v < 13.5) * .75))
        if t < 5.4:
            lid = lines("JULY 13", "1977", gain=.9 * there(t, .4, 5.2))
        elif party > .5:                                                                   # a record, almost from above
            hit = self.beat.env(.16)
            r = np.hypot((U - 33.5) / 2.9, V - 7)
            a = np.arctan2(V - 7, (U - 33.5) / 2.9)
            rec = disc(r, 6.9, .8) * (.16 + .55 * (.5 + .5 * np.cos(2 * (a - t * TAU * 33.3 / 60))) ** 5 + .10 * (np.sin(r * 5) > .3)) * (r > 2.2) + disc(r, 1.9, .6) * (.5 + .5 * hit)
            arm = .8 * gauss(to_line(U, V, 62, 1, 45, 6.5)[0], .7)
            say = there(t, 60, 65, .3)
            lid = np.maximum(rec, arm) * party * (1 - .93 * say) + say * lines("EVERYBODY", "IS A DJ", gain=.95)
        return np.clip(out, 0, 1), np.clip(lid, 0, 1)


# ---- OPS --------------------------------------------------------------------------------------------------
class HostOutage(Glow):
    """A calm evening on the scope: mustard targets on navy glass. Then the glass goes black. What is left is what was always there."""
    name, tag, accent, LOOP = "HOST OUTAGE", "The scopes went dark. The airplanes did not", rgb("#CDB53C"), 92.0
    DOWN, UP = 28.0, 68.0

    def __init__(self, seed=None):
        super().__init__(seed)
        r, n = self.rng, 10
        way = np.concatenate([r.uniform(-.35, .35, 5), r.uniform(-.35, .35, 5) + math.pi])
        self.x0, self.y0 = r.uniform(30, 372, n), np.array([84, 100, 118, 138, 158, 92, 108, 128, 146, 166.0])[r.permutation(n)]
        self.vx = 6.2 * np.cos(way) * r.uniform(.8, 1.25, n)
        self.when, self.tag_ = r.uniform(0, 1.3, n), np.where(np.arange(n) % 4 == 3, 1, 0)
        self.star = r.random(N) * IS_KEY

    def at(self, t):
        """Where they are. Nobody asks whether the computer is running."""
        return (self.x0 + self.vx * t - 10) % 382 + 10, self.y0 + 9 * np.sin(.05 * t + self.when * 5)

    def draw(self, t, c):
        t %= self.LOOP
        x, y = self.at(t)
        a = t - self.DOWN
        scope = 1.0 if a < 0 else .25 + .6 * (noise(t * 21, 1, 1) > .5) if a < .7 else 0.0
        up = span(t, self.UP, self.UP + 5)
        out = np.zeros((N, 3))
        if scope or up:
            level = max(scope, 1.0 * (up > 0))
            sx, sy = self.at(self.DOWN if 0 < a < 40 else math.floor(t))                    # a new position every second, frozen while it dies
            shown = (np.arange(10) / 10 <= up) if up else np.ones(10)
            out = paint((.10 + .05 * (np.abs(X - 140 - .35 * (Y - 120)) < 9) + .05 * (np.abs(Y - 104 - .12 * (X - 200)) < 7)) * IS_KEY * level, rgb("#1838A0"))
            for back in (3, 2, 1):                                                         # where they were
                bx, by = self.at(math.floor(t) - 2.6 * back if not 0 < a < 40 else self.DOWN - 2.6 * back)
                out = cover(out, np.clip((near(bx, by, 6.5) * shown).max(1), 0, 1) * (.30 - .07 * back) * level * IS_KEY, rgb("#CDB53C"))
            w = near(sx, sy, 7.5) * shown
            k = w.argmax(1)
            tint = np.where(self.tag_[k][:, None] > 0, rgb("#07CDED"), rgb("#FFD820"))
            out = cover(out, np.clip(w.max(1) * 1.2, 0, 1) * level * IS_KEY, tint)
            block = near(sx + 25, sy - 17, 8.5) * shown                                     # call sign and altitude
            out = cover(out, np.clip(block.max(1), 0, 1) * .42 * level * IS_KEY, tint)
        if a > .7 and up < 1:
            real = float(ease((a - 1.2) / 1.5)) * (1 - up)
            out = np.maximum(out, paint(.016 * IS_KEY + .09 * (self.star > .93) * real, rgb("#8098FF")))
            for k in range(10):                                                            # the same ten airplanes
                d = np.hypot(X - x[k], Y - y[k])
                q, b = (t + self.when[k]) % 1.15, (t + self.when[k] * 2) % 1.4
                strobe = (q < .05) + (.16 < q < .21)
                out = over(np.clip(out, 0, 1), paint(real * np.clip((.60 + .40 * strobe) * gauss(d, 9.5) + .28 * strobe * gauss(d, 24), 0, 1) * IS_KEY, rgb("#F4F6FF")))
                out = over(out, paint(real * .55 * math.exp(-b / .14) * gauss(d, 19) * IS_KEY, rgb("#FF1808")))
        out[IS_BAR] = rgb("#1838A0") * .4 * max(scope, up) + rgb("#FF1808") * .05
        out[IS_LOGO] = rgb("#CDB53C") * (.65 * max(scope, up)) + rgb("#F4F6FF") * (.8 * ((t % 1.15) < .05)) * (scope + up == 0)
        self.info = "ten airplanes, a quiet evening" if t < 18 else "coffee" if t < self.DOWN else "the scopes went dark" if t < 34 else "the airplanes did not" if t < 46 else "paper strips, and a good memory" if t < 58 else \
            "and all ten are where they should be" if t < self.UP else "it comes back, one target at a time"
        lid = NOTHING.copy()
        u, v = (x - 10) / 382 * 67, 1.5 + (y - 76) / 98 * 12
        if scope or up:
            for k in range(10):
                if up and k / 10 > up:
                    continue
                stamp(lid, art("#"), u[k], v[k], .95 * max(scope, up > 0))
                stamp(lid, art("###", "##."), u[k] + 3, v[k] - 3, .42 * max(scope, up > 0))
                stamp(lid, art("-"), u[k] + 1, v[k] - 1, 1)
        elif a > 1:
            for k in range(10):
                q = (t + self.when[k]) % 1.15
                strobe = (q < .05) + (.16 < q < .21)
                lid = np.maximum(lid, (.35 + .65 * strobe) * gauss(np.hypot(U - u[k], V - v[k]), .8 + .7 * strobe))
        for s, e, text in ((self.DOWN + .9, self.DOWN + 5, ("HOST", "DOWN")), (self.UP + 1, self.UP + 5, ("BACK", "ONLINE"))):
            say = there(t, s, e, .3)
            if say:
                lid = lid * (1 - .93 * say) + say * lines(*text, gain=.9)
        return np.clip(out, 0, 1), np.clip(lid, 0, 1)


# ---- SIGNAL -----------------------------------------------------------------------------------------------
class Uvb76(Hands):
    """It buzzes, day and night. Once in a while a man reads a name and some numbers, and then it buzzes."""
    name, tag, accent, LOOP = "UVB-76", "The buzzer does not take requests. 4625 kHz, 25 times a minute, day and night", rgb("#C9A227"), 108.0
    EVERY, LONG, VOICE = 2.4, 1.15, (62.4, 81.6)
    TEXT = "NZHTI NZHTI   19 683   KEFIR   42 07 88 15"          # its name since the last days of 2020

    def __init__(self, seed=None):
        super().__init__(seed)
        self.asked, self.no = [], -9.0

    def draw(self, t, c):
        t %= self.LOOP
        for _ in self.hits():
            self.asked = self.asked[-19:] + [t]
        self.asked = [a for a in self.asked if 0 <= t - a < 5]
        if len(self.asked) >= 8 and not 0 <= t - self.no < 6:
            self.no = t
        speaks = there(t, *self.VOICE, .3)
        a = t % self.EVERY
        buzz = float(ease(a / .05) * (1 - ease((a - self.LONG) / .06))) * (0 if self.VOICE[0] - .1 < t < self.VOICE[1] + .1 else 1)
        rough = .55 + .45 * np.sin(X * .42 + 2.6 * math.sin(t * 7.3)) * np.sin(Y * .30 + t * 9.1)
        out = paint((.030 + .015 * noise(X / 50, Y / 50, t / 3)) * IS_KEY, rgb("#C9A227"))
        out = out + paint(buzz * (.18 + .72 * rough) * np.exp(-(np.hypot((X - 201) / 1.9, Y - 122) / 105) ** 2) * IS_KEY, rgb("#FFB818"))
        talk = float(np.clip(1.6 * noise(t * 4.6, 2, 8) - .25, 0, 1)) * speaks
        out = over(np.clip(out, 0, 1), paint(talk * np.exp(-(np.hypot((X - 201) / 1.6, Y - 122) / (26 + 40 * talk)) ** 2) * IS_KEY, rgb("#FF3018")))
        out[IS_BAR], out[IS_LOGO] = rgb("#FFB818") * .40 * buzz + rgb("#FF3018") * .3 * talk, rgb("#FFB818") * (.10 + .80 * buzz) + rgb("#FF3018") * .8 * talk
        out = np.clip(out, 0, 1)
        self.info = "the buzzer does not take requests" if 0 <= t - self.no < 5 or self.asked else "a man reads a name and some numbers" if speaks else "it buzzes" if t < 30 or t > 90 else "nobody has ever said why"
        if 0 <= t - self.no < 2.6 and captions():
            return out, lines("NO", "REQUESTS", gain=.95)
        if speaks and captions():
            text = word(self.TEXT, "highway", 9)
            return out, put(NOTHING.copy(), text, 68 - (t - self.VOICE[0]) * (68 + text.shape[1]) / (self.VOICE[1] - self.VOICE[0]), .92)
        if speaks:                                          # his voice, as a line
            return out, np.clip(1.2 - np.abs(V - 7 - 6 * talk * np.sin(U * .55 + t * 23) * np.sin(U * .13 - t * 5)) * .75, 0, 1) * (.35 + .6 * talk) * speaks
        saw = ((U / 4.2 - t * 6) % 1) * 2 - 1
        wave = np.clip(1.2 - np.abs(V - 7 - 5.2 * saw) * .7, 0, 1) if buzz > .5 else .75 * (np.abs(V - 7) < .5)
        say = there(t, 1.2, 6.5, .3) * captions()
        return out, np.clip(wave * (.35 + .55 * buzz) * (1 - .95 * say) + say * lines("4625", "KHZ", gain=.9), 0, 1)


class RedSprite(Glow):
    """A storm far away, flickering inside its clouds. Look above it, not at it."""
    name, tag, accent, LOOP, can_level = "RED SPRITE", "Red lightning, fifty miles up. The first picture of one was an accident", rgb("#E83C5A"), 74.0, True
    BOLTS = ((1.2, 150), (4.0, 90), (6.7, 300), (9.4, 270), (12.3, 60), (14.8, 180), (17.6, 340), (20.6, 210), (24.1, 100), (27.2, 330), (30.0, 200), (32.5, 120), (35.8, 290), (38.8, 240), (41.6, 70), (44.6, 170),
             (47.9, 310), (50.4, 60), (53.3, 220), (56.0, 300), (59.0, 140), (61.8, 195), (65.0, 260), (67.5, 110), (71.0, 320))
    SPRITES = (7, 15, 21)                                                                  # the big ones that hit the ground

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.star = r.random(N) * IS_KEY * (Y < 125)
        self.views = {}
        for level, (u, v) in ((False, (U, V)), (True, (LU, LV))):
            top = 11.4 + 1.5 * (fbm(u / 6, 3, 1) - .5) * 2
            self.views[level] = u, v, np.clip((v - top) / 1.1 + .5, 0, 1), (noise(np.floor(u) * 9.1, np.floor(v) * 7.3, 3) > .93) * (v < top - 1)
        self.shape = {k: self.jelly(*self.views[k][:2]) for k in self.views}

    @staticmethod
    def jelly(u, v):
        """A jellyfish, up to thirty miles wide: a bright head, and thin threads that hang down from it."""
        x = u - 33.5
        head = np.exp(-(np.hypot(x / 2.1, v - 2.6) / 3.0) ** 2) + .8 * np.exp(-(np.hypot((x - 10) / 1.3, v - 3.6) / 2.0) ** 2) + .7 * np.exp(-(np.hypot((x + 10) / 1.3, v - 3.4) / 2.0) ** 2)
        threads = sum(gauss(x - at - .28 * (v - 4) * way, .62) * np.clip((v - 3) / 1.5, 0, 1) * np.clip((end - v) / 3, 0, 1) for at, way, end in ((-12, -.6, 8), (-9, .3, 9), (-4.5, -.5, 10), (-1.5, .1, 10.6), (1.8, -.1, 10.4),
                                                                                                                                                       (5, .5, 9.6), (9, -.3, 9), (12, .6, 8)))
        return np.clip(head + .62 * threads, 0, 1)

    def draw(self, t, c):
        t %= self.LOOP
        tex = fbm(X / 48 + t * .02, Y / 26, t / 30)
        cloud = np.clip((Y - 134) / 14 + (tex - .5) * 1.6, 0, 1) * IS_KEY
        out = paint(.028 + .02 * np.exp(-((Y - 104) / 16) ** 2), rgb("#2C40D0")) + paint(cloud * (.05 + .10 * tex), rgb("#5060A0"))
        out = over(out, paint(.26 * (self.star > .88) * (.6 + .4 * np.sin(t * 2 + self.star * 60)), rgb("#DCE6FF")))
        u, v, deck, star = self.views[bool(c.level)]
        lid = np.maximum(star * .42, deck * (.05 + .07 * fbm(u / 7, v / 3, t / 20)))
        shot, bar = None, 0.0
        for n, (at, x) in enumerate(self.BOLTS):
            a = t - at
            if not 0 < a < 6:
                continue
            strong = n in self.SPRITES
            flick = max(math.exp(-a / .07), .75 * math.exp(-max(a - .17, 0) / .09) * (a > .17), .5 * math.exp(-max(a - .38, 0) / .12) * (a > .38)) * (1 if strong else .62)
            glow = flick * np.exp(-(np.hypot((X - x) / 1.5, Y - 160) / (44 + 22 * strong)) ** 2)
            out = over(np.clip(out, 0, 1), paint(np.clip(glow * (.25 + .9 * cloud), 0, 1) * IS_KEY, rgb("#D8D0FF")))
            lid = np.maximum(lid, deck * np.clip(flick * 1.3 * np.exp(-(np.hypot((u - (x - 26) / 350 * 67) / 2.4, v - 13) / 10) ** 2), 0, 1))
            bar = max(bar, flick * .5)
            if strong:
                b = a - .06
                red = float(b > 0) * math.exp(-max(b - .05, 0) / .13)                      # it is over before you know it. The real one is ten times faster
                body = np.exp(-(np.hypot((X - x) / 1.7, Y - 82) / 24) ** 2) + .55 * sum(gauss(X - x - k * 24 - .1 * k * (Y - 90), 8) for k in (-2, -1, 0, 1, 2)) * np.clip((Y - 84) / 12, 0, 1) * np.clip((140 - Y) / 22, 0, 1)
                out = over(np.clip(out, 0, 1), paint(red * np.clip(body, 0, 1) * IS_KEY, rgb("#FF0C28")) + paint(red * .30 * np.clip(body, 0, 1) * np.clip((Y - 96) / 40, 0, 1) * IS_KEY, rgb("#7030FF")))
                bar = max(bar, red * .4)
                lid = np.maximum(lid, red * self.shape[bool(c.level)])
                if n != self.SPRITES[1] and .9 < a < 4.6:
                    shot = float(there(a, .9, 4.6, .3))
                if n == self.SPRITES[1] and 1.0 < a < 3.6:
                    lid = np.maximum(lid * .2, lines("YOU", "BLINKED", gain=.9 * there(a, 1.0, 3.6)))
        if shot:                                                                           # the camera was running, by accident
            corner = ((np.abs(U - 33.5) > 17) & (np.abs(U - 33.5) < 21.5) & (np.abs(V - 7) > 6.4)) | ((np.abs(np.abs(U - 33.5) - 21) < .6) & (np.abs(V - 7) > 4))
            lid = lid * (1 - shot) + shot * np.maximum(self.jelly(U, V) * .85, .6 * corner)
        out[IS_BAR] = rgb("#D8D0FF") * bar + rgb("#2C40D0") * .07
        since = [t - self.BOLTS[k][0] for k in self.SPRITES if 0 < t - self.BOLTS[k][0] < 1.2]
        out[IS_LOGO] = np.maximum(rgb("#D8D0FF") * bar, rgb("#FF0C28") * (math.exp(-max(since[0] - .1, 0) / .3) if since else .06))
        self.info = "there! Above it" if since else "you had the camera running. By accident" if shot else "you blinked" if 45.5 < t < 48.5 else "a storm, 200 miles away" if t < 14 else "do not look at the clouds, look above them"
        return np.clip(out, 0, 1), np.clip(lid, 0, 1)


class GreenFlash(Glow):
    """A clear horizon over the ocean, and the sun goes down. Do not look away at the end."""
    name, tag, accent, LOOP, can_level = "GREEN FLASH", "One second of green at the last edge of the sun. Do not look away", rgb("#2EE87A"), 76.0, True
    GREEN, LINE = 50.0, 141.0
    SKY = [(0, rgb("#FFC060")), (.25, rgb("#FF7030")), (.55, rgb("#C03868")), (.8, rgb("#4038A0")), (1, rgb("#1828A0"))]

    def draw(self, t, c):
        t %= self.LOOP
        green = self.GREEN <= t < self.GREEN + 1
        down = span(t, 0, self.GREEN)
        night = float(ease((t - self.GREEN - 2) / 17))
        fresh = .14 + .86 * float(ease(t / 3))                                             # as dark as the night was, and then it is the next evening
        cy = 92 + 75.5 * down                                                              # the last edge leaves the last row of sky just in time
        high = np.clip((self.LINE - Y) / 85, 0, 1)
        glow = np.exp(-(np.hypot((X - 201) / 2.1, np.minimum(Y - self.LINE, 0)) / 62) ** 2)
        sky = ramp(np.clip(high * (1.05 + .5 * down) - .28 * glow + .10, 0, 1), self.SKY) * (.36 + .34 * glow + .10 * (1 - down))[:, None]
        sea = ramp(np.clip(.35 + (Y - self.LINE) / 60, 0, 1), self.SKY) * .20 + paint(.05 * np.ones(N), rgb("#1040C0"))
        path = np.exp(-((X - 201) / (20 + .75 * np.maximum(Y - self.LINE, 0))) ** 2) * (.35 + .65 * noise(X / 11, Y / 7 - t * .5, t * 1.7))
        below = np.clip((Y - self.LINE) / 6 + .5, 0, 1)
        sun_low = float(np.clip((cy - 60) / 70, 0, 1))
        tint = rgb("#FFE0A0") * (1 - sun_low) + rgb("#FF5A18") * sun_low
        sea = over(sea, paint(np.clip(path * .75 * (cy - 41 < self.LINE), 0, 1), tint))
        out = sky * (1 - below[:, None]) + sea * below[:, None]
        r = np.hypot(X - 201, (Y - cy) * (1.0 + .18 * down))                               # near the horizon it gets squashed
        disc_ = np.clip((42 - r) / 7 + .5, 0, 1) * (1 - below)
        out = cover(np.clip(out, 0, 1), disc_ * (t < self.GREEN), tint * (.92 + .08 * math.sin(t)))
        out = out * (1 - .86 * night) * fresh
        if green:                                                                          # there
            edge = np.exp(-(np.hypot((X - 201) / 2.0, Y - 131) / 15) ** 2)
            out = cover(np.clip(out, 0, 1), np.clip(1.3 * edge, 0, 1) * IS_KEY, rgb("#08FF50"))
            out = over(out, paint(.10 * np.ones(N), rgb("#08FF50")))
        star = (self.own > .90) * high * night * .45
        out = over(np.clip(out, 0, 1), paint(star * IS_KEY, rgb("#DCE6FF")))
        out[IS_BAR] = tint * .42 * (1 - night) * fresh * (1 - green) + rgb("#1828A0") * .22 * night * float(1 - ease((t - self.LOOP + 1) / 1)) + rgb("#08FF50") * .60 * green
        out[IS_LOGO] = tint * .60 * (1 - night) * fresh * (1 - green) * (t < self.GREEN) + rgb("#08FF50") * green + rgb("#1828A0") * .25 * night
        self.info = "a clear horizon, and nothing to do" if t < 24 else "do not look away now" if t < self.GREEN else "THERE" if green else "did you see it?" if t < 60 else "same time tomorrow"
        u, v = (LU, LV) if c.level else (U, V)
        sea_line, sy = 9.6, .6 + 14.2 * down
        sun = np.clip((5.2 - np.hypot(u - 33.5, (v - sy) * 1.05)) / .9 + .5, 0, 1) * (v < sea_line) * (t < self.GREEN)
        gleam = (v >= sea_line) * np.exp(-((u - 33.5) / (3.2 + .8 * np.maximum(v - sea_line, 0))) ** 2) * (np.sin(v * 2.6 - t * 1.4 + .6 * np.sin(u)) > .1) * .62 * (t < self.GREEN)
        air = np.where(v < sea_line, .30 * np.exp(-np.hypot((u - 33.5) / 2.4, v - sea_line) / 9), .05) * (1 - night)
        lid = np.maximum(np.maximum(sun, gleam), air) * fresh
        if green:
            lid = np.maximum(lid, np.exp(-(np.hypot((u - 33.5) / 3.2, v - 9) / 1.3) ** 2))
        return np.clip(out, 0, 1), np.clip(lid, 0, 1)


FINALLY = (RollerParty, BacklightsBack, DaBaUi, GlowGlow, BowlingAlley, Ticket847, Y2k, Blackout77, HostOutage, Uvb76, RedSprite, GreenFlash)
