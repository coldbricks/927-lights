"""Second batch: live data, games, and big set pieces."""
import math
import time
import numpy as np
from lights.geometry import N, X, Y, U, V, LW, LH, USAGE, IS_KEY, IS_BAR, IS_LOGO, IS_FRONT, LID_MASK, lid_grid
from lights.brush import AMBER, ANG, CX, CYAN, DX, DY, gauss, GOLD, GREEN, ICE, noise, paint, PINK, R, ramp, RED, rgb, TAU, VIOLET, WARM, WHITE
from lights.shows.base import Scene
from lights.shows.first import Radar
from lights.lidtext import Words, centered, put, text_image
from lights.pixels import captions, may, shown

EDGE = (IS_BAR | IS_LOGO)
BLANK = np.zeros((LH, LW))
KX, KY = (X - 36) / 331, (Y - 78) / 91              # 0..1 over the typing area
LAMP = {int(u): i for i, u in reversed(list(enumerate(USAGE))) if u}
UP, DOWN, LEFT, RIGHT = (LAMP[k] for k in (0x52, 0x51, 0x50, 0x4F))
W, A, S, D = (LAMP[k] for k in (0x1A, 0x04, 0x16, 0x07))
STEER = {UP: "u", DOWN: "d", LEFT: "l", RIGHT: "r", W: "u", S: "d", A: "l", D: "r"}
BACK = dict(u="d", d="u", l="r", r="l")


def edge(out, level, color):
    return np.where(EDGE[:, None], paint(np.clip(np.broadcast_to(level, N), 0, 1), color), out)


# ---- the keyboard as a game board: each key knows its neighbors --------------------------------
def _board():
    rows = [[], [], [], [], [], []]
    for i in np.flatnonzero(IS_KEY & (Y > 70)):
        y = {122.0: 113, 159.0: 151}.get(float(Y[i]), Y[i])
        rows[int(np.abs(np.array([78, 94, 113, 131, 151, 169]) - y).argmin())].append(int(i))
    rows = [sorted(r, key=lambda i: X[i]) for r in rows]
    step = {}
    for r, row in enumerate(rows):
        for n, i in enumerate(row):
            near = lambda q: min(rows[q], key=lambda j: abs(X[j] - X[i])) if 0 <= q < 6 else None
            step[i] = dict(l=row[n - 1] if n else None, r=row[n + 1] if n + 1 < len(row) else None, u=near(r - 1), d=near(r + 1))
    return rows, step


ROWS, STEP = _board()
CELLS = [i for r in ROWS for i in r]


def wrap(i, d):
    j = STEP[i][d]
    if j is not None:
        return j
    r = next(n for n, row in enumerate(ROWS) if i in row)
    if d in "lr":
        return ROWS[r][-1 if d == "l" else 0]
    return min(ROWS[-1 if d == "u" else 0], key=lambda j: abs(X[j] - X[i]))


# ---- live data ----------------------------------------------------------------------------------
class RealTraffic(Radar):
    name, tag, accent, needs = "REAL TRAFFIC", "actual planes, right now", CYAN, ("traffic",)
    likes = ("weather",)                                    # for the altimeter setting

    def __init__(self, seed=None):
        Scene.__init__(self, seed)
        self.tape = Words()

    def step(self, c):
        f = c.feeds.traffic
        beam = (c.t * self.RPS * TAU) % TAU
        behind = (beam - ANG) % TAU
        phos = np.exp(-behind / 1.0)
        out = paint(IS_KEY * (.02 + .05 * gauss((R % 55) - 27, 6) + .42 * phos), rgb("#0A6CFF"))
        out += paint(IS_KEY * gauss(behind * np.maximum(R, 25), 13) * .6, ICE) + paint(IS_KEY * gauss(R, 11) * .7, GOLD)
        out += paint(IS_BAR * np.exp(-behind / .7), CYAN) + paint(IS_LOGO * .4, CYAN)
        fresh = f.loaded == f.airport and f.age < 40
        now, sos = time.monotonic(), False
        for p in (f.planes if fresh else []):
            dt = now - p["t"]
            x, y = (p["x"] + p["vx"] * dt) * 165 / 60, -(p["y"] + p["vy"] * dt) * 73 / 60
            fade = .25 + .75 * math.exp(-((beam - math.atan2(y, x)) % TAU) / 2.6)
            color = RED if p["sos"] else GREEN if p["rate"] > 400 else AMBER if p["rate"] < -400 else WHITE
            near = IS_KEY * gauss(np.hypot(DX - x, DY - y), 12) * fade
            out = out * (1 - near[:, None]) + paint(near * 1.15, color)
            sos |= p["sos"]
        if sos:
            out = edge(out, 1.0 if c.t * 1.2 % 1 < .5 else .15, RED)
        self.info = (f"{len(f.planes)} planes within 60 nm of {f.airport}" if fresh else f"waiting for live traffic at {f.airport}")
        text = "  -  ".join(f"{p['name']} {p['type']} {c.feeds.height(p['alt'])}{'' if p['alt'] >= 18000 else ' FT'}"
                           for p in f.planes[:8]) if fresh and f.planes else ("CLEAR SKIES" if fresh else "NO FEED" if f.error else "SCANNING")
        return out, self.tape.draw(c.dt, text, fresh) if may(True) else np.zeros((LH, LW))


class Tape(Scene):
    """An hour of Bitcoin across the keys, the live price on the lid."""
    name, tag, accent, needs = "BTC TAPE", "live price, last hour", GOLD, ("btc",)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.tape, self.seen, self.hit, self.tick, self.last = Words(), None, -99.0, -99.0, 0

    def step(self, c):
        f, t = c.feeds.btc, c.t
        live = f.price > 0 and f.age < 20 and len(f.minutes) > 5
        if not live:
            self.info = "waiting for the BTC feed"
            glow = .12 + .08 * math.sin(t * 2)
            return edge(paint(IS_KEY * glow, AMBER), glow, AMBER), self.tape.draw(c.dt, "NO FEED" if f.error else "BTC", False) if may(True) else np.zeros((LH, LW))
        if self.seen is None:
            self.seen = f.jolts
        if f.jolts != self.seen:
            self.seen, self.hit = f.jolts, t
        if f.price != self.last:
            self.last, self.tick = f.price, t
        line = np.array(f.minutes + [f.price])
        lo, span = line.min(), max(np.ptp(line), f.price * 1e-5)
        change = f.price / line[0] - 1
        color = GREEN if change >= 0 else RED
        h = (np.interp(KX, np.linspace(0, 1, len(line)), line) - lo) / span * .86 + .10
        height = 1 - KY
        out = paint(IS_KEY * np.clip((h - height) * 6 + .5, 0, 1) * (.10 + .22 * KX), color)
        out += paint(IS_KEY * gauss(height - h, .11) * (.5 + .5 * KX), color * .7 + WHITE * .3)
        dot = gauss(KX - 1, .05) * gauss(height - h[LAMP[0x57]], .16)
        out += paint(IS_KEY * dot * (.4 + math.exp(-(t - self.tick) / .3)), WHITE)
        a = t - self.hit
        if a < 1.5:
            out += paint(IS_KEY * gauss(np.hypot(X - 360, Y - 122) - a * 420, 28) * math.exp(-a / .5) * 1.3, WHITE)
        out = edge(out, .35 + .65 * math.exp(-a / .8), color)
        self.info = f"BTC ${f.price:,.2f}, {change:+.2%} over the hour"
        return out, self.tape.draw(c.dt, f"BTC ${f.price:,.0f}  {change * 100:+.2f}% 1H") if may(True) else np.zeros((LH, LW))


class Redline(Scene):
    """A tachometer for the laptop: whichever works harder, CPU or graphics card."""
    name, tag, accent, needs = "REDLINE", "CPU + GPU tachometer", RED, ("load",)
    DIAL = [(0, (0, .1, .8)), (.35, (0, .7, .9)), (.6, (.1, 1, .2)), (.8, (1, .6, 0)), (.92, (1, .05, .05)), (1, (1, 0, .1))]

    def __init__(self, seed=None):
        super().__init__(seed)
        self.v = 0.0

    def step(self, c):
        f, t = c.feeds.load, c.t
        goal = max(f.cpu, f.gpu)
        self.v += (goal - self.v) * (1 - math.exp(-c.dt / (.12 if goal > self.v else .5)))
        v = self.v + (.018 * math.sin(t * 40) if self.v > .92 else .006 * math.sin(t * 9))
        dial = ramp(KX, self.DIAL)
        out = dial * (IS_KEY * (.05 + .8 * np.clip((v - KX) * 22, 0, 1)))[:, None] + paint(IS_KEY * gauss(KX - v, .025), WHITE)
        shift = np.isclose(Y, 78)
        blink = 1.0 if v < .92 or t * 2.5 % 1 < .5 else .1
        out = np.where(shift[:, None], dial * (np.where(KX < v, blink, .06))[:, None], out)
        hot = np.clip((max(f.cpu_c, f.gpu_c) - 45) / 45, 0, 1)
        out = edge(out, .25 + .6 * v, rgb("#2060FF") * (1 - hot) + RED * hot)
        page = int(t / 2.5) % 3
        lid = shown(centered((f"{f.cpu * 100:.0f}% CPU", f"{f.watts:.0f}W GPU", f"{max(f.cpu_c, f.gpu_c)} C")[page], 9), need=True)
        lid = np.vstack([lid[2:12], np.zeros((5, LW))])          # sits above the bar
        lid += (V > 11.5) * (np.clip(v * 68 - U, 0, 1) * .8 + .08) * ((U % 4) > .5)
        self.info = f"CPU {f.cpu:.0%}, GPU {f.watts:.0f} W {f.gpu_c}C"
        return out, lid


class Kitt(Scene):
    """Red scanner. When the speakers talk, it becomes the voice box."""
    name, tag, accent, audio, wild = "KITT", "scanner, talks when it talks", RED, True, True

    def __init__(self, seed=None):
        super().__init__(seed)
        self.pk, self.env, self.talk, self.hold = .02, 0.0, 0.0, 0.0

    @staticmethod
    def sweep(x, t, period=1.7, trail=.24):
        k = t / period % 1
        pos, going = (k * 2, 1) if k < .5 else (2 - k * 2, -1)
        d = (pos - x) * going                       # behind the light is positive
        back = 2 * np.where(going > 0, x, 1 - x) + d   # light still fading from before the bounce
        return np.where(d >= 0, np.exp(-d / trail), np.exp(d / .035)) + .8 * np.exp(-back / trail) * (d < 0)

    def step(self, c):
        lv = c.audio.level
        self.pk = max(lv, self.pk * .5 ** (c.dt / 6), .004)
        self.env = max(lv / self.pk, self.env * math.exp(-c.dt / .07))
        self.hold = .9 if lv > 2e-4 else self.hold - c.dt
        self.talk += ((self.hold > 0) - self.talk) * (1 - math.exp(-c.dt / .12))
        scan, e = 1 - self.talk, min(self.env, 1)
        row = .25 + .75 * gauss(Y - 122, 34)
        out = paint(IS_KEY * (.02 + self.sweep(KX, c.t) * row * scan), RED)
        lid = self.sweep((U - 4) / 60, c.t) * (np.abs(V - 7) < 3.5) * (U % 8 < 7) * scan
        for mid, size in ((.18, .68), (.5, 1), (.82, .68)):
            out += paint(IS_KEY * (np.abs(KX - mid) < .115) * np.clip((e * size * 1.1 - np.abs(Y - 122) / 50) * 7 + .4, 0, 1) * self.talk, RED)
            lid += (np.abs(U - 33.5 - (mid - .5) * 50) < 5.6) * (np.abs(V - 7) <= e * size * 7.6) * (V % 2 == 1) * self.talk
        return edge(out, .12 + .8 * (self.sweep(X / 400, c.t) * scan + e * self.talk), RED), lid


# ---- games --------------------------------------------------------------------------------------
class Snake(Scene):
    """Arrows or WASD. Plays itself until you touch a key."""
    name, tag, accent, keys, game = "SNAKE", "arrows / WASD, on the keys", GREEN, True, True
    best = 0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.idle = 99.0
        self.reset()

    def reset(self):
        self.body, self.dir, self.want, self.grow, self.score = [LAMP[0x09]], "r", ["r"], 3, 0
        self.clock, self.dead, self.ate = 0.0, None, -9.0
        self.drop()

    def drop(self):
        self.food = int(self.rng.choice([i for i in CELLS if i not in self.body]))

    def pilot(self):
        free = [d for d in "lrud" if d != BACK[self.dir] and wrap(self.body[-1], d) not in self.body[1:]]
        room = lambda d: sum(wrap(wrap(self.body[-1], d), e) not in self.body for e in "lrud")
        far = lambda d: abs(X[wrap(self.body[-1], d)] - X[self.food]) + 1.3 * abs(Y[wrap(self.body[-1], d)] - Y[self.food])
        return min(free, key=lambda d: far(d) + (200 if room(d) == 0 else 0)) if free else self.dir

    def step(self, c):
        self.idle += c.dt
        for i in c.hits:
            if i in STEER:
                if self.idle > 12:
                    self.reset()
                self.idle = 0.0
                self.want = (self.want + [STEER[i]])[-2:]
        if self.dead is not None:
            if c.t - self.dead > 1.6:
                self.reset()
        else:
            self.clock += c.dt
            if self.clock > max(.09, .21 - .005 * self.score):
                self.clock = 0.0
                d = self.pilot() if self.idle > 12 else self.want.pop(0) if self.want else self.dir
                self.dir = d if d != BACK[self.dir] or len(self.body) < 2 else self.dir
                head = wrap(self.body[-1], self.dir)
                if head in self.body[0 if self.grow else 1:]:   # the tail moves out of the way unless growing
                    self.dead = c.t
                else:
                    self.body.append(head)
                    if head == self.food:
                        self.score, self.grow, self.ate = self.score + 1, self.grow + 2, c.t
                        Snake.best = max(Snake.best, self.score) if self.idle < 12 else Snake.best
                        self.drop()
                    if self.grow:
                        self.grow -= 1
                    else:
                        self.body.pop(0)
        out = paint(IS_KEY * .035, rgb("#1040FF"))
        fade = 1.0 if self.dead is None else max(0, 1 - (c.t - self.dead) / 1.2)
        for n, i in enumerate(self.body):
            k = (n + 1) / len(self.body)
            out[i] = (GREEN * (.25 + .5 * k) if self.dead is None else RED) * fade
        out[self.body[-1]] = (WHITE * .6 + GREEN * .4) * fade
        out[self.food] = GOLD * (.75 + .25 * math.sin(c.t * 6))
        a = c.t - self.ate
        out += paint(IS_KEY * gauss(np.hypot(X - X[self.body[-1]], Y - Y[self.body[-1]]) - a * 300, 16) * math.exp(-a / .3) * .8, GOLD)
        out = edge(out, .15 + .85 * math.exp(-a / .3) if self.dead is None else fade, GOLD if self.dead is None else RED)
        demo = self.idle > 12
        self.info = "demo: press an arrow to play" if demo else f"score {self.score}, best {Snake.best}"
        words = "GAME OVER" if self.dead is not None and not demo else ("SNAKE" if demo else f"BEST {Snake.best}") if int(c.t / 3) % 3 == 2 else str(self.score)
        return out, shown(centered(words, 12, .9), need=words == str(self.score) and not demo) + .5 * math.exp(-a / .2) * (V % 3 == int(c.t * 20) % 3)


class Pong(Scene):
    """W/S against up/down. A side with nobody on it plays itself."""
    name, tag, accent, keys, game = "LID PONG", "W/S vs arrows, match on the lid", ICE, True, True
    LEFT, RIGHT, HALF = 14.0, 53.0, 2.6
    FONT = {n: np.array([[int(b) for b in row] for row in g.split()]) for n, g in enumerate((
        "111 101 101 101 111", "010 110 010 010 111", "111 001 111 100 111", "111 001 111 001 111", "101 101 111 001 001",
        "111 100 111 001 111", "111 100 111 101 111", "111 001 010 010 010", "111 101 111 101 111", "111 101 111 001 111"))}

    def __init__(self, seed=None):
        super().__init__(seed)
        self.pad, self.idle, self.score, self.flash = [7.0, 7.0], [99.0, 99.0], [0, 0], -9.0
        self.serve(1)

    def serve(self, way):
        self.pos, self.vel, self.wait = [33.5, 7.0], [way * 24.0, float(self.rng.uniform(-8, 8))], .8
        self.miss = self.rng.uniform(-3.4, 3.4, 2)

    def step(self, c):
        for n, (up, down) in enumerate(((W, S), (UP, DOWN))):
            self.idle[n] = 0.0 if up in c.held or down in c.held else self.idle[n] + c.dt
            if self.idle[n] < 8:
                move = 20.0 * ((down in c.held) - (up in c.held))
            else:                                       # beatable: it aims a little off and has a top speed
                coming = (self.vel[0] < 0) == (n == 0)
                gap = (self.pos[1] + self.miss[n] if coming else 7.0) - self.pad[n]
                move = max(-13.0, min(13.0, gap * 7))
            self.pad[n] = min(14 - self.HALF + .6, max(self.HALF - .6, self.pad[n] + move * c.dt))
        self.wait -= c.dt
        if self.wait <= 0:
            p, v = self.pos, self.vel
            p[0] += v[0] * c.dt
            p[1] += v[1] * c.dt
            if not 0 <= p[1] <= 14:
                p[1], v[1] = min(max(p[1], 0), 14), -v[1]
            for n, wall in enumerate((self.LEFT + 1, self.RIGHT - 1)):
                if (p[0] - wall) * (1 if n else -1) >= 0 and (v[0] > 0) == (n == 1):
                    off = (p[1] - self.pad[n]) / (self.HALF + .7)
                    if abs(off) <= 1:
                        p[0], speed = wall, min(abs(v[0]) * 1.05, 52)
                        self.vel = [speed * (-1 if n else 1), off * 15 + float(self.rng.uniform(-2, 2))]
                        self.miss = self.rng.uniform(-3.4, 3.4, 2)
                        self.flash = c.t
                    elif (p[0] - wall) * (1 if n else -1) > 2.5:
                        self.score[1 - n] += 1
                        if self.score[1 - n] > 9:
                            self.score = [0, 0]
                        self.serve(-1 if n else 1)
                        break
        bu, bv = self.pos
        lid = 1.1 * gauss(np.hypot(U - bu, V - bv), .95) + .16 * (np.abs(U - 33.5) < .6) * (V % 3 < 1.5)
        for n, u in enumerate((self.LEFT, self.RIGHT)):
            lid += (np.abs(U - u) < .6) * np.clip(self.HALF + .5 - np.abs(V - self.pad[n]), 0, 1)
        for n, u in ((0, 7), (1, 58)):
            lid[0:5, u:u + 3] += self.FONT[self.score[n]] * .8
        bx, by = (bu - 14) / 39, bv / 14
        hit = math.exp(-(c.t - self.flash) / .15)
        out = paint(IS_KEY * .03, rgb("#2040FF")) + paint(IS_KEY * gauss(KX - bx, .045) * gauss(KY - by, .17), WHITE)
        out += paint(IS_KEY * (KX < .045) * gauss(KY - self.pad[0] / 14, .24), CYAN) + paint(IS_KEY * (KX > .97) * gauss(KY - self.pad[1] / 14, .24), PINK)
        for i, col in ((W, CYAN), (S, CYAN), (UP, PINK), (DOWN, PINK)):
            out[i] = np.maximum(out[i], col * (.9 if i in c.held else .4))
        human = [i < 8 for i in self.idle]
        self.info = f"{self.score[0]} : {self.score[1]}  " + ("two players" if all(human) else "you vs computer" if any(human) else "demo: W/S or up/down to play")
        return edge(out, .15 + .8 * hit, ICE), lid


# ---- set pieces ---------------------------------------------------------------------------------
class Finally1(Scene):
    """N1N4LY goes under both bridges at sunset, and off she goes. With captions on, she tows her own name."""
    name, tag, accent = "N1N4LY", "under both bridges", GOLD
    LOOP, FIRST, SECOND = 18.0, 3.5, 8.0

    def step(self, c):
        k, t = c.t % self.LOOP, c.t
        near = max(math.exp(-((k - b) / .9) ** 2) for b in (self.FIRST, self.SECOND))
        away = max(0.0, k - 10.2)
        pu, pv = 27 + away * 17, 4.2 + 3.6 * near + .5 * math.sin(t * 2.1)
        sun = np.hypot((U - 50), (V - 11.5) * 1.15)
        lid = .30 * (sun < 6.5) * (V < 11.5) * (V % 2 == 0)
        lid += (V > 11.5) * (.08 + .5 * np.clip(noise(U / 3 + t * 5, V, t * 1.3) * 2 - 1, 0, 1) + .25 * gauss(U - 50, 5) * (np.sin(U * 1.7 + t * 6) > 0))
        shade = 0.0
        for b in (self.FIRST, self.SECOND):
            mid = 27 + (b - k) * 17
            d = U - mid
            if abs(mid - 33) < 60:
                span = np.abs(d) < 18.5
                arch = 3 + 7.5 * (np.abs(np.abs(d) - 9) / 9) ** 2.2
                lid = np.maximum(lid, .5 * span * (np.abs(V - 2) < .6) + .5 * span * (np.abs(V - arch) < .75) * (V < 12) + .28 * span * (V > 2) * (V < arch) * (U % 3 < 1))
                shade = np.maximum(shade, gauss((X - (165 + (mid - 27) * 5.2)), 30))
        du, dv = U - pu, V - pv
        body = (np.abs(dv) < 1.1) * (du > -7) * (du < 5) + (np.abs(dv + 2) < .6) * (np.abs(du - .5) < 3.2) + (np.abs(du + 6.5) < 1) * (dv > -3.2) * (dv < .5)
        prop = (np.abs(du - 6) < .6) * (np.abs(dv) < 2.6) * (.5 + .5 * math.sin(t * 38))
        lid = np.where((np.abs(du) < 9) & (np.abs(dv) < 4), lid * .35, lid)
        lid = np.maximum(lid, np.clip(body + prop, 0, 1))
        if away and captions():
            img = text_image("N1N4LY", 11)
            put(lid, img, pu - 12 - img.shape[1])
            lid = np.maximum(lid, .5 * (np.abs(V - pv) < .6) * (U < pu - 7) * (U > pu - 12))
        px = 165 + away * 90
        rip = noise(X / 26 + t * 1.5, Y / 13, t * .9)
        out = ramp(rip, [(0, (0, .03, .16)), (.5, (0, .15, .42)), (.72, (.05, .42, .62)), (1, (.6, .9, 1))])
        glint = gauss(X - 300, 45) * np.clip(noise(X / 9 + t * 3, Y / 7, t * 2) * 2.6 - 1.2, 0, 1)
        out = out + paint(glint, GOLD)
        behind = px - X
        wake = (behind > 0) * gauss(np.abs(Y - 122) - behind * .38, 11) * np.exp(-behind / 90) * .6
        out += paint(wake, ICE)
        out = out * (1 - .85 * np.broadcast_to(shade, N))[:, None] + paint(np.broadcast_to(shade, N) * .35, rgb("#FF7A3C"))
        lit = 1 - .6 * near
        out += paint(gauss(X - px, 15) * gauss(Y - 122, 15) * 1.4 * lit, WHITE)
        out += paint(gauss(X - px + 4, 12) * gauss(Y - 86, 12) * lit, RED) + paint(gauss(X - px + 4, 12) * gauss(Y - 158, 12) * lit, GREEN)
        return edge(out, .55 - .4 * near + .1 * math.sin(t), rgb("#FF6A1E")), lid


class Cycles:
    """One light-cycle match on any board of cells."""

    def __init__(self, rng, step, starts, rate):
        self.rng, self.step, self.starts, self.rate = rng, step, starts, rate
        self.reset()

    def reset(self):
        self.trail, self.dir = [[s] for s, _ in self.starts], [d for _, d in self.starts]
        self.clock, self.over, self.loser = 0.0, None, None

    def run(self, cell, d, taken, limit=12):
        n = 0
        while n < limit and (cell := self.step(cell, d)) is not None and cell not in taken:
            n += 1
        return n

    def tick(self, dt):
        if self.over is not None:
            self.over += dt
            if self.over > 1.5:
                self.reset()
            return
        self.clock += dt * self.rate
        while self.clock >= 1 and self.over is None:
            self.clock -= 1
            taken = set().union(*map(set, self.trail))
            for n, tr in enumerate(self.trail):
                room = {d: self.run(tr[-1], d, taken) for d in "lrud" if d != BACK[self.dir[n]]}
                if room[self.dir[n]] < 2 or self.rng.random() < .06:
                    best = max(room.values())
                    self.dir[n] = str(self.rng.choice([d for d, v in room.items() if v >= min(best, 4)]))
                cell = self.step(tr[-1], self.dir[n])
                if cell is None or cell in taken:
                    self.over, self.loser = 0.0, n
                    break
                tr.append(cell)
                taken.add(cell)


class Grid(Scene):
    """Light cycles: one match on the keys, another on the lid."""
    name, tag, accent = "THE GRID", "light cycles, two arenas", CYAN
    COLORS = (CYAN, rgb("#FF6A00"))

    def __init__(self, seed=None):
        super().__init__(seed)
        move = dict(u=(0, -1), d=(0, 1), l=(-1, 0), r=(1, 0))

        def lid_step(cell, d):
            u, v = cell[0] + move[d][0], cell[1] + move[d][1]
            return (u, v) if 0 <= v < LH and 0 <= u < LW and LID_MASK[v, u] else None
        self.kb = Cycles(self.rng, lambda i, d: STEP[i][d], ((ROWS[3][0], "r"), (ROWS[2][-1], "l")), 9)
        self.top = Cycles(self.rng, lid_step, (((10, 7), "r"), ((57, 7), "l")), 34)

    def step(self, c):
        self.kb.tick(c.dt), self.top.tick(c.dt)
        out = paint(IS_KEY * (.03 + .03 * gauss((X + c.t * 30) % 80 - 40, 9)), CYAN)
        m = self.kb
        for n, tr in enumerate(m.trail):
            gone = 1.0 if m.over is None or n != m.loser else max(0, 1 - m.over / .9)
            for age, i in enumerate(reversed(tr)):
                out[i] = self.COLORS[n] * (.45 + .4 * math.exp(-age / 4)) * gone
            out[tr[-1]] = WHITE * gone
        win = CYAN if m.loser is None else self.COLORS[1 - m.loser]
        if m.over is not None:
            i = m.trail[m.loser][-1]
            out += paint(IS_KEY * gauss(np.hypot(X - X[i], Y - Y[i]) - m.over * 330, 20) * math.exp(-m.over / .35) * 1.2, WHITE)
        out = edge(out, .3 if m.over is None else .3 + .7 * math.exp(-m.over / .5), win)
        lid, m = .035 * ((U % 6 < 1) | (V % 5 == 2)), self.top
        for n, tr in enumerate(m.trail):
            gone = 1.0 if m.over is None or n != m.loser else max(0, 1 - m.over / .9)
            us, vs = zip(*tr)
            lid[list(vs), list(us)] = (.75 if n == 0 else .32) * gone
            for u, v in tr[-3:]:
                lid[v, u] = gone
        if m.over is not None:
            u, v = m.trail[m.loser][-1]
            lid = lid + gauss(np.hypot(U - u, V - v) - m.over * 40, 1.6) * math.exp(-m.over / .3)
        return out, lid


class Hole(Scene):
    """Everything spirals into the space bar. Then it comes back out."""
    name, tag, accent = "BLACK HOLE", "swallows the board, then blows", AMBER
    LOOP = 19.0

    def __init__(self, seed=None):
        super().__init__(seed)
        dx, dy = X - 154, (Y - 169) * 1.35
        self.r, self.a = np.hypot(dx, dy) + 1, np.arctan2(dy, dx)
        self.lr, self.la = np.hypot(U - 33.5, (V - 7)) + .01, np.arctan2(V - 7, U - 33.5)

    def step(self, c):
        k, t, r, a = c.t % self.LOOP, c.t, self.r, self.a
        grow = min(k / 2.5, 1)
        reach = 330.0 if k < 11 else max(330 * (1 - (k - 11) / 3) ** 1.6, 0) if k < 14 else 0.0
        out, lid = np.zeros((N, 3)), BLANK.copy()
        if reach:
            pull = 1 + 2.2 * max(0, k - 11) / 3
            arm = .5 + .5 * np.cos(2 * (a + 1.9 * np.log(r)) + t * 2.6 * pull)
            clump = noise(np.cos(a) * 2 + 5, np.sin(a) * 2 + 5, np.log(r) * 3 + t * 1.5 * pull)
            hot = np.clip(1.25 - r / 260, .1, 1) * (.12 + arm ** 3 * (.4 + .9 * clump)) * (1 + .35 * np.cos(a))
            out = ramp(np.clip(hot, 0, 1), [(0, (.01, 0, .03)), (.25, (.32, .02, .16)), (.5, (.95, .22, .02)), (.75, (1, .66, .15)), (1, (1, .96, .8))])
            out *= (np.clip((reach - r) / 40, 0, 1) * np.clip((r - 24) / 14, 0, 1) * grow)[:, None]
            out += paint(gauss(r - 36, 9) * .8 * grow, WARM)
            lr, la, size = self.lr, self.la, 5.4
            edge_l = np.clip((reach / 330 * 36 - lr) / 4, 0, 1)
            disk = gauss(V - 7 - .06 * (U - 33.5) * 0, .8 + .02 * lr) * (.45 + .55 * noise(lr / 3 + t * 6 * pull, 0 * U, t)) * np.exp(-lr / 26)
            halo = gauss(lr - size, 1.0) * (.75 + .25 * np.cos(la)) + .28 * gauss(lr - size - 2.6, 1.6)
            lid = (np.where(lr < size - .8, 0, halo) + disk * 1.25) * edge_l * grow
            lid += .5 * edge_l * grow * (noise(np.cos(la) * 3, np.sin(la) * 3, np.log(lr) * 4 + t * 2 * pull) > .8) * (lr > 8)
        if 13.4 < k < 15:
            q = gauss(k - 14.4, .5)
            out += paint(gauss(r, 20) * q, WHITE)
            lid += gauss(self.lr, 1.1) * q
        if k >= 15:
            b = k - 15
            out += paint(gauss(r - b * 360, 40) * math.exp(-b / .7) * 1.4, WHITE) + paint(gauss(r - b * 250, 60) * math.exp(-b / .9), CYAN)
            fog = np.clip(noise(X / 45, Y / 45, t * .7) * 1.7 - .35, 0, 1) * math.exp(-b / 1.5) * (r < b * 360)
            out += paint(fog * .8, VIOLET) + paint(fog ** 2 * .6, PINK)
            lid += gauss(self.lr - b * 42, 2.2) * math.exp(-b / .6) + (self.lr < b * 42) * (noise(U / 2, V / 2, t * 2) > .72) * math.exp(-b / 1.2) * .7
            out = edge(out, math.exp(-b / .8), ICE)
        else:
            out = edge(out, .1 + .3 * grow * (reach > 0) * (1 - reach / 660), AMBER)
        return out, lid


class DeepSea(Scene):
    """Jellyfish, plankton, and every half minute something very large."""
    name, tag, accent, can_level = "DEEP SEA", "jellyfish + a visitor", rgb("#18E0D0"), True
    LOOP, PASS = 30.0, 10.0
    JELLY = ((.0, PINK, 70, 8.0), (.37, rgb("#30C8FF"), 190, 11.0), (.71, VIOLET, 300, 9.0))

    def step(self, c):
        t = c.t
        water = noise(X / 70 + t * .12, Y / 50 - t * .2, t * .15)
        out = ramp(water, [(0, (0, .01, .06)), (.6, (0, .08, .22)), (1, (0, .30, .38))])
        sparkle = np.clip(noise(X / 5, Y / 5, t * .9) * 5 - 4.1, 0, 1)
        out += paint(sparkle * .8, rgb("#50FFD8"))
        lid = .10 * np.clip(noise(U / 9 + t * .2, V / 5, t * .2) * 2 - .8, 0, 1) + .55 * (noise(U / 1.7, V / 1.7 + t * .8, t * .3) > .9)
        for off, col, x0, period in self.JELLY:
            k = (t / period / 1.6 + off) % 1
            beat = .5 + .5 * math.sin(t * 2.3 + off * 9)
            jx, jy = x0 + 22 * math.sin(t * .4 + off * 7), 205 - 165 * k
            out += paint(IS_KEY * gauss(np.hypot(X - jx, (Y - jy) * 1.2), 17 + 8 * beat) * (.55 + .45 * beat), col)
            out += paint(IS_KEY * gauss(X - jx - 5 * np.sin(Y / 9 - t * 3), 9) * (Y > jy) * np.exp(-np.abs(Y - jy) / 34) * .5, col)
        for off, u0, period in ((.1, 21, 10.0), (.55, 46, 13.0)):
            k = (t / period + off) % 1
            beat = .5 + .5 * math.sin(t * 2.6 + off * 8)
            ju, jv, w = u0 + 3 * math.sin(t * .5 + off * 5), 18 - 26 * k, 4.2 + 1.3 * beat
            gu, gv = lid_grid(c.level)
            if c.level:                                     # they rise, and their threads hang straight down
                ju, jv = 27.5 + (ju - 21) * .55, 20 + .693 * (27.5 + (ju - 21) * .55 - 33.5) - 30 * k
            du, dv = gu - ju, gv - jv
            bell = (np.hypot(du / w, dv / 4.2) < 1) * (dv <= 0)
            legs = (dv > 0) * (dv < 8) * (np.abs((du - np.sin(dv * .8 - t * 4)) % 2.6 - 1.3) < .5) * (np.abs(du) < w - .6) * (1 - dv / 9)
            lid = np.maximum(lid, bell * (.45 + .4 * (dv / -4.2)) + .6 * np.clip(legs, 0, 1))
        k = (t % self.LOOP) - (self.LOOP - self.PASS)
        if k > 0:                                       # the visitor
            hx, hu = -150 + 78 * k, -30 + 14.5 * k
            d, y = hx - X, (Y - 122) / 46
            body = (d > -8) * (d < 185) * np.clip(1.25 - np.abs(y) / np.clip(np.sin(np.clip((d + 8) / 193, 0, 1) * math.pi) ** .6, .05, 1), 0, 1)
            out *= (1 - .94 * np.clip(body * 2, 0, 1))[:, None]
            out += paint(IS_KEY * (body > 0) * gauss(np.abs(y) - .32, .15) * (np.sin(d / 9 + t * 3) > .3) * .7, rgb("#20FFE0"))
            out += paint(IS_KEY * gauss(np.hypot(d - 24, Y - 108), 10) * 1.3, AMBER)
            d = hu - U
            shape = 6.6 * np.sin(np.clip((d + 2) / 44, 0, 1) * math.pi) ** .6
            tail = (d > 38) * (d < 48) * (np.abs(V - 7) < (d - 38) * .75)
            inside = (np.abs(V - 7) < shape) | tail
            jaw = (d < 12) * (np.abs(V - 9.4 + d * .06) < .6) * (U % 2 == 0)
            lid = np.where(inside, .10 + .4 * (np.abs(np.abs(V - 7) - shape) < 1) + .5 * (np.abs(V - 7) < .6) * (d > 14) * (U % 4 < 1) + .6 * jaw, lid * .5)
            lid = np.where(np.hypot(d - 7, V - 5) < 1.5, 1.0, lid)
        return edge(out, .12 + .12 * math.sin(t * .8), rgb("#0090B0")), lid


MORE = dict(traffic=RealTraffic, tape=Tape, redline=Redline, kitt=Kitt, snake=Snake, pong=Pong,
            finally1=Finally1, grid=Grid, hole=Hole, deepsea=DeepSea)
