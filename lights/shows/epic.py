"""Third batch, part two: the big set pieces. Each tells a short story and starts over."""
import math
import time
import numpy as np
from lights.geometry import N, X, Y, U, V, LU, LV, LW, LH, LID_MASK, IS_KEY, IS_BAR, lid_cell, lid_edges
from lights.lidtext import _grow, centered, fitted
from lights.pixels import KEY_LAND, LID_LAND, art, disc, ease, hue, key_at, key_spot, lid_spot, lines, shown, sign, span, stamp, to_line
from lights.brush import AMBER, CX, CY, CYAN, fbm, gauss, GOLD, GREEN, ICE, lightning, noise, paint, PINK, ramp, RED, rgb, TAU, VIOLET, WARM, WHITE
from lights.shows.base import Scene
from lights.shows.more import EDGE, BLANK, KX, KY, LAMP, edge
from lights.shows.mind import LETTER, away

FIRE = [(0, (0, 0, 0)), (.2, (.30, .01, 0)), (.42, (.95, .10, 0)), (.65, (1, .42, .02)), (.85, (1, .80, .25)), (1, (1, .97, .85))]
STARS = np.random.default_rng(11).random((LH, LW))
KSTARS = np.random.default_rng(12).random(N)


class Liftoff(Scene):
    """A whole launch: countdown, up the keys and over the lid, staging, and the booster comes home to the space bar."""
    name, tag, accent = "LIFTOFF", "launch, staging, and the booster lands on the space bar", rgb("#FF8A20")
    LOOP, PAD, TALL = 58.0, 154.0, 74.0

    def rocket(self, base, flame, reach, t):
        """The booster standing at height `base` on the keys, and the fire under it."""
        body = gauss(X - self.PAD, 11) * np.clip((base - Y) / 9 + .5, 0, 1) * np.clip((Y - base + self.TALL) / 9 + .5, 0, 1)
        d = Y - base
        fire = np.clip(d / 8 + .5, 0, 1) * np.exp(-np.maximum(d, 0) / reach) * gauss(X - self.PAD, 10 + .35 * np.maximum(d, 0))
        return IS_KEY * body, IS_KEY * fire * flame * (.8 + .4 * noise(X / 9, Y / 9 - t * 14, t * 9))

    def smoke(self, size, t):
        d = np.abs(X - self.PAD) / (30 + 190 * size)
        return IS_KEY * np.clip(1.15 - d, 0, 1) * np.clip((Y - 150 + 46 * size * (1.2 - d)) / 30, 0, 1) * (.35 + .8 * fbm(X / 34 - np.sign(X - self.PAD) * t * .8, Y / 26 + t * .3, t * .5))

    def step(self, c):
        k, t = c.t % self.LOOP, c.t
        sky_day = 1 - ease(span(k, 11, 17)) + ease(span(k, 30, 33))
        out = paint(IS_KEY * (.35 + .65 * KY) * sky_day * .22, rgb("#1048FF"))
        out += paint(IS_KEY * (KSTARS > .84) * (.35 + .5 * noise(X, Y, t * 1.5)) * (1 - .8 * sky_day), WHITE)
        lid, bar, color = BLANK.copy(), .08, rgb("#2050FF")

        if k < 14.8:                                        # on the pad, then up
            fire = ease(span(k, 7.4, 9.6))
            base = 178 - 5.2 * max(0, k - 10) ** 2.15
            body, flame = self.rocket(base, fire, 26 + 34 * span(k, 10, 12), t)
            cloud = self.smoke(ease(span(k, 7.6, 13)), t) * (fire > 0) * (1 - .6 * span(k, 12.5, 14.8))
            vent = IS_KEY * gauss(Y - 118, 13) * np.exp(-np.maximum(X - self.PAD, 0) / 26) * (X > self.PAD - 4) * noise(X / 13 - t * 2.4, Y / 15, t) * (k < 9)
            out += paint(IS_KEY * gauss(np.hypot(X - 192, Y - 94), 10) * (t * .8 % 1 < .5) * (k < 13), RED)              # tower beacon
            out += paint(cloud * .55, rgb("#C8D0E0")) + paint(cloud * fire * 1.1 * np.exp(-np.abs(X - self.PAD) / 90), rgb("#FF7010"))
            out = out * (1 - np.clip(body, 0, 1))[:, None] + paint(body * (.75 + .25 * fire), rgb("#F4F6FF")) + paint(vent * .5, ICE)
            out += ramp(np.clip(flame * 1.25, 0, 1), FIRE)
            bar, color = .08 + .85 * fire * (.7 + .5 * float(noise(t * 8, 0, 0))), rgb("#FF7A18")
        if 14 < k < 33:                                     # looking back down at the Earth
            rise = ease(span(k, 14.5, 18)) * (1 - ease(span(k, 30, 33)))
            limb = np.hypot((X - CX) * .9, Y - 122 - 330 + 40 * (1 - rise)) - 318
            out += (paint(IS_KEY * disc(limb, 0, 10) * (.30 + .5 * np.clip(noise(X / 28 + t * .5, Y / 16, t * .05) * 2 - .8, 0, 1)), rgb("#2A78FF"))
                    + paint(IS_KEY * gauss(limb - 2, 9) * .9, rgb("#70D8FF"))) * rise
            bar = .10 + .25 * rise
        if 31 < k:                                          # the booster comes back
            q, gone = span(k, 32, 42), 1 - ease(span(k, 55, 58))
            base = 176 - 260 * (1 - q) ** 2.1
            burn = ease(span(k, 36, 37)) * (1 - ease(span(k, 41.9, 42.3)))
            body, flame = self.rocket(base, burn, 20 + 22 * (1 - q), t)
            puff = self.smoke(ease(span(k, 39.5, 43)), t) * (1 - ease(span(k, 43, 50))) * (k > 39.5)
            deck = IS_KEY * (Y > 160) * (.10 + .55 * (np.abs(X - self.PAD) < 70) * ((X / 38 + t * (1 if k < 42 else 0)) % 1 < .5))
            out += paint(deck, GREEN if k > 42 else AMBER) + paint(puff * .5, rgb("#C8D0E0")) + paint(puff * burn, rgb("#FF7010"))
            out = out * (1 - np.clip(body, 0, 1))[:, None] + paint(body * .95, rgb("#F4F6FF")) + ramp(np.clip(flame * 1.2, 0, 1), FIRE)
            a = k - 42.1
            if a > 0:
                out += paint(IS_KEY * gauss(np.hypot(X - self.PAD, Y - 169) - a * 260, 26) * math.exp(-a / .45), GREEN)
            bar, color = (.12 + .6 * burn, rgb("#FF7A18")) if a < 0 else (.25 + .7 * math.exp(-a / 1.5), GREEN)
            out, bar = out * gone, bar * gone

        if k < 10:                                          # the lid: the count
            left = 10 - int(k)
            lid = shown(centered(str(left), 13)) * (.45 + .55 * math.exp(-(k % 1) / .35))
            edge_u = 33.5 - (k % 1) * 24
            lid += .4 * (np.abs(np.abs(U - 33.5) - edge_u) < .6) * (np.abs(U - 33.5) > 12) * (V % 2 == 0)
        elif k < 13:
            lid = stamp(BLANK.copy(), np.repeat(sign("LIFTOFF"), 2, 0), 14, 0, .85 + .15 * math.sin(t * 40))
        if 7.6 < k < 13:
            lh = (LH - 1 - V) / 14
            lid = np.maximum(lid, np.clip(2.2 * fbm(U / 6, V / 5 + t * 5, t) * span(k, 7.6, 9.8) - .35 - 1.25 * lh, 0, 1))
        if 13 <= k < 31:                                    # in flight, seen from the side
            fast, thin = span(k, 13, 20), span(k, 14, 24)
            lid = .75 * (STARS[V.astype(int), ((U + t * (9 + 26 * fast)) % LW).astype(int)] > .965) * thin
            nose = 3 + 43 * ease(span(k, 12.6, 18.5)) + 3 * math.sin(t * .7) + 60 * span(k, 27, 31) ** 2.2
            v = np.abs(V - 7)
            apart = max(0, k - 23.6)
            tail = nose - 12 - 3.2 * apart ** 2             # front end of the first stage
            one = (U <= tail) * (U > tail - 13) * (v < 2.4) + (U <= tail - 10) * (U > tail - 14) * (v < 4 - (U - tail + 14) * .4)
            two = (U <= nose) * (U > nose - 11.5) * (v < np.clip((nose - U) * .55 + .4, 0, 2.2))
            lid = np.where((U < nose + 1) & (U > tail - 15) & (v < 5), 0, lid)
            lid = np.maximum(lid, one * .62) + two * .95
            def plume(at, power, spread):
                b = at - U
                return (b > 0) * np.clip(1.3 - v / (1.5 + spread * np.maximum(b, 0)), 0, 1) * np.exp(-np.maximum(b, 0) / 13) * power * (.7 + .5 * noise(U / 2.5 + t * 22, V / 2, t * 9))
            lid += plume(tail - 13, 1.15 * (k < 22.4), .07 + .38 * thin) + plume(nose - 11, ease(span(k, 25, 25.4)), .22)
            if 15.6 < k < 18.2:                             # squeezing through the thickest air
                q = math.sin(span(k, 15.6, 18.2) * math.pi)
                lid += .8 * q * gauss(v - (nose + 1.5 - U) * .52, .8) * (U < nose + 1.5) * (U > nose - 16)
            lid += gauss(np.hypot(U - nose + 12, V - 7) - apart * 16, 1.5) * math.exp(-apart / .35) * (apart > 0)
        elif 31 <= k < 42.1:
            lid = lines("ALTITUDE", f"{68 * (1 - span(k, 32, 42)) ** 2.1:.0f} KM", gain=.9)
        elif k < 49 and k > 40:
            a = k - 42.1
            lid = lines("BOOSTER", "LANDED") * min(1, a / .2) + gauss(np.hypot(U - 33.5, V - 7) - a * 38, 2) * math.exp(-a / .5)
        elif k >= 49:                                       # and the rest of it is in orbit
            q = span(k, 49, 58)
            globe = np.hypot(U - 33.5, V - 52) - 42.5
            lid = disc(globe, 0) * (.18 + .4 * np.clip(noise(U / 5 + t * .7, V / 2.5, 2) * 2 - .9, 0, 1)) + .8 * gauss(globe, .8) + .6 * (STARS > .975) * (globe > 1.5)
            u, v = 4 + 60 * q, 5.5 - 3.5 * math.sin(q * math.pi)
            lid = np.where((np.abs(U - u) < 6) & (np.abs(V - v) < 2), 0, lid)
            lid += (np.abs(U - u) < 1.6) * (np.abs(V - v) < 1.3) + .7 * (np.abs(np.abs(U - u) - 4) < 1.8) * (np.abs(V - v) < .8)
            lid *= min(1, (k - 49) / .8) * (1 - ease(span(k, 56.5, 58)))
        self.info = (f"T minus {10 - k:.0f}" if k < 10 else "liftoff" if k < 15.6 else "max Q" if k < 18.2 else "climbing" if k < 22.4 else "main engine cutoff" if k < 23.6
                     else "stage separation" if k < 25 else "second stage burning" if k < 31 else "booster on its way back" if k < 42.1 else "booster landed, payload in orbit")
        return edge(out, bar, color), lid


class Wopr(Scene):
    """Shall we play a game? It types on your keys, cracks the code, starts the war, then plays itself at tic-tac-toe on the numpad."""
    name, tag, accent = "WOPR", "shall we play a game?", rgb("#50D8FF")
    LOOP, CODE = 66.0, "CPE1704TKS"
    ASK, MORAL = "SHALL WE PLAY A GAME?", "THE ONLY WINNING MOVE IS NOT TO PLAY"
    PAD = [LAMP[0x59 + n] for n in (6, 7, 8, 3, 4, 5, 0, 1, 2)]                    # 7 8 9 / 4 5 6 / 1 2 3
    CITIES = ((-74, 41), (-118, 34), (-88, 42), (-105, 40), (-149, 61), (0, 51), (13, 52), (37, 56), (60, 57), (83, 55), (104, 52), (132, 43), (116, 40), (77, 29))
    WINS = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
    MARKS = np.array([[[1, 0, 1], [0, 1, 0], [1, 0, 1]], [[1, 1, 1], [1, 0, 1], [1, 1, 1]]], float)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.ties = []
        while len(self.ties) < 24:                          # perfect players never win
            m = [int(i) for i in self.rng.permutation(9)]
            if not any(set(w) <= set(side) for w in self.WINS for side in (m[::2], m[1::2])):
                self.ties.append(m)
        self.locks = np.sort(self.rng.uniform(1.0, 9.6, len(self.CODE)))
        self.order = self.rng.permutation(len(self.CODE))
        self.keys_ = np.flatnonzero(IS_KEY)
        self.starts, at = [], 0.0                           # each game is quicker than the last
        for n in range(40):
            self.starts.append(at)
            at += max(.24, 1.7 * .82 ** n)
        self.shots = []
        for n in range(22):
            a, b = (self.rng.integers(0, 5), self.rng.integers(5, 14))
            a, b = (a, b) if n % 2 else (b, a)
            self.shots.append((24.6 + 9.4 * (n / 22) ** .7, self.CITIES[a], self.CITIES[b]))

    @staticmethod
    def tele(text, n, gain=1.0):
        """Typed one letter at a time; long lines slide left to make room."""
        img, wide = sign(text[:n] or " "), sign(text).shape[1]
        if wide < 55:                                       # it fits: stay centered, and higher up if it needs the width
            return stamp(np.zeros((LH, LW)), img, (LW - wide) / 2, 4 if wide < 48 else 1, gain)
        return stamp(np.zeros((LH, LW)), img, min(12, 54 - img.shape[1]), 4, gain)

    def typing(self, out, text, n, age):
        """The key it just pressed."""
        if 0 < n <= len(text) and text[n - 1] in LETTER:
            i = LETTER[text[n - 1]]
            out += paint(IS_KEY * gauss(away(i), 20) * math.exp(-age / .16) * .5, self.accent) + paint(gauss(away(i), 8) * math.exp(-age / .3), WHITE)

    def step(self, c):
        k, t = c.t % self.LOOP, c.t
        out, lid, bar, color = paint(IS_KEY * (.10 + .07 * (np.sin(Y / 5 - t * 5) > .6)), self.accent), BLANK.copy(), .1, self.accent
        cursor = (t * 1.6 % 1 < .5) * 1.0
        if k < 10:                                          # it introduces itself
            text, at = ("GREETINGS", k - .8) if k < 4 else (self.ASK, k - 4.4)
            n = int(max(at, 0) / .16)
            self.typing(out, text, n, max(at, 0) % .16 if n <= len(text) else 9)
            lid = self.tele(text, n)
            if n >= len(text) or n == 0:
                lid[11:12, 30:38] = cursor
            self.info = "it is typing"
        elif k < 23:                                        # ten characters, found one by one
            a, left = k - 10, 0
            r = np.random.default_rng(int(t * 11))
            out[self.keys_] += paint((r.random(len(self.keys_)) < .13) * .5, self.accent)
            shown = ""
            for n, ch in enumerate(self.CODE):
                since = a - self.locks[self.order[n]]
                left += since < 0
                shown += ch if since >= 0 else "ACEHKNPRSTUX0234568"[int(r.integers(19))]
                if since >= 0:
                    i = LETTER[ch]
                    out[i] = RED * .9
                    out += paint(IS_KEY * gauss(away(i) - since * 260, 14) * math.exp(-since / .25), AMBER) + paint(gauss(away(i), 8) * math.exp(-since / .2), WHITE)
            level = 1 + math.ceil(left * .4)
            stamp(lid, sign(shown), (LW - sign(shown).shape[1]) / 2, 0)
            stamp(lid, sign(f"DEFCON{level}"), 14, 8, .55 if level > 1 or cursor else 1.0)
            bar, color = .15 + .5 * (level < 3) * (.5 + .5 * math.sin(t * 5)), RED if level < 3 else AMBER
            self.info = f"cracking the launch code, DEFCON {level}"
        elif k < 38.5:                                      # the war, on every screen at once
            fade = 1 - ease(span(k, 37.4, 38.4))
            out = paint(IS_KEY * KEY_LAND * .42, rgb("#30FF90")) + paint(IS_KEY * .13, rgb("#1050FF"))
            lid, hot = LID_LAND * .27, 0.0
            for t0, a, b in self.shots:
                s = (k - t0) / 3.4
                if s <= 0:
                    continue
                (u0, v0), (u1, v1) = lid_spot(*a), lid_spot(*b)
                (x0, y0), (x1, y1) = key_spot(*a), key_spot(*b)
                q = s - np.linspace(0, .42, 26)
                q = q[(q > 0) & (q <= 1)]
                lift = 4 * q * (1 - q)
                uu, vv = np.rint(u0 + (u1 - u0) * q).astype(int), np.rint(v0 + (v1 - v0) * q - lift * (2 + .10 * abs(u1 - u0))).astype(int)
                ok = (vv >= 0) & (vv < LH) & (uu >= 0) & (uu < LW)
                lid[vv[ok], uu[ok]] = np.maximum(lid[vv[ok], uu[ok]], np.clip(1 - (s - q[ok]) / .42, 0, 1) ** 1.5)
                if s < 1:
                    hx, hy = x0 + (x1 - x0) * s, y0 + (y1 - y0) * s - 4 * s * (1 - s) * (12 + .10 * abs(x1 - x0))
                    out += paint(IS_KEY * gauss(np.hypot(X - hx, Y - hy), 11), WHITE)
                    d, along = to_line(X, Y, x0, y0, hx, hy)
                    out += paint(IS_KEY * gauss(d, 9) * along * .35, AMBER)
                else:                                       # impact
                    a2 = (s - 1) * 3.4
                    out += paint(IS_KEY * gauss(np.hypot(X - x1, Y - y1) - a2 * 55, 15) * math.exp(-a2 / .7) * 1.1, AMBER)
                    out += paint(IS_KEY * gauss(np.hypot(X - x1, Y - y1), 22) * math.exp(-a2 / 2.2) * .8, RED)
                    lid += gauss(np.hypot(U - u1, V - v1) - a2 * 7, 1.1) * math.exp(-a2 / .55) + .55 * gauss(np.hypot(U - u1, V - v1), 1.6) * math.exp(-a2 / 2.5)
                    hot += math.exp(-a2 / .8)
            out, lid = out * fade, lid * fade
            bar, color = (.1 + .3 * min(hot, 2.5)) * fade, RED
            self.info = "global thermonuclear war"
        elif k < 53:                                        # it studies the problem
            a = k - 38.8
            n = max(sum(s <= a for s in self.starts) - 1, 0)
            long = self.starts[n + 1] - self.starts[n]
            part = min(max(a - self.starts[n], 0) / long, 1)
            rush = span(n, 6, 20)
            for g in range(3):                              # this game and the ones just played
                game, moves = self.ties[(n - g) % 24], 9 if g else int(part * 10)
                if n - g < 0:
                    continue
                u = 28 + (0 if g == 0 else 15 if g == 1 else -15)
                lid[2:13, u + 3] = lid[2:13, u + 7] = lid[5, u:u + 11] = lid[9, u:u + 11] = .10 if g == 0 else 0
                for m, cell in enumerate(game[:moves]):
                    stamp(lid, self.MARKS[m % 2], u + cell % 3 * 4, 2 + cell // 3 * 4, (1.0 if g == 0 else .36))
                    if g == 0:
                        i = self.PAD[cell]
                        out[i] = RED if m % 2 else CYAN
            wave = (a * (.6 + 1.8 * rush)) % 1
            out += paint(IS_KEY * (X < 310) * gauss(X - 318 + wave * 330, 20 + 30 * rush) * (.18 + .5 * rush), self.accent)
            burst = ease(span(k, 51.4, 52.9))
            out, lid = out + paint(IS_KEY * burst * .8, ICE), lid * (1 - burst) + burst * .9
            bar = .1 + .3 * rush + .5 * burst
            self.info = f"tic-tac-toe, game {n + 1}: nobody wins"
        else:                                               # and learns
            a = k - 54.2
            out, lid = out * .4 + paint(IS_KEY * math.exp(-(k - 53) / .45) * .8, ICE), np.full((LH, LW), .9 * math.exp(-(k - 53) / .4))
            n = int(max(a, 0) / .17)
            self.typing(out, self.MORAL, n, max(a, 0) % .17 if n <= len(self.MORAL) else 9)
            lid = np.maximum(lid, self.tele(self.MORAL, n) * (1 - ease(span(k, 64.6, 65.8))))
            bar = .06
            self.info = "a strange game"
        return edge(out, bar, color), lid


def _glyphs(n=13):
    """Constellation-like symbols, seven to ten dots joined by strokes."""
    r, (gv, gu) = np.random.default_rng(39), np.mgrid[0:11, 0:9].astype(float)
    out = []
    for _ in range(n):
        p, img = np.stack([r.integers(0, 9, 5), r.integers(0, 11, 5)], 1).astype(float), np.zeros((11, 9))
        for a, b in zip(p, p[1:]):
            img = np.maximum(img, .75 * np.clip(1.25 - to_line(gu, gv, *a, *b)[0], 0, 1))
        for a in p:
            img = np.maximum(img, np.clip(1.6 - np.hypot(gu - a[0], gv - a[1]), 0, 1))
        out.append(img)
    return out


class Gate(Scene):
    """Seven chevrons, one address, and then the whoosh."""
    name, tag, accent = "CHEVRON SEVEN", "dials the gate, then stand back", rgb("#3A8CFF")
    LOOP, OPEN = 34.0, 16.8
    RHO, A = np.hypot((X - CX) / 166, (Y - CY) / 47), np.arctan2(X - CX, -(Y - CY) * 3.5)          # angle from the top, clockwise
    TURN = [math.radians(d) for d in (40, 80, 120, -120, -80, -40, 0)]
    SPOTS = [np.hypot(X - CX - 166 * math.sin(a), Y - CY + 47 * math.cos(a)) for a in TURN]
    GLYPHS = _glyphs()

    def __init__(self, seed=None):
        super().__init__(seed)
        self.stops = np.concatenate([[0], np.cumsum([(1 if n % 2 == 0 else -1) * self.rng.integers(4, 10) for n in range(7)])])

    def step(self, c):
        k, t = c.t % self.LOOP, c.t
        live, ring = 1 - ease(span(k, 30.2, 31)), IS_KEY * gauss(self.RHO - 1.0, .26)
        n = min(int(max(k - 1, 0) / 2.15), 7)
        q = (k - 1) / 2.15 - n if n < 7 else 0.0
        dial = self.stops[n] + (self.stops[n + 1] - self.stops[n]) * ease(q / .68) if n < 7 and q > 0 else self.stops[n]
        teeth = .5 + .5 * np.cos(self.A * 9 - dial * 1.7)
        out = paint(ring * (.16 + .45 * teeth) * (.35 + .65 * live), rgb("#7890B8")) + paint(IS_KEY * .012, ICE)
        inside = IS_KEY * disc(self.RHO, .80, .25)
        lit, flash = n + (q > .74), 0.0
        for m in range(7):
            since = k - 1 - 2.15 * (m + .74)
            on = (since > 0) * live
            out += paint(IS_KEY * gauss(self.SPOTS[m], 14) * (.10 + .75 * on + math.exp(-max(since, 0) / .2) * on), rgb("#FF6A08"))
            if on:
                flash = max(flash, math.exp(-since / .22))
                out += paint(IS_KEY * gauss(self.SPOTS[m] - since * 300, 18) * math.exp(-since / .22) * .5, AMBER)

        lid = BLANK.copy()
        if k < self.OPEN:                                   # the lid is the dial, turning one symbol at a time
            for g in range(math.floor(dial) - 3, math.floor(dial) + 5):
                u, hit = 33.5 + (g - dial) * 14, abs(g - dial) < .05 and q > .7
                stamp(lid, self.GLYPHS[g % 13], u - 4, 2, 1.0 if hit else .28 + .5 * math.exp(-abs(u - 33.5) / 14))
            grip = 8.5 - 1.8 * (q > .7)
            lid += (.35 + .65 * flash) * (np.abs(np.abs(U - 33.5) - grip) < .6) * (np.abs(V - 7) > 3) + .7 * flash * (np.abs(U - 33.5) > grip + 1) * gauss(np.abs(U - 33.5) - grip - 26 * (1 - flash), 3)
        a = k - self.OPEN
        if a > 0:
            d, foam = np.hypot(U - 33.5, (V - 7) * 1.5), noise(U / 3.2 - np.sign(U - 33.5) * t * 5, V / 3, t * 5)
            if a < 1.7:                                     # the whoosh: far out over the edge, then back
                size = 1.75 * math.sin(min(a / 1.7, 1) * math.pi * .86) ** .7
                boil = noise(X / 26, Y / 26, t * 4)
                blast = IS_KEY * np.clip((size - self.RHO + .5 * (boil - .5)) * 4, 0, 1)
                out = out * (1 - blast)[:, None] + paint(blast * (.45 + .5 * boil), rgb("#58B0FF")) + paint(blast * np.clip(boil * 2 - .75, 0, 1) * (1.1 - .5 * a / 1.7), WHITE)
                lid += np.clip((size * 24 - d) / 4 + 2.5 * (foam - .5), 0, 1) * (.35 + .8 * foam)
            elif a < 14:                                    # settled: still water, standing up
                shut = ease(span(a, 13.2, 14))
                wet = noise(X / 32 + t * .45, Y / 22 - t * .3, t * .7) + .5 * noise(X / 13, Y / 12, t * 1.6)
                pool = inside * (1 - shut) * min(1, (a - 1.6) / .3)
                out += ramp(np.clip(wet / 1.5, 0, 1), [(0, (0, .06, .38)), (.45, (.02, .30, .95)), (.65, (.20, .72, 1)), (1, (1, 1, 1))]) * pool[:, None]
                swell = .30 + .22 * np.sin(d * .9 - t * 4.5) + .35 * (foam - .5)
                for go in (4.2, 8.6):                       # someone steps through
                    b = a - go
                    if 0 < b < 2.5:
                        out += paint(inside * gauss(np.hypot(X - CX, (Y - CY) * 1.6) - b * 130, 20) * math.exp(-b / .7) * 1.1, WHITE)
                        swell = swell + 1.1 * gauss(d - b * 21, 2.2) * math.exp(-b / .7)
                    if -1.4 < b < .12:                      # walking in from the left
                        u = 33.5 + b * 17
                        man = (np.hypot(U - u, V - 3.6) < 1.5) + (np.abs(U - u) < 1.3 - .06 * (V - 5)) * (V > 4.5) * (V < 10) + (np.abs(np.abs(U - u) - 1.9 * abs(math.sin(t * 7)) * (V - 9) / 5) < .8) * (V >= 9.5)
                        swell = np.where(man > 0, 0.0, swell)
                lid = np.clip(swell, 0, 1.2) * np.clip((31 * (1 - shut) - np.abs(U - 33.5)) / 2, 0, 1)
            if 13.2 < a < 15:
                out += paint(IS_KEY * gauss(np.hypot(X - CX, Y - CY), 30) * gauss(a - 14, .16), WHITE)
                lid += gauss(d, 4) * gauss(a - 14, .16)
        glow = math.exp(-max(a, 0) / 1.2) if a > 0 else 0.0
        out = edge(out, .1 + .6 * flash + .8 * glow + .3 * (0 < a < 13.6), rgb("#FF6A08") if a < 0 else rgb("#50A8FF"))
        self.info = f"chevron {lit} locked" if 0 < lit < 7 and a < 0 else "chevron 7 locked" if a < 0 and lit >= 7 else "dialing" if a < 0 else "the gate is open" if a < 13.2 else "closed"
        return out, lid


class Dragon(Scene):
    """The keys are its scales, the lid is its eye. It watches your mouse. Do not be in front of it when it breathes in."""
    name, tag, accent, mouse = "DRAGON", "scales, one huge eye, then fire", rgb("#20D870"), True
    LOOP, INHALE, FIRE = 25.0, 13.5, 16.0
    SCALE = .72 + .28 * ((np.rint(X / 19) + np.rint(Y / 18.5)) % 2)
    RIM = np.hypot((X - CX) / 175, (Y - CY) / 62)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.look, self.aim, self.hop, self.blink, self.shut, self.still, self.was = 0.0, 0.0, 1.0, 3.0, 9.0, 9.0, None

    def step(self, c):
        k, t, r, m = c.t % self.LOOP, c.t, self.rng, c.mouse
        inhale, roar = ease(span(k, self.INHALE, self.FIRE)) * (k < self.FIRE), ease(span(k, self.FIRE, self.FIRE + .5)) * (1 - ease(span(k, 20.2, 22)))
        flex = .5 + .5 * np.sin(X / 46 + Y / 60 - t * 1.3 + 3 * noise(X / 90, Y / 80, t * .2))
        out = ramp(flex, [(0, (0, .05, .03)), (.45, (0, .34, .13)), (.75, (.05, .80, .35)), (.92, (.75, .85, .15)), (1, (1, .85, .30))]) * self.SCALE[:, None]
        breath = .5 + .5 * math.sin(t * 1.15)
        ember = np.clip(noise(X / 22, Y / 22, t * .35) * 2.6 - 1.55, 0, 1) * (.35 + .65 * breath)
        out += paint(IS_KEY * ember * .8, rgb("#FF4A00"))
        if inhale:                                          # the glow gathers in its throat
            heat = gauss(self.RIM - 1.5 * (1 - inhale), .35 + .3 * inhale) * (.4 + .8 * inhale) * (.75 + .4 * noise(X / 20, Y / 20, t * 4))
            out = out * (1 - .75 * inhale) + ramp(np.clip(heat, 0, 1), FIRE) * IS_KEY[:, None]
        if roar:                                            # straight at you
            rush = fbm(np.cos(np.arctan2(Y - CY, X - CX)) * 3 + 5, np.sin(np.arctan2(Y - CY, X - CX)) * 3 + 5, self.RIM * 0 + 1) * .5 + fbm(X / 34, Y / 34, t * 2.4) + .55 * noise(self.RIM * 5 - t * 7, X / 60, t)
            out = out * (1 - roar) + ramp(np.clip((rush - .70) * 1.55 + .20 * (1 - self.RIM), 0, 1), FIRE) * IS_KEY[:, None] * roar
        smolder = math.exp(-(k - 21) / 1.6) if k > 21 else 0.0
        out += paint(IS_KEY * smolder * np.clip(noise(X / 9, Y / 9, t * 2) * 3 - 1.7, 0, 1), rgb("#FF5A00"))
        out = edge(out, .12 + .25 * breath + .7 * max(inhale, roar) * (.8 + .4 * float(noise(t * 8, 4, 0))), rgb("#FF6A10") if max(inhale, roar) > .1 else rgb("#18C060"))

        self.still = 0.0 if m and self.was and abs(m[0] - self.was[0]) > .002 else self.still + c.real
        self.was = m
        self.hop -= c.real
        if m and self.still < 5:
            self.aim = 1 - 2 * m[0]                         # the lid faces away, so left and right swap
        elif self.hop <= 0:
            self.aim, self.hop = r.uniform(-1, 1), r.uniform(.6, 3)
        self.look += (self.aim - self.look) * (1 - math.exp(-c.real / .06))
        self.blink, self.shut = self.blink - c.real, self.shut + c.real
        if self.blink <= 0:
            self.shut, self.blink = 0.0, r.uniform(2.5, 7)
        lids = (1 - math.exp(-((self.shut - .12) / .08) ** 2)) * (1 - .45 * max(inhale, .7 * roar)) * min(1, .1 + t / 1.2)
        ix, v = 33.5 + 13 * self.look, V - 7
        tall = 7.9 * lids * np.clip(1 - ((U - 33.5) / 30) ** 2, 0, 1) ** .7
        slit = disc(np.abs(v), tall, .9)
        d, a = np.hypot(U - ix, v), np.arctan2(v, U - ix)
        fibers = .45 + .75 * noise(np.cos(a) * 7 + 40, np.sin(a) * 7 + 40, d / 6 - t * .25)
        iris = (.10 + .95 * np.exp(-(d / 15) ** 2)) * fibers
        wide = (1.0 + .5 * breath - .5 * inhale + 1.2 * math.exp(-self.shut / .4)) * np.sqrt(np.clip(1 - (v / 8.2) ** 2, 0, 1))
        eye = iris * (1 - disc(np.abs(U - ix), wide + .5, .9)) + disc(np.hypot(U - ix + 3.2, v + 3), 1.0, .8)
        hide = (.05 + .13 * np.abs(np.sin((U + V) * .72) * np.sin((U - V) * .72))) + .6 * gauss(np.abs(v) - tall - .7, .8)
        lid = eye * slit + hide * (1 - slit)
        if roar or smolder:
            lick = np.clip(2.1 * fbm(U / 7, V / 5 + t * 5, t * .8) - .3 - .75 * (LH - 1 - V) / 14, 0, 1) * max(roar, smolder * .6)
            lid = np.maximum(lid * (1 - .5 * roar), lick)
        self.info = "breathing in" if inhale else "FIRE" if roar > .5 else "it is watching"
        return out, lid


class Volcano(Scene):
    """Pressure builds under the crust, then the mountain goes, with lightning in the ash."""
    name, tag, accent, can_level = "KRAKATOA", "lava under the keys, lightning in the ash", rgb("#FF4A10"), True
    LOOP, BANG = 46.0, 13.0
    CRUST = [(0, (.015, .01, .02)), (.3, (.16, .008, 0)), (.55, (.95, .10, 0)), (.78, (1, .46, .02)), (1, (1, .92, .55))]

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.when = 1.2 + ((Y - 60) / 21 + np.abs(X - CX) / 62) * (.45 + 1.1 * noise(X / 38, Y / 60, 7.3)) * 1.25       # when the lava gets to each key
        self.top = [self.flank(u) for u in (U, LU)]
        self.bombs, self.due = np.zeros((0, 6)), 0.0        # u, v, speed u, speed v, age, brightness
        self.bolt, self.next, self.shape, self.kshape, self.r = -9.0, 0.0, BLANK, np.zeros(N), r

    @staticmethod
    def flank(u):
        """How high the mountain stands at u, as a row of the lid."""
        slope = np.abs(u - 33.5)
        return np.where(slope < 3.5, 7.6 - .25 * slope, 6.6 + 8.2 * (1 - np.exp(-(slope - 3.5) / 13)))

    def step(self, c):
        k, t, dt, r = c.t % self.LOOP, c.t, c.dt, self.rng
        lu, lv = (LU, LV) if c.level else (U, V)
        top = self.top[c.level]
        rise, a = ease(span(k, 0, self.BANG)), k - self.BANG
        live = ease(span(a, 0, .4)) * (1 - ease(span(a, 15, 21))) if a > 0 else 0.0
        vein = 1 - np.abs(2 * fbm(X / 44 + 3, Y / 40 - t * .02, t * .07) - 1)
        throb = .75 + .25 * math.sin(t * (1.4 + 3 * rise))
        heat = np.clip((vein - .80 + .10 * rise) * 5.2, 0, 1) * (.30 + .60 * rise * throb)
        if a > 0:
            age = a - self.when
            flow = .72 + .42 * noise(X / 17, Y / 15 - a * 1.6, a * .7)
            fresh = np.exp(-np.maximum(age - 6.5, 0) / 6.5) * flow
            heat = np.where(age > 0, np.maximum(heat, np.clip(fresh * np.minimum(age / .25, 1), 0, 1)), heat * (1 - .5 * live))
        out = ramp(np.clip(heat, 0, 1), self.CRUST) * IS_KEY[:, None]
        blast = math.exp(-a / .55) if a > 0 else 0.0
        out += paint(IS_KEY * gauss(np.hypot(X - CX, Y - 62) - max(a, 0) * 330, 40) * blast * 1.2, WARM)
        if live > .3 and t > self.next:                     # lightning, inside its own cloud
            left = r.random() < .5
            self.bolt, self.next = t, t + r.uniform(1.1, 3.4)
            tip = (r.uniform(12, 24), r.uniform(-12, 2)) if c.level else (r.uniform(3, 16) if left else r.uniform(51, 64), r.uniform(0, 5))     # level: the open sky is on the left
            self.shape = lightning(r, lu, lv, (33.5, r.uniform(1, 5)), tip, .8, 4, 9)[0]
            self.kshape = lightning(r, X, Y, (CX, 60), (r.uniform(40, 120) if left else r.uniform(280, 365), r.uniform(74, 130)), 9, 3, 50)[0] * IS_KEY
        zap = max(math.exp(-(t - self.bolt) / .07), .8 * math.exp(-(t - self.bolt - .13) / .09) * (t - self.bolt > .13)) if t >= self.bolt else 0.0
        out = out + paint(self.kshape * zap, rgb("#C8B0FF"))
        out = edge(out, .08 + .35 * rise * throb * (a < 0) + .85 * live * (.7 + .5 * float(noise(t * 7, 6, 0))) + blast, rgb("#FF5A10"))

        inside = lv >= top                                  # the lid: the mountain
        crater = gauss(lu - 33.5, 3 + 3 * rise) * gauss(lv - 7.2, 1.6) * (.25 + .75 * max(rise * throb, live))
        lid = np.where(inside, .07 + .30 * gauss(lv - top, .8), 0.0)
        lean = -.8 if c.level else .8                       # which way the wind takes the smoke: always where the lid still has room
        smoke = np.clip(fbm(lu / 7 - t * .5, lv / 4 + t * 1.3, t * .4) * 2.2 - .95, 0, 1) * np.exp(-np.abs(lu - 33.5 - (7 - lv) * lean) / (3 + np.maximum(7 - lv, 0) * .9 + 17 * live)) * (lv < 7.5)
        lid += smoke * (.35 + .35 * live)
        if a > 0:                                           # streams running down both sides
            for side, slow, seedy in ((1, 5.2, 1), (-1, 6.4, 5), (1, 9, 9)):
                run = np.clip(a * 26 / slow - np.abs(lu - 33.5) + 3, 0, 1) * ((lu - 33.5) * side > 1)
                lid += run * gauss(lv - top - 1.0 - (slow - 5) * .55 - noise(lu / 6, seedy, 0), .75) * (.45 + .55 * noise(np.abs(lu - 33.5) / 2.5 - t * 3, seedy, t)) * np.exp(-max(a - 14, 0) / 5)
        self.due += dt * live * 58
        born = int(self.due)
        self.due -= born
        if born:
            self.bombs = np.vstack([self.bombs, np.stack([33.5 + r.normal(0, 1.2, born), np.full(born, 7.0), r.normal(0, 8.5, born), -r.uniform(8, 21, born) * (.75 + .5 * float(noise(t * 1.6, 2, 0))),
                                                          np.zeros(born), r.uniform(.55, 1, born)], 1)])
        if len(self.bombs):
            b = self.bombs
            b[:, 3] += 24 * dt
            b[:, :2] += b[:, 2:4] * dt
            b[:, 4] += dt
            ui, vi = lid_cell(b[:, 0], b[:, 1]) if c.level else (np.rint(b[:, 0]).astype(int), np.rint(b[:, 1]).astype(int))
            ok = (b[:, 0] > -.5) & (b[:, 0] < LW - .5) & (b[:, 1] < self.flank(b[:, 0]) + 1.5)       # until they hit the mountain
            if not c.level:
                ok &= vi < LH
            self.bombs = b = b[ok]
            ui, vi = ui[ok], vi[ok]
            seen = (vi >= 0) & (vi < LH) & (ui >= 0) & (ui < LW)
            np.maximum.at(lid, (vi[seen], ui[seen]), b[seen, 5] * np.exp(-b[seen, 4] / 1.6))
        lid = lid + crater + self.shape * zap * ~inside + .22 * zap * smoke + blast * gauss(np.hypot(lu - 33.5, lv - 7) - max(a, 0) * 45, 3)
        self.info = "pressure building" if a < 0 else "eruption" if a < 16 else "cooling"
        return out, lid


class Bullet(Scene):
    """Green code rains down. Then time stops, the bullets go by, and it starts again."""
    name, tag, accent, can_level = "BULLET TIME", "the code rains, then time stops", rgb("#20FF70"), True
    LOOP, STOP, LONG = 19.0, 9.0, 5.0
    COL = np.clip(np.rint((X - 30) / 17.4), 0, 19).astype(int)

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.y, self.vy, self.tail = r.uniform(30, 260, (20, 2)), r.uniform(75, 190, (20, 2)), r.uniform(26, 62, (20, 2))
        self.v, self.vv, self.ltail = r.uniform(-4, 22, (LW, 2)), r.uniform(7, 24, (LW, 2)), r.uniform(2.5, 6.5, (LW, 2))
        self.clear, self.age, self.wrote, self.runs = 0.0, 0.0, np.zeros((LH, LW)), r.random((LH, LW))
        self.fall = r.uniform(0, 1, (LW, 2))                                               # level: every column falls straight down, from the banner's upper edge to its lower one
        self.col = np.clip(np.rint(LU), 0, LW - 1).astype(int)
        self.over = np.clip(LV - lid_edges(np.arange(LW))[0][self.col], 0, None)

    def step(self, c):
        k, t, r = c.t % self.LOOP, c.t, self.rng
        a = k - self.STOP
        slow = ease(span(a, 0, .5)) * (1 - ease(span(a, self.LONG - .25, self.LONG)))
        dt = c.dt * (1 - .985 * slow)
        self.age += dt
        self.y += self.vy * dt
        self.v += self.vv * dt
        gone = self.y > 178 + 2.2 * self.tail
        self.y[gone] = r.uniform(20, 55, gone.sum())
        lgone = self.v > LH + 2 * self.ltail
        self.v[lgone] = r.uniform(-7, 0, lgone.sum())
        d = self.y[self.COL] - Y[:, None]
        trail = np.where(d >= 0, np.exp(-d / self.tail[self.COL]), 0).max(1)
        head = gauss(d - 5, 9).max(1)
        flick = .72 + .28 * noise(X / 3, Y / 3, self.age * 6)
        green = rgb("#08FF48") * (1 - .55 * slow) + rgb("#58E8C8") * .55 * slow
        out = paint(IS_KEY * trail * flick * .85, green) + paint(IS_KEY * head * .75, rgb("#D8FFE4")) + paint(IS_KEY * .02, green)

        if c.level:
            self.fall = (self.fall + self.vv * dt / 26) % 1
            d = (self.fall * 26 - 2)[self.col] - self.over[..., None]
        else:
            d = self.v[None] - np.arange(LH)[:, None, None]     # row, column, drop
        rain = np.where(d >= 0, np.exp(-d / self.ltail), 0).max(-1) * (.45 + .55 * (np.take(self.runs.ravel(), (np.arange(LH * LW) * 7 + int(self.age * 9)) % (LH * LW)).reshape(LH, LW)))
        front = (np.abs(d - .5) < .75).any(-1)
        words = fitted(c.text, 11, 50)
        img = stamp(BLANK.copy(), words[:, :54], (LW - min(words.shape[1], 54)) / 2, 0)
        self.wrote = np.where(front & (k > 14.2), 1.0, self.wrote * math.exp(-c.dt / (9 if k > 14 or k < 1 else .7)))
        lid = np.maximum(rain * (.75 - .25 * (k > 14.2)), front * .95)
        hold = self.wrote * img * (1 - ease(span(k, 17.6, 18.8)) if k > 14 else 0)
        self.clear += ((hold.max() > .4) - self.clear) * (1 - math.exp(-c.dt / .35))
        lid = np.where(img > .3, np.maximum(lid * (k <= 14.2), hold), lid * (1 - .92 * self.clear))

        if 0 < a < self.LONG:                               # three rounds, and the rings they leave in the air
            for n, (row, y, wait) in enumerate(((3, 94, .5), (11, 151, 1.1), (7, 122, 1.7))):
                b = a - wait
                u, x = -6 + 26 * b, 5 + 135 * b
                if b < 0 or u > LW + 24:
                    continue
                body = (np.abs(V - row) < .7) * (U <= u) * (U > u - 4)
                rings = sum(gauss(np.hypot((U - u + 3 + 4.2 * j) * 1.5, V - row) - .7 - .95 * j, .55) * (.75 - .13 * j) for j in range(5))
                lid = np.maximum(lid * (1 - .8 * (np.abs(V - row) < 1.2 + .2 * (u - U)) * (U < u) * (U > u - 22)), np.maximum(body, rings))
                out += paint(IS_KEY * gauss(X - x, 14) * gauss(Y - y, 12) * 1.2, GOLD)
                wake = sum(gauss(np.hypot(X - x + 26 * j, (Y - y) * 1.1) - 9 - 11 * j, 7) * (.5 - .09 * j) for j in range(1, 5))
                out += paint(IS_KEY * wake, ICE)
        snap = math.exp(-(a - self.LONG) / .35) if a > self.LONG else 0.0
        out += paint(IS_KEY * snap * gauss(X - CX + 0 * Y, 60 + 500 * (1 - snap)) * .35, green)
        self.info = "time has stopped" if slow > .5 else "raining"
        return edge(out, .16 + .10 * math.sin(self.age * 2) + .5 * snap, green), lid


class Outrun(Scene):
    """Sunset, chrome and a neon road that never ends. Play music and the mountains become the spectrum."""
    name, tag, accent, audio, can_level = "OUTRUN", "neon road, music moves the mountains", rgb("#FF2A9A"), True, True
    HORIZON = 104.0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.road, self.seen, self.kick, self.quiet, self.ridge = 0.0, None, 0.0, 9.0, np.zeros(LW)

    def step(self, c):
        an, t = c.audio, c.t
        if self.seen is not None and an.kicks != self.seen:
            self.kick = an.kick_power
        self.seen = an.kicks
        self.kick *= math.exp(-c.dt / .22)
        self.quiet = 0.0 if an.level > 1e-4 else self.quiet + c.real
        live = 1 - min(max(self.quiet - 1, 0), 1)
        self.road += c.dt * (1.15 + .9 * self.kick)
        bend = .8 * math.sin(t * .23) * math.sin(t * .11 + 1)

        up = Y < self.HORIZON                               # sky and sun over the top rows, road below
        sky = ramp((Y - 60) / 44, [(0, (.03, 0, .16)), (.5, (.17, 0, .36)), (1, (.72, .04, .42))])
        d = np.hypot(X - CX, (Y - self.HORIZON) * 1.35)
        sun = disc(d, 66 + 7 * self.kick, 16) * (.80 + .35 * self.kick)
        glare = ramp((Y - 60) / 44, [(0, (1, .82, .10)), (.55, (1, .40, .12)), (1, (1, .06, .45))])
        out = np.where(up[:, None], sky * (1 - sun)[:, None] + glare * sun[:, None], 0)
        out += paint(up * (KSTARS > .86) * noise(X, Y, t * 2) * .6 * (1 - sun), WHITE)
        z = 60 / np.maximum(Y - self.HORIZON + 4, 6)
        cross = gauss((z * 1.35 + self.road) % 1 - .5, .15)
        side = (X - CX - bend * z * 26) / np.maximum(Y - self.HORIZON + 10, 8)
        rails = gauss((side * .55 + .5) % 1 - .5, .11)
        grid = np.maximum(cross, rails * .8)
        out += np.where(up[:, None], 0, paint(.05 + .05 * z, rgb("#5A10C8")) + paint(grid * (.55 + .6 * self.kick), rgb("#FF18B0") * .75 + rgb("#20D0FF") * .25))
        out += paint(IS_KEY * gauss(Y - 113, 8) * (.25 + .5 * self.kick), rgb("#40E0FF"))
        out = edge(out, .30 + .7 * self.kick, rgb("#FF20A0") * .8 + rgb("#3080FF") * .3)

        lu, lv = (LU, LV) if c.level else (U, V)            # lid: the same road, wider
        hv, v = 8.0, lv - 8.0
        d = np.hypot(lu - 33.5, (lv - hv) * 1.02)
        slits = (lv < 3) | ((lv + t * 1.2) % 2 < 1.15)
        lid = disc(d, 8.2 + .8 * self.kick, .8) * (lv <= hv) * slits * (.95 - .05 * lv)
        arm = np.abs(np.arange(LW) - 33.5)
        beat = np.interp(np.clip((arm - 8) / 26, 0, 1) * (len(an.bands) - 1), np.arange(len(an.bands)), an.bands) * 7.4
        rock = 1 + 5.6 * noise(np.arange(LW) / 5.2 + self.road * .10, 2, 0) * np.clip((arm - 8) / 9, 0, 1)
        goal = (beat * live + rock * (1 - live)) * (arm > 9)
        self.ridge += (goal - self.ridge) * (1 - math.exp(-c.real / .05))
        top = hv - np.interp(lu, np.arange(LW), self.ridge)
        hill = (lv <= hv) * (np.abs(lu - 33.5) > 9)
        lid += hill * (gauss(lv - top, .75) * .85 + .16 * (lv > top))
        lid += (lv < 6) * (STARS > .972) * (lv < top - 1) * (d > 9.5) * .5 + (np.abs(lv - hv) < .5) * .75
        z, fine = 3.2 / np.maximum(v, .6), 1 + c.level      # level, the road runs twice as far down toward you: twice the lines
        off = np.abs((z * 1.4 * fine + self.road) % 1 - .5)
        cross = np.clip(1.15 - off * 2.6 / fine * np.maximum(v, 1) ** .5, 0, 1)
        if c.level:                                         # and up close they stay lines
            cross = np.minimum(cross, np.clip(1.7 - off * v ** 2 / (4.48 * fine), 0, 1))
        side = (lu - 33.5 - bend * z * 3) / np.maximum(v + 1.2, 1)
        rails = np.clip(1 - np.abs((side * .42 * fine + .5) % 1 - .5) * 2.4 / fine * np.maximum(v, 1) ** .9, 0, 1)
        lid += (v > .5) * np.maximum(cross, rails) * (.40 + .45 * self.kick)
        self.info = "driving to your music" if live > .5 else "play some music"
        return out, lid


class Shatter(Scene):
    """Every bass hit breaks the board into new glass, and blows your words apart. They always come back."""
    name, tag, accent, audio = "SHATTER", "bass hits smash your words, they pull back together", rgb("#38E0FF"), True
    GLASS = [rgb(h) for h in ("#FF1060", "#1060FF", "#00E0D0", "#FFB000", "#8A18FF", "#FF5010", "#20FF80")]

    def __init__(self, seed=None):
        super().__init__(seed)
        self.seen, self.power, self.t0, self.last, self.quiet, self.count = None, 0.0, -9.0, 0.0, 9.0, 0
        self.new = self.old = self.pane()
        self.at, self.word, self.text, self.from_ = np.zeros((0, 4)), 0, None, (CX, CY)

    def pane(self):
        """A fresh pattern of shards: which piece each key belongs to, its color, and how close it is to a crack."""
        r = self.rng
        x, y, col = r.uniform(30, 372, 15), r.uniform(66, 176, 15), r.integers(0, len(self.GLASS), 15)
        d = np.sort(np.hypot(X[:, None] - x, (Y[:, None] - y) * 1.3), 1)
        who = np.hypot(X[:, None] - x, (Y[:, None] - y) * 1.3).argmin(1)
        shine = r.uniform(.35, 1, 15)[who] * np.clip((d[:, 1] - d[:, 0]) / 16, .12, 1)
        return np.stack(self.GLASS)[col[who]] * shine[:, None]

    def load(self, text):
        """The next word, as a cloud of dots that know where they belong."""
        words = [w for w in text.split() if any(ch.isalnum() for ch in w)] or ["COLDBRICKS"]
        img = stamp(BLANK.copy(), fitted(words[self.word % len(words)], 12), 0, 0)
        img = np.roll(img, (LW - np.flatnonzero(img.max(0) > .05)[-1] - 1) // 2, 1)
        v, u = np.nonzero(img > .3)
        old = self.at
        self.home, self.lum = np.stack([u, v], 1).astype(float), img[v, u]
        self.at = np.hstack([self.home, np.zeros_like(self.home)])
        if len(old):                                        # the old word's dots become the new word's dots
            self.at[:] = old[np.arange(len(u)) % len(old)]

    def step(self, c):
        an, t, r, dt = c.audio, c.t, self.rng, c.dt
        if self.text != c.text:
            self.text, self.word = c.text, 0
            self.load(c.text)
        self.quiet = 0.0 if an.level > 1e-4 else self.quiet + c.real
        hit = an.kick_power if self.seen is not None and an.kicks != self.seen else 0.0
        self.seen = an.kicks
        if not hit and self.quiet > 2 and t - self.t0 > 3.2:
            hit = .8                                        # no music: it still breaks now and then
        if hit:
            self.count += 1
            if t - self.t0 > .34:
                self.t0, self.power, self.old = t, hit, self.now
                self.from_, self.new = (r.uniform(60, 340), r.uniform(75, 170)), self.pane()
            if self.count % 8 == 0:
                self.word += 1
                self.load(c.text)
            e = np.array([r.uniform(16, 51), r.uniform(1, 13)])
            way = self.at[:, :2] - e
            far = np.sqrt((way ** 2).sum(1, keepdims=True)) + 1.5
            self.at[:, 2:] += way / far * r.uniform(35, 150, (len(way), 1)) * hit / (1 + far / 26) + r.normal(0, 16, way.shape) * hit
        a = t - self.t0
        pull = 230 * min(a / .22, 1) ** 2                   # drift first, then snap home
        s = self.at
        s[:, 2:] += ((self.home - s[:, :2]) * pull - s[:, 2:] * (3 + 24 * min(a / .3, 1))) * dt
        s[:, :2] += s[:, 2:] * dt

        d = np.hypot(X - self.from_[0], Y - self.from_[1])
        front = a * 1150 - d                                # the crack races outward and the new glass is behind it
        fade = .30 + .70 * np.exp(-np.maximum(front, 0) / 1150 / .55)
        out = np.where((front > 0)[:, None], self.new * fade[:, None], self.old_level())
        self.now = out * IS_KEY[:, None]
        out = self.now + paint(IS_KEY * gauss(front - 20, 30) * self.power * .9 * (a < .5), WHITE)
        pulse = self.power * math.exp(-a / .2)
        out = edge(out, .12 + .88 * pulse, self.accent)

        lid = np.zeros((LH + 1) * (LW + 1))
        u, v = np.clip(s[:, 0], 0, LW - 1.01), np.clip(s[:, 1], 0, LH - 1.01)
        ok = (s[:, 0] > -1) & (s[:, 0] < LW) & (s[:, 1] > -1) & (s[:, 1] < LH)
        i, j, fu, fv = u.astype(int), v.astype(int), u % 1, v % 1
        for di, dj, w in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
            lid += np.bincount((j + dj) * (LW + 1) + i + di, w * self.lum * ok, len(lid))
        lid = np.minimum(lid.reshape(LH + 1, LW + 1)[:LH, :LW], 1.2) * (.78 + .4 * pulse)
        self.info = "breaking on your bass" if self.quiet < 2 else "play some music"
        return out, lid

    now = np.zeros((N, 3))

    def old_level(self):
        return self.old * .8


class Santa(Scene):
    """Snow piles up on the keys until you type it away, and SANTA 1 HEAVY goes by. Position is wherever it is midnight right now."""
    name, tag, accent, keys, solo = "SANTA 1 HEAVY", "snow on the keys, typing melts it, sleigh overhead", rgb("#FF2030"), True, True
    LOOP = 41.0
    DEER = [art("........#.#.", "........###.", ".........###", ".....#####..", "#########...", ".########...", a, b)
            for a, b in ((".#.#...#.#..", "#...#...#..#"), ("..##...##...", "...#....#..."))]
    SLED = art("......##.....", "......###....", ".###..###....", "#####.#####..", "############.", ".###########.", "..#.....#...#", "############.")
    SMALL = [art("....#.#", ".....##", "######.", "######.", a) for a in ("#.#.#.#", ".#..#..")]
    SMALL_SLED = art("....##..", "##.####.", "########", ".######.", "#######.")
    PLACES = ((178, "FIJI"), (174, "AUCKLAND"), (166, "NOUMEA"), (151, "SYDNEY"), (140, "TOKYO"), (127, "SEOUL"), (121, "MANILA"), (116, "BEIJING"),
              (106, "HANOI"), (100, "BANGKOK"), (90, "DHAKA"), (77, "DELHI"), (67, "KARACHI"), (55, "DUBAI"), (45, "BAGHDAD"), (37, "MOSCOW"), (25, "HELSINKI"),
              (19, "WARSAW"), (13, "BERLIN"), (2, "PARIS"), (-4, "MADRID"), (-9, "LISBON"), (-22, "ICELAND"), (-34, "OPEN SEA"), (-43, "RIO"), (-52, "GREENLAND"),
              (-63, "HALIFAX"), (-74, "NEW YORK"), (-80, "MIAMI"), (-88, "CHICAGO"), (-97, "DALLAS"), (-105, "DENVER"), (-112, "PHOENIX"), (-119, "LA"),
              (-123, "SEATTLE"), (-135, "JUNEAU"), (-149, "ANCHORAGE"), (-158, "HAWAII"), (-172, "SAMOA"))
    BULB = np.where((np.argsort(np.argsort(X * IS_BAR)) % 2 == 0)[:, None], RED, GREEN)

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.snow, self.warm = .25 * KY + .3 * r.random(N) * KY, np.zeros(N)
        self.fall = np.stack([r.uniform(28, 372, 22), r.uniform(50, 178, 22), r.uniform(26, 58, 22)])
        self.flake = np.stack([r.uniform(0, LW, 46), r.uniform(0, LH, 46), r.uniform(1.6, 5.5, 46)])
        self.dust = np.zeros((0, 4))
        self.roof = np.array([13.0 + (.0 if n % 9 < 5 else 1.4) - 1.1 * (n % 9 == 2) - (n % 27 in (15, 16)) * 1.0 for n in range(135)])

    def step(self, c):
        k, t, r = c.t % self.LOOP, c.t, self.rng
        x, y, v = self.fall
        y += v * c.dt
        x += 9 * np.sin(t * .8 + v) * c.dt
        low = y > 182
        x[low], y[low] = r.uniform(28, 372, low.sum()), 48
        cap = np.clip(.18 + .92 * KY, 0, 1)
        self.snow += (cap - self.snow) * c.dt / (6 + 34 * (1 - KY))
        for i in c.hits:
            self.snow *= 1 - .97 * gauss(away(i), 27)
            self.warm = np.maximum(self.warm, gauss(away(i), 19))
        self.warm *= math.exp(-c.dt / .45)
        glint = np.clip(noise(X / 4, Y / 4, t * 1.1) * 5 - 4, 0, 1)
        out = paint(IS_KEY * (.10 + .10 * (1 - KY)), rgb("#0A20A0")) + paint(IS_KEY * self.snow * (.78 + .4 * glint), rgb("#DCECFF"))
        near = gauss(np.hypot(X[:, None] - x, Y[:, None] - y), 9.5).max(1)
        out += paint(IS_KEY * near * .55 * (1 - .8 * self.snow), WHITE) + paint(IS_KEY * self.warm, rgb("#FF7A20"))
        q = span(k, 11.5, 17.5)
        if 0 < q < 1:                                       # the whole team goes over the keys, red nose first
            for n, (color, size, power) in enumerate(((RED, 15, 1.5), (WARM, 11, .7), (WARM, 11, .7), (GOLD, 17, 1.0))):
                hx = -10 + 520 * q - n * 27
                hy = 118 - 34 * math.sin((hx - 20) / 360 * math.pi) + 5 * math.sin(t * 7 + n)
                spot = IS_KEY * gauss(np.hypot(X - hx, Y - hy), size)
                out = out * (1 - np.clip(spot, 0, 1))[:, None] + paint(spot * power, color)
            back = hx - 14 - X
            out += paint(IS_KEY * (back > 0) * np.exp(-back / 80) * np.clip(noise(X / 5, Y / 5, t * 7) * 3 - 1.7, 0, 1), GOLD)
        out = edge(out, .30 + .55 * (np.sin(t * 1.3 + (self.BULB[:, 0] > .5) * math.pi) * .5 + .5), self.BULB)

        fu, fv, fs = self.flake
        fv += fs * c.dt
        fu += (.6 * np.sin(t + fs * 5) - 1.1) * c.dt
        low = fv >= LH - .5
        fu[low], fv[low] = r.uniform(0, LW + 8, low.sum()), -.4
        lid = BLANK.copy()
        snowing = .0 if 17.5 < k < 27 else 1.0
        spots = np.rint(fv).astype(int).clip(0, LH - 1), np.rint(fu).astype(int) % LW
        lid[spots] = .16 + .07 * fs
        lid *= snowing
        step, bob = int(t * 5) % 2, 1.2 * math.sin(t * 1.9)
        nose = None
        if k < 13:                                          # low over the rooftops
            tops = self.roof[(np.arange(LW) + int(t * 9)) % len(self.roof)]
            lid = np.where(V >= tops, .16 + .55 * (V == 14) * ((U + int(t * 9)) % 9 == 4), lid)
            u0 = -44 + 124 * k / 13
            self.trail(c, u0, 6 + bob)
            for n, (img, du) in enumerate(((self.SLED, 0), (self.DEER[step], 15), (self.DEER[1 - step], 28))):
                stamp(lid, img, u0 + du, 2.4 + bob + .8 * math.sin(t * 1.9 - n), .9)
            lid = np.maximum(lid, .35 * (np.abs(V - round(6.4 + bob)) < .5) * (U > u0 + 12) * (U < u0 + 29) * (lid < .3))
            nose = u0 + 40, 4.4 + bob + .8 * math.sin(t * 1.9 - 2)
        elif 17.5 < k < 23:                                 # where it is midnight, right now
            lon = (180 - (c.clock / 3600 % 24) * 15) % 360 - 180         # midnight sits 15 degrees west for every hour past 0 UTC
            place = min(self.PLACES, key=lambda p: abs((p[0] - lon + 180) % 360 - 180))[1]
            lid = lines(place, "IS NEXT") * min(1, (k - 17.5) * 3) * (1 - span(k, 22.6, 23))
            self.info = f"it is midnight over {place.title()}"
        elif 23 <= k < 27:
            lid = lines("SANTA 1", "HEAVY", gain=.95) * min(1, (k - 23) * 3) * (1 - span(k, 26.6, 27))
        elif 27 <= k < 40:                                  # across the moon
            up = 17 * (1 - ease(span(k, 27, 30))) + 17 * ease(span(k, 37.5, 40))
            d = np.hypot(U - 33.5, V - 17 - up)
            moon = disc(d, 24, 1.2) * (.74 - .34 * np.clip(noise(U / 5, (V - up) / 3.4, 4.4) * 3 - 1.9, 0, 1))
            lid = np.maximum(lid * .7, moon)
            u0, train = -36 + 108 * span(k, 29, 38.4), BLANK.copy()
            stamp(train, self.SMALL_SLED, u0, 5)
            for n in range(3):
                stamp(train, self.SMALL[(step + n) % 2], u0 + 9 + 8 * n, 5 + .8 * math.sin(t * 3 - n * .9))
            lid = np.where(train > .5, .5 * (moon < .3), lid)
            nose = (u0 + 32, 6 + .8 * math.sin(t * 3 - 1.8)) if abs(u0) < 60 else None
        if len(self.dust):
            i, j = np.rint(self.dust[:, 0]).astype(int), np.rint(self.dust[:, 1]).astype(int)
            ok = (i >= 0) & (i < LW) & (j >= 0) & (j < LH)
            np.maximum.at(lid, (j[ok], i[ok]), np.exp(-self.dust[ok, 3] / .7) * (.4 + .6 * r.random(ok.sum())))
            self.dust[:, 1] += self.dust[:, 2] * c.dt
            self.dust[:, 3] += c.dt
            self.dust = self.dust[self.dust[:, 3] < 1.8]
        if nose:
            lid = lid + gauss(np.hypot(U - nose[0], V - nose[1]), 1.3) * (.8 + .4 * math.sin(t * 6))
        if not 17.5 < k < 23:
            self.info = "type to melt the snow"
        return out, lid

    def trail(self, c, u, v):
        """Gold dust off the back of the sleigh."""
        if self.rng.random() < c.dt * 42:
            self.dust = np.vstack([self.dust[-60:], [u + self.rng.uniform(-2, 1), v + self.rng.uniform(0, 2.5), self.rng.uniform(.8, 4), 0.0]])


def _solid(n, seed=5):
    """The hologram's shapes: n points and the way each one faces, sized to the lid's 15 rows."""
    r = np.random.default_rng(seed)
    a, b = r.uniform(0, TAU, n), r.uniform(0, TAU, n)
    unit = lambda v: v / (np.sqrt((v ** 2).sum(1, keepdims=True)) + 1e-9)
    ring = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    face = ring * np.cos(b)[:, None] + np.array([0, 0, 1.0]) * np.sin(b)[:, None]
    dull = np.zeros(n)
    donut = ring * 4.7 + face * 2.3, face, dull

    side, u, v = r.integers(0, 6, n), r.uniform(-1, 1, n), r.uniform(-1, 1, n)      # a cube, most of its light in the edges
    rim = r.random(n) < .72
    u = np.where(rim, np.sign(u) * (1 - .10 * r.random(n)), u)
    flip = r.random(n) < .5
    u, v = np.where(flip, u, v), np.where(flip, v, u)
    way = np.eye(3)[side % 3] * np.where(side < 3, 1, -1)[:, None]
    cube = way + np.roll(np.eye(3), 1, 0)[side % 3] * u[:, None] + np.roll(np.eye(3), 2, 0)[side % 3] * v[:, None], way
    cube = cube[0] * 4.4, cube[1] * np.where(rim, 1, .22)[:, None], rim * 1.0

    s, z = np.sqrt(r.random(n)), np.where(r.random(n) < .5, 1, -1)
    heart = np.stack([16 * np.sin(a) ** 3, -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)) - 1.5, 0 * a], 1) * .43
    puff = heart * s[:, None] + np.array([0, 0, 2.9]) * (z * np.sqrt(1 - s ** 2))[:, None]
    heart = puff, unit(puff * (.6, .6, 2.2)), dull

    def path(q):
        return np.stack([(2 + np.cos(3 * q)) * np.cos(2 * q), (2 + np.cos(3 * q)) * np.sin(2 * q), np.sin(3 * q)], 1) * 1.95
    go = unit(path(a + .01) - path(a - .01))
    one = unit(np.cross(go, np.array([0, 0, 1.0]) + .3 * go[:, ::-1]))
    two = np.cross(go, one)
    face = one * np.cos(b)[:, None] + two * np.sin(b)[:, None]
    knot = path(a) + face * 1.15, face, dull

    x, strand, rung = r.uniform(-34, 34, n), r.integers(0, 2, n), r.random(n) < .36         # DNA, the full length of the lid
    x = np.where(rung, np.rint(x / 4) * 4, x)
    h, q = np.where(rung, r.uniform(-1, 1, n), np.where(strand == 0, 1.0, -1.0)), x * .19
    helix = np.stack([x, 5.9 * h * np.cos(q), 5.9 * h * np.sin(q)], 1) + face * np.where(rung, .25, .95)[:, None]
    dna = helix, np.where(rung[:, None], unit(np.stack([0 * x, np.cos(q), np.sin(q)], 1) * h[:, None] + .01), face), dull
    return donut, dna, cube, knot, heart


class Hologram(Scene):
    """Solid shapes, really lit and really spinning, that melt into one another. The last one is your words, going round and round."""
    name, tag, accent = "HOLOGRAM", "solid 3D shapes that melt into each other", rgb("#30E8FF")
    COUNT, HOLD, MELT = 1800, 7.0, 1.7
    SOLID, NAMES = _solid(1800), ("donut", "DNA", "cube", "knot", "heart", "your words")
    SUN = np.array([-.48, -.62, .62])

    def __init__(self, seed=None):
        super().__init__(seed)
        self.text, self.ring = None, None

    def words(self, text):
        """The words wrapped around a drum as wide as the lid."""
        img = np.repeat(np.pad(sign(text, need=True), ((0, 0), (0, 8))), 2, 0)          # these are your own words
        many = max(1, round(195 / img.shape[1]))
        img = np.tile(img, many)
        v, u = np.nonzero(img)
        a = u / img.shape[1] * TAU
        n = np.arange(self.COUNT) % len(u)
        way = np.stack([np.sin(a), 0 * a, np.cos(a)], 1)
        return (way * (31, 0, 31) + np.stack([0 * a, v - 7.0, 0 * a], 1))[n], way[n], np.zeros(self.COUNT)

    def step(self, c):
        t = c.t
        if c.text != self.text:
            self.text, self.ring = c.text, self.words(c.text)
        shapes = (*self.SOLID, self.ring)
        n, k = int(t / self.HOLD), t % self.HOLD
        (p, w, own), melt = shapes[n % 6], 1 - ease(span(k, 0, self.MELT)) if n else 0.0
        wide, spin_ = n % 6 in (1, 5), t * 1.15
        if melt:
            p0, w0, own0 = shapes[(n - 1) % 6]
            burst = math.sin(melt * math.pi)
            p = p + (p0 - p) * melt + w * burst * 2.2
            w, own = w + (w0 - w) * melt, own + (own0 - own) * melt
        if n % 6 == 4:
            p = p * (1 + .10 * math.exp(-((t * 1.15 % 1) / .16) ** 2))       # the heart beats
        lid, out = BLANK.copy(), np.zeros((N, 3))
        flat = 1 - melt if wide else melt if (n - 1) % 6 in (1, 5) and n else 0.0       # the wide ones only turn, the others tumble
        for m, u0 in ((-1, -21.5), (1, 21.5), (0, 0.0)):
            if m and flat > .5:
                continue
            a = spin_ * (1 if m == 0 else -1) + m
            tilt = (.62 if n % 6 == 2 else .75 * math.cos(a)) * (1 - flat)
            if n % 6 == 1 or (n % 6 == 2 and flat > .5):    # DNA rolls about its own length
                cy, sy = math.cos(a), math.sin(a)
                q = p @ np.array([[1, 0, 0], [0, cy, sy], [0, -sy, cy]])
                g = w @ np.array([[1, 0, 0], [0, cy, sy], [0, -sy, cy]])
            else:
                turn = a * .42 if n % 6 == 5 else a * .8 if n % 6 == 2 else .85 * math.sin(a)
                cy, sy, cx, sx = math.cos(turn), math.sin(turn), math.cos(tilt), math.sin(tilt)
                m3 = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, sx], [0, -sx, cx]])
                q, g = p @ m3, w @ m3
            size = 1.0 if m == 0 else .80
            deep = 1 / (1 - q[:, 2] / 95 * (1 - flat))
            uu, vv = np.rint(33.5 + u0 + q[:, 0] * deep * size).astype(int), np.rint(7 + q[:, 1] * deep * size).astype(int)
            lit = .10 + .95 * np.clip(g @ self.SUN, 0, 1) ** 1.25 if n % 6 != 5 else np.where(g[:, 2] > 0, .25 + .75 * g[:, 2], .10)
            lit = lit * (1 - own) + own * np.where(q[:, 2] > -1.5, .95, .30)
            order = np.argsort(q[:, 2] + 3 * own)
            order = order[(uu[order] >= 0) & (uu[order] < LW) & (vv[order] >= 0) & (vv[order] < LH)]
            lid[vv[order], uu[order]] = lit[order] * (1.0 if m == 0 else .62)     # nearest drawn last
            if m == 0:                                      # the same thing on the keys, colored by the way each side faces
                front = g[:, 2] > -.05
                i = key_at(CX + q[front, 0] * (5.0 if flat > .5 else 11.0), CY + q[front, 1] * 6.6)
                many = np.bincount(i, minlength=N)
                for ch in range(3):
                    out[:, ch] = np.bincount(i, (.5 + .5 * g[front, (0, 1, 2)[ch]]) ** 1.5 * (.35 + .9 * lit[front]), N) / (many + 1.2)
        beam = (t * 46) % 150 + 50
        out = np.clip(out * 1.25, 0, 1) + paint(IS_KEY * (.035 + .16 * gauss(Y - beam, 9)), self.accent)
        self.info = self.NAMES[n % 6]
        return edge(out, .20 + .12 * math.sin(t * 2) + .7 * melt * (1 - melt) * 4 * .5, self.accent), lid


EPIC, MUSIC = (Liftoff, Wopr, Gate, Dragon, Volcano, Bullet, Hologram, Santa), (Outrun, Shatter)
