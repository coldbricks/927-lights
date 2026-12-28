"""Third batch, part three: the real world, live, and games you can play on it."""
import math
import time
import numpy as np
from lights.feeds import AIRPORTS
from lights.geometry import N, X, Y, U, V, LU, LV, LW, LH, LID_MASK, IS_KEY, IS_BAR, lid_cell, lid_edges
from lights.pixels import KEY_LAND, KEY_LAT, KEY_LON, LID_LAND, LID_LAT, LID_LON, art, captions, disc, ease, hue, key_spot, lid_spot, lines, sign, span, stamp
from lights.brush import AMBER, CX, CY, CYAN, fbm, gauss, GOLD, GREEN, ICE, lightning, noise, paint, PINK, ramp, RED, rgb, TAU, VIOLET, WARM, WHITE
from lights.shows.base import Scene
from lights.shows.more import BACK, BLANK, CELLS, EDGE, KX, KY, LAMP, ROWS, STEER, STEP, edge, wrap
from lights.shows.mind import away


def sun_at(clock):
    """Where on Earth the sun stands straight overhead right now: longitude and latitude, good to a hundredth of a degree."""
    n = clock / 86400 - 10957.5                             # days since noon, January 1 2000
    g = math.radians(357.528 + .9856003 * n)
    lam = math.radians(280.460 + .9856474 * n + 1.915 * math.sin(g) + .020 * math.sin(2 * g))
    tilt = math.radians(23.439 - 4e-7 * n)
    ra, dec = math.atan2(math.cos(tilt) * math.sin(lam), math.cos(lam)), math.asin(math.sin(tilt) * math.sin(lam))
    return (math.degrees(ra) - 280.46062 - 360.98564737 * n + 180) % 360 - 180, math.degrees(dec)


def sun_height(lon, lat, clock):
    """How high the sun stands at a place, degrees above the horizon."""
    slon, slat = sun_at(clock)
    lat, slat = np.radians(lat), math.radians(slat)
    return np.degrees(np.arcsin(np.clip(np.sin(lat) * math.sin(slat) + np.cos(lat) * math.cos(slat) * np.cos(np.radians(lon - slon)), -1, 1)))


def orbit(station, clock, back=0.0):
    """The space station's track: where it is at `clock`, or was `back` seconds earlier, from one sighting."""
    lat, lon, north, seen = station
    tilt = math.radians(51.64)
    u = math.asin(max(-1.0, min(1.0, math.sin(math.radians(lat)) / math.sin(tilt))))
    u = u if north else math.pi - u
    spot = lambda a: (np.arcsin(np.sin(tilt) * np.sin(a)), np.arctan2(math.cos(tilt) * np.sin(a), np.cos(a)))
    ahead = np.asarray(clock - seen - np.asarray(back, float))
    la, lo = spot(u + ahead * TAU / 5574)
    turned = np.degrees(lo - spot(u)[1]) - ahead * 360.98564737 / 86400     # the Earth turns underneath
    return (lon + turned + 180) % 360 - 180, np.degrees(la)


class Earth(Scene):
    """Live: day and night where they really are, the last 24 hours of real earthquakes, and the space station overhead."""
    name, tag, accent, needs = "PLANET EARTH", "real day and night, real quakes, the space station", rgb("#3A9BFF"), ("planet",)
    LOOP = 30.0
    GLOW = np.random.default_rng(8).random(N)
    TOWNS = np.random.default_rng(9).random((LH, LW)) > .55
    last, list, done, marks = 1e9, None, set(), np.zeros((N, 3))

    def step(self, c):
        f, k, t = c.feeds.planet, c.t % self.LOOP, c.t
        up, lid_up = sun_height(KEY_LON, KEY_LAT, c.clock), sun_height(LID_LON, LID_LAT, c.clock)
        day, land = np.clip(up / 14 + .5, 0, 1), np.clip(KEY_LAND * 1.6 - .1, 0, 1)
        dusk = gauss(up + 1, 7)
        ground = ramp(np.abs(KEY_LAT), [(0, (.04, .60, .08)), (18, (.40, .52, .08)), (32, (.62, .50, .12)), (46, (.08, .52, .10)), (62, (.30, .46, .30)), (75, (.85, .92, 1))])
        sea = np.array([.01, .20, .62]) * (.75 + .35 * noise(X / 26 + t * .5, Y / 20, t * .4))[:, None]
        lights = .55 + .45 * noise(X / 3, Y / 3, t * .9)
        dark = (paint(land * lights * (.30 + .5 * self.GLOW), rgb("#FF9A20")) + paint(1 - land, rgb("#02061C") * 1.4))
        out = (ground * land[:, None] + sea * (1 - land)[:, None]) * day[:, None] + dark * (1 - day)[:, None] + paint(dusk * .34, rgb("#FF5A18"))
        out *= IS_KEY[:, None]
        lid = np.where(lid_up > 0, LID_LAND * .62 + .05, LID_LAND * .09 + .75 * self.TOWNS * (LID_LAND > .5) * (np.abs(LID_LAT - 25) < 34) * (.5 + .5 * noise(U * 2, V * 2, t)))
        lid = lid + .10 * gauss(lid_up, 5)

        hour = span(k, 1, 25) * 24                          # the last day, an hour per second
        big, shown = None, sum(0 <= c.clock - q["at"] < 86400 for q in f.quakes)
        if k < self.last or f.quakes is not self.list:
            self.list, self.done, self.marks = f.quakes, set(), np.zeros((N, 3))
        self.last, fade = k, 1 - ease(span(k, 27, 28.5))
        for n, q in enumerate(f.quakes):
            when = 24 - (c.clock - q["at"]) / 3600
            a = hour - when                                 # hours, and so seconds, since it hit
            if n in self.done or when < 0 or a < 0:
                continue
            power = min(max((q["mag"] - 2) / 5, .08), 1)
            color = RED if q["deep"] < 70 else AMBER if q["deep"] < 300 else PINK
            x, y = key_spot(q["lon"], q["lat"])
            d = np.hypot(X - x, Y - y)
            spot = paint(IS_KEY * gauss(d, 6 + 6 * power) * (.18 + .7 * power), color)
            if a >= 3:
                self.done.add(n)
                self.marks = np.maximum(self.marks, spot)
                continue
            u, v = lid_spot(q["lon"], q["lat"])
            out += spot * fade + paint(IS_KEY * gauss(d - a * (30 + 90 * power), 9 + 8 * power) * math.exp(-a / (.25 + .7 * power)) * (.35 + .9 * power), color)
            lid += gauss(np.hypot(U - u, V - v) - a * (5 + 16 * power), 1.0) * math.exp(-a / (.2 + .5 * power)) * (.4 + .8 * power)
            if big is None or q["mag"] > big["mag"]:
                big = q
        out += self.marks * fade
        if f.station and abs(c.clock - f.station[3]) < 5400:
            back = np.arange(0, 1500, 75.0)
            lo, la = orbit(f.station, c.clock, back)
            tail = np.exp(-back / 600)
            (xs, ys), (us, vs) = key_spot(lo, la), lid_spot(lo, la)
            out += paint(IS_KEY * (gauss(np.hypot(X[:, None] - xs[1:], Y[:, None] - ys[1:]), 8) * tail[1:]).max(1) * .45, CYAN)
            blink = .55 + .45 * math.sin(t * 5)
            out += paint(IS_KEY * gauss(np.hypot(X - xs[0], Y - ys[0]), 11) * 1.2 * blink, WHITE)
            i, j = np.rint(us).astype(int) % LW, np.rint(vs).astype(int)
            ok = (j >= 0) & (j < LH)
            lid[j[ok], i[ok]] = np.maximum(lid[j[ok], i[ok]], .55 * tail[ok])
            lid = lid + gauss(np.hypot(U - us[0], V - vs[0]), 1.2) * blink
        fresh = f.age < 600
        self.info = (f"M{big['mag']:.1f} {big['place']}" if big else f"{shown} earthquakes in the last 24 hours" if fresh else "waiting for live data")
        return edge(out, .15 + (.6 * min(max((big["mag"] - 3) / 3, 0), 1) if big else 0), RED if big else self.accent), np.clip(lid, 0, 1)


class Sky(Scene):
    """The real sky over your airport: sun, clouds, wind, rain, snow, fog, lightning. The light bar is the flight category."""
    name, tag, accent, needs, can_level = "LIVE SKY", "the real weather at your airport, right now", rgb("#58B8FF"), ("weather",), True
    CATS = dict(VFR=GREEN, MVFR=rgb("#2060FF"), IFR=RED, LIFR=PINK)
    COVER = dict(FEW=.18, SCT=.42, BKN=.74, OVC=1.0, OVX=1.0, VV=1.0)
    TOP = [(-20, (0, 0, .05)), (-8, (.02, .02, .20)), (0, (.08, .14, .50)), (10, (.03, .30, .85)), (40, (.02, .38, 1))]
    LOW = [(-20, (0, .01, .09)), (-9, (.10, .03, .24)), (-3, (.80, .20, .12)), (2, (1, .50, .14)), (12, (.45, .70, .95)), (40, (.35, .72, 1))]

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.rain = np.stack([r.uniform(0, LW, 70), r.uniform(0, LH, 70), r.uniform(.7, 1.3, 70)])
        self.keys_ = np.stack([r.uniform(20, 380, 40), r.uniform(50, 180, 40), r.uniform(.7, 1.3, 40)])
        self.tall = np.stack([r.uniform(0, LW, 210), r.uniform(-17, 31, 210), r.uniform(.7, 1.3, 210)])      # the same rain for the level view: three times the sky
        self.blow, self.bolt, self.wait, self.shape, self.kshape = 0.0, -9.0, 1.0, BLANK, np.zeros(N)

    def pages(self, w, code):
        """The report, the way a controller would read it."""
        yield f"K{code}", time.strftime("%H%MZ", time.gmtime(w["at"]))
        way = "VRB" if w["wdir"] < 0 else f"{w['wdir']:03.0f}"
        yield ("CALM" if w["wind"] < 1 else f"{way} AT {w['wind']:.0f}"), "WIND"
        if w["gust"]:
            yield f"{w['gust']:.0f} KT", "GUSTS"
        yield f"{w['see']:g} SM", "VISIBLE"
        low = next(((n, b) for n, b in w["sky"] if n in ("BKN", "OVC", "OVX", "VV")), None)
        yield (f"{low[1]:,.0f} FT" if low else "NO"), "CEILING"
        if w["temp"] is not None:
            yield f"{w['temp']:.0f}C {w['temp'] * 1.8 + 32:.0f}F", "TEMP"
        if w["qnh"]:
            yield f"{w['qnh'] / 33.8639:.2f}", "ALTIM"
        yield "FIELD IS", w["cat"]

    def step(self, c):
        f, t, dt, r = c.feeds.weather, c.t, c.dt, self.rng
        lat, lon = AIRPORTS[f.airport]
        up = float(sun_height(lon, lat, c.clock))
        ready = f.now and f.loaded == f.airport and f.age < 5400
        w = f.now if ready else dict(sky=[], wx="", wind=4.0, wdir=270.0, gust=0, see=10.0, cat="VFR")
        wx = w["wx"]
        cover = max([self.COVER.get(n, 0) for n, _ in w["sky"]] + [.9 if "OVC" in str(w["sky"]) else 0])
        wet = 0 if not any(k in wx for k in ("RA", "DZ", "SH", "UP")) else .35 if "-" in wx or "DZ" in wx else 1.0 if "+" in wx else .65
        snow = 0 if "SN" not in wx and "SG" not in wx and "PL" not in wx else .4 if "-" in wx else 1.0 if "+" in wx else .7
        fog, storm = max(1 - span(w["see"], .3, 5), .5 * ("BR" in wx or "HZ" in wx)), "TS" in wx
        # Drawn as you face north: wind from the west blows left to right.
        push = -math.sin(math.radians(w["wdir"] if w["wdir"] >= 0 else 270)) * w["wind"]
        gust = 1 + .8 * max(w["gust"] - w["wind"], 0) / (w["wind"] + 4) * float(noise(t * .5, 3, 0))
        self.blow += (push if abs(push) > 2 else 2.0) * gust * dt

        h = 1 - KY                                          # 0 at the space bar, 1 at the top row
        clear = ramp(np.full(N, up), self.TOP) * h[:, None] + ramp(np.full(N, up), self.LOW) * (1 - h)[:, None]
        out = clear * (1 - .55 * cover)
        out += paint((1 - cover) * (up < -6) * (noise(X, Y, 3.3) > .74) * h * (.4 + .6 * noise(X, Y, t * 2)), WHITE)
        slon, _ = sun_at(c.clock)
        hour = ((lon - slon + 180) % 360 - 180) / 15        # hours from local noon, east is morning
        sx, sy = CX - 26 * hour * -1, 172 - 100 * max(up, -10) / 60
        seen = 1 - .75 * cover
        if up > -4:
            d = np.hypot(X - sx, Y - sy)
            out += paint((gauss(d, 17) * 1.2 + gauss(d, 55) * .35) * seen, ramp(up, [(-4, (1, .20, .04)), (6, (1, .55, .12)), (20, (1, .90, .55))]))
        else:
            night = ((hour + 12 + 6) % 24 - 6) / 6          # the moon keeps the sun's night shift
            d = np.hypot(X - (CX + 120 * (night - .5)), Y - 88)
            out += paint((gauss(d, 13) * .9 + gauss(d, 40) * .18) * seen, rgb("#D8E4FF"))
        lit = min(max(up / 12 + .6, .16), 1)
        puff = fbm(X / 62 - self.blow * .035, Y / 44, t * .05)
        cloud = np.clip((puff - .74 + .52 * cover) * 5, 0, 1) * (cover > 0) * (.45 + .55 * h)
        shade = ramp(puff, [(.3, (.30, .34, .42)), (.7, (.78, .84, .94))]) * lit * (1 - .45 * max(wet, storm * 1.0))
        out = out * (1 - cloud * .88)[:, None] + shade * (cloud * .88)[:, None]
        fall = max(wet, snow)
        x, y, s = self.keys_
        y += s * (150 * (wet > 0) + 42 * (snow > 0)) * dt
        x += (push * 3.5 + (12 * np.sin(t + s * 40) if snow else 0)) * dt
        gone = y > 184
        x[gone], y[gone] = r.uniform(20, 380, gone.sum()), r.uniform(40, 55, gone.sum())
        if fall:
            use = slice(0, int(12 + 28 * fall))
            dx, dy = X[:, None] - x[use] % 380, Y[:, None] - y[use]
            drop = (gauss(dx, 9) * np.where(dy < 0, gauss(dy, 26 if wet else 10), gauss(dy, 7))).max(1)
            out += paint(drop * (.75 if snow else .6), WHITE if snow else rgb("#58B0FF"))
        out = out * (1 - .62 * fog) + paint(fog * .42 * lit * (.6 + .8 * noise(X / 70 + t * .22, Y / 50, t * .12)), rgb("#B8C4D4"))
        self.wait -= c.real
        if storm and self.wait <= 0:
            self.bolt, self.wait, x0 = t, r.uniform(2.5, 9), r.uniform(70, 330)
            self.kshape = lightning(r, X, Y, (x0, 60), (x0 + r.uniform(-60, 60), 176), 9, 3, 50)[0]
            u0, u1 = x0 / 6, x0 / 6 + r.uniform(-8, 8)
            self.shape = lightning(r, LU, LV, (u0, float(lid_edges(u0)[0])), (u1, float(lid_edges(u1)[1])), .8, 4, 7)[0] if c.level else lightning(r, U, V, (u0, 0), (u1, 14), .8, 4, 7)[0]
        a = t - self.bolt
        zap = math.exp(-a / .12) if a >= 0 else 0.0
        out = out * IS_KEY[:, None] + paint(IS_KEY * (self.kshape + .22) * zap, rgb("#D8D0FF"))

        # The lid: the same air, with the report on top.
        gu, gv = (LU, LV) if c.level else (U, V)
        band = fbm(gu / 11 - self.blow * .16, gv / 5, t * .06)
        lid = np.clip((band - .72 + .45 * cover) * 3.2, 0, 1) * (cover > 0) * .42 * np.clip(1.2 - (gv + 12) / 34 if c.level else 1.2 - V / 12, .15, 1)
        if c.level:
            u, v, s = self.tall
            v[:] = (v + s * (30 * (wet > 0) + 5 * (snow > 0)) * dt + 17) % 48 - 17
            u[:] = (u + (push * .55 + (1.8 * np.sin(t * .9 + s * 40) if snow else 0)) * dt) % LW
            use = slice(0, int(3 * (20 + 50 * fall)) if fall else 0)
            for tail in range(3 if wet else 1):
                i, j = lid_cell(u[use] - push * .018 * tail, v[use] - tail)
                ok = (j >= 0) & (j < LH) & (i >= 0) & (i < LW)
                lid[j[ok], i[ok]] = np.maximum(lid[j[ok], i[ok]], (.75 - .24 * tail) if wet else .8)
        u, v, s = self.rain
        v += s * (30 * (wet > 0) + 5 * (snow > 0)) * dt
        u += (push * .55 + (1.8 * np.sin(t * .9 + s * 40) if snow else 0)) * dt
        gone = v > LH
        v[gone] = -r.uniform(0, 4, gone.sum())
        if fall and not c.level:
            use = slice(0, int(20 + 50 * fall))
            for tail in range(3 if wet else 1):
                i, j = np.rint(u[use] - push * .018 * tail).astype(int) % LW, np.rint(v[use]).astype(int) - tail
                ok = (j >= 0) & (j < LH)
                lid[j[ok], i[ok]] = np.maximum(lid[j[ok], i[ok]], (.75 - .24 * tail) if wet else .8)
        lid = lid * (1 - .3 * fog) + .20 * fog * noise(U / 14 + t * .25, V / 5, t * .15) + self.shape * zap
        if ready:
            pages = list(self.pages(w, f.airport))
            q, n = t % 3.0, int(t / 3.0) % len(pages)
            text = lines(*pages[n], need=True) * min(1, q / .25) * min(1, (3 - q) / .25)
            clear_ = np.maximum(np.maximum(np.roll(text, 1, 1), np.roll(text, -1, 1)), np.maximum(np.vstack([text[1:], BLANK[:1]]), np.vstack([BLANK[:1], text[:-1]])))
            lid = np.maximum(lid * (1 - .9 * np.clip(clear_, 0, 1)), text)
            self.info = f"K{f.airport} {w['cat']}: " + ", ".join(f"{b.lower()} {a.lower() if a.isalpha() else a}" for a, b in pages[1:4])
        else:
            lid, self.info = np.maximum(lid, lines(f"K{f.airport}", "NO REPORT" if f.error else "STAND BY", need=True)), f"waiting for the report from K{f.airport}"
        bar = self.CATS.get(w["cat"], GREEN) if ready else ICE
        return edge(out, (.55 if ready else .15 + .1 * math.sin(t * 2)) + zap, bar), lid


class Block(Scene):
    """The whole world's miners are looking for the next Bitcoin block. The board heats up while they do, and goes off when one hits."""
    name, tag, accent, needs = "NEW BLOCK", "blows up when a real Bitcoin block is found", GOLD, ("chain",)
    HEAT = [(0, (.0, .02, .16)), (.3, (.16, .02, .42)), (.55, (.75, .05, .22)), (.8, (1, .42, .02)), (1, (1, .85, .45))]
    BRICK = .55 + .45 * ((np.rint(Y / 18.6) * .5 + X / 38) % 1 > .16)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.seen, self.hit, self.replay, self.again = None, -99.0, True, None

    def step(self, c):
        f, t = c.feeds.chain, c.t
        if not f.blocks:
            glow = .12 + .08 * math.sin(t * 2)
            self.info = "waiting for the Bitcoin network"
            return edge(paint(IS_KEY * glow, AMBER), glow, AMBER), lines("BITCOIN", "NO FEED" if f.error else "STAND BY")
        if self.seen is None:
            self.seen, self.again = f.found, t + 4
        if f.found != self.seen:                            # the real thing
            self.seen, self.hit, self.replay, self.again = f.found, t, False, t + 150
        elif t > self.again:                                # the last one again, so you need not wait ten minutes to see it
            self.hit, self.replay, self.again = t, True, t + 90
        b, a = f.blocks[0], t - self.hit
        waited = max(c.clock - b["at"], 0) / 60
        press = 1 - math.exp(-waited / 10)                  # how likely it was to be found by now
        tries = np.random.default_rng(int(t * 14)).random(N)            # hashing: every guess is a fresh one
        flick = np.clip((tries - .80 + .10 * press) * 6, 0, 1)
        deep = .10 + .62 * press * (.7 + .5 * noise(X / 46, Y / 34 - t * (.2 + .7 * press), t * .5))
        out = ramp(deep, self.HEAT) * .75 + paint(flick * (.16 + .5 * press), ramp(min(press + .25, 1), self.HEAT))
        bar, color = .12 + .5 * press * (.6 + .4 * math.sin(t * (1.5 + 3 * press))), ramp(max(press, .5), self.HEAT)
        d = np.hypot(X - CX, (Y - CY) * 1.3)
        if a < 14:                                          # found
            front, gold = a * 520 - d, math.exp(-max(a - 3, 0) / 3.2)
            brick = ramp(np.clip(.62 + .4 * noise(X / 30 + a, Y / 26, a * 1.2) * self.BRICK, 0, 1), [(0, (.3, .10, 0)), (.6, (1, .48, .02)), (.85, (1, .78, .22)), (1, (1, .95, .7))]) * self.BRICK[:, None]
            k = np.clip(front / 40, 0, 1) * gold
            out = out * (1 - k)[:, None] + brick * k[:, None] + paint(gauss(front, 34) * (a < 1.2), WHITE)
            for wait in (.35, .7):
                out += paint(gauss((a - wait) * 430 - d, 22) * math.exp(-a / .6) * (a > wait), WARM)
            bar, color = max(bar, math.exp(-a / 2.2)), GOLD
        out *= IS_KEY[:, None]

        lid = BLANK.copy()
        slide = ease(span(a, .15, 1.0)) if a < 14 else 1.0      # the chain on the lid: a new block slams in from the right
        for n in range(6):
            q = f.blocks[n] if n < len(f.blocks) else None
            u = 38 - 19 * (n - (1 - slide)) + (60 * (1 - slide) if n == 0 else 0)
            if q is None or u < -18:
                continue
            lid = np.maximum(lid * ~((np.abs(U - u - 6.5) < 7.5) & (np.abs(V - 7) < 5)), self.cube(u, q, 1.0 if n == 0 else .42))
            lid = np.maximum(lid, .5 * (np.abs(V - 7) < .6) * (U > u - 4) * (U < u))
        if a < 14:
            jolt = math.exp(-max(a - .9, 0) / .18) * (a > .9)
            if a > 1.6:
                n = int((a - 1.6) / 3.1)
                pages = (("NEW BLOCK" if not self.replay else "LAST BLOCK", f"{b['height']}"), (b["pool"].upper() if len(b["pool"]) < 10 else b["pool"].upper().split()[0][:10], "GOT IT"),
                         (f"{b['tx']:,} TX", f"{b['btc']:.2f} BTC"), ("NEXT ONE", "10 MIN?"))
                n = min(n, 3) if captions() else min(n // 2 * 2, 2)                      # without captions: only the height, then what is in it
                lid = lid * (1 - min((a - 1.6) * 4, 1)) + lines(*pages[n], need=n % 2 == 0) * min(1, ((a - 1.6) % 3.1) * 5) * (1 - span(a, 13.4, 14))
            lid = lid + jolt * .55
        else:
            q = t % 12
            if q < 4.5:
                lid = lines(f"{b['height']}", f"{waited:.0f} MIN" if waited < 1000 else "STALE", need=True) * min(1, q * 4) * min(1, (4.5 - q) * 4)
        lid += .22 * (np.random.default_rng(int(t * 20)).random((LH, LW)) > .992 - .02 * press) * (a > 2)
        self.info = (f"block {b['height']:,} by {b['pool']}, " + (f"found {waited:.0f} min ago" if waited >= 1 else "just now") + (" (replay)" if self.replay and a < 14 else ""))
        return edge(out, bar, color), lid

    @staticmethod
    def cube(u, q, gain):
        """One block, drawn in relief with its own fingerprint taken from its real hash."""
        du, dv = U - u, V - 7
        box = (du >= 0) & (du <= 13) & (np.abs(dv) <= 5)
        rim = box & ((du <= .5) | (du >= 12.5) | (np.abs(dv) >= 4.5))
        print_ = np.array([int(ch, 16) for ch in (q["id"][-32:] or "5a" * 16).rjust(32, "7")])
        cell = print_[(np.clip(du - 2, 0, 9) // 2.5).astype(int) + 4 * np.clip((dv + 4) // 2, 0, 4).astype(int)] / 15
        return (box * .16 + box * ~rim * (du > 1.5) * (du < 11.5) * (np.abs(dv) < 4) * cell ** 2 * .7 + rim * .95) * gain


class Aurora(Scene):
    """Curtains of light, driven by the real solar wind and the real Kp index. A quiet night glows, a storm goes red."""
    name, tag, accent, needs, can_level = "AURORA", "northern lights, driven by the real solar wind", rgb("#30FF9A"), ("space",), True
    PINES = np.array([14.4 - 3.6 * max(0, 1 - abs((u * 1.0 + 3 * math.sin(u * 1.7)) % 7 - 3.5) / 2.6) * (.6 + .4 * math.sin(u * 2.3)) for u in range(LW)])
    #        x and height for the curtains, and what is hidden by the trees: along the banner, and level with the forest on its flat lower end
    VIEW = (U / LW, 1.05 - V / 13, V > PINES), (LU / LW, (20.5 - LV) / 21, LV > np.interp(LU, np.arange(LW), 22 - (14.4 - PINES) * 1.7))

    odd, sheet = False, BLANK

    def curtain(self, x, h, t, seed, speed, sharp, crisp=2.0):
        """One sheet: a wandering hem, and rays standing on it. h is height, 0 at the hem line."""
        hem = .16 * np.sin(x * 2.1 + t * .23 * speed + seed) + .24 * (noise(x * 1.7 + seed, t * .16 * speed, seed) - .5)
        rays = noise(x * 13 + 2.4 * np.sin(x * 2.1 + t * .23 * speed + seed) + seed * 5, t * .55 * speed, t * .3) ** crisp
        tall = .28 + .55 * noise(x * 2.7 - seed, t * .22 * speed, 4)
        d = h - .20 - hem
        return np.where(d > 0, np.exp(-d / tall), np.exp(d / sharp)) * (.60 / crisp + 1.35 * rays) * (.30 + .95 * noise(x * 1.1 + t * .12 * speed, seed, t * .1)), d / tall

    def step(self, c):
        f, t = c.feeds.space, c.t
        live = f.age < 7200
        kp, wind = (f.kp, f.wind) if live else (4.0, 450.0)
        force = min(max(kp, 0) / 8, 1)
        speed = min(max(wind, 250) / 400, 2.4)
        size = .50 + .75 * force
        out = paint(IS_KEY * (.35 + .65 * KY), rgb("#040A2C")) + paint(IS_KEY * (1 - KY) * (noise(X, Y, 7.7) > .80) * (.25 + .5 * noise(X, Y, t * 1.7)), WHITE)
        x, h = X / 400, 1.08 - KY
        for seed, gain in ((1.0, 1.0), (4.2, .7), (8.1, .45 + .4 * force)):
            a, high = self.curtain(x, h, t, seed, speed, .05)
            color = ramp(np.clip(high, 0, 1.6), [(0, (.55, 1, .45)), (.18, (.04, 1, .36)), (.7, (.02, .75, .55)), (1.1, (.42, .10, .95)), (1.6, (.95, .04, .28))])
            if force < .5:
                color = color * (1 - .5 * (high > .9))[:, None]
            out += color * (IS_KEY * a * gain * size)[:, None]
        out = edge(out, .22 + .30 * size * float(noise(t * .7 * speed, 2, 0)), GREEN * (1 - force * .7) + VIOLET * force)

        self.odd = not self.odd
        if self.odd:                                        # the lid runs at 60, so every second frame will do
            x, h, trees = self.VIEW[c.level]
            lid = .5 * (noise(U * 1.9, V * 1.9, 2.2) > .93) * (.5 + .5 * noise(U, V, t * 2))
            for seed, gain in ((2.0, 1.0), (6.5, .6 + .3 * force)):
                lid = lid + self.curtain(x * 1.25, h, t, seed, speed, .06, 4.0)[0] * gain * size * 1.5
            self.sheet = np.where(trees, 0.0, lid)
        lid = self.sheet
        q = t % 26
        if live and q > 20:
            text = lines(f"KP {kp:.1f}", f"{wind:.0f} KM/S") * min(1, (q - 20) * 3) * min(1, (26 - q) * 3)
            lid = lid * (1 - .85 * min(1, (q - 20) * 3) * min(1, (26 - q) * 3)) + text
        word = "storm" if kp >= 5 else "active" if kp >= 4 else "unsettled" if kp >= 3 else "quiet"
        self.info = f"Kp {kp:.1f} ({word}), solar wind {wind:.0f} km/s" if live else "waiting for NOAA"
        return out, lid


# ---- games --------------------------------------------------------------------------------------
class Doom(Scene):
    """Yes, it runs on the lid. The keys are the map. Leave it alone and it plays itself."""
    name, tag, accent, keys, game, solo = "LID DOOM", "WASD + space. The lid is the screen, the keys are the map", RED, True, True, True
    MAP = np.array([[ch == "#" for ch in row] for row in (
        "##############################",
        "#......#.........#...........#",
        "#......#.........#...........#",
        "#..........##....#....####...#",
        "#......#...##.........#......#",
        "####.###.........#....#......#",
        "#......#####..####....#..#####",
        "#......#.................#...#",
        "#..##..#..#....#..####.......#",
        "#..##.....#....#..#......#...#",
        "#......#..#....#..#..##..##.##",
        "####.###..........#..##......#",
        "#......####..######..........#",
        "#......#...............##....#",
        "#..........#....#......##....#",
        "#......#.....................#",
        "##############################")])
    IMP = art("+.......+", "++.+++.++", ".+++++++.", ".+##+##+.", ".+++++++.", "..#+#+#..", "#+++++++#", "#.+++++.#", "..++.++..")
    GUN = art("....##....", "....##....", "...+##+...", "..++##++..", ".+++##+++.")
    FOV, FAR = math.radians(74), np.arange(.06, 17, .045)
    MOVE = {LAMP[0x1A]: "f", LAMP[0x52]: "f", LAMP[0x16]: "b", LAMP[0x51]: "b", LAMP[0x04]: "sl", LAMP[0x07]: "sr", LAMP[0x50]: "tl", LAMP[0x4F]: "tr"}
    FIRE = LAMP[0x2C]
    best = 0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.idle, self.open = 99.0, [(int(x), int(y)) for y, x in zip(*np.nonzero(~self.MAP))]
        plane = np.tan(self.FOV / 2) * (np.arange(LW) - 33.5) / 33.5
        self.off, self.flat = np.arctan(plane), 1 / np.sqrt(1 + plane ** 2)
        self.reset()

    def reset(self):
        self.x, self.y, self.a, self.hp, self.kills, self.dead = 3.5, 2.5, 0.0, 100.0, 0, None
        self.imps, self.balls, self.path = [], [], []
        self.shot, self.hurt, self.walk, self.puffs = -9.0, -9.0, 0.0, []
        for _ in range(7):
            self.spawn()

    def spawn(self, least=6.0):
        far = [p for p in self.open if math.hypot(p[0] + .5 - self.x, p[1] + .5 - self.y) > least]
        x, y = far[int(self.rng.integers(len(far)))]
        self.imps.append(dict(x=x + .5, y=y + .5, hp=2, hit=-9.0, wait=float(self.rng.uniform(1, 3)), way=float(self.rng.uniform(0, TAU))))

    def solid(self, x, y):
        return bool(self.MAP[int(y), int(x)])

    def slide(self, o, dx, dy, r=.24):
        """Move, sliding along whatever is in the way."""
        x, y = o
        if not (self.solid(x + dx + math.copysign(r, dx), y - r) or self.solid(x + dx + math.copysign(r, dx), y + r)):
            x += dx
        if not (self.solid(x - r, y + dy + math.copysign(r, dy)) or self.solid(x + r, y + dy + math.copysign(r, dy))):
            y += dy
        return x, y

    def sees(self, x, y):
        d = math.hypot(x - self.x, y - self.y)
        k = np.linspace(0, 1, max(int(d * 6), 2))
        return not self.MAP[(self.y + (y - self.y) * k).astype(int), (self.x + (x - self.x) * k).astype(int)].any()

    def route(self, goal):
        """Shortest way to a cell."""
        start, came, todo = (int(self.x), int(self.y)), {}, [(int(self.x), int(self.y))]
        came[start] = None
        for cell in todo:
            if cell == goal:
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = cell[0] + dx, cell[1] + dy
                if n not in came and not self.MAP[n[1], n[0]]:
                    came[n] = cell
                    todo.append(n)
        out, cell = [], goal
        while cell is not None and cell in came:
            out.append(cell)
            cell = came[cell]
        return out[::-1][1:]

    def pilot(self, t):
        """What a decent player would press."""
        near = sorted((math.hypot(m["x"] - self.x, m["y"] - self.y), n) for n, m in enumerate(self.imps) if self.sees(m["x"], m["y"]))
        if near and near[0][0] < 9:
            m = self.imps[near[0][1]]
            off = (math.atan2(m["y"] - self.y, m["x"] - self.x) - self.a + math.pi) % TAU - math.pi
            go = {"tr" if off > .06 else "tl" if off < -.06 else ""}
            go |= {"b"} if near[0][0] < 2 else {"f"} if near[0][0] > 4 and abs(off) < .4 else {"sl" if math.sin(t * 1.1) > 0 else "sr"}
            return go, abs(off) < .12 and near[0][0] < 4.6
        if not self.path:
            self.path = self.route(self.open[int(self.rng.integers(len(self.open)))])
        if not self.path:
            return set(), False
        gx, gy = self.path[0][0] + .5, self.path[0][1] + .5
        if math.hypot(gx - self.x, gy - self.y) < .3:
            self.path.pop(0)
        off = (math.atan2(gy - self.y, gx - self.x) - self.a + math.pi) % TAU - math.pi
        return ({"tr" if off > .08 else "tl" if off < -.08 else ""} | ({"f"} if abs(off) < .7 else set())), False

    def play(self, c):
        t, dt, r = c.t, c.dt, self.rng
        mine = {self.MOVE[i] for i in c.held if i in self.MOVE}
        fire = self.FIRE in c.held or self.FIRE in c.hits
        if mine or fire:
            if self.idle > 10:
                self.reset()
            self.idle = 0.0
        self.idle += c.real
        go, pull = self.pilot(t) if self.idle > 10 else (mine, fire)
        self.a += (("tr" in go) - ("tl" in go)) * 2.7 * dt
        ahead, aside = ("f" in go) - ("b" in go), ("sr" in go) - ("sl" in go)
        size = 2.9 * dt / max(math.hypot(ahead, aside), 1)
        if ahead or aside:
            self.walk += dt * 8
            ca, sa = math.cos(self.a), math.sin(self.a)
            self.x, self.y = self.slide((self.x, self.y), (ahead * ca - aside * sa) * size, (ahead * sa + aside * ca) * size)
        if pull and t - self.shot > .55:
            self.shot = t
            hit = None
            for m in self.imps:
                d = math.hypot(m["x"] - self.x, m["y"] - self.y)
                off = abs((math.atan2(m["y"] - self.y, m["x"] - self.x) - self.a + math.pi) % TAU - math.pi)
                if off < .08 + .45 / max(d, .4) and self.sees(m["x"], m["y"]) and (hit is None or d < hit[0]):
                    hit = d, m
            if hit:
                hit[1]["hp"], hit[1]["hit"] = hit[1]["hp"] - (2 if hit[0] < 3 else 1), t
                if hit[1]["hp"] <= 0:
                    self.imps = [m for m in self.imps if m is not hit[1]]
                    self.puffs.append((hit[1]["x"], hit[1]["y"], t))
                    self.kills += 1
                    if self.idle < 10:
                        Doom.best = max(Doom.best, self.kills)
                    self.spawn(8.0)
        for m in self.imps:
            d = math.hypot(m["x"] - self.x, m["y"] - self.y)
            m["wait"] -= dt
            if d < 10 and self.sees(m["x"], m["y"]):
                m["way"] = math.atan2(self.y - m["y"], self.x - m["x"])
                if m["wait"] <= 0 and d > 1.4:
                    m["wait"] = float(r.uniform(2.2, 4.2))
                    self.balls.append([m["x"], m["y"], math.cos(m["way"]) * 4.2, math.sin(m["way"]) * 4.2])
                if d < 1.2:
                    self.hp, self.hurt = self.hp - 16 * dt, t
            elif m["wait"] <= 0:
                m["way"], m["wait"] = float(r.uniform(0, TAU)), float(r.uniform(1, 3))
            if d > 1.0:
                m["x"], m["y"] = self.slide((m["x"], m["y"]), math.cos(m["way"]) * .95 * dt, math.sin(m["way"]) * .95 * dt)
        for b in list(self.balls):
            b[0], b[1] = b[0] + b[2] * dt, b[1] + b[3] * dt
            near = math.hypot(b[0] - self.x, b[1] - self.y) < .35
            if near:
                self.hp, self.hurt = self.hp - 9, t
            if near or self.solid(b[0], b[1]):
                self.balls.remove(b)
        self.hp = min(100.0, self.hp + 1.1 * dt)
        if self.hp <= 0:
            self.dead = t

    def view(self, t):
        """The lid: 68 rays, then everything that stands in front of the walls."""
        ang = self.a + self.off
        rx, ry = self.x + self.FAR[:, None] * np.cos(ang), self.y + self.FAR[:, None] * np.sin(ang)
        wall = self.MAP[ry.astype(int).clip(0, self.MAP.shape[0] - 1), rx.astype(int).clip(0, self.MAP.shape[1] - 1)]
        n = wall.argmax(0)
        far, col = self.FAR[n] * self.flat, np.arange(LW)
        fx, fy = rx[n, col] % 1, ry[n, col] % 1
        ex, ey = np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy)
        side, along = ex < ey, np.where(ex < ey, fy, fx)
        tone = np.where(side, .62, .34) / (1 + .16 * far ** 1.25) * (.72 + .28 * (along * 4 % 1 > .22))
        tone = np.where((along < .06) | (along > .94), tone * 1.35, tone)
        half = np.minimum(6.4 / far, 40)
        mid = 7 + .35 * math.sin(self.walk)
        d = np.abs(V - mid)
        lid = np.where(d < half + .5, tone * np.clip(half + .5 - d, 0, 1) * (.86 + .14 * ((V - mid) / half * 3 % 1 > .3)), 0)
        lid += (d >= half) * (V > mid) * .10 * ((U + V) % 2 < 1) * np.clip((V - mid) / 7, 0, 1)
        things = [(m["x"], m["y"], "imp", m) for m in self.imps] + [(b[0], b[1], "ball", None) for b in self.balls] + [(x, y, "puff", t0) for x, y, t0 in self.puffs if t - t0 < .7]
        for x, y, kind, m in sorted(things, key=lambda o: -math.hypot(o[0] - self.x, o[1] - self.y)):
            deep = (x - self.x) * math.cos(self.a) + (y - self.y) * math.sin(self.a)
            if deep < .35:
                continue
            across = -(x - self.x) * math.sin(self.a) + (y - self.y) * math.cos(self.a)
            u0, size = 33.5 + across / deep / math.tan(self.FOV / 2) * 33.5, 6.4 / deep
            clear, glow = far > deep, 1 / (1 + .16 * deep)
            if kind == "imp":
                tall = size * 1.55
                i = (V - (mid + size - tall)) / tall * 9
                j = (U - u0) / tall * 9 + 4.5 + .35 * np.sin(t * 9 + x * 7) * (i > 7)
                ok = (i >= 0) & (i < 9) & (j >= 0) & (j < 9) & clear
                pic = np.where(ok, self.IMP[i.clip(0, 8).astype(int), j.clip(0, 8).astype(int)], 0)
                lid = np.where(pic > 0, pic * glow * 1.25 + .7 * (t - m["hit"] < .12), np.where(ok & (deep < 6), lid * .45, lid))
            elif kind == "ball":
                e = np.hypot(U - u0, V - mid - .1 * size)
                lid = np.where(clear, np.maximum(lid, 1.2 * disc(e, .22 * size + .5) + .5 * gauss(e, .5 * size + .8)), lid)
            else:
                a = t - m
                e = np.hypot(U - u0, V - mid - .5 * size)
                lid = np.where(clear, np.maximum(lid, gauss(e - a * 2.6 * size, .3 * size + .4) * (1 - a / .7) * 1.1 * (noise(U, V, t * 6) > .35)), lid)
        a = t - self.shot
        kick = 2.6 * math.exp(-a / .10)
        gun = stamp(BLANK.copy(), self.GUN, 28.6 + 1.3 * math.sin(self.walk * .5), 10 + kick + .5 * abs(math.sin(self.walk * .5)))
        lid = np.where(gun > 0, gun * .9, lid)
        if a < .11:
            e, w = np.hypot(U - 33.5, V - 8.4), np.arctan2(V - 8.4, U - 33.5)
            lid = np.maximum(lid * 1.35, 1.1 * disc(e, 3.2 + 2.2 * np.cos(w * 5) ** 2, 1.4))
        return lid

    def step(self, c):
        t = c.t
        if self.dead is None:
            self.play(c)
        elif t - self.dead > 2.6:
            self.reset()
        cx, cy = self.x + (X - CX) / 19, self.y + (Y - CY) / 18.6      # the keys: straight down, you in the middle
        i, j = np.floor(cy).astype(int), np.floor(cx).astype(int)
        inside = (i >= 0) & (i < self.MAP.shape[0]) & (j >= 0) & (j < self.MAP.shape[1])
        wall = np.where(inside, self.MAP[i.clip(0, self.MAP.shape[0] - 1), j.clip(0, self.MAP.shape[1] - 1)], True)
        d, off = np.hypot(X - CX, Y - CY), np.abs((np.arctan2(Y - CY, X - CX) - self.a + math.pi) % TAU - math.pi)
        cone = np.clip((self.FOV / 2 - off) * 5 + .5, 0, 1) * np.exp(-d / 110)
        flash = math.exp(-(t - self.shot) / .09)
        out = np.where(wall[:, None], rgb("#2038D0") * .42, rgb("#180800") * .5) * (1 + .5 * inside[:, None]) + paint(~wall * cone * (.30 + .6 * flash), rgb("#FF9A30"))
        for m in self.imps:
            out += paint(gauss(np.hypot((m["x"] - cx) * 19, (m["y"] - cy) * 18.6), 11) * (.8 + .2 * math.sin(t * 8)), RED)
        for b in self.balls:
            out += paint(gauss(np.hypot((b[0] - cx) * 19, (b[1] - cy) * 18.6), 8) * .9, AMBER)
        for x, y, t0 in self.puffs:
            if t - t0 < .6:
                out += paint(gauss(np.hypot((x - cx) * 19, (y - cy) * 18.6) - (t - t0) * 120, 12) * (1 - (t - t0) / .6), WARM)
        self.puffs = [p for p in self.puffs if t - p[2] < 1]
        out += paint(gauss(d, 10), GREEN * .7 + WHITE * .5) + paint(gauss(np.hypot(X - CX - 17 * math.cos(self.a), Y - CY - 17 * math.sin(self.a)), 8) * .5, GREEN)
        full = np.clip((self.hp / 100 * 262 + 74 - X) / 12 + .5, 0, 1)         # F1 to PAUSE: health
        row = np.isclose(Y, 78) & (X > 60) & (X < 345)
        out = np.where(row[:, None], ramp(self.hp, [(0, (1, 0, .05)), (35, (1, .35, 0)), (70, (.1, 1, .2))]) * (.07 + .75 * full)[:, None], out) * IS_KEY[:, None]
        pain = math.exp(-(t - self.hurt) / .3)
        out += paint(IS_KEY * pain * .30, RED)
        lid = self.view(t)
        if self.dead is not None:
            a = t - self.dead
            out = out * max(0, 1 - a) + paint(IS_KEY * min(a, 1) * .35 * (1 - span(a, 1.9, 2.6)), RED)
            lid = lid * max(0, 1 - a * 1.4) + (lines("YOU DIED", f"{self.kills} KILLS") if a > .6 else 0)
        demo = self.idle > 10
        self.info = f"{self.kills} kills, health {max(self.hp, 0):.0f}" + ("  (demo: W A S D, arrows turn, space shoots)" if demo else f", best {Doom.best}")
        return edge(out, .10 + .6 * flash + .8 * pain, RED if pain > flash else AMBER), np.clip(lid, 0, 1)


class Chomp(Scene):
    """Every key is a dot. Eat them all. The lid is the close-up."""
    name, tag, accent, keys, game, solo = "CHOMP", "arrows / WASD: eat every key, dodge the ghosts", rgb("#FFE020"), True, True, True
    GHOSTS = (RED, PINK, CYAN)
    HOME = [LAMP[k] for k in (0x0A, 0x0B, 0x0D)]
    PILLS = [ROWS[0][0], ROWS[0][-1], ROWS[-1][0], ROWS[-1][-1]]
    NEAR = {i: [wrap(i, d) for d in "lrud"] for i in CELLS}
    BODY = art("....#####....", "..#########..", ".###########.", ".###########.", "#############", "#############", "#############", "#############", "#############", "#############",
               "#############")
    FEET = [art("##.###.###.##", "#...##.##...#"), art("####.###.####", ".##...#...##.")]
    best = 0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.idle, self.score, self.lives = 99.0, 0, 3
        self.level()

    def level(self):
        self.dots, self.won = set(CELLS), None
        self.places()

    def places(self):
        self.at = self.old = LAMP[0x51]
        self.dir, self.want, self.k = "l", "l", 0.0
        self.gh = [dict(at=h, old=h, dir="l", k=.3 * n, out=0.0) for n, h in enumerate(self.HOME)]
        self.scared, self.dead, self.clock, self.combo = 0.0, None, 0.0, 0
        self.dots.discard(self.at)

    def hops(self, start):
        """How many steps from one key to every other."""
        far, todo = {start: 0}, [start]
        for i in todo:
            for j in self.NEAR[i]:
                if j not in far:
                    far[j] = far[i] + 1
                    todo.append(j)
        return far

    def pilot(self):
        """Nearest dot, but not through a ghost."""
        danger = [self.hops(g["at"]) for g in self.gh if g["out"] <= 0] if self.scared <= .8 else []
        prey = {g["at"] for g in self.gh if g["out"] <= 0} if self.scared > 1.5 else set()
        best, pick = 1e9, self.dir
        for d in "lrud":
            i = wrap(self.at, d)
            risk = min([f[i] for f in danger] or [9])
            if risk <= 1:
                cost = 500 - risk
            else:
                far = self.hops(i)
                goal = min(far[j] - (6 if j in prey else 0) for j in (self.dots | prey or {self.at}))
                cost = goal + (40 / risk ** 2 if risk < 4 else 0) + (.4 if d == BACK[self.dir] else 0)
            if cost < best:
                best, pick = cost, d
        return pick

    def move(self, c):
        t, r = c.t, self.rng
        self.clock += c.dt
        if self.clock < 1.4:
            return                                          # READY!
        self.scared = max(0.0, self.scared - c.dt)
        self.k += c.dt / .155
        if self.k >= 1:
            self.k -= 1
            self.old = self.at
            self.dir = self.pilot() if self.idle > 12 else self.want
            self.at = wrap(self.at, self.dir)
        if self.k > .5 and self.at in self.dots:
            self.dots.discard(self.at)
            self.score += 10
            if self.at in self.PILLS:
                self.scared, self.combo, self.score = 6.5, 0, self.score + 40
                for g in self.gh:
                    g["dir"] = BACK[g["dir"]]
        chase = self.clock % 11 > 3.5
        for n, g in enumerate(self.gh):
            if g["out"] > 0:
                g["out"] -= c.dt
                continue
            g["k"] += c.dt / (.36 if self.scared else .225 + .02 * n)
            if g["k"] < 1:
                continue
            g["k"] -= 1
            g["old"] = g["at"]
            aim = self.at if n != 1 else wrap(wrap(self.at, self.dir), self.dir)
            aim = aim if chase else self.PILLS[n]
            ways = [d for d in "lrud" if d != BACK[g["dir"]]]
            away_ = lambda d: math.hypot(X[wrap(g["at"], d)] - X[aim], (Y[wrap(g["at"], d)] - Y[aim]) * 1.05)
            g["dir"] = str(r.choice(ways)) if self.scared or r.random() < .12 else min(ways, key=away_)
            g["at"] = wrap(g["at"], g["dir"])
        for g in self.gh:
            if g["out"] <= 0 and (g["at"] == self.at or g["at"] == self.old and g["old"] == self.at):
                if self.scared:
                    self.combo += 1
                    self.score += 100 * 2 ** self.combo
                    g.update(at=self.HOME[1], old=self.HOME[1], out=3.0, k=0.0)
                    self.pop = (t, X[self.at], Y[self.at], 100 * 2 ** self.combo)
                else:
                    self.dead = t
        if self.idle < 12:
            Chomp.best = max(Chomp.best, self.score)
        if not self.dots:
            self.won = t

    pop = (-9.0, 0.0, 0.0, 0)

    def step(self, c):
        t = c.t
        for i in c.hits:
            if i in STEER:
                if self.idle > 12:
                    self.score, self.lives = 0, 3
                    self.level()
                self.idle, self.want = 0.0, STEER[i]
        self.idle += c.real
        if self.won is not None:
            if t - self.won > 2.4:
                self.level()
        elif self.dead is not None:
            if t - self.dead > 1.7:
                self.lives -= 1
                if self.lives <= 0:
                    self.lives, self.score = 3, 0
                    self.level()
                else:
                    self.places()
        else:
            self.move(c)
        out = paint(IS_KEY * .20, rgb("#1828FF"))
        for i in self.dots:
            out[i] = rgb("#FFB070") * .62
        for i in self.PILLS:
            if i in self.dots:
                out[i] = WHITE * (.45 + .4 * math.sin(t * 6))
        flee = self.scared > 0
        warn = flee and self.scared < 2 and t * 2.5 % 1 < .5
        for g, col in zip(self.gh, self.GHOSTS):
            if g["out"] > 0 or self.dead is not None or self.won is not None:
                continue
            col, f = (WHITE * .8 if warn else rgb("#2038FF")) if flee else col, min(g["k"] * 1.6, 1)
            out[g["old"]] = np.maximum(out[g["old"]] * f, col * (1 - f))
            out[g["at"]] = out[g["at"]] * (1 - f) + col * f
        bite = .72 + .28 * math.sin(t * 22)
        if self.dead is None:
            f = min(self.k * 1.6, 1)
            out[self.old] = np.maximum(out[self.old], self.accent * (1 - f) * bite)
            out[self.at] = out[self.at] * (1 - f) + self.accent * f * bite
            bar, color = (.55 + .3 * math.sin(t * 5), rgb("#2038FF")) if flee else (.22, self.accent)
        else:
            a = t - self.dead
            out += paint(IS_KEY * gauss(np.hypot(X - X[self.at], Y - Y[self.at]) - a * 130, 14) * math.exp(-a / .5), self.accent)
            bar, color = math.exp(-a / .7), RED
        if self.won is not None:                            # the board flashes, slowly
            out = paint(IS_KEY * (.08 + .30 * (.5 - .5 * math.cos((t - self.won) * TAU * 1.25))), rgb("#4060FF"))
        a = t - self.pop[0]
        if a < .8:
            out += paint(IS_KEY * gauss(np.hypot(X - self.pop[1], Y - self.pop[2]) - a * 240, 15) * math.exp(-a / .3), CYAN)
        self.info = ("demo: press an arrow to play" if self.idle > 12 else f"score {self.score}, lives {self.lives}, best {Chomp.best}")
        return edge(out, bar, color), self.closeup(t, flee, warn)

    def closeup(self, t, flee, warn):
        """The chase, as close as it really is: the gap on the lid is the gap on the keys."""
        lid = BLANK.copy()
        if self.dead is not None:
            a = t - self.dead
            shut = min(a / 1.1, 1) * math.pi
            ang = np.abs(np.arctan2(V - 7, U - 33.5) + math.pi / 2)
            return lid + disc(np.hypot(U - 33.5, V - 7), 6.8) * (ang > shut) * (a < 1.15) + gauss(np.hypot(U - 33.5, V - 7) - (a - 1.1) * 40, 1.5) * (a > 1.1) * math.exp(-max(a - 1.1, 0) / .2)
        if self.won is not None and captions():
            return lines("BOARD", "CLEAR")
        if self.clock < 1.4 and captions():
            return lines("READY!") * (.6 + .4 * math.sin(self.clock * 9))
        if t % 9 > 7.2 and not flee and captions():
            return lines("SCORE", str(self.score)) if self.idle < 12 else lines("CHOMP", "DEMO")
        live = [(g, n) for n, g in enumerate(self.gh) if g["out"] <= 0]
        gap = min([self.hops(self.at)[g["at"]] for g, _ in live] or [9])
        self.gap = getattr(self, "gap", 6.0)
        self.gap += (gap - self.gap) * .03
        way = -1 if flee else 1                             # scared ghosts run, and he turns around
        pu = 46 if way > 0 else 52
        roll = (t * 26) % 8
        for n in range(-1, 9):                              # dots coming at him
            u = pu + 8 + n * 8 - roll
            if way > 0 and u > pu + 2:
                lid[6:9, max(round(u), 0):max(round(u) + 2, 0)] = .55
        mouth = .16 + .62 * abs(math.sin(t * 11))
        e, ang = np.hypot(U - pu, V - 7), np.abs(np.arctan2(V - 7, (U - pu) * way))
        lid = np.maximum(lid, disc(e, 6.9) * (ang > mouth))
        for k, (g, n) in enumerate(live[:3]):
            u = pu - way * 0 - 16 - self.gap * 1.6 - 15 * k if way > 0 else pu - 17 - self.gap * 1.2 - 15 * k
            u = round(u) - 6
            img = np.vstack([self.BODY, self.FEET[int(t * 8 + n) % 2]]) * (.62 if not flee else .30 if not warn else .8)
            look = 1 if way > 0 else -1
            if flee:
                img[4:6, 3:5] = img[4:6, 8:10] = 1.0
                img[8, 2:11] = np.where(np.arange(9) % 2, 1.0, img[8, 2:11])
                img[9, 2:11] = np.where(np.arange(9) % 2 == 0, 1.0, img[9, 2:11])
            else:
                img[3:7, 2:5] = img[3:7, 8:11] = 1.0
                img[4:6, 3 + (look > 0):5 + (look > 0)] = img[4:6, 9 + (look > 0) - 1:11 + (look > 0) - 1] = 0.0
            stamp(lid, img, u, 1)
        return lid


class Rush(Scene):
    """One endless road through all six rows, with real car-following physics. Tap a key: that driver brakes, and the jam rolls backward for miles."""
    name, tag, accent, keys, solo = "RUSH HOUR", "tap a key to brake one car and start a phantom jam", rgb("#FFB010"), True, True
    ROAD = 6 * 340.0                                        # mm of keyboard, all six rows end to end
    SCALE = 7 / 19.0                                        # meters of road per mm: one key is one car and its gap
    SAYS = (("THE L.I.E.", "IS A LIE"), ("USE YOUR", "BLINKER"), ("ROAD WORK", "TIL 2049"), ("STAY IN", "LANE"), ("MERGE", "OR ELSE"), ("LEFT LANE", "TO PASS"))

    def __init__(self, seed=None):
        super().__init__(seed)
        self.where = np.full(N, -1e6)
        for n, row in enumerate(ROWS):
            for i in row:
                self.where[i] = n * 340 + (X[i] - 27 if n % 2 == 0 else 376 - X[i])
        for i in np.flatnonzero(IS_KEY & (self.where < 0)):
            self.where[i] = X[i] - 27                       # the media keys ride along with the first row
        n = 28
        self.s = np.sort((np.arange(n) + self.rng.uniform(-.2, .2, n)) * self.ROAD / n) * self.SCALE % (self.ROAD * self.SCALE)
        self.v, self.brake, self.fade = np.full(n, 14.0), np.zeros(n), np.ones(n)
        self.blame, self.next, self.avg, self.turn, self.accel = -99.0, 9.0, 14.0, 0, np.zeros(n)

    def drive(self, dt):
        """The intelligent driver model: speed up if there is room, brake for the car ahead, no faster than people really do."""
        ring = self.ROAD * self.SCALE
        gap = np.maximum((np.roll(self.s, -1) - self.s) % ring - 4.6, .3)
        close = self.v - np.roll(self.v, -1)
        want = 2.0 + np.maximum(self.v * 1.15 + self.v * close / (2 * math.sqrt(.95 * 1.7)), 0)
        a = .95 * (1 - (self.v / 27) ** 4 - (want / gap) ** 2)
        a = np.where(self.brake > 0, -6.5, np.maximum(a, -9))
        self.accel = a
        self.brake = np.maximum(self.brake - dt, 0)
        self.v = np.maximum(self.v + a * dt, 0)
        self.s = (self.s + self.v * dt) % ring

    def step(self, c):
        t, r, ring = c.t, self.rng, self.ROAD * self.SCALE
        at = self.s / self.SCALE
        for i in c.hits:
            if self.where[i] >= 0:
                d = np.abs((at - self.where[i] + self.ROAD / 2) % self.ROAD - self.ROAD / 2)
                self.brake[int(d.argmin())] = 2.6
                self.blame = t
        self.next -= c.dt
        if self.next <= 0:                                  # somebody always looks at their phone
            self.brake[int(r.integers(len(self.s)))], self.next = 2.0, r.uniform(16, 30)
        goal = 28 + round(8 * math.sin(t / 19))             # the rush comes and goes
        order = np.argsort(self.s)
        if (order != np.arange(len(order))).any():
            self.s, self.v, self.brake, self.fade = (q[order] for q in (self.s, self.v, self.brake, self.fade))
        if len(self.s) < goal and r.random() < c.dt * 1.2:
            gap = (np.roll(self.s, -1) - self.s) % ring
            n = int(gap.argmax())
            if gap[n] > 26:
                self.s = np.insert(self.s, n + 1, self.s[n] + gap[n] / 2)
                self.v, self.brake, self.fade = np.insert(self.v, n + 1, self.v[n]), np.insert(self.brake, n + 1, 0), np.insert(self.fade, n + 1, 0)
                if self.s[n + 1] >= ring:
                    self.s[n + 1] -= ring
                    order = np.argsort(self.s)
                    self.s, self.v, self.brake, self.fade = (q[order] for q in (self.s, self.v, self.brake, self.fade))
        elif len(self.s) > goal and r.random() < c.dt * 1.2:
            n = int(self.v.argmin())
            self.s, self.v, self.brake, self.fade = (np.delete(q, n) for q in (self.s, self.v, self.brake, self.fade))
        for _ in range(2):                                  # two real seconds pass for each of ours
            self.drive(c.dt)
        self.fade = np.minimum(self.fade + c.dt * 2, 1)
        self.avg += (float(self.v.mean()) - self.avg) * (1 - math.exp(-c.dt / .8))

        at = self.s / self.SCALE
        d = (self.where[:, None] - at + self.ROAD / 2) % self.ROAD - self.ROAD / 2       # + is ahead of the car
        body = gauss(d, 9.5) * self.fade
        lamp = np.where(d > 0, gauss(d - 13, 10), 0) * .10 * self.fade
        tint = ramp(self.v, [(0, (1, 0, .04)), (3, (1, .06, 0)), (8, (1, .48, 0)), (14, (.55, 1, .05)), (22, (.05, 1, .35))])
        stop = np.clip(-self.accel / 3, 0, 1)
        out = paint(IS_KEY * .20, rgb("#2038FF")) + (body[..., None] * (tint * (.55 + .45 * stop)[:, None])).max(1) + paint(lamp.max(1), WARM)
        slow = float((self.v < 4).mean())
        for i in [i for i in c.held if IS_KEY[i]]:
            out[i] = np.maximum(out[i], RED * .9)
        flash = t * 1.1 % 1 < .5
        out = np.where(EDGE[:, None], paint(np.where((X < 200) == flash, .15 + .85 * min(slow * 4, 1), .08), AMBER), out * IS_KEY[:, None])

        mph, q = self.avg * 2.237, t % 4.2
        page = int(t / 4.2)
        if t - self.blame < 7 and t > self.blame + .4:
            text = ("YOU DID", "THIS") if (t - self.blame) % 3 < 1.6 else ("PHANTOM", "JAM")
        elif page % 3 == 0:
            text = "AVG SPEED", f"{mph:.0f} MPH"
        elif page % 3 == 1:
            text = "EXIT 49", f"{min(max(60 * 9 / max(mph, 4), 9), 99):.0f} MIN"
        else:
            text = self.SAYS[page // 3 % len(self.SAYS)]
        lid = lines(*text) * (.95 if t - self.blame < 7 else min(1, q * 5) * min(1, (4.2 - q) * 5))
        self.info = f"{len(self.s)} cars, {mph:.0f} mph average" + (f", {slow:.0%} stopped" if slow > .1 else ", moving") + ". Tap a key to brake one"
        return out, lid


LIVE, PLAY = (Earth, Sky, Block, Aurora), (Doom, Chomp, Rush)
