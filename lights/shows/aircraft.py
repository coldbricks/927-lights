"""Aircraft lights after dark. The laptop is the airplane, nose toward the screen: red wingtip at your left hand, green at your right.
From the other side of the lid you see it head on.

Where the timing comes from (all of it runs in real seconds, whatever the speed slider says):
  A320      Goodrich / Collins "LED Anti-Collision Lighting System for Airbus A320 Family", page 3 chart and data tables: wing strobes 50 ms on,
            60 off, 50 on; tail strobe one flash of 110 ms at the same moment; both red beacons together, 200 ms, half a second later; 60 a minute.
  737       737NG training notes (ATA 33): 42 a minute, the three white strobes together, the two red beacons together. One flash, xenon.
            That white and red run on separate clocks is what spotters report; no Boeing document was found for it.
  Skyhawk   Whelen installation manual and catalog: CometFlash = four pulses in 4/10 of a second, 45 bursts a minute; an old flash tube skips.
            AOPA Pilot, April 1995: the first pulse is 20 joules, the other three 8 each. Its 25 + 2 joule "old double strobe" is on the Bonanza.
  Colors    14 CFR 25.1385: red left, green right, white aft. 25.1401: 40 to 100 flashes a minute.
  Airport   Rotating beacon of a civil land airport: white and green back to back, 12 turns a minute (AIM 2-1-9: 24 to 30 flashes).
  G450      Gulfstream G450 Maintenance Manual 33-42-00 (quoted on code450.com): three strobes, both wingtips and the tail cone, on one clock, 47 a minute.
            FAA equipment list for the type: a landing light pulse system is an option. Pulselite, the usual one: left and right in turn, 45 a minute.
            No document was found for the rate of its red beacon.
  747       FAA equipment list for the 747-8: red beacons above and below the fuselage, white strobes on both wingtips and the tail.
            The rate is from an enthusiast's timing diagram of the 747-400, read frame by frame: all three white together every 1.143 s, one flash,
            both red 0.43 s later. No Boeing document was found for it, and none at all for the 747-100, which borrows it here.
  TWA       NTSB report AAR-00/03: N93119 was a 747-131, bought new in 1971. (Boeing's -121 was built for Pan Am; TWA's number was 31.) Runway 22R at
            Kennedy, airborne about 8:19 p.m., in dusk. The tower called it "TWA 800 heavy". Colors: twin red stripes to a point at the nose, 1975 to 1995.
"""
from functools import lru_cache
import math
import numpy as np
from PIL import Image, ImageDraw
from lights.geometry import IS_BAR, IS_KEY, IS_LOGO, LH, LW, N, U, V, X, Y
from lights.pixels import captions, ease, lines
from lights.brush import fbm, gauss, ICE, noise, paint, ramp, rgb, TAU, WHITE
from lights.shows.base import Scene

RED, GREEN, XENON = rgb("#FF0000"), rgb("#00FF3C"), rgb("#F4F8FF")
MID, LEFT = 203.0, X < 203                               # middle of the board, mm
MOON, STREETS = rgb("#5A78B4"), rgb("#FF9A30")
PUNCH = 1.5                                             # a strobe may shine this much more than the KEYS slider allows everything else


def lit(now, dt, every, pulses, fade=0.0):
    """How bright a flasher is during this frame. pulses are (start, length, power) in each cycle. One that falls between two frames still shows."""
    best = 0.0
    for start, long, power in pulses:
        a = (now - start) % every
        on = (min(a, long) - max(a - dt, 0.0)) / min(dt, long)
        if a > long:                                    # over, or it ended inside this very frame: the afterglow takes it from there
            on = max(on, math.exp(-(a - long) / fade) if fade else 0.0)
        best = max(best, min(on, 1.0) * power)
    return best


LED2, LED1, BEACON = ((0, .05, 1), (.11, .05, 1)), ((0, .11, 1),), ((.5, .2, 1),)
POP = ((0, .045, 1),)                                    # a real xenon flash is 2 ms; the keyboard needs 30 to 40 to turn every key white
COMET = tuple((n * .125, .025, p) for n, p in enumerate((1.0, .55, .55, .55)))       # 20 J, then 8 J: eyes and gamma make 40% look like 55
OLD2 = ((0, .025, 1), (.14, .025, .25))


# ---- the airplanes, from their own three-view drawings, in meters: right half, (out from the middle, back from the nose) ----------
_BODY = (0, 0), (1.3, .9), (2.4, 2.6), (3.1, 5.2), (3.25, 8), (3.25, 47), (2.7, 55), (1.6, 63), (.6, 68.6), (0, 70.66)      # any 747 from above
_REST = (((1.6, 58.5), (11.08, 67.3), (11.08, 70.4), (1.2, 67.5)), ((10.5, 24.4), (12.9, 24.4), (12.9, 29.8), (10.5, 29.8)),       # tailplane, engines
         ((19.6, 32.4), (22, 32.4), (22, 37.6), (19.6, 37.6)))
CRAFT = dict(
    a320=dict(long=37.57, half=17.9, tip=(17.2, 20.4), aft=((0, 37.2),), beacon=(0, 15.5), parts=(
        ((0, 0), (1, .8), (1.7, 2.2), (1.98, 4.2), (1.98, 25.5), (1.5, 31), (.6, 36.5), (0, 37.57)),
        ((1.9, 11.7), (17, 19.9), (17.9, 21.2), (17.9, 22), (17, 21.6), (6.4, 18.3), (1.9, 18.6)),
        ((.8, 31.8), (6.2, 34.9), (6.2, 36.2), (.8, 35.6)), ((4.7, 11), (6.8, 11), (6.8, 15.2), (4.7, 15.2)))),
    b737=dict(long=39.47, half=17.9, tip=(17.2, 22.3), aft=((16.8, 31.5), (-16.8, 31.5)), beacon=(0, 16.5), parts=(        # white position lights on the wingtips' rear edge; drawn one key row behind, or they would wash out the red and green
        ((0, 0), (.9, .7), (1.6, 2), (1.88, 4), (1.88, 27), (1.4, 33), (.5, 38.5), (0, 39.47)),
        ((1.8, 13.2), (17, 21.9), (17.9, 23.6), (17.9, 24.3), (17, 23.6), (5.8, 20.2), (1.8, 20.4)),
        ((.8, 33.6), (7.17, 37.2), (7.17, 38.5), (.8, 37.6)), ((3.8, 12.6), (5.9, 12.6), (5.9, 16.6), (3.8, 16.6)))),
    c172=dict(long=8.28, half=5.5, tip=(5.4, 2.6), aft=((0, 8.2),), beacon=(0, 7.5), parts=(
        ((0, 0), (.25, .05), (.5, .5), (.55, 2.3), (.5, 3.6), (.28, 5.5), (.12, 8), (0, 8.1)),
        ((0, 1.95), (2.6, 1.95), (5.4, 2.15), (5.5, 2.5), (5.5, 3.2), (5.3, 3.28), (2.6, 3.58), (0, 3.58)),
        ((0, 6.9), (1.7, 7.15), (1.7, 7.85), (0, 8.1)))),
    g450=dict(long=27.23, half=11.86, tip=(11.4, 17.2), aft=((0, 26.7),), beacon=(0, 12.5), parts=(
        ((0, 0), (.55, .5), (.95, 1.6), (1.2, 3.2), (1.2, 18.5), (1, 22), (.55, 25.2), (0, 27.23)),
        ((1.1, 10.2), (11.3, 16.4), (11.86, 17.4), (11.86, 18.9), (11.2, 18.4), (1.1, 16.6)),
        ((.2, 23.4), (4.88, 25.8), (4.88, 26.9), (.2, 26.4)), ((1.5, 17.9), (3.1, 17.9), (3.1, 22.6), (1.5, 22.6)))),
    b747=dict(long=70.66, half=32.2, tip=(30.4, 46.2), aft=((0, 69.8),), beacon=(0, 22.8), parts=(
        _BODY, ((3.1, 21.8), (30, 45), (32.2, 47.8), (32.2, 51.5), (30, 49.9), (12, 39.5), (3.1, 37.8)), *_REST)),
    b741=dict(long=70.66, half=29.82, tip=(29.2, 45.6), aft=((0, 69.8),), beacon=(0, 22.8), parts=(         # no winglets
        _BODY, ((3.1, 21.8), (29, 44.4), (29.82, 45.6), (29.82, 49.8), (12, 39.5), (3.1, 37.8)), *_REST)))


def _fill(size, scale, parts, blur):
    """Draw outlines big, then average them down over the area of each light."""
    im = Image.new("L", (int(size[0] * scale), int(size[1] * scale)), 0)
    d = ImageDraw.Draw(im)
    for kind, *p in parts:
        if kind == "poly":
            d.polygon([(x * scale, y * scale) for x, y in p[0]], fill=255)
        else:
            (x, y), rx, ry = p
            d.ellipse([(x - rx) * scale, (y - ry) * scale, (x + rx) * scale, (y + ry) * scale], fill=255)
    a = np.asarray(im, float) / 255
    return lambda x, y: a[max(int((y - blur) * scale), 0):int((y + blur) * scale) + 1, max(int((x - blur) * scale), 0):int((x + blur) * scale) + 1].mean()


def _front(kind):
    """The same airplane from straight ahead, on the lid. The long top edge of the lid carries the wingtips."""
    m, parts = 33.5, []
    def both(*pts):
        parts.extend(("poly", [(m + s * x, y) for x, y in pts]) for s in (1, -1))
    if kind == "c172":                                  # high wing, struts, three wheels
        both((0, 3.4), (28.6, 3.0), (28.6, 4.0), (0, 5.2))
        both((3, 9.6), (15, 4.6), (15.7, 4.8), (3.4, 10.4))
        both((2, 11), (6.6, 12.8), (6.6, 14.4), (5.6, 14.4), (5.4, 13.2), (1.6, 11.8))
        parts += [("oval", (m, 8.4), 3.4, 3.8), ("poly", [(m - .4, 0), (m + .4, 0), (m + .5, 4), (m - .5, 4)]), ("poly", [(m - .5, 12), (m + .5, 12), (m + .5, 14.6), (m - .5, 14.6)])]
        return parts, (28.8, 3.4), ((0, .3),)
    if kind == "g450":                                  # low wing with tall winglets, the engines beside the fuselage, the tailplane on top of the fin
        both((2, 10.9), (24.3, 8), (24.9, 8.4), (2, 12.4))  # narrower than the others: down here the slanted ends of the lid cut in sooner
        both((24, 8.3), (25.7, 3.4), (26.7, 3.4), (25.2, 8.6))
        both((0, .2), (10.3, .2), (10.3, 1.1), (0, 1.5))
        parts += [("oval", (m, 9.2), 3, 3.1), ("poly", [(m - .6, .4), (m + .6, .4), (m + .8, 6.6), (m - .8, 6.6)])] + [("oval", (m + s * 5.4, 7.4), 1.9, 1.8) for s in (1, -1)]
        return parts, (24.8, 7.2), ((0, 0), (0, 12.6))
    if kind in ("b747", "b741"):                        # a deck on top of the deck, and four engines
        both((2.6, 10), (28.4, 4.3), (29, 4.8), (20, 8.2), (11.6, 10.7), (2.6, 12.3))
        if kind == "b747":
            both((28.2, 4.7), (30.2, .8), (31.2, .8), (29.5, 5))
        both((.8, 5.4), (11.1, 4.4), (11.1, 5.1), (.8, 6.4))
        parts += [("oval", (m, 9.7), 3.4, 3.3), ("oval", (m, 7.6), 2.5, 2.7), ("poly", [(m - .5, 0), (m + .5, 0), (m + .8, 6), (m - .8, 6)])]
        parts += [("oval", (m + s * u, v), 1.7, 1.6) for u, v in ((11.2, 12.2), (19.8, 9.9)) for s in (1, -1)]
        return parts, (28.7, 4), ((0, 4.6), (0, 13.2))
    e = 10.2 if kind == "a320" else 8.8
    both((2, 9.2), (29.3, 3.4), (29.8, 3.9), (e, 9.6), (2, 11.6))                                      # wing, bent up the way it flies
    both((28.8, 3.8), (30.6, 0), (31.6, 0), (30, 4))                                                  # sharklet or winglet
    both((1, 5.6), (11, 4.6), (11, 5.3), (1, 6.9))                                                    # tailplane
    parts += [("oval", (m, 9), 3.6, 3.7), ("poly", [(m - .55, 0), (m + .55, 0), (m + .8, 6), (m - .8, 6)])]
    parts += [("oval", (m + s * e, 11.9), 2.1, 2.1 if kind == "a320" else 1.8) for s in (1, -1)]
    return parts, (29.6, 3.4), ((0, 5), (0, 12.8))


@lru_cache(None)
def layers(kind):
    """Everything that does not change: the shape of the airplane, and what each of its lights falls on."""
    c = CRAFT[kind]
    kx, ky = 167 / c["half"], 118 / c["long"]
    spot = lambda p: (MID + p[0] * kx, 56 + p[1] * ky)
    outline = [("poly", [spot((s * x, y)) for x, y in part]) for part in c["parts"] for s in (1, -1)]
    at = _fill((420, 300), 2, outline, 8)
    body = np.array([at(x, y) for x, y in zip(X, Y)]) * IS_KEY
    far = lambda p: np.hypot(X - spot(p)[0], Y - spot(p)[1])
    parts, (tu, tv), dots = _front(kind)
    lbody = _shape(*parts)
    lbody = (lbody + lbody[:, ::-1]) / 2                # both wings exactly alike
    small = kind == "c172"                              # four pulses in a row must stay local, so a Skyhawk's strobes are as small as they are
    out = dict(body=body, lbody=lbody)
    nav = np.zeros((N, 3))
    for s, name, color in ((-1, "left", RED), (1, "right", GREEN)):
        d, side = far((s * c["tip"][0], c["tip"][1])), IS_BAR & (LEFT == (s < 0))
        nav += paint(IS_KEY * np.clip(1.25 * gauss(d, 19), 0, 1) + .22 * body * gauss(d, 62) + side * .95, color)
        glow = IS_KEY * (1.5 * gauss(d, 13) + body * .22 * gauss(d, 80)) if small else IS_KEY * (1.7 * gauss(d, 34) + body * (.40 + .6 * np.exp(-d / 100)) + .10 + .12 * np.exp(-d / 120))
        out[name] = np.clip(glow + side, 0, 1)
        q = np.hypot(U - (33.5 - s * tu), V - tv)       # someone facing the lid has the airplane's left wing on their right
        run = np.abs(U - (33.5 - s * tu))
        flare = 1.4 * gauss(q, 3.4) if small else 1.7 * gauss(q, 6.2) + .75 * gauss(V - tv, .8) * np.exp(-run / 13) + .5 * gauss(run, .8) * np.exp(-np.abs(V - tv) / 7)
        out["l" + name] = np.clip(flare + lbody * (.18 if small else .75) * np.exp(-run / (10 if small else 26)), 0, 1)
        out["lnav"] = out.get("lnav", 0) + .55 * gauss(q, 1.1)
    for p in c["aft"]:
        nav = np.maximum(nav, paint(IS_KEY * gauss(far(p), 14 if len(c["aft"]) == 1 else 10) * .6, WHITE))
    d = far(c["aft"][0]) if len(c["aft"]) == 1 else far((0, c["long"] - .4))
    out["tail"] = np.clip(IS_KEY * (1.5 * gauss(d, 21) + .5 * body * gauss(d, 60)), 0, 1)
    d = far(c["beacon"])                                # one on top, one below: the lower one paints the air around the fuselage
    out["beacon"] = paint(np.clip(IS_KEY * (1.5 * gauss(d, 15) + body * .85 * np.exp(-d / (45 if small else 75)) + .22 * gauss(d, 70)) + IS_LOGO, 0, 1), RED)
    out["lbeacon"] = np.clip(sum(1.3 * gauss(np.hypot(U - 33.5 - u, V - v), 1.7) for u, v in dots) + lbody * .35 * gauss(U - 33.5, 9), 0, 1)
    out["nav"] = np.clip(nav, 0, 1)
    out["open"] = np.clip(1 - body * 1.6 - out["nav"].max(1) * 2.5, 0, 1)      # where the ground shows: not under the airplane, and never mixed into its colors
    return out


def over(out, glow):
    """Add light to light: a lit key gets brighter, never past full."""
    return out + (1 - out) * glow


def cover(out, a, color):
    """One color in front of another. Red light added to green keys would come out yellow."""
    a = np.clip(a, 0, 1)[:, None]
    return out * (1 - a) + a * color


class Ship(Scene):
    """One airplane at night, with city lights going by underneath."""
    KIND, SKIN = "a320", MOON * .20                     # what the airplane itself looks like in the dark

    def __init__(self, seed=None):
        super().__init__(seed)
        self.now, self.is_ = .25, layers(self.KIND)

    def bare(self):
        """The airplane's own color, but not on the wingtips: a red light on pale paint would come out pink."""
        return self.SKIN * np.clip(1 - 2.5 * self.is_["nav"].max(1), 0, 1)[:, None]

    def beat(self, dt):
        """Left strobe, right strobe, tail strobe, beacon: 0..1 each."""
        raise NotImplementedError

    def ground(self, c):
        """Towns and dark country, 3,000 feet down, sliding toward your palms."""
        y = Y - c.t * 13
        town = np.clip(noise(X / 95, y / 70, 3) * 3 - 1.25, 0, 1)
        return paint(IS_KEY * town * np.clip(noise(X / 8, y / 8, 9) * 3.4 - 1.9, 0, 1) * .5 * self.is_["open"], STREETS)

    def step(self, c):
        self.now += c.real
        l = self.is_
        left, right, tail, beacon = self.beat(c.real)
        out = over(np.maximum(self.ground(c) + paint(l["body"], self.SKIN), l["nav"]), l["beacon"] * beacon)
        white = np.clip(l["left"] * left + l["right"] * right + l["tail"] * tail, 0, 1)
        self.punch = 1 + PUNCH * white[:, None]
        lid = over(np.maximum(l["lbody"] * .17, l["lnav"]), l["lbeacon"] * beacon * .8)
        return over(out, paint(white, XENON)), over(lid, np.clip(l["lleft"] * left + l["lright"] * right, 0, 1))


class A320(Ship):
    """The strobe maker's own chart, to the millisecond."""
    name, tag, accent, KIND = "A320 LIGHTS", "the Airbus double flash, on the strobe maker's own timing chart", ICE, "a320"
    info = "wing strobes 50 ms on, 60 off, 50 on; tail 110 ms; both beacons half a second later"

    def beat(self, dt):
        wing = lit(self.now, dt, 1.0, LED2)
        return wing, wing, lit(self.now, dt, 1.0, LED1), lit(self.now, dt, 1.0, BEACON)


class B737(Ship):
    """One hard xenon pop. White and red keep their own time, so they drift past each other."""
    name, tag, accent, KIND = "737 LIGHTS", "one hard xenon pop, 42 a minute. The beacons drift against it", rgb("#6FA8FF"), "b737"
    info = "three strobes together, 42 a minute; the beacons run on their own clock"

    def beat(self, dt):
        wing = lit(self.now, dt, 60 / 42, POP, .014)
        return wing, wing, wing, lit(self.now, dt, 60 / 43.6, ((.6, .06, 1),), .035)


class Skyhawk(Ship):
    """Each wingtip has its own power supply, so they wander in and out of step. The right tube is getting old."""
    name, tag, accent, KIND = "SKYHAWK LIGHTS", "Whelen CometFlash: four pulses in 0.4 s, and one tired flash tube", rgb("#FF4A30"), "c172"
    RATE = 60 / 45, 60 / 46.7

    def __init__(self, seed=None):
        super().__init__(seed)
        self.heat, self.burst, self.good = 0.0, None, COMET

    def beat(self, dt):
        turn = int(self.now // self.RATE[1])
        if turn != self.burst:                          # a new burst from the old tube: usually fine, sometimes short, sometimes nothing
            r = self.rng.random()
            self.burst, self.good = turn, () if r < .10 else tuple(p for p in COMET if self.rng.random() > .35) if r < .32 else COMET
            self.info = f"45 bursts a minute, 20 joules then 8, 8, 8. Right wing: {('SKIPPED', 'misfiring')[bool(self.good)] if self.good != COMET else 'all four'}"
        want = (self.now % (60 / 44)) < .5              # the beacon on the fin is a hot wire: it glows up and dies down
        self.heat += (want - self.heat) * (1 - math.exp(-dt / (.07 if want else .11)))
        return lit(self.now, dt, self.RATE[0], COMET, .010), lit(self.now, dt, self.RATE[1], self.good, .010), 0.0, self.heat


class Soup(Ship):
    """The same A320 in cloud. Every flash lights whatever happens to be out there, from nothing between layers to a white wall."""
    name, tag, accent = "IN THE SOUP", "strobes inside real moving cloud: from nothing at all to a white wall", rgb("#C8DCFF")
    beat = A320.beat

    def __init__(self, seed=None):
        super().__init__(seed)
        self.go, self.thick = float(self.rng.uniform(0, 500)), .5
        self.frame, self.fog, self.lfog = 0, None, None
        tip = CRAFT["a320"]["tip"]
        x, y = tip[0] * 167 / 17.9, 56 + tip[1] * 118 / 37.57
        self.far = [np.hypot(X - MID - s * x, Y - y) for s in (-1, 1)]
        self.mid = np.hypot(X - MID, Y - 105)
        self.lfar = [np.hypot(U - 33.5 + s * 29.6, V - 3.4) for s in (-1, 1)]

    def step(self, c):
        self.now += c.real
        self.go += c.dt
        l, t = self.is_, self.go
        layer = .62 * noise(t / 6.5, 1, 0) + .38 * noise(t / 2.1, 5, 0)       # how deep in cloud we are: layers, holes, solid again
        self.thick = thick = float(np.clip((layer - .30) * 2.9, 0, 1))
        self.info = "between layers" if thick < .12 else "in and out of the tops" if thick < .55 else "solid IMC. The book says strobes off in this"
        if self.frame % 2 == 0 or self.fog is None:     # half the frames is plenty for the cloud itself
            self.fog = np.clip(fbm(X / 62, (Y - t * 150) / 46, t * .5) * 2.5 - .72, 0, 1)
        else:
            self.lfog = np.clip(fbm((U - 33.5) / (9 + 2 * math.sin(t * .2)) + 3, V / 6 - t * 1.1, t * .9) * 2.5 - .72, 0, 1)
        self.lfog = np.zeros((LH, LW)) if self.lfog is None else self.lfog
        self.frame += 1
        fog, lfog = (thick * (.22 + .78 * f) for f in (self.fog, self.lfog))
        left, right, tail, beacon = self.beat(c.real)
        out = self.ground(c) * (1 - thick) ** 2 + paint(l["body"] * .16 + IS_KEY * fog * .10, MOON)
        for d, color in zip(self.far, (RED, GREEN)):    # the position lights hang a colored halo in it
            out = out + paint(IS_KEY * fog * .85 * np.exp(-d / 48), color)
        out = over(np.clip(np.maximum(out, l["nav"]), 0, 1), l["beacon"] * beacon * .8 + paint(IS_KEY * fog * .55 * np.exp(-self.mid / 55) * beacon, RED))
        white, lwhite = l["tail"] * tail, np.zeros((LH, LW))
        for d, ld, name, on in zip(self.far, self.lfar, ("left", "right"), (left, right)):
            white = white + on * (l[name] * (1 - .25 * thick) + IS_KEY * fog * (.25 + .95 * np.exp(-d / 130)))
            lwhite = lwhite + on * (l["l" + name] + lfog * (.18 + .95 * np.exp(-ld / 20)))
        white = np.clip(white, 0, 1)
        self.punch = 1 + PUNCH * white[:, None]
        lid = over(np.maximum(l["lbody"] * .15, l["lnav"]) + lfog * .07, np.clip(l["lbeacon"] + lfog * .3 * gauss(U - 33.5, 7), 0, 1) * beacon * .7)
        return over(out, paint(white, XENON)), over(np.clip(lid, 0, 1), np.clip(lwhite, 0, 1))


class Push(Scene):
    """The arrival push from the tower cab. Traffic moving right shows you its right side, so its green light; moving left, red.
    Now and then one turns final straight at you: then green is on YOUR left. The airport beacon turns around the light bar."""
    name, tag, accent = "THE PUSH", "night traffic from the tower cab, every type with its own strobes", rgb("#30FF70")
    # name, length on the board, speed, (strobe cycle, pulses, fade), tail strobe pulses, (beacon cycle, pulses, fade)
    TYPES = (("A320", 1.0, 1.0, (1.0, LED2, 0), LED1, (1.0, BEACON, 0)), ("737", 1.0, 1.0, (60 / 42, POP, .014), POP, (60 / 43.6, ((.6, .06, 1),), .035)),
             ("757", 1.25, 1.05, (60 / 45, POP, .014), None, (60 / 47, ((.4, .06, 1),), .035)), ("SKYHAWK", .45, .5, (60 / 45, COMET, .010), None, (60 / 44, ((.2, .4, .8),), .06)),
             ("BONANZA", .5, .75, (60 / 52, OLD2, .010), None, (60 / 48, ((.3, .3, .8),), .06)))
    ROWS = (64, 78, 94, 113, 131)
    BLUE = IS_KEY & (Y > 160) & (np.arange(N) % 2 == 0)

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.now, self.sky, self.wait, self.final, self.t0, self.dazzle = 5.0, [], 0.0, r.uniform(16, 26), None, 0.0
        self.stars = np.where(IS_KEY & (Y < 140) & (r.random(N) < .13), r.uniform(.12, .3, N), 0)
        self.spin = np.arctan2(Y - 145, (X - 200) * .73)
        self.nose = self.TYPES[0]
        for x in (70, 170, 300):
            self.launch(x)

    def launch(self, x=None):
        """One more airplane. Near ones are bigger, faster and lower on the board."""
        r = self.rng
        kind = self.TYPES[r.choice(len(self.TYPES), p=(.3, .3, .1, .18, .12))]
        near = float(r.choice([r.uniform(.35, .55), r.uniform(.65, 1.0), r.uniform(1.25, 1.7)], p=(.35, .43, .22)))
        if any(p["near"] > 1 for p in self.sky):
            near = min(near, .8)
        way = 1 if r.random() < .5 else -1
        used = [p["y"] for p in self.sky]
        rows = [y for y in self.ROWS if y not in used] or self.ROWS
        y = min(rows, key=lambda y: abs(y - (66 + 42 * near)) + r.uniform(0, 30))
        self.sky.append(dict(kind=kind, near=near, way=way, y=y, x=x if x is not None else MID - way * (190 + 60 * near), climb=float(r.uniform(-.05, .05)),
                             v=way * (9 + 34 * near) * kind[2], ph=float(r.uniform(0, 60)), rate=float(r.uniform(.96, 1.04))))

    def step(self, c):
        dt, real, r = c.dt, c.real, self.rng
        self.now += real
        self.wait -= dt
        self.sky = [p for p in self.sky if abs(p["x"] - MID) < 200 + 70 * p["near"]]
        if self.wait <= 0 and len(self.sky) < (3 if self.t0 is not None else 6):
            self.launch()
            self.wait = r.uniform(.8, 4.5)
        out = paint(IS_KEY * (.03 + .05 * np.clip((Y - 80) / 90, 0, 1)), rgb("#3050FF")) + paint(self.stars * (.7 + .3 * np.sin(c.t * 1.7 + X)), WHITE)
        out[self.BLUE] = 0, .10, .62                     # taxiway edge lights
        white, lid = np.zeros(N), .10 * (V > 12.5) * (U % 3 < 1)
        lwhite = np.zeros((LH, LW))

        for p in self.sky:
            name, size, _, (every, pulses, fade), aft, (bevery, bpulses, bfade) = p["kind"]
            near, way = p["near"], p["way"]
            p["x"] += p["v"] * dt
            p["y"] += p["v"] * p["climb"] * dt * way
            t, half = self.now * p["rate"] + p["ph"], 36 * near * size
            strobe, tail = lit(t, real, every, pulses, fade), lit(t, real, every, aft, fade) if aft else 0.0
            beacon, power = lit(t, real, bevery, bpulses, bfade), min(.5 + .6 * near, 1.0)
            x, y, w = p["x"], p["y"], 8 + 9 * near
            row = Y - y
            line = IS_KEY * gauss(row, 9)
            out = over(out, paint(line * (np.abs(X - x) < half) * .10 * min(near, 1), MOON))
            out = over(np.clip(out, 0, 1), paint(IS_KEY * gauss(np.hypot(X - x, row), w) * min(.45 + .55 * near, 1), GREEN if way > 0 else RED))
            out = over(out, paint(IS_KEY * gauss(np.hypot(X - x + way * half, row), w * .7) * .30, WHITE))
            u, v, s = 67 * (1 - (x - 36) / 331), 1 + (y - 60) / 9.5, near * size          # the lid sees the same sky from the other side
            du, dv = (U - u) * -way, V - v              # du: toward the nose
            long = 8.5 * s
            if near > .5:                               # close enough to see the cabin windows
                lid = np.maximum(lid, .34 * (np.abs(dv) < .6) * (np.abs(du) < long) * ((U - math.floor(u)).astype(int) % 2 == 0))
            lid = np.maximum(lid, .5 * gauss(np.hypot(du, dv), .8 + .3 * near))
            if beacon > .01:                            # drawn halfway to the tail, so it gets keys of its own
                out = cover(out, IS_KEY * (gauss(np.hypot(X - x + way * half * .5, row), w) + .22 * near * gauss(np.hypot(X - x, row), 45 * near)) * beacon * power, RED)
                lid = np.maximum(lid, .8 * beacon * power * (gauss(np.hypot(du + long * .5, dv + 1.6 * s), .6 + .7 * near) + gauss(np.hypot(du + long * .5, dv - 1.6 * s), .6 + .7 * near)))
            if strobe > .01:
                white += IS_KEY * strobe * power * (1.4 * gauss(np.hypot(X - x, row), w * 1.35) + .10 * max(near - .9, 0) * np.exp(-np.abs(X - x) / 120))
                q = np.hypot(du, dv)
                lwhite += strobe * power * (1.5 * gauss(q, 1 + 2.4 * near) + .6 * near * gauss(dv, .7) * np.exp(-np.abs(du) / (1 + 6 * near)))
            if tail > .01:
                white += IS_KEY * tail * power * gauss(np.hypot(X - x + way * half, row), w)
                lwhite += tail * power * gauss(np.hypot(du + long, dv), .7 + 1.1 * near)

        self.dazzle -= real
        if self.dazzle > 0:                             # landing lights in your eyes: nobody else's strobes get through
            white, lwhite = white * 0, lwhite * 0
        self.final -= real
        if self.final <= 0 and self.t0 is None and all(p["near"] < 1.1 for p in self.sky):
            self.t0, self.nose = 0.0, self.TYPES[int(r.integers(3))]
        if self.t0 is not None:
            out, lid = self.arrival(dt, real, np.clip(out, 0, 1), lid, white, lwhite)
        big = max(self.sky, key=lambda p: p["near"], default=None)
        self.info = (f"{self.nose[0]} on final, straight at you: green on your left, red on your right" if self.t0 is not None else
                     f"{big['kind'][0]} going {'right' if big['way'] > 0 else 'left'}: you see its {'green' if big['way'] > 0 else 'red'} side" if big else "quiet for a second")

        turn = self.now * TAU / 5                       # the airport beacon: 12 turns a minute, white one way and green the other
        ring = IS_BAR | IS_LOGO
        for at, color in ((turn, WHITE), (turn + math.pi, GREEN)):
            off = np.abs((self.spin - at + math.pi) % TAU - math.pi)
            out = np.where(ring[:, None], np.maximum(out * ring[:, None], paint(gauss(off, .42) * .9, color)), out)
        white = np.clip(white, 0, 1) * IS_KEY
        self.punch = 1 + PUNCH * white[:, None]
        return over(np.clip(out, 0, 1), paint(white, XENON)), over(np.clip(lid, 0, 1), np.clip(lwhite, 0, 1))

    FINAL = 15.0                                        # seconds from the turn onto final until it is overhead

    def arrival(self, dt, real, out, lid, white, lwhite):
        """Head on, everything spreads out from one point: slowly at first, then all at once, and it is over your head."""
        self.t0 += dt
        left = self.FINAL - self.t0
        self.dazzle = 1.1 if left < 1.3 else self.dazzle
        if left < .16:
            self.t0, self.final = None, self.rng.uniform(35, 70)
            return out, lid
        name, _, _, (every, pulses, fade), _, (bevery, bpulses, bfade) = self.nose
        size = 1.15 / left                              # 1 = the wings reach both edges of the board
        in_ = min(self.t0 / 2, 1)
        y, span = 88 + 26 * min(size, 1.2), 9 + 165 * size
        d = np.hypot(X - MID, Y - y)
        out = over(out, paint(IS_KEY * np.clip(gauss(d, 9 + 40 * size) * 1.1 + .5 * gauss(Y - y, 6 + 10 * size) * np.exp(-np.abs(X - MID) / (6 + 90 * size)), 0, 1) * in_ * min(.55 + size, 1), rgb("#FFF0D0")))
        for s, color in ((-1, GREEN), (1, RED)):        # it faces you, so its right wing is on your left
            out = over(out, paint(IS_KEY * gauss(np.hypot(X - MID - s * span, Y - y), 8 + 16 * min(size, 1.5)) * in_ * .95, color))
        v, reach = 6.5 + 1.5 * min(size, 1), 2 + 30 * size
        q = np.hypot(U - 33.5, V - v)
        lid = over(np.clip(lid, 0, 1), np.clip(gauss(q, 1.2 + 5 * size) + .6 * gauss(V - v, .7 + size) * np.exp(-np.abs(U - 33.5) / (1.5 + 14 * size)), 0, 1) * in_)
        strobe, beacon = lit(self.now, real, every, pulses, fade), lit(self.now, real, bevery, bpulses, bfade)
        if beacon > .01:
            out = cover(out, IS_KEY * gauss(np.hypot(X - MID, Y - y + 16 * size), 8 + 22 * size) * beacon * in_, RED)
        if strobe > .01:
            for s in (-1, 1):
                white += IS_KEY * strobe * in_ * (1.5 * gauss(np.hypot(X - MID - s * span, Y - y), 9 + 34 * min(size, 1.4)) + .35 * min(size, 1))
                lwhite += strobe * in_ * (1.5 * gauss(np.hypot(U - 33.5 - s * reach, V - v + 2 * size), 1.2 + 5 * min(size, 1.4)) + .25 * min(size, 1))
        return out, lid


class G450(Ship):
    """The quick one. High and dark first; then down below 10,000 feet, where the landing lights pulse left, right, left, so nobody can miss it."""
    name, tag, accent, KIND = "GULFSTREAM", "G450: three strobes on one clock, and landing lights that pulse left, right", rgb("#FFD9A0"), "g450"
    SKIN, WARM, LOOP = rgb("#A8C4F0") * .46, rgb("#FFE2B0"), 60.0

    def __init__(self, seed=None):
        super().__init__(seed)
        self.trip, self.low, self.lamps, self.SKIN = 0.0, 0.0, (0.0, 0.0), self.bare()
        body, ahead = self.is_["body"], 104 - Y
        self.beam = [IS_KEY * np.clip(gauss(X - MID - s * (30 + ahead * .45), 13 + np.maximum(ahead, 0) * .42) * np.clip((ahead + 12) / 14, 0, 1) * 1.3, 0, 1) * (1 - .7 * body) for s in (-1, 1)]
        self.root = [gauss(np.hypot(U - 33.5 + s * 5.4, (V - 11.2) * 1.1), 2.6) + .5 * gauss(V - 11.2, .8) * np.exp(-np.abs(U - 33.5 + s * 5.4) / 6) for s in (-1, 1)]
        self.cabin = IS_KEY * gauss(np.abs(X - MID) - 11, 8) * (Y > 66) * (Y < 134) * .62      # big oval windows, warm light behind them

    def beat(self, dt):
        flash = lit(self.now, dt, 60 / 47, POP, .014)
        for_, soft = 60 / 45, []
        for side in (0, .5):                            # halogen: they glow up and die down, and never go quite cold
            a = (self.now / for_ + side) % 1 * for_
            soft.append(.12 + .88 * ((1 - math.exp(-a / .06)) if a < for_ / 2 else math.exp(-(a - for_ / 2) / .10)))
        self.lamps = soft
        return flash, flash, flash, lit(self.now, dt, 60 / 44, ((.55, .09, 1),), .04)

    def ground(self, c):
        self.trip = (self.trip + c.dt) % self.LOOP
        self.low = low = ease((self.trip - 20) / 6) * (1 - ease((self.trip - 54) / 6))
        self.info = "below 10,000 feet: the landing lights pulse left, right" if low > .5 else "flight level 450: three strobes, 47 a minute"
        size = 1 + .7 * low                             # lower means bigger, brighter and faster
        y = Y - (c.t * 11 + 260 * math.sin(self.trip * TAU / self.LOOP - math.pi / 2) * .2)
        town = np.clip(noise(X / 88 / size, y / 66 / size, 21) * 3 - 1.45 + .35 * low, 0, 1)
        out = paint(IS_KEY * self.is_["open"] * .11, rgb("#2048D0")) + paint(IS_KEY * town * np.clip(noise(X / 8, y / 8, 4) * 3.4 - 1.9, 0, 1) * (.26 + .34 * low) * self.is_["open"], STREETS)
        out = out + paint(self.cabin, rgb("#FF9A30"))
        for on, beam in zip(self.lamps, self.beam):
            out = over(np.clip(out, 0, 1), paint(beam * on * low * .92, self.WARM))
        return out

    def step(self, c):
        out, lid = super().step(c)
        lid = np.maximum(lid, self.is_["lbody"] * .28)
        for on, root in zip(self.lamps, self.root[::-1]):
            lid = over(lid, np.clip(root * on * self.low, 0, 1))
        return out, lid


class B747(Ship):
    """The Queen at cruise. Four engines, four contrails, and every flash lights up all of it."""
    name, tag, accent, KIND = "747 LIGHTS", "the Queen of the Skies: three strobes, two beacons, four contrails", rgb("#9FC0FF"), "b747"
    info, SKIN = "three white strobes together every 1.143 s, both red beacons 0.43 s behind them", rgb("#8FB0F0") * .42

    def __init__(self, seed=None):
        super().__init__(seed)
        self.flash, self.red, self.SKIN = 0.0, 0.0, self.bare()
        c, ky = CRAFT[self.KIND], 118 / 70.66
        self.trail = np.zeros(N)
        for x, y in ((11.7, 30), (20.8, 38)):           # from each engine to the tail end of the board, spreading as they go
            back = np.maximum(Y - 56 - y * ky, 0)
            for s in (-1, 1):
                self.trail += gauss(X - MID - s * x * 167 / c["half"], 8 + back * .10) * np.clip(back / 12, 0, 1)
        self.trail = IS_KEY * np.clip(self.trail, 0, 1) * (1 - self.is_["body"] * .9) * np.clip(1 - self.is_["nav"].max(1) * 1.4, 0, 1)

    def beat(self, dt):
        self.flash, self.red = lit(self.now, dt, 1.143, POP, .014), lit(self.now, dt, 1.143, ((.43, .06, 1),), .04)
        return self.flash, self.flash, self.flash, self.red

    def ground(self, c):
        """An ocean of cloud far below, moonlit, and the contrails on top of it."""
        t = c.t
        cloud = np.clip(fbm(X / 74, (Y - t * 9) / 52, t * .02) * 2.4 - .62, 0, 1)
        smoke = self.trail * (.55 + .7 * noise(X / 16, (Y - t * 120) / 26, t * .6))
        out = paint(IS_KEY * (.10 + .38 * cloud) * self.is_["open"], rgb("#1C48D8")) + paint(smoke * .46, rgb("#A8C8FF"))
        return np.clip(out + paint(smoke * .55 * self.flash, XENON) + paint(smoke * .35 * self.red, RED), 0, 1)

    def step(self, c):
        out, lid = super().step(c)
        return out, np.maximum(lid, self.is_["lbody"] * .30)                           # four engines deserve to be seen between the flashes


class Twa(B747):
    """TWA's own 747: twin red stripes, the red tail, and heavy reds. "TWA 800 heavy", the tower called one of them on the evening of July 17, 1996.
    Up off runway 22R at dusk, Long Island on the left, the ocean on the right. Here she flies on through the night, and in the morning there is Paris."""
    name, tag, accent, KIND, LOOP = "TWA HEAVY", "747-131, out of Kennedy at dusk in the red stripes. Here she makes it to Paris", rgb("#FF1428"), "b741", 75.0
    PAINT = rgb("#FF0818")
    ALONG = ((0, "off runway 22R at dusk: Long Island on your left, the ocean on your right"), (24, "over the Atlantic"), (48, "first light ahead"), (62, "Paris"))
    DUSK = ((52, (.03, .01, .13)), (95, (.13, .01, .20)), (125, (.42, .02, .16)), (150, (.80, .08, .06)), (178, (1, .30, .03)))        # the glow is behind you: you fly east
    DAWN = ((52, (1, .46, .12)), (78, (.95, .22, .14)), (105, (.50, .07, .22)), (140, (.12, .03, .22)), (178, (.03, .01, .12)))        # and now ahead

    def __init__(self, seed=None):
        super().__init__(seed)
        self.trip, body, off = 0.0, self.is_["body"], np.abs(X - MID)
        hull = IS_KEY * (Y > 56) * (Y < 172)
        white, stripe = hull * gauss(off, 9) * .42, hull * np.clip(1.2 * gauss(off - 19, 9), 0, 1) * np.clip((Y - 56) / 26, .35, 1)
        tail = IS_KEY * np.clip(1.3 * gauss(np.hypot(off * .8, Y - 166), 20), 0, 1)
        self.SKIN = np.clip(paint(np.clip(body * .5, 0, 1), rgb("#A01020")) * .8 + paint(white, rgb("#FFD8D0")) * (1 - tail)[:, None], 0, 1)
        self.SKIN = np.clip(self.SKIN * (1 - np.maximum(stripe, tail) * .9)[:, None] + paint(np.maximum(stripe, tail) * .92, self.PAINT), 0, 1)
        self.flood = IS_KEY * (.22 + .5 * np.exp(-off / 90))
        self.sky = [ramp(Y, stops) * IS_KEY[:, None] * self.is_["open"][:, None] for stops in (self.DUSK, self.DAWN)]
        self.side, self.words = _side(), {}

    def ground(self, c):
        self.trip = (self.trip + c.dt) % self.LOOP
        k, t = self.trip, c.t
        dusk, dawn = max(1 - ease((k - 16) / 14), ease((k - 71) / 4)), ease((k - 46) / 16) * (1 - ease((k - 71) / 4))
        self.day, self.info = dawn, next(text for at, text in self.ALONG[::-1] if k >= at)
        y = Y - t * 16
        shore = 96 + 26 * noise(y / 90, 2, 0) + (1 - dusk) * -160                      # the barrier beach, and the island behind it
        island = np.clip((shore - X) / 16 + .5, 0, 1)
        lamps = np.clip(noise(X / 9, y / 9, 7) * 3.2 - 1.25, 0, 1)
        city = ease((k - 58) / 8) * (1 - ease((k - 71) / 4))                           # Paris, all of it
        out = self.sky[0] * dusk * .62 + self.sky[1] * dawn * .70
        out = out * (1 - .7 * island * dusk)[:, None] + paint(IS_KEY * self.is_["open"] * (island * dusk * (.18 + .75 * lamps) + gauss(X - shore, 7) * dusk * .30), STREETS)
        glint = np.clip(noise(X / 11, y / 13, t * .5) * 3.4 - 2.1, 0, 1)
        out = out + paint(IS_KEY * self.is_["open"] * glint * .30 * (1 - dusk) * (1 - dawn), MOON) + paint(IS_KEY * self.is_["open"] * lamps * city * .8, rgb("#FFB040"))
        smoke = self.trail * (.5 + .6 * noise(X / 16, (Y - t * 120) / 26, t * .6))
        return np.clip(out + paint(smoke * (.10 + .4 * self.flash), XENON) + paint(smoke * .3 * self.red, RED), 0, 1)

    def step(self, c):
        out, _ = Ship.step(self, c)
        out = over(out, paint(self.flood * self.red * .75, RED))                       # heavy reds: both beacons, all over the board
        s, k, flash, red = self.side, self.trip, self.flash, self.red
        drift = np.clip(noise((U - c.t * 5) / 5, V / 1.1, 3) * 5 - 4.05, 0, 1) * .5     # stars go by, or the last of the light
        glow = .30 * self.day * np.exp(-U / 26)
        lid = np.maximum((drift + glow) * (1 - s["mask"]), s["plane"])
        lid = over(lid, np.clip(s["wing"] * flash * 1.5 + s["tail"] * flash + s["body"] * .5 * flash + s["beacon"] * red, 0, 1))
        for a, b, name in ((0, 3.4, "call"), (3.4, 8.2, "logo"), (67.5, 75, "end")):
            on = ease((k - a) / .5) * (1 - ease((k - b + .5) / .5))
            if on > 0 and captions():
                lid = lid * (1 - on) + on * _title(name) * (.72 + .28 * flash)
        return out, lid


@lru_cache(None)
def _title(name):
    """TWA's letters lean forward. The other two are plain sign lettering."""
    if name != "logo":
        return lines("TWA 800", "HEAVY") if name == "call" else lines("BONJOUR", "PARIS")
    lean = lambda *pts: ("poly", [(u + (7 - v) * .28, v) for u, v in pts])
    return _shape(lean((6, .5), (22, .5), (22, 3.6), (6, 3.6)), lean((12.2, 3), (15.8, 3), (15.8, 13.5), (12.2, 13.5)),
                  lean((23.5, .5), (27, .5), (29.2, 8.6), (31.4, .5), (34.6, .5), (36.8, 8.6), (39, .5), (42.5, .5), (38.6, 13.5), (35.2, 13.5), (33, 6), (30.8, 13.5), (27.4, 13.5)),
                  lean((47.6, .5), (51, .5), (45.4, 13.5), (41.6, 13.5)), lean((48, .5), (51.4, .5), (57, 13.5), (53.2, 13.5)), lean((45.4, 8), (53, 8), (54, 10.8), (44.4, 10.8)))


def _shape(*parts):
    """Outlines as a lid picture: how much of each light they cover."""
    at = _fill((LW, LH), 12, [(k, [(x + .5, y + .5) for x, y in p[0]]) if k == "poly" else (k, (p[0][0] + .5, p[0][1] + .5), *p[1:]) for k, *p in parts], .5)
    return np.array([[at(u + .5, v + .5) for u in range(LW)] for v in range(LH)])


@lru_cache(None)
def _side():
    """A 747-100 from its left side, nose to the left: the short upper deck, two stripes that come to a point, the red tail."""
    shape = _shape
    hull = shape(("poly", [(10, 10), (10.8, 8.6), (12.4, 7.2), (13.4, 5.9), (15, 5.4), (20.5, 5.4), (24, 6.6), (46, 6.6), (52, 6.9), (55.6, 7.9), (55, 8.8), (48, 10.7), (42, 11.7), (14, 11.8), (11, 11.2)]))
    fin = shape(("poly", [(45, 6.9), (52.2, -.5), (56.6, -.5), (54.8, 7.4)]))
    wing = shape(("poly", [(24, 11.2), (32.5, 12), (43.4, 9.6), (41, 9.4)]))
    pods = shape(("oval", (28, 13), 2.1, .95), ("oval", (33.6, 12.4), 1.9, .85))
    stripes = shape(("poly", [(11.6, 9), (17, 7.5), (50.5, 7.5), (50.5, 8.5), (17, 8.5)]), ("poly", [(11.6, 9), (17, 9.5), (49, 9.5), (47, 10.5), (17, 10.5)]))
    deck = (V == 6) * ((U == 16) | (U == 18) | (U == 20)) * .8                         # the first ones had three windows up there
    plane = np.maximum.reduce([hull * .17, fin * .85, stripes * .92, wing * .38, pods * .42, deck])
    out = dict(plane=plane, mask=np.clip(hull + fin + wing + pods, 0, 1), body=np.clip(hull + fin, 0, 1))
    for name, spots, w in (("wing", ((42.6, 9.2),), 4.2), ("tail", ((56.2, 7.8),), 3.0), ("beacon", ((25, 5.8), (26, 12.2)), 1.8)):
        out[name] = np.clip(sum(gauss(np.hypot(U - u, V - v), w) for u, v in spots) * 1.3, 0, 1)
    return out


LIGHTS = (A320, B737, B747, Twa, G450, Skyhawk, Soup, Push)
