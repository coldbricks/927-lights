"""Heart, brain, nerves and bad decisions.

What is real about them:
  QRST            The keys are a heart, and the wave crosses it the way it does in yours: from the corner where it starts, over the atria in a tenth of a second, a pause of a tenth in
                  the middle, then down and out in 80 ms. The lid draws the lead that makes of it. A false V-tach alarm because somebody brushes his teeth is a classic: look closely
                  and the normal beats still march through the mess.
  Brain waves     A night in a sleep lab. Alpha sits at the back of the head and shows up when the eyes close. Spindles run at 13 a second, slow waves at 0.8, and those travel from
                  the front to the back at 1.2 to 7 m/s; the keys are about as long as a head, so here they run at life size and real speed. A noise makes a sleeping brain answer with
                  one big wave, a K-complex: tap a key in N2.
  EMG             First the zaps: the pulse reaches the thumb after 3 ms, but it also runs up to the spine in 11, and at 26 the thumb moves again. That is the F wave. Then the needle: the small
                  units join first and the big ones last (Henneman's size principle). Every pulse starts in the middle of the muscle and runs both ways. Type, and you are the muscle.
  Stubbed toe     Real speed. Touch runs at 55 m/s, sharp pain at 15, dull pain at 1.2, which is walking (2.7 mph), and in the spine it is hardly faster: 1 to 4. Six rows of keys end to end
                  are 2.1 m, about the way from a toe to a head.
  Eight Difficult The name was rolled with dice from a word list, once. 250 million start, a few hundred get anywhere near, and when one gets in, the egg throws out billions of zinc atoms,
                  one wave after another, and locks the door. Nobody would see that; in the lab a dye that lights up on zinc makes it a flash. Here you get the dye.
  Champagne room  Velvet Rope, Clear Platforms and After Hours are three themes of the Finally VR player. Then the lights go up.
Sources: OpenStax Anatomy and Physiology 19.2; American Family Physician, September 15, 2006, letters (the toothbrush); Massimini and others, J. Neurosci. 24 (2004); Wikipedia "K-complex"
and "Henneman's size principle"; Neuroscience, 2nd ed. (NCBI NBK10965) for the nerve speeds, and Kakigi and others, 2003, for the slow one in the spine;
Alanazy and others, Neurosciences 25 (2020), for the zaps: 3.0 +- 0.4 ms to the thumb and 24.5 +- 2.1 for the F wave, up to 31 in tall people; Northwestern University News, December 2014 and April 2016 (the zinc).
"""
from collections import deque
import math
import numpy as np
from lights.geometry import IS_BAR, IS_KEY, IS_LOGO, LH, LW, N, U, V, X, Y
from lights.pixels import art, big, captions, disc, ease, key_at, lines, sign, span, stamp, to_line
from lights.brush import fbm, gauss, noise, paint, rgb, TAU
from lights.shows.base import Scene
from lights.shows.day import DIGIT, NOTHING, near
from lights.shows.aircraft import cover, over
from lights.shows.night import Glow
from lights.shows.signal import there
from lights.shows.stage import ROW, Beat


class Sweep:
    """A monitor trace: drawn from left to right, and it stays until the next round wipes it. Remembers the lowest and highest row of every column."""

    def __init__(self, home=7.0):
        self.lo, self.hi, self.at, self.u, self.last = np.full(LW, home), np.full(LW, home), np.full(LW, -99.0), 0.0, home

    def add(self, row, move, now):
        """The pen goes to this row, and move columns to the right."""
        a, b = self.u, self.u + move
        for k in range(int(a), int(b) + 1):
            i = k % LW
            if k > int(a):
                self.lo[i], self.hi[i] = 99.0, -99.0
            p = self.last + (row - self.last) * (min(k + 1, b) - a) / max(move, 1e-6) if b > a else row
            q = self.last + (row - self.last) * (max(k, a) - a) / max(move, 1e-6)
            self.lo[i], self.hi[i], self.at[i] = min(self.lo[i], p, q), max(self.hi[i], p, q), now
        self.u, self.last = b % LW, row

    def draw(self, now, keep=4.0, gap=4):
        """The picture. gap columns in front of the pen are blank."""
        ahead = (np.arange(LW) - int(self.u)) % LW
        level = np.clip(1.05 - .55 * (now - self.at) / keep, .3, 1) * ((ahead == 0) | (ahead > gap)) * (now - self.at < 2 * keep)
        lit = np.clip(1.15 - np.maximum(np.maximum(self.lo - V, V - self.hi), 0) * 1.3, 0, 1)
        return lit * level


# ---- the heart --------------------------------------------------------------------------------------------
TINY = dict(P=art("##.", "#.#", "##.", "#..", "#.."), Q=art("###", "#.#", "#.#", "###", "..#"), R=art("##.", "#.#", "##.", "#.#", "#.#"), S=art(".##", "#..", ".#.", "..#", "##."),
            T=art("###", ".#.", ".#.", ".#.", ".#."))


class Qrst(Scene):
    """One beat in slow motion with its letters, then a night on the monitor: a beat that comes too early, and an alarm that is a toothbrush."""
    keys = True
    name, tag, accent, solo = "QRST", "a real heartbeat runs across the keys. Then the alarm goes off, and he is only brushing his teeth. Type fast and it races", rgb("#FF2038"), True
    LOOP, SLOW, AV, APEX, NODE = 92.0, 9.0, (150.0, 114.0), (236.0, 168.0), (74.0, 78.0)
    SPOTS = (("P", 60, 14, 2), ("Q", 172, 21, 10), ("R", 198, 31, 0), ("S", 224, 33, 10), ("T", 455, 52, 1))

    def __init__(self, seed=None):
        super().__init__(seed)
        self.t, self.tau, self.rr, self.odd, self.rush = 0.0, 0.0, 850.0, False, 0.0
        top = np.hypot((X - 104) / 58, (Y - 88) / 27) < 1
        top |= np.hypot((X - 200) / 62, (Y - 88) / 27) < 1
        low = np.hypot((X - 160 - (Y - 142) * .55) / 108, (Y - 142) / 37) < 1
        self.atria, self.vent = IS_KEY & top & (Y < 105), IS_KEY & low & (Y > 105)
        d, s = to_line(X, Y, *self.AV, *self.APEX)
        self.on = np.where(self.atria, .56 * np.hypot(X - self.NODE[0], Y - self.NODE[1]), np.where(self.vent, 166 + .44 * d + 14 * (1 - s), 9e9))
        self.wire = np.where(IS_KEY & (d < 10) & (Y > 105), 152 + 14 * s, 9e9)             # the fast line down the middle
        self.off = np.where(self.atria, self.on + 130, 440 - .5 * (self.on - 166))         # the last to start are the first to let go
        self.extra = np.where(self.vent, .95 * np.hypot(X - 84, Y - 160), 9e9)             # a beat that starts in the wrong place, and has no fast line
        self.node = int(key_at(*self.AV))
        self.trace = Sweep(10.0)

    @staticmethod
    def lead(tau, odd):
        """What the monitor sees, in millivolts, tau milliseconds after the beat began."""
        g = lambda at, wide: math.exp(-((tau - at) / wide) ** 2)
        if odd:
            return .95 * g(84, 38) - .42 * g(300, 74)
        return .16 * g(60, 27) - .12 * g(172, 8) + g(198, 11) - .25 * g(224, 10) + .30 * g(455, 58 if tau < 455 else 42)

    def step(self, c):
        self.t = (self.t + c.dt) % self.LOOP
        t = self.t
        if t < c.dt:
            self.tau, self.trace = 0.0, Sweep(10.0)
        self.rush = min(self.rush + .07 * len(c.hits), 1) * math.exp(-c.dt / 7)
        slow = t < self.SLOW
        alarm = 43.5 < t < 64
        rate = 62 + 60 * self.rush + 3 * math.sin(TAU * t / 4.3)                            # breathing in speeds it up a little
        self.tau += c.dt * 1000 / (13 if slow else 1)
        if self.tau >= self.rr and not slow:
            self.tau -= self.rr
            skipped, self.odd = self.odd, any(0 < t - x < 1.0 for x in (22, 35.5)) and not self.odd
            normal = 60000 / rate
            self.rr = normal * 1.45 if self.odd else normal                                # after an early one the heart waits: that pause is what you feel
            if any(-1.05 < t - x <= -.05 for x in (22, 35.5)) and not self.odd and not skipped:
                self.rr = normal * .62
        tau = self.tau
        on, off = (self.extra, self.extra + 300) if self.odd else (self.on, self.off)
        wide = 13 if slow else 17
        front = np.exp(-((tau - on) / wide) ** 2)
        hold = np.clip((tau - on) / 14, 0, 1) * (1 - np.clip((tau - off) / 80, 0, 1))
        muscle = self.atria | self.vent
        out = paint(np.where(muscle, .13, .012) * np.ones(N), rgb("#FF1030"))
        out = cover(out, .62 * hold * muscle, rgb("#FF0620"))
        out = cover(out, np.clip(front, 0, 1) * muscle, rgb("#FFE0A0"))
        if not self.odd:
            wire = np.exp(-((tau - self.wire) / 10) ** 2)
            out = cover(out, wire, rgb("#FFFFFF"))
            out[self.node] = np.maximum(out[self.node], rgb("#FFB020") * (.95 * float(ease((tau - 42) / 14) * (1 - ease((tau - 150) / 14)))))
            out[int(key_at(*self.NODE))] = np.maximum(out[int(key_at(*self.NODE))], rgb("#FFE0A0") * math.exp(-tau / 60))
        beat = math.exp(-max(tau - 200, 0) / 160) * (tau > 190)
        blink = float(ease((t * 1.3 % 1 - .04) / .08) * (1 - ease((t * 1.3 % 1 - .5) / .08))) if alarm else 0.0
        shown = 218 if alarm else round(rate)
        for ch in str(shown):                                                              # the number pad shows the rate
            out[DIGIT[ch]] = rgb("#FF1408") * (.25 + .75 * blink) if alarm else rgb("#20FF60") * (.42 + .58 * beat)
        frame = IS_KEY & (ROW == 0) | IS_KEY & (X > 355)
        out[frame] = np.maximum(out[frame], rgb("#FF1408") * .9 * blink)
        door = there(t, 58, 68, .8)                                                        # somebody ran down the hall and opens the door
        out = over(np.clip(out, 0, 1), paint(.75 * door * np.exp(-np.maximum(392 - X, 0) / 58) * IS_KEY, rgb("#FFD8A0")))
        out[IS_BAR] = rgb("#FF1408") * (.75 * blink) if alarm else rgb("#FF1030") * (.10 + .45 * beat)
        out[IS_LOGO] = rgb("#FF1020") * (.10 + .85 * math.exp(-max(tau - 330, 0) / 200) * (tau > 320))       # the clip on his finger: the blood gets there a little later
        self.info = "slowly, once: P, then a pause, then QRS, then T" if slow else "a beat came too early. The pause after it is the part you feel" if 22 < t < 25.5 or 35.5 < t < 39 else \
            "V-TACH! Everybody runs" if 43.5 < t < 50 else "look closer: his normal beats are still in there" if alarm and t < 58 else "he is brushing his teeth" if t > 58 and t < 74 else \
            f"{shown} beats a minute" + (". Easy there" if rate > 95 else ", sleeping")
        # the monitor
        mess = 0.0
        if alarm:
            mess = float(ease((t - 43.5) / .4) * (1 - ease((t - 63) / 1))) * (.46 * math.sin(TAU * 4.6 * t) + .20 * math.sin(TAU * 8.9 * t + 1) + .30 * (noise(t * 11, 1, 1) - .5))
        moved = c.dt * 1000 * (.095 / 13 if slow else .0175)
        self.trace.add(10 - 9 * np.clip(self.lead(tau, self.odd) + mess, -.42, 1.08), moved, t)
        if slow:
            if t < .05:
                self.trace.u = 10.0
            lid = self.trace.draw(t, 20, 0)
            for ch, at, u, v in self.SPOTS:
                captions() and stamp(lid, TINY[ch], u, v, float(ease((tau - at) / 30)))
            return out, lid
        lid = self.trace.draw(t, 4)
        if 43.9 < t < 49.5:
            lid = big("V-TACH", "impact", 13, .30 + .70 * blink)
        elif 59 < t < 74:
            text = lines("HE IS") if t < 61 else lines("BRUSHING") if t < 64.5 else lines("HIS", "TEETH")
            say = there(t, 59, 61, .25) + there(t, 61, 64.5, .25) + there(t, 64.5, 69, .3)
            lid = lid * (1 - .92 * min(say, 1)) + text * .95 * min(say, 1)
        return out, np.clip(lid, 0, 1)


# ---- the brain --------------------------------------------------------------------------------------------
class BrainWaves(Glow):
    """The keys are the top of a head, nose to the left. A whole night in under two minutes."""
    keys = True
    name, tag, accent, solo = "BRAIN WAVES", "a night in the sleep lab: 22 wires on you, and now please sleep normally. Tap a key in N2 and the brain answers", rgb("#8060FF"), True
    LOOP = 116.0
    STAGES = ((0, 9, ""), (9, 24, "ALPHA"), (24, 37, "N1"), (37, 63, "N2"), (63, 87, "N3"), (87, 109, "REM"), (109, 116, ""))
    JERK, BLINKS, SPINDLES, KS = 33.0, (2.2, 3.1, 6.4), (39.5, 44.6, 49.0, 55.2, 60.0), (42.2, 52.0, 58.0)

    def __init__(self, seed=None):
        super().__init__(seed)
        self.pens, self.taps, self.new, self.t0 = (Sweep(3.4), Sweep(10.6)), [], False, 0.0
        self.back = np.exp(-(np.hypot((X - 376) / 1.6, Y - 122) / 78) ** 2)
        self.r = np.hypot(X - 385, (Y - 122) * 1.1)

    def step(self, c):
        self.new = self.new or bool(c.hits)
        return super().step(c)

    def weight(self, t, n, soft=1.6):
        a, b, _ = self.STAGES[n]
        return float(ease((t - a + soft / 2) / soft) * (1 - ease((t - b + soft / 2) / soft))) if n else 1 - float(ease((t - b + soft / 2) / soft))

    @staticmethod
    def spindle(t, start, long=1.15):
        return math.sin(math.pi * (t - start) / long) ** 2 if 0 < t - start < long else 0.0

    @staticmethod
    def answer(a):
        """A K-complex: one sharp wave, and a slow one the other way."""
        return -math.exp(-((a - .12) / .07) ** 2) + .8 * math.exp(-((a - .45) / .17) ** 2) if -.1 < a < 1.2 else 0.0

    def signal(self, t, front):
        """What the pen writes, in rows."""
        w = [self.weight(t, n) for n in range(7)]
        fast = (math.sin(TAU * 18.3 * t + 1) + math.sin(TAU * 23.1 * t) + math.sin(TAU * 27.7 * t + 2)) / 3
        y = 1.3 * (w[0] + w[6]) * fast + w[1] * (.7 if front else 3.0) * (.35 + .65 * noise(t * .55, 3, 3)) * math.sin(TAU * 10 * t)
        y += (w[2] + .55 * w[3]) * 1.2 * math.sin(TAU * 5.2 * t + 1.5 * math.sin(t))
        y += w[3] * sum(self.spindle(t, s) for s in self.SPINDLES) * (1.6 if front else 2.0) * math.sin(TAU * 13 * t)
        y += 3.3 * (1 if front else .6) * sum(self.answer(t - k) for k in (*self.KS, *self.taps)) * w[3]
        y += w[4] * (3.0 if front else 2.4) * (math.sin(TAU * .8 * t - (0 if front else .85)) + .3 * math.sin(TAU * 1.7 * t + 2)) * (.6 + .5 * noise(t * .3, 7, 1))
        y += w[5] * (.8 * fast + (2.4 * self.look(t)[0] if front else .7 * math.sin(TAU * 4 * t)))
        if front:
            y -= sum(2.8 * math.exp(-((t - b) / .10) ** 2) for b in self.BLINKS) * w[0]
        return y + 4.5 * math.exp(-max(t - self.JERK, 0) / .18) * math.sin(TAU * 7 * t) * (t > self.JERK)

    @staticmethod
    def look(t):
        """Where the eyes are in a dream: they jump, both together."""
        k = math.floor(t * 2.6 + .6 * math.sin(t * .7))
        return noise(k * 7.7, 1, 2) * 2 - 1, noise(k * 5.1, 9, 4) * 2 - 1

    def draw(self, t, c):
        t %= self.LOOP
        if self.new:
            if self.weight(t, 3) > .5 and (not self.taps or t - self.taps[-1] > 1.5 or t < self.taps[-1]):
                self.taps = self.taps[-2:] + [t]                                           # it heard you, and it stays asleep
            self.new = False
        self.taps = [k for k in self.taps if 0 <= t - k < 3]
        w = [self.weight(t, n) for n in range(7)]
        out = paint(.020 * np.ones(N), rgb("#4030FF"))
        awake = w[0] + w[6]
        if awake > .01:
            buzz = noise(X / 15, Y / 15, t * 7) ** 2 * (.35 + .65 * np.exp(-(X - 26) / 160))
            blink = sum(math.exp(-((t - b) / .09) ** 2) for b in self.BLINKS)
            out = over(out, paint(awake * np.clip(.80 * buzz + .8 * blink * np.exp(-(X - 26) / 55), 0, 1), rgb("#FF9820")))
        if w[1] > .01:                                                                     # ten a second would be a flicker, so the keys show it eight times slower
            power = (.30 + .70 * noise(t * .55, 3, 3)) * w[1]
            out = over(out, paint(power * self.back * (.30 + .70 * (.5 + .5 * np.cos(TAU * (t * 1.25 - self.r / 92))) ** 1.5), rgb("#00FFC8")))
            out = over(out, paint(w[1] * .10 * noise(X / 30, Y / 30, t), rgb("#00B0FF")))
        if w[2] + w[3] > .01:
            drift = np.clip(1.7 * fbm(X / 74 - t * .16, Y / 60, t * .33) - .45, 0, 1)
            out = over(out, paint((.55 * w[2] + .30 * w[3]) * drift, rgb("#7A20FF")))
        if w[3] > .01:
            s = sum(self.spindle(t, k) for k in self.SPINDLES)
            if s:
                d = np.minimum(np.hypot(X - 196, Y - 92), np.hypot(X - 196, Y - 152))
                out = over(out, paint(w[3] * s * np.exp(-(d / 62) ** 2) * (.35 + .65 * (.5 + .5 * np.cos(TAU * (2.6 * t - d / 38)))), rgb("#B8FF30")))
            for k in (*self.KS, *self.taps):
                a = t - k
                if 0 < a < .9:                                                             # it runs over the whole head
                    out = over(out, paint(w[3] * .85 * gauss(X - 10 - 620 * a, 62) * (1 - a / .9), rgb("#F0F2FF")))
        if w[4] > .01:                                                                     # 2 m/s, front to back
            high = .5 + .5 * np.cos(TAU * (.8 * t - (X - 26) / 2000 * .8 - .035 * np.sin(Y / 30)))
            out = over(out, paint(w[4] * (.08 + .80 * high ** 2.2 * (.6 + .5 * noise(t * .3, 7, 1)) * (1 - .30 * (X - 26) / 350)), rgb("#1238FF")))
        if w[5] > .01:
            out = over(out, paint(w[5] * (.10 + .34 * noise(X / 20, Y / 20, t * 4.5) ** 2), rgb("#FF1890")))
            a, b = self.look(t)
            eyes = near([58 + 22 * a] * 2, [94 + 9 * b, 150 + 9 * b], 13).max(1)
            out = cover(out, w[5] * np.clip(eyes, 0, 1), rgb("#FFF0F8"))
        jolt = math.exp(-(t - self.JERK) / .28) if t > self.JERK else 0.0
        morning = w[6] * .55 * np.exp(-np.maximum(392 - X, 0) / 150)
        out = over(np.clip(out, 0, 1), paint(.62 * jolt * np.ones(N), rgb("#E0D8FF")) + paint(morning * IS_KEY, rgb("#FFC070")))
        tint = [rgb(h) for h in ("#FF9820", "#00FFC8", "#7A20FF", "#7A20FF", "#1238FF", "#FF1890", "#FFC070")]
        now = sum(a * b for a, b in zip(w, tint)) / max(sum(w), 1e-6)
        swell = .5 + .5 * math.cos(TAU * .8 * t) if w[4] > .5 else .6
        out[IS_BAR], out[IS_LOGO] = now * .40 * swell, now * (.25 + .60 * swell)
        self.info = "try to sleep normally" if t < 9 else "eyes closed: alpha, at the back of the head" if t < 24 else "you miss a step that is not there" if t > self.JERK and t < 37 else "drifting off" if t < 37 else \
            ("it heard you, and it stays asleep" if self.taps else "spindles. Tap a key, the brain hears it") if t < 63 else "deep: slow waves run from front to back" if t < 87 else \
            "REM. You are late for a math test, and you have no pants on" if t < 109 else "good morning. You slept four hours"
        while self.t0 > t or t - self.t0 > .5:
            self.t0 = t
        n = max(int((t - self.t0) / .008), 1)
        for k in range(1, n + 1):
            x = self.t0 + (t - self.t0) * k / n
            for pen, front in zip(self.pens, (True, False)):
                pen.add((3.4 if front else 10.6) - self.signal(x, front), 30 * (t - self.t0) / n, x)
        self.t0 = t
        lid = np.maximum(self.pens[0].draw(t, 2.2) * (V < 7.4), self.pens[1].draw(t, 2.2) * (V > 6.6))
        for a, _, word_ in self.STAGES:
            if word_ and 0 < t - a - .6 < 2.4:
                say = there(t, a + .6, a + 3.0, .3)
                lid = lid * (1 - .9 * say) + say * big(word_, "impact", 12, .95)
        if t > 110:
            lid = lines("GOOD", "MORNING", gain=.9 * there(t, 110, 115.6))
        return out, np.clip(lid, 0, 1)


# ---- nerve and muscle -------------------------------------------------------------------------------------
class Emg(Glow):
    """Two parts, like the real appointment: three zaps on the wrist, then a needle in the muscle and somebody who says "relax"."""
    keys = True
    name, tag, accent, solo = "EMG", "three zaps, then the needle. Relax. Now push. Type harder and more of the muscle joins in", rgb("#FFE060"), True
    LOOP, NEEDLE, ZAPS, WRIST = 90.0, 27.0, ((3.5, .40), (11.0, .70), (18.5, 1.0)), 268.0
    PLAN = ((27, 0), (34, 0), (35.5, .17), (46, .17), (48, .52), (58, .52), (60, 1), (71.5, 1), (72.2, 0), (90, 0))
    JOIN = np.array([.03, .12, .24, .38, .52, .68])                                         # how hard you have to push before a unit joins
    COLOR = np.array([rgb(h) for h in ("#B00010", "#E00C10", "#FF2A14", "#FF5A28", "#FF9460", "#FFD0B0")])      # small ones are red, slow muscle; the big ones white, fast muscle

    def __init__(self, seed=None):
        super().__init__(seed)
        self.turn, self.real, self.fired = self.rng.random(6), self.rng.random(6), [deque(maxlen=9) for _ in range(6)]
        self.work, self.lo, self.hi, self.pen = 0.0, np.full(LW, 7.0), np.full(LW, 7.0), 0.0
        self.unit = np.clip(ROW - 1, 0, 5)

    def step(self, c):
        self.work = min(self.work + .11 * len(c.hits), 1) * math.exp(-c.dt / 1.6)
        return super().step(c)

    def effort(self, t):
        return max(float(np.interp(t, *np.array(self.PLAN, float).T)), self.work if t > self.NEEDLE else 0)

    def zap(self, t):
        """Seconds since the last zap, and how strong it was. A second is 1/60 of a second."""
        past = [(t - a, p) for a, p in self.ZAPS if t >= a]
        return past[-1] if past and t < self.NEEDLE else (99.0, 0.0)

    def draw(self, t, c):
        t %= self.LOOP
        if t < self.NEEDLE:
            return self.shock(t)
        e, slow = self.effort(t), 5.0
        rate = np.where(e > self.JOIN, 6 + 21 * (e - self.JOIN), 0)
        self.turn += rate / slow * self.dt
        for k in np.flatnonzero(self.turn >= 1):
            self.turn[k] %= 1
            self.fired[k].append(t)
        far = np.abs(X - 201)
        glow = np.zeros(N)
        for k in range(6):
            mine = self.unit == k
            for at in self.fired[k]:
                a = t - at
                if 0 <= a < .75:                                                           # from the middle to both ends
                    glow[mine] = np.maximum(glow[mine], (gauss(far[mine] - 330 * a, 17) + .45 * gauss(far[mine] - 330 * a + 26, 20)) * (1 - .35 * a))
        size = .58 + .42 * self.unit / 5
        tint = self.COLOR[self.unit]
        rest = .055 + .035 * noise(X / 26, Y / 7, t * .25)
        out = tint * (rest + .10 * e * (e > self.JOIN[self.unit]))[:, None] * IS_KEY[:, None]
        out = cover(out, np.clip(glow * size, 0, 1) * IS_KEY, tint)
        needle, _ = to_line(X, Y, 201, 122, 268, 50)                                       # it hurts less than it looks
        out = over(np.clip(out, 0, 1), paint(.20 * gauss(needle, 7) * IS_KEY, rgb("#C8E0FF")))
        out[IS_BAR] = rgb("#FF3018") * (.10 + .65 * e)
        out[IS_LOGO] = rgb("#FF3018") * (.10 + .85 * e)
        self.info = "you are the muscle now" if self.work > .12 else "relax" if t < 35 else "just a little. One small unit, all alone" if t < 47 else "more. Bigger ones join in" if t < 59 else \
            "all you have" if t < 72 else "and relax" if t < 81 else "you did great"
        # what the needle hears, at full speed: every unit has its own size
        n = 46 * self.dt
        old, self.pen = int(self.pen), self.pen + n
        for k in range(old + 1, int(self.pen) + 1):
            i = k % LW
            self.real += rate / 46
            hit = np.flatnonzero(self.real >= 1)
            self.real %= 1
            up = max((.9 + 1.05 * h * (.8 + .4 * self.rng.random()) for h in hit), default=.10 * self.rng.random())
            self.lo[i], self.hi[i] = 7 - up, 7 + up * (.55 + .4 * self.rng.random())
        ahead = (np.arange(LW) - int(self.pen)) % LW
        lid = np.clip(1.1 - np.maximum(np.maximum(self.lo - V, V - self.hi), 0) * 1.2, 0, 1) * (.95 - .5 * (LW - ahead) / LW) * (ahead > 3)
        for a, text in ((27.6, ("RELAX",)), (35.2, ("JUST A", "LITTLE")), (47.4, ("MORE",)), (59.3, ("ALL YOU", "HAVE")), (72, ("RELAX",)), (82, ("ALL", "DONE"))):
            say = there(t, a, a + (2.2 if a < 82 else 7), .25)
            if say:
                lid = lid * (1 - .92 * say) + say * lines(*text, gain=.95)
        return out, np.clip(lid, 0, 1)

    def shock(self, t):
        a, power = self.zap(t)
        ms = a * 1000 / 60
        nerve = np.exp(-(np.abs(Y - 122) / 15) ** 2) * (X < 312) * IS_KEY
        hand = IS_KEY & (X > 310)
        out = paint(.07 * nerve + .05 * hand + .012, rgb("#FFB040"))
        speed = (self.WRIST - 36) / 11.0                                                   # mm of board in a millisecond: 11 ms up to the spine
        if ms < 60:
            up = self.WRIST - speed * ms
            back = 36 + speed * (ms - 12)
            volley = gauss(X - up, 15) * (ms < 11) + gauss(X - self.WRIST - 20 * ms, 13) * (ms < 4)
            answer = gauss(X - back, 13) * .75 * (12 < ms < 24.5) * (power == 1)
            out = cover(out, np.clip(power * volley + answer, 0, 1) * nerve, rgb("#FFF4B0"))
            spine = math.exp(-((ms - 11.6) / 2.2) ** 2) * (IS_KEY & (X < 50))
            out = cover(out, power * .9 * spine, rgb("#40C8FF"))
            m = float(ease((ms - 3.2) / 1.0)) * math.exp(-max(ms - 4.2, 0) / 5.5)
            f = float(ease((ms - 25.7) / 1.0)) * math.exp(-max(ms - 26.7, 0) / 3.5) * .45 * (power == 1)
            out = cover(out, np.clip(hand * (power * m + f), 0, 1), rgb("#FF2A20"))
            zap = math.exp(-a / .13) * power
            out = over(np.clip(out, 0, 1), paint(np.clip(zap * (1.1 * np.exp(-np.hypot(X - self.WRIST, Y - 122) / 46) + .22), 0, 1), rgb("#D8ECFF")))
        soon = min((s - t for s, _ in self.ZAPS if s > t), default=9)
        wait = max(1 - soon / 1.6, 0) * (.5 + .5 * math.sin(t * 9))
        out[IS_BAR] = rgb("#40A0FF") * (.12 + .35 * wait) + rgb("#D8ECFF") * .8 * math.exp(-a / .13) * power
        out[IS_LOGO] = rgb("#D8ECFF") * min(.12 + .5 * wait + math.exp(-a / .3) * power, 1)
        self.info = "you will feel a little snap" if t < 3.5 or soon < 1.6 else "zap" if ms < 3 else "the thumb jumps by itself" if ms < 12 else "it also ran up to the spine, and here it comes back" if power == 1 and ms < 40 else \
            "one more" if t < 18 else "now the needle"
        if a < .42:
            return out, 1 - big("ZAP", "impact", 13) if a < .12 else big("ZAP", "impact", 13, .95)
        if ms > 52:
            return out, lines("LITTLE", "SNAP", gain=.85 * there(t, .6, 3.4)) if t < 3.5 else .3 * (np.abs(V - 7) < .5)
        u = np.arange(LW)
        x = (u - 7) / 1.2                                                                  # milliseconds, left to right
        wave = power * 5.6 * (np.exp(-((x - 5.6) / 1.5) ** 2) - .62 * np.exp(-((x - 9.4) / 2.2) ** 2)) + (power == 1) * 1.8 * (np.exp(-((x - 27.8) / 1.1) ** 2) - .6 * np.exp(-((x - 30.3) / 1.4) ** 2))
        y = 7 - wave
        lo, hi = np.minimum(y, np.roll(y, 1)), np.maximum(y, np.roll(y, 1))
        return out, np.clip(1.1 - np.maximum(np.maximum(lo - V, V - hi), 0) * 1.2, 0, 1) * (x < ms) * .95


# ---- 2:07 a.m. --------------------------------------------------------------------------------------------
class StubbedToe(Glow):
    """In the dark, barefoot, and there is the corner of the bed. Touch is there at once. Then you know what is coming, because it walks."""
    name, tag, accent, LOOP = "STUBBED TOE 2AM", "touch arrives at once, sharp pain a blink later, and the dull one walks to your brain. You can wait for it", rgb("#FF2418"), 72.0
    HIT, REPLAY, AGAIN, LONG = 11.4, 27.0, 60.0, 2100.0
    SPEED = dict(touch=55000.0, sharp=15000.0, dull=1200.0)                                # mm a second, all real
    TOE = (317.0, 169.0)

    def __init__(self, seed=None):
        super().__init__(seed)
        r = np.clip(6 - ROW, 0, 5)                                                         # rows from the bottom up, and every other one runs the other way: toe to head
        self.s = np.where(IS_KEY, r * 350 + np.where(r % 2 == 0, 376 - X, X - 26), 9e9)
        self.s = np.where(IS_KEY & (ROW == 0), 1990.0, self.s)

    def pulses(self, a, slow=1.0):
        """What is on the way, a seconds after it happened: one level for every key and kind."""
        got = {}
        for kind, tail in (("touch", .10), ("sharp", .30), ("dull", .55)):
            v = self.SPEED[kind] / slow
            late = a - self.s / v
            got[kind] = np.where((late > 0) & (self.s < 9e8), np.exp(-np.maximum(late, 0) / (tail * (slow ** .55))), np.exp(-(np.minimum(late, 0) * v / 14) ** 2)) * (a > 0)
        return got

    def feet(self, t, start, x0, x1, steps):
        out = np.zeros(N)
        for k in range(steps):
            a = t - start - .95 * k
            if a > 0:
                x = x0 + (x1 - x0) * k / max(steps - 1, 1)
                out = np.maximum(out, near(x, 154 if k % 2 else 170, 15)[:, 0] * math.exp(-a / .55) * min(a / .06, 1))
        return out * IS_KEY

    def draw(self, t, c):
        t %= self.LOOP
        out = paint(.018 + .012 * noise(X / 60, Y / 40, t / 8), rgb("#3050FF"))
        out = over(out, paint(.42 * np.exp(-np.hypot((X - 30) / 1.6, Y - 172) / 26) * IS_KEY, rgb("#FFB060")))        # light under the bathroom door
        out[int(key_at(366, 78))] = rgb("#10FF40") * (.9 * (t % 9 < .12) + .05)             # the smoke detector
        step = self.feet(t, .8, 60, 296, 11) if t < 20 else self.feet(t, self.AGAIN - 9.8, 60, 296, 10)
        hit = t - self.HIT if t < self.REPLAY else t - self.AGAIN if t > self.AGAIN else -1
        out = over(out, paint(step * .55 * (hit < 0), rgb("#90A8FF")))
        slow, again = 12.0, self.REPLAY + 1.4 < t < 53
        a = t - self.REPLAY - 1.4 if again else hit
        pain = 0.0
        if a > 0:
            p = self.pulses(a, slow if again else 1.0)
            out = cover(out, .85 * p["touch"] * (1 if again else math.exp(-a / .25)), rgb("#40A0FF"))
            out = cover(out, .95 * p["sharp"] * (1 if again else math.exp(-a / .9)), rgb("#FFE020"))
            out = cover(out, .95 * p["dull"], rgb("#FF1408"))
            home = a - self.LONG / self.SPEED["dull"] * (slow if again else 1)
            if home > 0 and not again:                                                     # and there it is
                beat = math.exp(-((home * 1.55) % 1) * 2.6)
                pain = math.exp(-home / 5.0) * (.40 + .60 * beat)
                out = cover(out, np.clip(pain * (.55 + .55 * np.exp(-np.hypot(X - self.TOE[0], Y - self.TOE[1]) / 120)), 0, 1) * (IS_KEY | IS_BAR), rgb("#FF0A04"))
            bang = math.exp(-a / (.10 if not again else .5))
            out = over(np.clip(out, 0, 1), paint(np.clip(bang * (1.1 * np.exp(-np.hypot(X - self.TOE[0], Y - self.TOE[1]) / 42) + .30 * (not again)), 0, 1), rgb("#FFFFFF")))
        out[IS_BAR] = np.maximum(out[IS_BAR], rgb("#3050FF") * .06)
        out[IS_LOGO] = rgb("#FF1408") * (.06 + .94 * pain) if a > 0 else rgb("#FF3010") * (.35 + .1 * (t % 2 < 1))      # the alarm clock
        mark = 0.0 if a < 0 else a
        clock_ = big("2:07" if t < 40 else "2:11", "highway", 11, .55)
        if hit < 0 and not again:
            self.info = "you know the way. No need for a light" if t < self.HIT else "nobody woke up" if t < self.REPLAY else "again, twelve times slower" if t < self.AGAIN - 7 else "and now back to bed"
            lid = clock_ if t < self.HIT or t > 53.5 else lines("AGAIN,", "SLOWLY", gain=.9)
        elif again:
            say = (("TOUCH", "123 MPH"), ("SHARP", "34 MPH"), ("DULL", "2.7 MPH"), ("STILL", "WALKING"), ("AND...", ""))[0 if mark < 1.2 else 1 if mark < 4.4 else 2 if mark < 10 else 3 if mark < 18 else 4]
            self.info = dict(TOUCH="blue: touch. 123 miles an hour", SHARP="yellow: the sharp one. 34 miles an hour", DULL="red: the dull one. 2.7 miles an hour. It walks").get(say[0], "it takes the same way as the others, on foot")
            lid = lines(*say, gain=.92)
        else:
            first = t < self.REPLAY
            wait = self.LONG / self.SPEED["dull"]
            self.info = "THUD" if mark < .4 else "wait for it" if mark < wait else ("there it is" if first else "same corner. Other foot") if mark < wait + 4 else "you make no sound. Everybody is asleep"
            if mark < .36:
                word_ = big("THUD", "impact", 13)
                lid = 1 - word_ if mark < .10 else word_
            elif mark < wait:
                lid = lines("WAIT", "FOR IT", gain=.9) if first else lines("OH", "NO", gain=.9)
            elif mark < wait + 3.6:
                lid = big("#@%&!", "impact", 12, .45 + .55 * min(pain * 1.4, 1)) if first else lines("OTHER", "FOOT", gain=.45 + .55 * min(pain * 1.4, 1))
            else:
                lid = big("SHHH", "impact", 11, .7 * there(mark, wait + 3.6, wait + 8.4))
        return out, np.clip(lid, 0, 1)


# ---- please do not ask ------------------------------------------------------------------------------------
class EightDifficult(Glow):
    """The name is what the dice said. Everything else happened to everybody you know."""
    name, tag, accent, LOOP = "EIGHT DIFFICULT", "do not ask about the name, it was dice. 250 million start and nobody asks for directions", rgb("#C8E4FF"), 100.0
    EGG, IN, WAVES = (330.0, 122.0), 58.0, (58.0, 60.4, 62.8, 65.2)
    SPLIT = (68.0, 72.0, 76.0, 80.0)

    def __init__(self, seed=None):
        super().__init__(seed)
        r, n = self.rng, 46
        self.x0, self.y0, self.v = r.uniform(0, 460, n), r.uniform(58, 176, n), r.uniform(34, 62, n)
        self.lost = np.where(np.arange(n) % 6 == 5, -1.0, 1.0)                              # some of them go the other way, very sure of themselves
        self.beat, self.turn, self.place = r.uniform(4, 7, n), r.uniform(0, TAU, n), np.linspace(-1.35, 1.35, 10)[r.permutation(10)]
        self.u0, self.v0, self.w = r.uniform(0, 96, 11), np.linspace(1.4, 12.6, 11)[r.permutation(11)], r.uniform(7, 12, 11)
        g = np.arange(16)
        self.cell = np.stack([np.sqrt((g + .5) / 16) * np.cos(2.39996 * g), np.sqrt((g + .5) / 16) * np.sin(2.39996 * g)])

    def swim(self, t):
        """Where everybody is on the keys, and who is still in it."""
        x = (self.x0 + self.lost * self.v * t) % 460 - 30
        y = self.y0 + 7 * np.sin(self.beat * t + self.turn)
        left = float(np.interp(t, (0, 9, 24, 40, 48), (46, 40, 22, 12, 10)))
        on = np.clip(left - np.arange(46) + .5, 0, 1) * min(t / 1.5, 1)
        k = float(ease((t - 44) / 7))                                                      # the last ten find it
        if k > 0:
            ex, _ = self.egg(t)
            a = math.pi + self.place
            rim = 47 + 3 * np.sin(5 * t + self.turn[:10])
            x[:10] = x[:10] * (1 - k) + (ex + rim * np.cos(a)) * k
            y[:10] = y[:10] * (1 - k) + (122 + .82 * rim * np.sin(a)) * k
        if t > self.IN:                                                                    # one is in. The others can go home
            q = span(t, self.IN, self.IN + 6)
            x[:10] -= 150 * q * q
            on[1:10] *= 1 - q
            on[0] = 0
            on[10:] = 0
        return x, y, on

    def egg(self, t):
        go = float(ease((t - 63) / 5))
        return 460 - 130 * float(ease((t - 40) / 7)) - 129 * go, float(ease((t - 40) / 6))

    def draw(self, t, c):
        t %= self.LOOP
        end = 1 - float(ease((t - 97) / 3))
        warm = .10 + .13 * fbm(X / 70 - t * .05, Y / 50, t / 12)
        out = paint(warm * end, rgb("#FF1048"))
        x, y, on = self.swim(t)
        ex, there_ = self.egg(t)
        r = np.hypot(X - ex, (Y - 122) * 1.12)
        grown = float(ease((t - 66) / 3))
        if there_ and grown < 1:
            hard = float(ease((t - self.IN) / .5))
            out = cover(out, there_ * (1 - grown) * np.clip(disc(r, 30, 9) * (.72 + .10 * math.sin(t * 1.3)), 0, 1), rgb("#FFB838"))
            out = cover(out, there_ * (1 - grown) * .75 * gauss(r - 38, 7) * (.45 + .55 * hard), rgb("#FFE8B0") * (1 - hard) + rgb("#FF5A10") * hard)
        if t < 66:
            tail = near(x - 13 * self.lost, y - 5 * np.sin(self.beat * t + self.turn - 1.2), 7.5) * on * .30
            head = near(x, y, 7.5) * on * .95
            out = cover(np.clip(out, 0, 1), np.clip(np.maximum(head, tail).max(1), 0, 1) * IS_KEY, rgb("#DCEBFF"))
        spark = 0.0
        for k, at in enumerate(self.WAVES):                                                # zinc
            a = t - at
            if 0 < a < 2.4:
                power = (1.0, .62, .42, .28)[k]
                spark = max(spark, power * math.exp(-a / .35))
                glow = power * (math.exp(-a / .30) * np.exp(-r / 80) + .75 * math.exp(-a / .75) * gauss(r - 34 - 150 * a, 26))
                out = over(np.clip(out, 0, 1), paint(np.clip(glow, 0, 1), rgb("#70FFD8")))
        heart = 0.0
        if grown:                                                                          # one, two, four, eight, sixteen
            count = 1 + sum(float(ease((t - s) / 1.4)) * 2 ** k for k, s in enumerate(self.SPLIT))
            shown = np.clip(count - np.arange(16), 0, 1)
            wide = 12 + 32 * min(math.log2(max(count, 1)) / 4, 1)
            px, py = 201 + self.cell[0] * wide * 1.35 * (count > 1.01), 122 + self.cell[1] * wide * .95 * (count > 1.01)
            size = 22 / max(count, 1) ** .22
            body = (near(px, py, size) * shown).max(1)
            old = float(ease((t - 85) / 3))
            out = cover(np.clip(out, 0, 1), np.clip(body * grown * end * (.92 - .55 * old), 0, 1) * IS_KEY, rgb("#FFB070"))
            if old:                                                                        # six weeks
                q = (t * 1.85) % 1
                heart = (math.exp(-q / .13) + .55 * math.exp(-((q - .24) / .09) ** 2)) * old * end
                out = cover(out, np.clip(heart, 0, 1) * near(201, 122, 27)[:, 0] * IS_KEY, rgb("#FF1430"))
        out[IS_BAR] = rgb("#FF1048") * (.22 * end + .5 * min(heart, 1)) + rgb("#70FFD8") * .8 * spark
        out[IS_LOGO] = np.clip(rgb("#FFB838") * (.15 + .4 * there_) * end * (heart == 0) + rgb("#70FFD8") * spark + rgb("#FF1430") * min(heart, 1), 0, 1)
        self.info = "250 million of them, and nobody asks for directions" if t < 13 else "a few are going the wrong way. Very fast" if t < 27 else "a few hundred left" if t < 42 else "there it is" if t < 52 else \
            "who is it going to be" if t < self.IN else "one is in, and the egg lets go of billions of zinc atoms. In the lab, with a dye, that is a flash" if t < 66 else "one becomes two" if t < 72 else "and four, and eight" if t < 84 else "six weeks later" if t < 91 else "hi"
        if t < self.IN + .16 and t > self.IN:
            return out, np.ones((LH, LW))
        if t > self.IN:
            if t < 67:
                return out, lines("NO", "VACANCY", gain=.95 * there(t, 59, 66.6))
            if t < 86:
                return out, big(str(1 + sum(2 ** k * (t > s) for k, s in enumerate(self.SPLIT))), "impact", 13, .95 * there(t, 67, 86))
            word_ = big("HI", "impact", 13, .95 * there(t, 90.5, 98, 1.2))
            return out, np.maximum(word_, .85 * min(heart, 1) * (t < 90.5) * gauss(np.hypot((U - 33.5) / 1.3, V - 7), 3.4))
        lid = NOTHING.copy()
        many = int(np.interp(t, (0, 12, 30, 46), (11, 11, 7, 5)))
        u = (self.u0 + (7 + self.w) * t) % 96 - 12
        for k in range(many):
            wave = np.arange(1, 10)
            tu, tv = u[k] - 1.2 - wave, self.v0[k] + .16 * wave * np.sin(.95 * wave - 13 * t + 3 * k)
            i, j = np.rint(tu).astype(int), np.rint(tv).astype(int)
            ok = (i >= 0) & (i < LW) & (j >= 0) & (j < LH)
            lid[j[ok], i[ok]] = np.maximum(lid[j[ok], i[ok]], .62 - .045 * wave[ok])
            lid = np.maximum(lid, .95 * gauss(np.hypot((U - u[k]) / 1.45, V - self.v0[k]), 1.15))
        if t > 46:
            lid = np.maximum(lid, disc(np.hypot(U - 78 + 16 * float(ease((t - 46) / 6)), V - 6), 13, 1.5) * .8)
        for a, b, text in ((1.2, 6.0, "250|MILLION"), (17, 21, "1,000,000"), (30, 34, "300"), (41, 44.6, "10")):
            say = there(t, a, b)
            if say:
                lid = lid * (1 - .93 * say) + say * (lines(*text.split("|"), gain=.95) if len(text) > 4 else big(text, "impact", 12, .95))
        return out, np.clip(lid, 0, 1)


# ---- 1:30 a.m. --------------------------------------------------------------------------------------------
class ChampagneRoom(Glow):
    """A red curtain and a gold rope. A clear stage lit from inside, chrome, and dollar bills. Then late purple. Then somebody turns the lights on."""
    name, tag, accent, LOOP, hears = "CHAMPAGNE ROOM", "velvet rope, clear platforms, after hours. Then the lights go up and somebody sweeps up the ones", rgb("#FF4DA6"), 108.0, True
    PINK, PURPLE, TEAL, GOLD, HOT = map(rgb, ("#FF2E8C", "#9A30FF", "#10E8C0", "#FFB030", "#FF1070"))
    GLASS = art("###########", ".#.......#.", "..#..+..#..", "...#+++#...", "....###....", ".....#.....", ".....#.....", ".....#.....", ".....#.....", "...#####...")

    def __init__(self, seed=None):
        super().__init__(seed)
        r = self.rng
        self.beat = Beat(104)
        self.bx, self.by, self.bv, self.bw = r.uniform(30, 372, 24), r.uniform(0, 1, 24), r.uniform(.17, .30, 24), r.uniform(0, TAU, 24)
        self.dots = r.uniform(0, 1, (2, 14))
        self.floor = r.random(N) * IS_KEY
        ring = np.hypot((X - 201) / 152, (Y - 128) / 46)
        self.stage, self.inside, self.round = np.exp(-((ring - 1) / .16) ** 2) * IS_KEY, np.clip((1 - ring) / .2, 0, 1) * IS_KEY, np.arctan2(Y - 128, (X - 201) / 3)
        posts = np.array([64., 201, 338])
        self.post = (np.abs(X[:, None] - posts) < 10).any(1) & (Y > 105) & IS_KEY
        k = np.clip((X - 64) / 137, 0, 2)
        self.rope = gauss(Y - 122 - 26 * 4 * (k % 1) * (1 - k % 1), 9.5) * (X > 64) * (X < 338) * IS_KEY

    def step(self, c):
        self.beat.step(c)
        return super().step(c)

    def draw(self, t, c):
        t %= self.LOOP
        hit, big_ = self.beat.env(.16), self.beat.n % 2 == 0
        out, lid = np.zeros((N, 3)), NOTHING.copy()
        if t < 22:                                                                         # Velvet Rope
            open_ = float(ease((t - 17.5) / 3.8))
            sway = X + 5 * np.sin(t * .6 + X / 70) + 60 * open_ * np.sign(X - 201)
            fold = (.5 + .5 * np.sin(sway / 6.4)) ** 1.6
            cloth = paint((.12 + .56 * fold) * (.72 + .28 * np.clip((176 - Y) / 110, 0, 1)) * float(ease(t / 1.6)), rgb("#E00828"))
            shut = np.clip((np.abs(X - 201) - 215 * open_) / 14 + .5, 0, 1) if open_ else np.ones(N)
            out = paint(self.stage * .55 * open_ + .10 * self.inside * open_, self.PINK) * (1 - shut[:, None]) + cloth * shut[:, None]
            rope = 1 - float(ease((t - 14.5) / 1.6))
            out = cover(out, np.clip(self.rope * 1.25, 0, 1) * rope, rgb("#FF4468"))
            out = cover(out, np.where(self.post, (.80 + .2 * np.sin(t * 1.4 + Y / 9)) * (1 - open_), 0), self.GOLD)
            out[IS_BAR], out[IS_LOGO] = self.GOLD * .30, self.GOLD * (.45 + .25 * hit)
            self.info = "name?" if t < 6 else "you are on the list" if t < 14 else "the rope goes down"
            lid = lines("NAME?", gain=.9 * there(t, 1, 6)) if t < 6.2 else lines("YOU ARE ON", "THE LIST", gain=.9 * there(t, 6.6, 13.5)) if t < 13.6 else \
                np.maximum(.75 * gauss(V - 2 - 8 * (1 - ((U - 33.5) / 33) ** 2) * (1 - .9 * span(t, 14.5, 16)), .9), 0) * there(t, 13.8, 18)
        elif t < 64:                                                                       # Clear Platforms: acrylic stage, pink light, black void
            run = (.5 + .5 * np.cos(self.round * 3 - t * 2.4)) ** 2
            out = paint(self.stage * (.50 + .30 * run + .20 * hit) + self.inside * (.10 + .22 * hit * big_), self.PINK)
            sx, sy = (self.dots[0] * 420 + t * (13 + 9 * self.dots[1])) % 420 - 9, 58 + self.dots[1] * 118      # the mirror ball
            out = over(np.clip(out, 0, 1), paint(np.clip(near(sx, sy, 8).max(1) * .55, 0, 1) * IS_KEY, self.TEAL))
            pole = np.abs(X - 201) < 10.5
            shine = (.5 + .5 * np.cos(Y / 8.5 - t * 3.4)) ** 2
            out[pole & IS_KEY] = (paint(.30 + .70 * shine, rgb("#F4F6FF")) * .85 + paint(.35 * (1 - shine), self.PINK))[pole & IS_KEY]      # the chrome does the talking
            rain = there(t, 33, 62.5, 2.5)
            if rain:
                y = 48 + (self.by + t * self.bv) % 1 * 140
                x = self.bx + 15 * np.sin(t * 2.1 + self.bw)
                flat = .45 + .55 * np.abs(np.sin(t * 3.1 + self.bw * 2))                   # they tumble
                out = cover(np.clip(out, 0, 1), rain * np.clip((near(x, y, 8.5) * flat).max(1), 0, 1) * IS_KEY, rgb("#18F050"))
            pile = np.clip((Y - 186 + 30 * span(t, 35, 62)) / 8, 0, 1) * (self.floor > .25) * IS_KEY
            out = cover(np.clip(out, 0, 1), .85 * pile, rgb("#0CB038"))
            out[IS_BAR], out[IS_LOGO] = self.PINK * (.25 + .60 * hit), self.PINK * (.35 + .65 * hit)
            self.info = "the DJ thinks this is a stadium" if t < 33 else "it rains ones" if t < 48 else "tip your bartender"
            bars = np.zeros(LW)
            for k in range(11):
                bars[4 + 6 * k:9 + 6 * k] = .25 + .75 * noise(t * 3 + k, k * 5, 1) * (.45 + .55 * hit)
            lid = np.where(V > 13.5 - 12 * bars, .30 + .30 * hit, 0) * (bars > 0) * (U > 3)
            for a, b, text in ((22.5, 25, "COMING TO"), (25, 27.4, "THE STAGE"), (27.6, 32.5, "DESTINY"), (39, 43.5, "TWO|FOR ONE"), (50, 52.4, "TIP YOUR"), (52.4, 55.4, "BARTENDER")):
                say = there(t, a, b, .3)
                if say:
                    lid = lid * (1 - .95 * say) + say * lines(*text.split("|"), gain=.75 + .25 * hit if text == "DESTINY" else .95)
        elif t < 87:                                                                       # After Hours: dim purple, late-bar neon
            on = there(t, 64, 87.2, 1.4)
            smoke = fbm(X / 80 - t * .06, Y / 46, t / 9)
            out = paint(on * (.10 + .42 * smoke), self.PURPLE)
            buzz = .72 + .28 * (noise(t * 13, 2, 2) > .30)
            tube = gauss(Y - 78 - 5 * np.sin(X / 38), 8.5) * IS_KEY
            out = cover(np.clip(out, 0, 1), on * tube * buzz * .95, self.HOT)
            out = over(out, paint(on * .26 * np.exp(-np.abs(Y - 78) / 26) * IS_KEY, self.HOT))
            left = np.where((self.floor > .55) & (Y > 140), .30 * on, 0)
            out = cover(np.clip(out, 0, 1), left, rgb("#0CB038"))
            out[IS_BAR], out[IS_LOGO] = self.PURPLE * .42 * on, self.HOT * .75 * buzz * on
            self.info = "last call" if t < 73 else "is a suggestion"
            lid = stamp(NOTHING.copy(), self.GLASS, 28, 2, .85 * buzz * there(t, 80, 87)) if t > 80 else lines("LAST", "CALL", gain=.9 * there(t, 66, 72.5)) if t < 73 else lines("IS A", gain=.9 * there(t, 73.2, 75)) if t < 75 else stamp(NOTHING.copy(), sign("SUGGESTION"), 5, 0, .95 * there(t, 75, 79.8))
        else:                                                                              # the lights
            up = 0.0 if t < 87.6 else .55 if t < 87.74 else .16 if t < 88.35 else 1.0       # an old tube: it tries once, then it is on
            up *= 1 - float(ease((t - 104.6) / .25))
            out = paint(up * (.50 + .05 * noise(X / 30, Y / 30, 2)), rgb("#E8FFE4")) * IS_KEY[:, None]
            broom = -20 + 44 * max(t - 91, 0)
            lying = (self.floor > .52) & (X > broom)
            out[lying] = rgb("#0CD040") * .80 * up
            swept = min(max(broom, 0) / 380, 1)
            out = cover(out, up * np.clip(gauss(X - broom - 16, 15) * swept * 1.4, 0, 1) * IS_KEY * (broom < 400), rgb("#0CD040"))
            out = cover(out, up * .8 * gauss(X - broom, 6) * IS_KEY, rgb("#C08030"))
            out[IS_BAR], out[IS_LOGO] = rgb("#E8FFE4") * .30 * up, rgb("#E8FFE4") * .40 * up
            self.info = "and somebody turns the lights on" if t < 91 else "one guy with a broom sweeps up the ones" if t < 101 else "same time tomorrow"
            count = int(312 * min(swept, 1))
            lid = lines("GOOD", "NIGHT", gain=.95 * there(t, 101.5, 107)) if t > 101.3 else big(f"${count}", "highway", 12, .95) if t > 91 else np.full((LH, LW), .55 * up)
        return np.clip(out, 0, 1), np.clip(lid, 0, 1)


BODY = (Qrst, BrainWaves, Emg, StubbedToe, EightDifficult, ChampagneRoom)
