"""Heart, brain, nerves and the rest: do the numbers match the ones in the book?"""
import numpy as np
import pytest
from lights import geometry as g
from lights.shows import SCENES
from lights.shows.body import BrainWaves, ChampagneRoom, EightDifficult, Emg, Qrst, StubbedToe, Sweep
from tests.test_signal import KEYS, at, tick


# ---- the heart --------------------------------------------------------------------------------------------
def test_the_wave_crosses_the_heart_in_the_right_order():
    s = Qrst(1); lead = np.array([s.lead(x, False) for x in range(800)]); peak = {k: lead[a:b] for k, a, b in (("P", 30, 110), ("Q", 160, 182), ("R", 185, 212), ("S", 214, 240), ("T", 360, 560))}
    assert max(peak["R"]) > 3 * max(peak["T"]) > 4 * max(peak["P"]) > 0 and min(peak["Q"]) < 0 and min(peak["S"]) < min(peak["Q"])
    a, v = s.on[s.atria], s.on[s.vent]; assert a.max() < 120 and 160 < v.min() and v.max() - v.min() < 100                  # atria, a pause, and the big half inside a QRS
    assert 40 < v.min() - a.max() < 120 and s.wire[s.wire < 9e8].max() < v.min() + 2 and (s.off[s.vent] > 380).all()         # the fast line gets there before the muscle
    first, last = s.on[s.vent].argmin(), s.on[s.vent].argmax(); assert s.off[s.vent][first] > s.off[s.vent][last]            # the last to start are the first to let go


def test_his_normal_beats_go_right_through_the_alarm():
    s, beats, was = Qrst(1), [], 0.0
    for n in range(9200):
        t = n * .01; tick(s, t)
        if s.tau < was: beats.append(t)
        was = s.tau
    b = np.array(beats); inside = b[(b > 45) & (b < 63)]; assert 15 <= len(inside) <= 21 and np.diff(inside).max() < 1.1                 # 62 a minute, asleep, whatever the monitor says
    early = [np.diff(b)[np.flatnonzero(b[1:] > x)[0]] for x in (22, 35.5)]; after = [np.diff(b)[np.flatnonzero(b[1:] > x)[0] + 1] for x in (22, 35.5)]
    assert max(early) < .7 and min(after) > 1.2                                                                             # one comes early, and then the pause


def test_typing_makes_it_race():
    def rate(keys):
        s, n_, was = Qrst(2), 0, 0.0
        for n in range(5000):
            tick(s, n * .01, hits=[40] if keys and n % 12 == 0 else ()); n_ += n > 1000 and s.tau < was; was = s.tau         # the first nine seconds are slow motion
        return n_ / 40 * 60
    calm, fast = rate(False), rate(True); assert 58 < calm < 66 and 110 < fast < 125


def test_the_trace_is_one_line_without_holes():
    s = Sweep(7.0)
    for n in range(300): s.add(7 + 5 * np.sin(n * .35), .4, n * .01)
    assert (s.hi >= s.lo).all() and all(max(s.lo[k + 1] - s.hi[k], s.lo[k] - s.hi[k + 1]) < 1.01 for k in range(5, 45))       # every column touches the next


# ---- the brain --------------------------------------------------------------------------------------------
def test_every_stage_has_its_own_rhythm():
    s = BrainWaves(1); s.taps = []
    def top(a, b, front, lo=.3):
        x = np.arange(a, b, .005); y = np.array([s.signal(t, front) for t in x]); p = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y)))); f = np.fft.rfftfreq(len(x), .005); return f[f > lo][p[f > lo].argmax()]
    assert top(12, 22, False) == pytest.approx(10, abs=.3) and top(68, 84, True) == pytest.approx(.8, abs=.1)
    k = s.SPINDLES[1]; x = np.arange(k, k + 1.15, .005); assert ((np.diff(np.sign([s.spindle(t, k) * np.sin(2 * np.pi * 13 * t) for t in x])) != 0).sum() / 2) == pytest.approx(13 * 1.15, abs=1.5)
    front, back = (np.std([s.signal(t, f) for t in np.arange(12, 22, .01)]) for f in (True, False)); assert back > 2 * front       # alpha sits at the back


def test_slow_waves_walk_from_front_to_back_at_a_real_speed():
    s = BrainWaves(2); rows = []
    for n in range(500): rows.append(tick(s, 70 + n * .03, .03)[0][KEYS, 2])
    p, x = np.array(rows), g.X[KEYS]; f, b = (p[:, a].mean(1) - p[:, a].mean() for a in (x < 70, x > 340)); lag = max(range(20), key=lambda k: np.dot(f[:len(f) - k], b[k:]))
    assert 1.2 < .30 / max(lag * .03, .01) < 7.5                                                                             # Massimini 2004: 1.2 to 7 m/s


def test_it_hears_you_in_n2_and_only_then():
    for t, hears in ((50.5, True), (75.0, False), (98.0, False)):
        s = BrainWaves(3); tick(s, t); [tick(s, t + .01 * k, hits=[40] if k == 1 else ()) for k in range(1, 8)]; assert bool(s.taps) == hears, t


# ---- nerve and muscle -------------------------------------------------------------------------------------
def test_small_units_first_big_ones_last():
    s, who = Emg(1), {}; assert (np.diff(s.JOIN) > 0).all()
    for n in range(4400):
        t = 27.5 + n * .01; tick(s, t)
        for k in range(6):
            if s.fired[k] and k not in who: who[k] = s.fired[k][0]
    assert sorted(who, key=who.get) == list(range(6)) and who[0] < 38 and who[1] < 46 < who[2] and who[5] > 58
    s = Emg(2); [tick(s, 28 + n * .01) for n in range(300)]; assert not any(s.fired)                                         # relax means relax


def test_the_f_wave_comes_back_from_the_spine():
    s = Emg(3); hand = KEYS & (g.X > 330); a = s.ZAPS[2][0]; ms = np.arange(1, 45, .5); red = np.array([(lambda o: (o[hand, 0] - o[hand, 2]).mean())(s.shock(a + m * .06)[0]) for m in ms])
    m, f = ms[red.argmax()], ms[(ms > 20)][red[ms > 20].argmax()]; assert 3 < m < 6 and 25.5 < f < 28 and red[(ms > 18) & (ms < 24.5)].max() < .15        # 3 ms down, 26 ms the long way round
    spine = KEYS & (g.X < 50); blue = [s.shock(a + m * .06)[0][spine, 2].mean() for m in ms]; assert 10 < ms[int(np.argmax(blue))] < 13


# ---- the toe ----------------------------------------------------------------------------------------------
def test_pain_travels_at_the_real_speed():
    s = StubbedToe(1); head = int(np.where(KEYS, np.where(s.s < 9e8, s.s, -1), -1).argmax()); d = s.s[head] / 1000
    for kind, v in (("touch", 55), ("sharp", 15), ("dull", 1.2)):
        a = np.arange(.001, 2.4, .001); got = np.array([s.pulses(x)[kind][head] for x in a]); assert a[(got > .9).argmax()] == pytest.approx(d / v, rel=.06), kind
    assert 1.6 < s.LONG / s.SPEED["dull"] < 1.9 and 1.9 < d < 2.2                                                            # a toe is about two meters from a head


# ---- please do not ask ------------------------------------------------------------------------------------
def test_one_gets_in_and_the_door_is_locked():
    s = EightDifficult(1); assert s.swim(s.IN + .1)[2][0] == 0 and s.swim(s.IN - .5)[2][:10].min() == 1 and s.swim(66)[2].max() == 0
    dark, flash = (at(s, t)[0][KEYS].mean() for t in (s.IN - .1, s.IN + .06)); assert flash > 2 * dark and s.WAVES[0] == s.IN and len(s.WAVES) == 4       # zinc
    cells = [1 + sum(2 ** k * (t > x) for k, x in enumerate(s.SPLIT)) for t in (67, 70, 74, 78, 83)]; assert cells == [1, 2, 4, 8, 16]
    left = [s.swim(t)[2].sum() for t in (5, 20, 38, 50)]; assert (np.diff(left) < 0).all() and left[-1] == pytest.approx(10, abs=.6) and (s.lost < 0).sum() == 7


# ---- and then the lights go on ----------------------------------------------------------------------------
def test_somebody_sweeps_up_every_dollar():
    s = ChampagneRoom(1); green = lambda o: ((o[KEYS, 1] > .5) & (o[KEYS, 0] < .4)).sum(); before = green(at(s, 90.5)[0]); after = green(at(s, 101.0)[0]); assert before > 30 and after == 0
    assert KEYS.sum() * .9 < (at(s, 90.0)[0][KEYS].max(1) > .4).sum() and at(s, 87.4)[0][KEYS].max() < .35                  # everybody can see everybody
