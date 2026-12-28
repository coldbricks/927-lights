"""Towers and radio: is it what the FAA, the FCC and the physics say it is? And the checks all 25 new scenes share."""
import math
import numpy as np
import pytest
from lights import geometry as g
from lights.inputs import Analyzer
from lights.pixels import Guard, key_at
from lights.shows import SCENES
from lights.shows import body as scenes_body, finally_vr as scenes_finally, signal as scenes_signal
from lights.shows.body import BODY
from lights.shows.finally_vr import FINALLY, Hands
from lights.shows.signal import MORSE, SIGNALS, AmRadio, BaldMountain, FmRadio, GraveyardCab, Harmony, Modulation, TowerLights, bessel, bulb, keyed
from lights.shows.stage import ROW
from tests.test_engine import ctx
from tests.test_stage import band

KEYS, NEW = g.IS_KEY, SIGNALS + BODY + FINALLY
ALL = pytest.mark.parametrize("scene", NEW, ids=lambda s: s.__name__)


def tick(s, t, dt=.01, an=None, hits=(), level=False):
    c = ctx(t, an, hits, level=level); c.real = c.dt = dt
    o, l = s.step(c); return np.clip(o, 0, 1), np.clip(l, 0, 1)


def at(s, t, dt=.01, level=False):
    """The picture at t, for the scenes that only look at the clock."""
    s.frame = 0
    return tick(s, t, dt, level=level)


# ---- all 25 of them ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("bpm", (0, 140))
@ALL
def test_the_flash_guard_has_nothing_to_do(scene, bpm):
    s, r, an, t = scene(5), np.random.default_rng(5), Analyzer(), 0.0; guards = Guard(np.ones((g.N, 3))), Guard(g.LID_MASK)
    while t < scene.LOOP + 1:
        dt = float(np.clip(r.normal(.0104, .0012), .008, .03)); t += dt
        for guard, p in zip(guards, tick(s, t, dt, band(bpm, t, an) if bpm else an)): assert guard(p, dt) is p, t


def test_they_come_first_in_the_panel():
    assert (len(SIGNALS), len(BODY), len(FINALLY)) == (7, 6, 12) and [s.name for s in list(SCENES.values())[:25]] == [s.name for s in NEW] and all(s.info == "" and s.tag for s in NEW)


@ALL
def test_the_logo_has_a_job(scene):
    s, lit = scene(3), []
    for n in range(int(min(scene.LOOP, 90) * 25)): o, _ = tick(s, n * .04, .04); lit.append(o[g.IS_LOGO].max())
    lit = np.array(lit); assert lit.max() > .45 and np.ptp(lit) > .25


@ALL
def test_no_word_loses_a_letter(scene, monkeypatch):
    lost = {}
    def watch(f):
        def w(*a, **k):
            r = f(*a, **k); full = f(*a, **{**k, "gain": 1.0}) if "gain" in k or f.__name__ == "lines" else f(*a[:3], **k)
            lost[a[:4]] = float((full > .5)[~g.LID_MASK].sum() / max((full > .5).sum(), 1)); return r
        return w
    for m in (scenes_signal, scenes_body, scenes_finally):
        for name in ("lines", "big"): monkeypatch.setattr(m, name, watch(getattr(m, name)))
    s = scene(4)
    for n in range(int(scene.LOOP * 10)): tick(s, n * .1, .1)
    assert not {k: v for k, v in lost.items() if v > .045}, "cut off by the edge of the lid"


@ALL
def test_starts_over_without_a_bang(scene):
    s, L = scene(6), scene.LOOP; last = None; step = []
    for n in range(int(1.2 / .01)): o, l = tick(s, L - .6 + n * .01); step.append(np.abs(o - last).mean() if last is not None else 0); last = o
    assert max(step[1:]) < .18                                                                   # UVB-76 gets .17 from its own buzz


def test_only_scenes_that_need_your_keys_get_them():                                             # everything a scene does with your typing goes through c.hits, and the engine only passes that on if it asks
    for s in NEW: assert s.keys == (issubclass(s, Hands) or s.__name__ in ("Qrst", "BrainWaves", "Emg")), s


# ---- bald mountain ----------------------------------------------------------------------------------------
def test_the_mast_is_lit_the_way_the_faa_wants_it():
    s, on = BaldMountain(1), []
    for n in range(1200): on.append(tick(s, 48 + n * .01)[0][s.mast + s.county, 0])
    on = np.array(on); big, dim = on[:, [0, 2, 4]], on[:, [1, 3, 5]]
    assert min(np.corrcoef(big.T)[0]) > .995 and np.ptp(big, 0).min() > .5 and np.ptp(dim, 0).max() < .25               # red beacons all at once, the lights between them steady
    for every in (s.BIG, s.SMALL): assert 27 <= 60 / every <= 33                                # 30 a minute, give or take three
    assert len(set(np.round(ROW[s.mast]))) == 6                                                 # one level for every full row
    white, red = [], []
    for n in range(4000): o = tick(s, n * .01)[0][s.county[0]]; white.append(o.min()); red.append(o[0] - o[2])
    white, red = np.array(white), np.array(red); last, first = np.flatnonzero(white > .7).max() * .01, np.flatnonzero(red > .5); assert 26 < last < 28 and first[first > 2000].min() * .01 - last < 2.4


def test_fog_turns_the_whole_mountain_red():
    s = BaldMountain(2); peak = lambda a: max(tick(s, a + k * .05)[0][KEYS, 0].mean() for k in range(45)); assert peak(85) > 2.2 * peak(50)


def test_the_tower_stands_up_when_the_lid_is_level():
    s = BaldMountain(3); t = 61.2                                                              # the name has gone by, and the fog is not here yet
    while bulb(t, s.BIG) < .97: t += .01
    for level in (True, False):
        s.frame = 0; _, l = tick(s, t, level=level); q = (l > .55) * g.LID_MASK * (g.lid_grid(level)[1] < 12) if level else l
        if level: x = g.LU[(q > 0) & (np.abs(g.LU - s.um) < 2)]; assert len(x) >= 3 and np.ptp(x) <= 1.01


# ---- twelve towers ----------------------------------------------------------------------------------------
def test_twelve_towers_meet_again_every_two_minutes():
    s, t = TowerLights(1), np.arange(0, 120, .005); p = np.array([s.phase(x) for x in t]) / s.size
    rise = ((p[1:] > .5) & (p[:-1] <= .5)).sum(0); assert (rise == s.COUNT).all() and (rise / 2 >= 27).all() and (rise / 2 <= 33).all()
    assert np.allclose(s.phase(0), s.phase(120), atol=.02) and p[(t > .2) & (t < .8)].min(1).max() > .8 and p[(t > 5) & (t < 115)].min(1).max() < .75      # all at once then, and only then


# ---- the cab ----------------------------------------------------------------------------------------------
def test_light_gun_and_beacon_by_the_book():
    s = GraveyardCab(1); assert 24 <= s.SPIN / math.tau * 60 * 2 <= 30                           # AIM 2-1: white and green, 24 to 30 a minute
    def logo(a, b): s.frame = 0; return np.array([tick(s, a + n * .02)[0][g.IS_LOGO][0, 1] for n in range(int((b - a) / .02))])
    blink, steady = logo(60, 65), logo(73, 80.5); assert ((blink[1:] > .5) & (blink[:-1] <= .5)).sum() == 5 and blink.min() < .1 and steady.min() > .9
    o = at(s, 25.0)[0]; x = np.flatnonzero(s.edge & (o.max(1) > .4)); warm = o[x, 2] / o[x, 0]; assert warm[g.X[x] < 200].min() > .5 > .4 > warm[g.X[x] > 210].max()      # white, and amber where it ends
    assert o[s.start].argmax(1).tolist() == [1] * s.start.sum() and o[s.stop].argmax(1).tolist() == [0] * s.stop.sum() and o[s.blue].argmax(1).min() == 2


# ---- medium wave ------------------------------------------------------------------------------------------
def test_miles_and_places_are_real():
    def haversine(a, b):
        p, q, r, s = map(math.radians, (*a, *b)); return 2 * 3958.8 * math.asin(math.sqrt(math.sin((r - p) / 2) ** 2 + math.cos(p) * math.cos(r) * math.sin((s - q) / 2) ** 2))
    from lights.feeds import AIRPORTS
    khz = [c[0] for c in AmRadio.CITIES]; assert khz == sorted(khz) and all(k % 10 == 0 and 540 <= k <= 1700 for k in khz)
    for home in ("ALB", "JFK", "LAX"):
        for _, _, la, lo in AmRadio.CITIES: assert AmRadio.miles(la, lo, AIRPORTS[home]) == pytest.approx(haversine((la, lo), AIRPORTS[home]), abs=.5)
    s = AmRadio(1)
    for (x, y), c in zip(s.at, s.CITIES): i = key_at(x, y); assert s.map[i] and np.hypot(g.X[i] - x, g.Y[i] - y) < 16 and s.land[np.hypot(g.X - x, g.Y - y) < 25].max() > .5, c[1]


def test_by_day_there_is_one_station_and_at_night_the_rest():
    s = AmRadio(2); o = at(s, 1.0)[0]; far = [k for k in range(12) if k != 4]
    lamp = s.dot.argmax(0).tolist(); assert len(set(lamp)) == 12; day = at(s, .6)[0][lamp]; night = at(s, 12.4)[0][lamp]
    assert np.mean([night[k, 0] - night[k, 2] > .1 for k in far]) > .85 and o.max() > .2 and np.abs(day[far, 0] - s.land[[lamp[k] for k in far]] * .36).max() < .2


# ---- very high frequency ----------------------------------------------------------------------------------
def test_no_pilot_no_stereo_and_one_station_at_a_time():
    s = FmRadio(1); _, l = at(s, 15.0); col = lambda l, k: l[:, k].sum(); assert col(l, 19) > 3 * max(col(l, 17), col(l, 21), .1) and tick(s, 15)[0][g.IS_LOGO][0, 0] > .8
    pilot, light, talk = [], [], []
    for n in range(960):
        t = 6 + n * .1; o, l = tick(s, t, .1); a, b, music = s.signals(t); light.append(o[g.IS_LOGO][0, 0]); talk.append(music); pilot.append(a)
    light, talk = np.array(light), np.array(talk); assert light[:150].min() > .8 and light[-200:].max() < .1 and not talk[-200:].any() and talk[:300].all()
    flips = np.abs(np.diff(talk.astype(int))).sum(); assert 3 <= flips <= 40                      # at the edge it jumps back and forth: one or the other, never a mix
    assert np.flatnonzero(light < .1).min() < np.flatnonzero(~talk).min()                         # stereo goes first


# ---- how to put something on a wave -----------------------------------------------------------------------
def test_sidebands_are_the_ones_from_the_book():
    assert abs(bessel(0, 2.4048)) < 1e-4 and bessel(0, 0) == 1 and bessel(1, 1.8412) == pytest.approx(.5819, abs=1e-4)      # Abramowitz and Stegun
    for x in (.5, 2.405, 5.3): assert sum(bessel(n, x) ** 2 for n in range(-20, 21)) == pytest.approx(1)      # bending the pitch costs no power


def test_the_morse_can_be_read():
    tones, done = keyed("COLDBRICKS 927", 1.0); back = {v: k for k, v in MORSE.items()}; text, word_, last = "", "", 0.0
    for a, b in tones:
        if last and a - last > 2: text += back[word_]; word_ = ""
        word_ += "." if b - a < 2 else "-"; last = b
    assert text + back[word_] == "COLDBRICKS927" and [c for _, c in done] == list("COLDBRICKS927")
    s, seen = Modulation(1), ""
    for n in range(1900): t = 79 + n * .01; c = ctx(t, None, text="cq 73"); s.step(c); seen = "".join(ch for w, ch in s.done if w <= t - 80.2)
    assert seen == "CQ73"


def test_every_kind_of_modulation_looks_like_itself():
    s = Modulation(2); got = {}
    for n in range(7900):
        t = n * .01; tick(s, t); k, h, side = s.part(t)[1], *s.log[-1][2:4]; got.setdefault(k, []).append((h, side, s.log[-1][5]))
    got = {k: np.array(v[3:]) for k, v in got.items()}                                          # the first ones are still the last of the part before
    assert np.ptp(got["CARRIER"], 0).max() == 0 and np.ptp(got["AM"][300:, 0]) > .7 and got["AM"][:, 1].min() == 1 and got["DSB"][:, 1].min() == -1       # only without a carrier does it turn over
    assert np.ptp(got["FM"][:, 0]) == 0 and np.ptp(got["FM"][600:, 2]) > 1 and got["SSB"][:, 2].min() > 0


# ---- in tune ----------------------------------------------------------------------------------------------
def test_the_wobble_slows_down_and_stops():
    s, a = Harmony(1), np.arange(0, 17, .01); turns = np.array([s.off(x, 2) for x in a]); rate = np.abs(np.diff(turns)) / .01; assert (np.diff(rate) < 1e-9).all() and rate[0] > .8 and rate[-1] < .01
    assert all(s.off(x, k) == 0 for x in (17, 20, 33) for k in range(4)) and all(np.gcd.reduce(c[0]) == 1 and c[1] == ":".join(map(str, c[0][::-1] if len(c[0]) == 2 else c[0])) for c in s.CHORDS)
    still = [at(s, t)[0][KEYS] for t in (90.0, 90.5, 91.0)]; assert np.abs(still[0] - still[2]).max() < .06      # it stands
