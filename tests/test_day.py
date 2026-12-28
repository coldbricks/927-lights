"""Low key: is an ordinary day as ordinary as it should be?"""
import numpy as np
import pytest
from lights import geometry as g
from lights.inputs import Analyzer
from lights.pixels import Guard, big, lines
from lights.shows import SCENES
from lights.shows.day import DAY, CopyRoom, DialUp, Drums, FireAlarm, Laundromat, MathTest, MotelPool, Popcorn, RedEye, Road, PhantomJam, SnowDay, _written
from lights.shows.mind import LETTER
from lights.shows.more import LAMP
from tests.test_engine import ctx
from tests.test_stage import band

KEYS, ALL = g.IS_KEY, pytest.mark.parametrize("scene", DAY, ids=lambda s: s.__name__)


def tick(s, t, dt=.01, an=None, hits=(), held=()):
    c = ctx(t, an, hits, held); c.real = c.dt = dt
    o, l = s.step(c); return np.clip(o, 0, 1), np.clip(l, 0, 1)


def at(s, t, dt=.01):
    """The picture at t, for the scenes that only look at the clock."""
    s.frame = 0
    return tick(s, t, dt)


@pytest.mark.parametrize("bpm", (0, 140))
@ALL
def test_the_flash_guard_has_nothing_to_do(scene, bpm):
    s, r, an, t = scene(5), np.random.default_rng(5), Analyzer(), 0.0; guards = Guard(np.ones((g.N, 3))), Guard(g.LID_MASK)
    while t < min(getattr(scene, "LOOP", 60), 80):
        dt = float(np.clip(r.normal(.0104, .0012), .008, .03)); t += dt
        for guard, p in zip(guards, tick(s, t, dt, band(bpm, t, an) if bpm else an)): assert guard(p, dt) is p, t


def test_ten_of_them_in_the_panel_in_the_order_of_the_day():
    names = [s.name for s in SCENES.values()]; k = names.index(DAY[0].name); assert len(DAY) == 10 and names[k:k + 10] == [s.name for s in DAY] and all(s.info == "" for s in DAY)


@ALL
def test_the_logo_has_a_job(scene):
    s, lit = scene(3), []
    for n in range(2600): o, _ = tick(s, n * .02, .02); lit.append(o[g.IS_LOGO].max())
    lit = np.array(lit[50:]); assert (lit > .15).mean() > (.9 if scene not in (DialUp, FireAlarm) else .4) and lit.max() > .45


# ---- snow day ---------------------------------------------------------------------------------------------
def test_your_school_is_the_last_one_and_then_it_is_closed():
    s = SnowDay(1); assert SnowDay.CRAWL.endswith("YOUR SCHOOL") and SnowDay.CRAWL.count("CLOSED") + SnowDay.CRAWL.count("DELAY") == 11
    first = [w.strip()[0] for w in SnowDay.CRAWL.split("    ")]; k = first.index("A"); assert first[:k] == sorted(first[:k]) and first[k:-1] == sorted(first[k:-1])      # you tuned in after your letter
    _, l = at(s, 70.0); assert ((l > .5) & (big("CLOSED", "impact", 13) > .5)).sum() > .95 * (big("CLOSED", "impact", 13) > .5).sum() and "CLOSED" in s.info


def test_the_snow_piles_up_on_the_sill():
    s, low = SnowDay(2), KEYS & (g.Y > 165); level = [np.mean([at(s, t + k * .5)[0][low].mean() for k in range(8)]) for t in (1, 34, 58)]
    assert level[0] < .6 * level[1] < level[2] and level[2] > .25


# ---- math test --------------------------------------------------------------------------------------------
def test_everybody_leaves_and_you_are_the_last_one():
    s = MathTest(3); left = [int((s.leave[KEYS] > t).sum()) for t in range(0, 82, 4)]
    assert left[0] == left[4] == 104 and all(a >= b for a, b in zip(left, left[1:])) and left[18] == 10 and s.leave[KEYS].max() == s.leave[LETTER["X"]]
    for t in (10, 50, 75): o, _ = at(s, t); assert o[LETTER["X"], 0] > 3 * o[LETTER["X"], 2]                       # you are X, in pencil yellow, all the way


def test_the_first_second_on_the_clock_takes_too_long():
    s = MathTest(3); faces = [at(s, 15.3 + .1 * k)[1] for k in range(32)]; jumps = [k for k in range(1, 32) if np.abs(faces[k] - faces[k - 1]).max() > .1]
    assert jumps[0] in (14, 15) and np.diff(jumps) == pytest.approx(10, abs=1)                                          # 1.7 seconds, and then one second each


def test_what_you_write_lights_its_key_and_the_sign_gets_fixed():
    s = MathTest(3); start, long, text = MathTest.LINES[0]; img, ends = _written(text)
    for ch, end in zip(text, ends):
        if ch in "560": o, _ = at(s, start + long * end / img.shape[1] + .06); i = MathTest.ON[ch]; assert o[i, 0] > .8 and o[i, 2] < .2, ch
    wrong, right = (_written(t)[0] for t in ("(X-2)(X+3)", "(X-2)(X-3)")); u = (g.LW - wrong.shape[1]) // 2
    read = lambda t: at(s, t)[1][1:8, u:u + wrong.shape[1]] > .6
    assert (read(29.9) == (wrong > 0))[:5].mean() > .99 and (read(34.0) == (right > 0))[:5].mean() > .99 and (2 - 2) * (2 - 3) == 0 == (3 - 2) * (3 - 3) == 2 * 2 - 5 * 2 + 6


# ---- copy room --------------------------------------------------------------------------------------------
def test_ten_copies_and_the_seventh_gets_stuck():
    s, lit, info, row = CopyRoom(1), [], [], np.flatnonzero(KEYS & (np.abs(g.Y - 131) < 2))
    for n in range(int(s.LOOP * 50)): o, l = tick(s, n * .02, .02); lit.append(o[row, 0]); info.append((round(s.t, 2), s.info, l))
    first = np.array(lit)[70:175].argmax(0) * .02; assert np.polyfit(first, g.X[row], 1)[0] == pytest.approx(190, rel=.03) and np.corrcoef(first, g.X[row])[0, 1] > .998          # 380 mm in two seconds
    assert {f"copy {k} of 10" for k in range(1, 11)} == {i.split(":")[0] for _, i, _ in info if i.startswith("copy")}
    jam = [t for t, i, _ in info if "LETTER" in i]; assert 10 < jam[-1] - jam[0] < 12.5 and any("kicks" in i for _, i, _ in info)
    pic = next(l for t, i, l in info if t > jam[0] + 4 and l.max() > .9); assert ((pic > .5) == (lines("PC LOAD", "LETTER") > .5)).all()


# ---- fire alarm -------------------------------------------------------------------------------------------
def test_every_strobe_at_the_same_instant_once_a_second():
    s, low, peak = FireAlarm(1), [], []
    for n in range(5400): o, _ = tick(s, n * .01); m = o[KEYS].mean(1); low.append(m.min()); peak.append(m.mean())
    low, peak = np.array(low), np.array(peak); hit = [n for n in range(1, 5399) if peak[n] - peak[n - 1] > .35]
    assert len(hit) == 46 and np.diff(hit) == pytest.approx(100, abs=1) and min(low[n] for n in hit) > .65                # not one key is left out


def test_the_horn_is_temporal_three():
    s, red = FireAlarm(1), []
    for n in range(4000): o, _ = tick(s, n * .01); red.append(o[KEYS, 0].mean() - o[KEYS, 2].mean())
    on = np.array(red) > .12; edge = np.flatnonzero(on[1:] & ~on[:-1]) + 1; edge = edge[(edge > 2300) & (edge < 3900)]     # everybody is out of the hallway lights by then
    gap = np.diff(edge) / 100; assert sorted(set(np.round(gap))) == [1, 2] and [round(x) for x in gap[:9]] in ([1, 1, 2] * 3, [1, 2, 1] * 3, [2, 1, 1] * 3)


def test_everybody_gets_out_and_the_exit_stays_green():
    s = FireAlarm(4); x0, *_ = s.kids(0); x1, y1, _ = s.kids(s.STOP); assert (x0 > 50).all() and (x1 < 6).all() and (np.abs(y1 - 122) < .01).all()
    for t in (3, 10.5, 25.7, 45.9, 60): s.t = t; o, _ = tick(s, 0); assert o[LAMP[0x29], 1] > .6, t


# ---- phantom jam ------------------------------------------------------------------------------------------
def test_one_tap_on_the_brakes_and_the_jam_rolls_backward():
    r, where = Road(24), []; calm = r.v.copy()
    for n in range(600): r.step(.05)
    assert np.ptp(r.v) < 1e-6 and r.v[0] == pytest.approx(calm[0], abs=.01) and 7 < calm[0] < 9                             # left alone nothing ever happens
    close = 99
    for n in range(8000):
        r.step(.05, n < 50); gap = (np.roll(r.x, -1) - r.x) % r.LONG - r.CAR; close = min(close, gap.min()); slow = r.v < 1.5
        if n == 600: assert slow.sum() >= 3                                                                                 # half a minute later cars stand still
        if n > 5000 and slow.sum() > 1: where.append((n * .05, np.angle(np.exp(2j * np.pi * r.x[slow] / r.LONG).mean())))
    t, a = np.array(where).T; speed = np.polyfit(t, np.unwrap(a), 1)[0] / 2 / np.pi * r.LONG * 3.6
    assert -16 < speed < -9 and close > .3                                                                                  # km/h, against the traffic, and nobody crashed


def test_the_road_wraps_over_three_rows_and_the_panel_knows_the_speed():
    s = PhantomJam(2); x, y = s.lay(s.near, s.ROWS, 1); assert set(y) == set(s.ROWS) and x.min() > 11 and x.max() < 395
    say = []
    for n in range(7000): tick(s, n * .01); "mph" in s.info and say.append(int(s.info.split(" at ")[1].split()[0]))
    assert len(say) > 1000 and 6 <= np.median(say) <= 9


# ---- motel pool -------------------------------------------------------------------------------------------
def test_the_water_light_is_the_real_thing():
    s = MotelPool(1); x, y, e = np.array([120., 200, 260]), np.array([90., 120, 160]), .01
    slope = lambda x, y, t: [-(np.sin(x[:, None] * s.k[0] + y[:, None] * s.k[1] - s.w * t + s.p) * s.h) @ s.k[i] for i in (0, 1)]          # where a ray lands: x + slope
    ax, bx, ay, by = slope(x + e, y, 3.), slope(x - e, y, 3.), slope(x, y + e, 3.), slope(x, y - e, 3.)
    j = [[1 + 0 * x - (ax[0] - bx[0]) / 2 / e, -(ay[0] - by[0]) / 2 / e], [-(ax[1] - bx[1]) / 2 / e, 1 - (ay[1] - by[1]) / 2 / e]]
    assert s.light(x, y, 3., 0) == pytest.approx(1 / np.maximum(np.abs(j[0][0] * j[1][1] - j[0][1] * j[1][0]), .16), rel=1e-3)
    s.h = s.h * 0; assert s.light(x, y, 3., 0) == pytest.approx(1)                                                          # flat water: even light


def test_somebody_jumps_in_and_the_ring_runs_out():
    s = MotelPool(1); s.h = s.h * 0; r = np.linspace(4, 200, 400); far = []
    for a in (.4, .8, 1.4): k = s.light(s.AT[0] + r, s.AT[1] + 0 * r, 0, a); far.append(r[np.abs(k - 1) > .3].max())
    assert far[0] < far[1] < far[2] < 200


# ---- dial-up ----------------------------------------------------------------------------------------------
def test_the_tones_are_the_right_ones():
    s, w, hz = DialUp(1), DialUp.WHEN, np.arange(100, 3700, 10.); top = lambda t: hz[s.heard(hz, t) > .9]
    assert s.PAIR["5"] == (770, 1336) and s.PAIR["0"] == (941, 1336) and s.PAIR["1"] == (697, 1209) and s.PAIR["9"] == (852, 1477)
    a = top(w["dial"] + .2); assert np.abs(a - 770).min() < 1 and np.abs(a - 1336).min() < 7 and ((np.abs(a - 770) < 60) | (np.abs(a - 1336) < 60)).all()
    assert s.heard(2100, 8.2) > .7 and s.heard(1000, 8.2) < .1 and s.heard(3000, 8.2) < .1
    comb = s.heard(hz, 13.); assert all(comb[np.abs(hz - f).argmin()] < .1 for f in (900, 1200, 1800, 2400)) and all(comb[np.abs(hz - f).argmin()] > .6 for f in (300, 1500, 2100, 3000))
    loud = lambda a, b: np.mean([s.heard(hz, t).mean() for t in np.linspace(a, b, 60)]); assert loud(23, 45) < .4 * loud(17.2, 20)      # connected: the speaker goes quiet


def test_the_waterfall_runs_toward_you_and_it_ends_like_it_always_did():
    s, col = DialUp(1), KEYS & (np.abs(g.X - 225) < 11); rows = {}
    for n in range(5450):
        o, l = tick(s, n * .01); lit = o[col].max(1) > .5
        for y in g.Y[col][lit]: 7.3 < s.t < 9 and rows.setdefault(float(y), s.t)
    ys = sorted(rows); assert len(ys) >= 5 and all(rows[a] < rows[b] for a, b in zip(ys, ys[1:])) and "Mom" in s.info
    assert ((l > .3) == (lines("NO", "CARRIER") > .3)).all()


def test_the_picture_never_finishes():
    s, share = DialUp(1), []
    for n in range(5000): tick(s, n * .01); "%" in s.info and share.append(int(s.info.split()[-1][:-1]))
    assert share[0] == 0 and 78 <= share[-1] < 90 and all(a <= b for a, b in zip(share, share[1:]))


# ---- popcorn ----------------------------------------------------------------------------------------------
def play(s, seconds, press=None):
    seen = []
    for n in range(int(seconds * 100)): o, l = tick(s, n * .01, hits=[LAMP[0x2C]] if press is not None and n == int(press * 100) else ()); seen.append((s.info, s.left, s.pops, o[KEYS].mean()))
    return seen


def test_the_pops_come_in_a_bell_curve():
    n = np.array([[s[2] for s in play(Popcorn(k), 38)][i] for k in range(5) for i in (1200, 3200, 3790)]).reshape(5, 3).mean(0)
    assert n[0] < .15 * n[2] and n[1] - n[0] > .7 * n[2] and 70 < n[2] < 120


def test_the_space_bar_opens_the_door_at_any_time():
    s = Popcorn(1); seen = play(s, 12, 10); assert seen[-1][0].startswith("0:30 left") and s.door > 1.5 and seen[-1][3] > 1.5 * seen[900][3]
    s = Popcorn(1); s.left = 1.4; seen = play(s, 1.5, .7); assert seen[-1][0] == "0:01. Nobody woke up"


def test_too_late_and_everybody_is_up():
    s = Popcorn(1); s.left = 2.0; tick(s, 0, hits=[LETTER["Q"]]); seen = play(s, 7.5)                                     # somebody is at the keys, so nobody else stops it
    level = np.array([x[3] for x in seen]); assert ((level[1:] > .5) & (level[:-1] <= .5)).sum() >= 3 and seen[230][0] == "BEEP" and seen[-1][0] == "now everybody is up"


def test_alone_it_makes_it_two_times_out_of_three():
    s, ends = Popcorn(2), []
    for _ in range(6): s.left = .8; seen = play(s, 11.0); ends.append(any("Nobody" in i for i, *_ in seen)); s.begin() if s.left < 30 else None
    assert ends.count(True) in (3, 4, 5) and ends.count(False) >= 1


# ---- laundromat -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rpm,falls", ((46, True), (56, True), (64, False), (300, False)))
def test_above_sixty_turns_a_minute_clothes_stick_to_the_wall(rpm, falls):
    d, off, low = Drums(1, 6, np.random.default_rng(1)), 0, 1.0
    for n in range(900): d.step([rpm * 2 * np.pi / 60], .01); n > 200 and (off := off + int((~d.on).sum())); low = min(low, np.hypot(*d.p).min())
    assert (off > 50) == falls and np.hypot(*d.p).max() <= .30 and 60 / 2 / np.pi * np.sqrt(9.81 / .25) == pytest.approx(59.8, abs=.1) and (low < .2) == falls


def test_one_machine_at_a_time_takes_off():
    s = Laundromat(1); fast = np.array([s.rpm(t) > 300 for t in np.arange(0, s.LOOP, .1)]); assert fast.any(0).all() and fast.sum(1).max() == 1


# ---- red-eye ----------------------------------------------------------------------------------------------
def test_two_flashes_a_green_light_and_then_the_sun():
    s, lit = RedEye(1), []
    for n in range(550): o, l = tick(s, n * .01); lit.append(l[4:8, 11:16].mean()); assert o[LAMP[0x4A], 1] > .5
    lit = np.array(lit); up = np.flatnonzero((lit[1:] - lit[:-1]) > .2) + 1; gap = np.diff(up); assert len(up) >= 9 and all(abs(a - (13 if k % 2 == gap[0] // 50 else 97)) <= 1 for k, a in enumerate(gap))
    line, high = KEYS & (np.abs(g.Y - 113) < 2), KEYS & (g.Y < 80); seen = {}
    for t in (30, 72, 97): s.t = t; s.frame = 0; o, l = tick(s, t); seen[t] = o[line].mean(0), o[high].mean(0), l
    assert seen[30][0].max() < .25 and seen[72][0][0] > .6 > 3 * seen[72][0][2] and seen[72][0][0] > 1.5 * seen[72][1][0] and seen[97][0][1] > .55 and seen[97][2][3:6, 36:41].min() > .9 and seen[97][2][7, 36:41].max() < .3       # a red line first, then gold, then the sun behind the wing
