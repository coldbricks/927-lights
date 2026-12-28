"""Before the crowd: does the empty arena behave like one?"""
import re
import numpy as np
import pytest
from lights import geometry as g
from lights.inputs import Analyzer
from lights.pixels import Guard
from lights.shows import SCENES
from lights.shows.house import EXIT, HOUSE, Channels, Focus, GhostLight, HalfHour, HouseLights, LoadIn, PowerAlley, Soundcheck, mirror
from lights.shows.stage import ROW
from tests.test_engine import ctx, make
from tests.test_stage import band

KEYS, ALL = g.IS_KEY, pytest.mark.parametrize("scene", HOUSE, ids=lambda s: s.__name__)


def tick(s, t, dt=.01, an=None, hits=(), held=()):
    c = ctx(t, an, hits, held); c.real = c.dt = dt
    o, l = s.step(c); return np.clip(o, 0, 1), np.clip(l, 0, 1)


@pytest.mark.parametrize("scene", (LoadIn, HouseLights, Focus, GhostLight))
def test_the_exit_signs_never_go_off(scene):
    s = scene(2)
    for n in range(round(scene.LOOP * 25)): o, _ = tick(s, n * .04, .04); bar = o[g.IS_BAR]; assert bar[:, 0].min() > .2 and np.ptp(bar, 0).max() < 1e-6 and bar[:, 1:].max() < .03
    assert EXIT[0] == 1


@pytest.mark.parametrize("bpm", (0, 140))
@ALL
def test_the_flash_guard_has_nothing_to_do(scene, bpm):
    s, r, an, t = scene(5), np.random.default_rng(5), Analyzer(), 0.0; guards = Guard(np.ones((g.N, 3))), Guard(g.LID_MASK)
    while t < min(scene.LOOP, 80):
        dt = float(np.clip(r.normal(.0104, .0012), .008, .03)); t += dt
        for guard, p in zip(guards, tick(s, t, dt, band(bpm, t, an) if bpm else an)): assert guard(p, dt) is p, t


# ---- 6 a.m. -----------------------------------------------------------------------------------------------
def test_the_truss_goes_up_stops_halfway_and_its_pools_of_light_melt_together():
    s, row, spread = LoadIn(1), {}, {}
    line = np.flatnonzero(KEYS & (np.abs(g.Y - 131) < 2) & (g.X > 90) & (g.X < 352))
    for n in range(7400):
        o, l = tick(s, n * .01)
        if n in (4600, 5000, 5250, 6000, 6800): row[n] = int((l * (g.V < 14)).sum(1).argmax()) if n < 0 else float((l[:, 20:48] > .2).sum(1).argmax())
        if n in (3700, 6800): v = o[line].mean(1); spread[n] = v.std() / v.mean()
    assert row[5000] == row[5250] and row[4600] > row[5000] > row[6000] > row[6800] <= 2 and spread[6800] < .6 * spread[3700]


# ---- 8 a.m. -----------------------------------------------------------------------------------------------
def test_metal_halide_starts_blue_wanders_and_ends_white():
    s, tint = HouseLights(3), []
    for t in (9, 20, 34, 62): o, _ = [tick(s, t + n * .01) for n in range(4)][-1]; m = o[KEYS].mean(0); tint.append(m / m.max())
    blue, green, pink, white = tint
    assert blue[2] == 1 and blue[0] < .3 and green[1] > .9 and green[0] < .7 and pink[0] == 1 and pink[1] < .85 and white.min() > .75


def test_one_old_lamp_goes_out_hot_and_has_to_start_over():
    s = HouseLights(3); k = s.old; quits = s.lamps(0)[2]
    state = lambda t: (float(s.lamps(t)[0][k]), float(s.lamps(t)[1][k]))
    assert state(quits - .1)[0] > .7 and state(quits - .1)[1] == 1 and state(quits + 4)[1] == 0 and state(quits + 10)[1] == 1 and state(quits + 10)[0] < .1 and (s.lamps(quits + 4)[1] > 0).sum() == 41


def test_clunk_clunk_clunk():
    s, rows = HouseLights(3), []
    for n in range(6300, 7300): o, l = tick(s, n * .01); lit = tuple(bool(o[KEYS & (ROW == r)].mean() > .4) for r in range(1, 7)); (not rows or rows[-1][1] != lit) and rows.append((n * .01, lit))
    assert [sum(r) for _, r in rows] == [6, 5, 4, 3, 2, 1, 0] and all(r == tuple(sorted(r)) for _, r in rows)       # the dark comes from the stage toward you
    assert np.diff([t for t, _ in rows[1:]]) == pytest.approx(.95, abs=.05) and o[KEYS].max() < .05 and l.max() < .05


# ---- 10 a.m. ----------------------------------------------------------------------------------------------
def test_every_lamp_in_the_laptop_is_called_once_by_its_number():
    s, called, alone = Channels(4), {}, []
    assert sorted(s.ORDER.tolist()) == list(range(g.N)) and s.NUMBER[s.ORDER[41]] == 42 and s.ORDER[-1] == np.flatnonzero(g.IS_LOGO)[0]
    dead = set(s.ORDER[s.dead].tolist())
    for n in range(int(s.all * 100)):
        tick(s, n * .01)
        for i in np.flatnonzero(s.lamps.heat > .9): called.setdefault(int(i), n)
        alone.append(int((s.lamps.heat > .5).sum()))
    assert set(called) == set(range(g.N)) - dead and list(called) == [i for i in s.ORDER.tolist() if i not in dead] and max(alone) <= 2 and 60 < s.at[-1] < 80
    late = [tick(s, 0) and (min(s.lamps.heat[list(dead)]), np.delete(s.lamps.heat, list(dead)).min()) for _ in range(900)]
    first = next(n for n, (_, rest) in enumerate(late) if rest > .9); assert late[first][0] < .5 and max(d for d, _ in late) > .9      # all of them, and at last the two that needed a ladder


def test_press_a_key_and_that_channel_goes_to_full():
    s = Channels(4); i = int(np.flatnonzero(g.USAGE == 0x0B)[0]); before = tick(s, 0)[0][i].max()
    for n in range(28): o, l = tick(s, n * .01, hits=[i] if n == 0 else ())
    assert before < .05 and o[i].min() > .7 and s.info == f"Channel {s.NUMBER[i]} @ Full" and l.max() > .9
    for n in range(200): o, _ = tick(s, n * .01, held=[i])
    assert o[i].min() > .75 and s.keys and s.solo


# ---- 1 p.m. -----------------------------------------------------------------------------------------------
def test_each_lamp_finds_its_mark_by_hand_and_then_gets_its_gel():
    s, was, fast = Focus(2), None, 0; row = KEYS & (np.abs(g.Y - 151) < 9)
    for n in range(5700):
        o, l = tick(s, n * .01); k, a = int(s.t // s.EACH), s.t % s.EACH
        if abs(a - 4.7) < .006:
            i = np.flatnonzero(row)[o[row].mean(1).argmax()]; assert abs(g.X[i] - s.MARKS[k]) < 20 and np.ptp(o[i]) < .45, k          # white, and on the mark
            u = float(mirror(s.MARKS[k])); assert l[8:14, int(u) - 1:int(u) + 2].max() > .9, k                                     # and the one standing there is lit
        if abs(a - 5.7) < .006: i = np.flatnonzero(row)[o[row].max(1).argmax()]; got, want = o[i] / o[i].max(), s.tone[k] / s.tone[k].max(); assert np.abs(got - want).max() < .12, k
    assert len(set(s.MARKS)) == 8 and np.abs(np.diff(s.MARKS)).max() < 80                                                           # never more than a short walk


def test_cool_from_one_side_warm_from_the_other():
    s = Focus(2); s.t = 8 * s.EACH; got = {}
    for n in range(1150): o, _ = tick(s, n * .01); n in (380, 700) and got.__setitem__(n, o[KEYS].mean(0))
    assert got[380][2] > 3 * got[380][0] and got[700][0] > 3 * got[700][2] and o[KEYS].mean(0)[[0, 2]].min() > .15


# ---- 3 p.m. -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("hz,fingers", ((100, 5), (63, 3), (50, 3), (31.5, 1)))
def test_two_stacks_of_subs_agree_in_as_many_directions_as_the_physics_says(hz, fingers):
    s, wave = PowerAlley(1), 343 / hz; s.hz = hz; a = np.radians(np.linspace(-88, 88, 3000)); loud = s.agree(400 * np.sin(a), 400 * np.cos(a), s.WIDE / 2, wave)
    peaks = ((loud[1:-1] > loud[:-2]) & (loud[1:-1] >= loud[2:]) & (loud[1:-1] > .99)).sum(); assert peaks == s.fingers(s.WIDE) == fingers
    assert loud[1499:1501].min() > .999 and (loud.min() < .01 or hz < 40)                                                         # always loud in the middle; elsewhere there are seats with no bass at all


def test_with_every_sub_in_the_middle_everybody_gets_the_same():
    s, seen = PowerAlley(1), {}
    for n in range(6200): o, _ = tick(s, n * .01); n in (450, 6100) and seen.__setitem__(n, o[KEYS].mean(1))
    assert seen[450].std() / seen[450].mean() > .5 > .25 > seen[6100].std() / seen[6100].mean() and "same bass" in s.info
    assert "5 fingers" in [tick(s, n * .01) and s.info for n in range(1400)][-1]


# ---- 4 p.m. -----------------------------------------------------------------------------------------------
def test_the_kick_takes_a_quarter_of_a_second_to_the_back_wall():
    s, rows, wall = Soundcheck(1), [], []; first = s.HITS[0][0]
    for n in range(round((first + .9) * 100)): o, l = tick(s, n * .01); n * .01 >= first and (rows.append([o[KEYS & (ROW == r)][:, 0].mean() - o[KEYS & (ROW == r)][:, 1].mean() for r in range(2, 7)]), wall.append(o[g.IS_FRONT, 0].mean()))
    rows, wall = np.array(rows), np.array(wall); at = rows[:40].argmax(0)
    assert (np.diff(at) > 0).all() and at[-1] == pytest.approx(26, abs=5) and wall.argmax() == pytest.approx(26, abs=3) and s.ROOM == pytest.approx(.262, abs=.001)
    back = rows[at[-1] + 4:at[-1] + 40, 0].argmax() + at[-1] + 4; assert back == pytest.approx(50, abs=8)                          # and home again at the stage


def test_it_goes_kick_snare_toms_bass_voice_everybody():
    order = list(dict.fromkeys(d for _, d, _ in Soundcheck.HITS)); assert order == ["kick", "snare", "high", "mid", "floor", "bass", "voice", "all"]
    assert [w for *_, w in Soundcheck.WORDS] == ["KICK", "SNARE", "TOMS", "BASS"] + ["CHECK", "ONE", "TWO"] * 2 + ["ALL"] and 60 <= Soundcheck.LOOP < 70
    hits = np.array([t for t, *_ in Soundcheck.HITS]); assert (np.diff(hits) > 0).all() and all(((hits >= t) & (hits < t + 1)).sum() <= 3 for t in hits)
    s = Soundcheck(1)
    for n in range(round((s.END + 5.5) * 50)): o, _ = tick(s, n * .02, .02)
    assert o[KEYS].max() < .30 and "Listen to the room" in s.info                                                                 # they stop, and the room goes quiet


def test_with_your_music_on_every_kick_goes_down_the_room():
    s, an, hits = Soundcheck(1), Analyzer(), []
    for n in range(1200): tick(s, n * .01, an=band(100, n * .01, an)); s.live and s.live[-1][0] == 0 and hits.append(n)
    assert s.beat.heard and np.diff(hits[3:]) == pytest.approx(60, abs=1.1) and {d for _, d, _ in s.live} == {"kick"} and "your music" in s.info
    for n in range(400): tick(s, n * .01, an=an)
    assert not s.beat.heard and s.t < 2.6 and "kick, please" in s.info                                                            # the band went for coffee: from the top


# ---- 6:30 p.m. and 1 a.m. ---------------------------------------------------------------------------------
@pytest.mark.parametrize("scene", (HalfHour, GhostLight))
def test_nothing_hurries(scene):
    s, K, L = scene(2), [], []
    for n in range(round(scene.LOOP * 50)): o, l = tick(s, n * .02, .02); n % 5 == 0 and (K.append(o.mean((1))), L.append(l[g.LID_MASK].mean()))
    K, L = np.array(K), np.array(L); room = K.mean(1); assert scene.LOOP >= 60 and scene.gentle and room.min() > .05 and np.abs(room[10:] - room[:-10]).max() < .09 and np.abs(L[10:] - L[:-10]).max() < .09
    assert K.std(0).max() > .03 and len({s.LOOKS[k][0] for k in range(5)}) == 5 if scene is HalfHour else True


def test_somebody_is_there_and_has_no_shadow():
    s, seen = GhostLight(1), []
    for n in range(4800):
        o, l = tick(s, n * .02, .02); r = np.hypot(g.X - 201, g.Y - 106)
        if min(abs(n * .02 - s.STANDS - 2.75), abs(n * .02 - s.GONE)) > 1: assert r[KEYS][o[KEYS].mean(1).argmax()] < 25             # the bulb is the brightest thing in the building, except when it blinks
        if n * .02 in (30.0, 57.0, 90.0): seen.append((o.copy(), l.copy(), s.info))
    body = lambda l: l[7:13, round(float(mirror(260))) - 1:round(float(mirror(260))) + 2].mean()
    (a, la, _), (b, lb, said), (c, lc, _) = seen; cold = b[:, 2] - a[:, 2]; k = np.flatnonzero(KEYS)[cold[KEYS].argmax()]
    assert cold[k] > .15 and 235 < g.X[k] < 285 and "no shadow" in said and body(lb) > .25 > .15 > max(body(la), body(lc)) and (b - a)[KEYS & (g.X > 300)].min() > -.06


def test_the_day_is_in_order_and_only_two_of_them_listen(tmp_path):
    clock = [re.match(r"[\d:]+ [ap]\.m\.", s.tag)[0] for s in HOUSE]; assert clock == ["6 a.m.", "8 a.m.", "10 a.m.", "1 p.m.", "3 p.m.", "4 p.m.", "6:30 p.m.", "1 a.m."]
    assert [s for s in HOUSE if s.hears] == [PowerAlley, Soundcheck] and not any(s.audio or s.wild or s.private for s in HOUSE)
    e = make(tmp_path); e.change(dict(scene="channels")); e.keys.poll = lambda: [5]; e.render(.01); assert e.scene.touch[5] > 0 and SCENES["channels"].solo
