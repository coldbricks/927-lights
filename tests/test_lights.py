"""Aircraft lights: do they flash the way the real ones do, are they on the right side, and are they safe to look at?"""
import numpy as np
import pytest
from lights import engine as eng, geometry as g
from lights.pixels import Guard
from lights.shows import SCENES
from lights.shows.aircraft import COMET, CRAFT, G450, LIGHTS, PUNCH, A320, B737, B747, Push, Skyhawk, Soup, Twa, _side, _title, lit
from tests.test_engine import ctx, make

KEYS, L, R = g.IS_KEY, g.IS_BAR & (g.X < 203), g.IS_BAR & (g.X > 203)
SHIPS = pytest.mark.parametrize("ship", (A320, B737, B747, Twa, G450, Skyhawk, Soup), ids=lambda s: s.__name__)


def tick(s, dt=.01, t=None, speed=1.0):
    c = ctx(s.now * speed if t is None else t, None); c.real, c.dt = dt, dt * speed
    out, lid = s.step(c)
    return np.clip(out, 0, 1), np.clip(lid, 0, 1)


def edges(on, dt):
    """[(start, length)] in ms of every stretch where `on` is true."""
    d = np.diff(np.r_[0, np.asarray(on, int), 0]); a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(round(x * dt * 1000), round((y - x) * dt * 1000)) for x, y in zip(a, b)]


def test_a320_keeps_to_the_makers_chart_to_the_millisecond():
    s = A320(1); s.now = -.1; wing, tail, red = [], [], []                          # 1 ms frames, straight from what the lights show
    space = KEYS & (np.abs(g.X - 212) < 2) & (g.Y > 160); top = KEYS & (np.abs(g.X - 203) < 14) & (np.abs(g.Y - 105) < 14)
    for _ in range(3100):
        o, l = tick(s, .001); wing.append(o[L].min()), tail.append(o[space].mean()); red.append((o[top, 0] - o[top, 2]).mean())
    w, t, b = edges(np.array(wing) > .5, .001), edges(np.array(tail) > .9, .001), edges(np.array(red) > .4, .001)
    assert [n for _, n in w] == pytest.approx([50] * 6, abs=1) and [n for _, n in t] == pytest.approx([110] * 3, abs=1) and [n for _, n in b] == pytest.approx([200] * 3, abs=1)
    for k in range(3):
        start = w[2 * k][0]
        assert w[2 * k + 1][0] - start == pytest.approx(110, abs=1) and t[k][0] == pytest.approx(start, abs=1) and b[k][0] - start == pytest.approx(500, abs=1)
        assert start == pytest.approx(100 + 1000 * k, abs=1)


def test_every_flasher_keeps_the_faa_rate():
    """14 CFR 25.1401: 40 to 100 flashes a minute, a burst counting as one."""
    for name, _, _, (every, *_), _, (bevery, *_) in Push.TYPES:
        for cycle in (every, bevery): assert 40 <= 60 / cycle / 1.04 and 60 / cycle * 1.04 <= 100, name
    for every in Skyhawk.RATE: assert 45 <= 60 / every <= 50
    s, on = B737(1), []
    for _ in range(6000): on.append(tick(s)[0][L].min() > .5)
    assert 41 <= len(edges(on, .01)) <= 43


@SHIPS
def test_red_is_on_your_left_and_green_on_your_right(ship):
    s = ship(1)
    if ship is Skyhawk: s.now = .9
    s.beat = lambda dt: (0, 0, 0, 0)
    for _ in range(20): o, l = tick(s)
    assert (o[L] == o[L][0]).all() and o[L][0, 0] > .9 and o[L][0, 1:].max() == 0 and o[R][0, 1] > .9 and o[R][0, 0] == 0
    left, right = KEYS & (g.X < 60), KEYS & (g.X > 345)
    assert o[left][o[left, 0].argmax()][1:].max() < .1 and o[left, 0].max() > .9
    assert o[right][o[right, 1].argmax()][0] < .1 and o[right, 1].max() > .9


def test_the_lid_sees_the_airplane_from_the_front():
    s = Skyhawk(1); s.beat = lambda dt: (1, 0, 0, 0)                                 # its left strobe: your left, but the right-hand end for whoever faces the lid
    o, l = tick(s); assert o[L].min() > .9 and o[R, 0].max() == 0
    assert l[:, 45:][g.LID_MASK[:, 45:]].mean() > 4 * l[:, :23][g.LID_MASK[:, :23]].mean()
    assert Skyhawk(1).is_["lbody"][:, 33:35].max() > .9


@SHIPS
def test_no_part_of_a_light_falls_off_the_lid(ship):
    lay = ship(1).is_
    for name, least in (("lleft", .9), ("lright", .9), ("lnav", .4)): assert lay[name][g.LID_MASK].max() > least
    assert np.allclose(lay["lleft"], lay["lright"][:, ::-1], atol=1e-9) and np.allclose(lay["lbody"], lay["lbody"][:, ::-1], atol=1e-9)


def test_the_speed_slider_moves_the_ground_not_the_strobes():
    for ship in (A320, B737, Skyhawk):
        a, b = ship(1), ship(1)
        for _ in range(500):
            x, y = tick(a, speed=.25), tick(b, speed=2.5)
            assert np.array_equal(x[0][L | R], y[0][L | R]) and np.array_equal(x[1], y[1])
        assert np.abs(x[0] - y[0]).max() > .02


def test_a_stuttering_pc_never_loses_a_flash():
    for dt in (.004, .0167, .05, .1):
        seen, was = 0, 0
        for n in range(int(30 / dt)):
            on = lit(n * dt, dt, 60 / 42, ((0, .03, 1),)) > .25
            seen, was = seen + (on and not was), on
        assert 20 <= seen <= 22, dt
        assert max(lit(n * dt, dt, 60 / 42, ((0, .03, 1),)) for n in range(int(30 / dt))) > .9


def test_cometflash_is_four_pulses_and_the_old_tube_misses_some():
    s, left, right = Skyhawk(3), [], []
    for _ in range(12000):
        a, b, _, _ = (s.__setattr__("now", s.now + .01), s.beat(.01))[1]; left.append(a > .3), right.append(b > .3)
    count = lambda on, every: np.bincount([int((a / 1000 + .25 + .02) // every) for a, _ in edges(on, .01)], minlength=int(120 / every))[1:-1]
    a, b = count(left, Skyhawk.RATE[0]), count(right, Skyhawk.RATE[1])
    assert (a == 4).all() and (b == 4).mean() > .5 and (b == 0).any() and ((b > 0) & (b < 4)).any()
    assert COMET[-1][0] + COMET[-1][1] == pytest.approx(.4) and COMET[0][2] > COMET[1][2] == COMET[3][2]


def test_in_the_soup_goes_from_nothing_to_a_white_wall():
    s, peak, thick = Soup(2), [], []
    for _ in range(9000):
        o, l = tick(s); thick.append(s.thick)
        if s.now % 1 < .05: peak.append((s.thick, o[KEYS].mean(), l[g.LID_MASK].mean()))
    p = np.array(peak); thin, solid = p[p[:, 0] < .1], p[p[:, 0] > .9]
    assert len(thin) > 5 and len(solid) > 5 and (np.array(thick) < .1).mean() > .05 and (np.array(thick) > .9).mean() > .05
    assert solid[:, 1].mean() > thin[:, 1].mean() * 1.3 and solid[:, 2].mean() > thin[:, 2].mean() * 2


def test_in_the_push_you_see_the_side_that_faces_you():
    for way, own, other in ((1, 1, 0), (-1, 0, 1)):
        s = Push(1); s.wait = s.final = 1e9
        s.sky = [dict(kind=("X", 1, 1, (1e9, (), 0), None, (1e9, (), 0)), near=1.4, way=way, y=113, x=203., climb=0, v=way * 60, ph=5, rate=1)]
        x = []
        for _ in range(60):
            o, _ = tick(s); k = o * KEYS[:, None]; x.append(g.X[(k[:, own] - k[:, other]).argmax()])
        assert (k[:, own] - k[:, other]).max() > .8 and (k[:, other] - k[:, own]).max() < .2
        assert (x[-1] - x[0]) * way > 0 and ("green" if way > 0 else "red") in s.info


def test_head_on_the_green_light_is_on_your_left():
    s = Push(1); s.wait, s.sky, s.final, wide = 1e9, [], 0, []
    for n in range(1500):
        o, _ = tick(s)
        if s.t0 is None: break
        if 300 < n < 1300 and lit(s.now, .01, *s.nose[3][:2]) + lit(s.now, .01, *s.nose[5][:2]) < .01 and s.now % 1 > .75:
            k = o * (KEYS & (g.Y < 160))[:, None]; green, red = g.X[(k[:, 1] - k[:, 0]).argmax()], g.X[(k[:, 0] - k[:, 1]).argmax()]
            assert green < 203 < red; wide.append(red - green)
    assert "green on your left" in s.info or n > 1400
    assert wide[-1] > wide[0] * 3 and (np.diff(wide) >= -40).all()                    # it spreads out as it comes
    assert s.t0 is None and s.final > 30


@pytest.mark.parametrize("seed", (1, 2))
@pytest.mark.parametrize("ship", LIGHTS, ids=lambda s: s.__name__)
def test_the_flash_guard_has_nothing_to_do(ship, seed):
    """Never more than 3 whole-picture flashes in a second by design, with frames as uneven as on the real PC."""
    s, r, held = ship(seed), np.random.default_rng(seed), 0
    guards, t = (Guard(np.ones((g.N, 3))), Guard(g.LID_MASK)), 0.0
    while t < 100:
        dt = float(np.clip(r.normal(.0104, .0012), .008, .03)); t += dt
        for guard, p in zip(guards, tick(s, dt, t)): held += guard(p, dt) is not p
    assert held == 0


def test_strobes_get_more_than_the_brightness_slider_and_nothing_else_does(tmp_path, monkeypatch):
    class Dev:
        fps, error, frame, seen = 60, "", None, []
        def start(self): pass
        def stop(self): pass
        def __setattr__(self, k, v): object.__setattr__(self, k, v); k == "frame" and Dev.seen.append(v)
    monkeypatch.setattr(eng.devices, "Keyboard", Dev); monkeypatch.setattr(eng.devices, "Lid", Dev)
    import time
    for bright, most in ((.36, 230), (.05, 32), (1.0, 255)):
        e = make(tmp_path); Dev.seen.clear(); e.change(dict(scene="a320", bright=bright, rings=False)); e.start(); time.sleep(2.2); e.quit.set(); e.join(2)
        k = np.array([f for f in Dev.seen if f.shape == (g.N, 3)][20:]).astype(int); bars = k[:, L]
        assert abs(int(bars[..., 2].max()) - most) <= 4                              # the flash: 2.5 times the slider, never past full
        steady = np.median(bars[..., 0]); assert steady == pytest.approx(255 * bright * .95 ** eng.GAMMA_KEYS, abs=2)      # the red wingtip stays where the slider put it
    assert all(np.ndim(s.punch) == 0 and s.punch == 1 for s in SCENES.values()) and PUNCH == 1.5


@pytest.mark.parametrize("fade", (.010, .014, .035, .04))
def test_a_flash_is_never_cut_in_two(fade):
    """It used to drop out for one frame when it ended inside one."""
    for off in np.linspace(0, .0104, 40):
        b = [lit(off + n * .0104, .0104, 1.143, ((.2, .045, 1),), fade) for n in range(90)]; top = int(np.argmax(b)); assert b[top] == 1
        assert (np.diff(b[top:]) <= 1e-9).all() and (np.diff(b[:top + 1]) >= -1e-9).all()


@pytest.mark.parametrize("ship", (B747, Twa))
def test_the_747_flashes_white_then_red_on_one_clock(ship):
    s = ship(1); s.now = -.1; wing, red = [], []; body = KEYS & (np.abs(g.X - 203) < 14) & (g.Y > 70) & (g.Y < 120)
    for _ in range(4700): o, l = tick(s, .001); wing.append(o[L].min()), red.append(s.red)
    w, r = edges(np.array(wing) > .6, .001), edges(np.array(red) > .9, .001)
    assert np.diff([a for a, _ in w]) == pytest.approx([1143] * (len(w) - 1), abs=2) and len(w) >= 4 and all(40 < n < 60 for _, n in w[:-1])        # the last one runs off the end
    assert [a - b for (a, _), (b, _) in zip(r, w)] == pytest.approx([430] * len(r), abs=4) and 40 <= 60 / 1.143 <= 100
    for _ in range(1200): o, l = tick(s, .001, 1.0); (s.red > .95) and (o[body, 0] - o[body, 2]).min() > .3 and red.append("seen")
    assert "seen" in red


def test_gulfstream_strobes_together_and_pulses_left_right_only_down_low():
    s, whites, lamps = G450(1), [], []
    for n in range(6000):
        a, b, t, _ = s.beat(.01) if n % 1 else (0, 0, 0, 0); o, l = tick(s); whites.append(o[L].min() > .6), lamps.append((*s.lamps, s.low)); assert a == b == t
    assert 42 <= len(edges(whites, .01)) <= 52                                      # the manual: 47 a minute, give or take 5
    p = np.array(lamps); down = p[:, 2] > .99
    assert 20 < down.sum() / 100 < 40 and (p[:, 2] < .01).any()
    left, right = p[:, 0] > .7, p[:, 1] > .7
    assert not (left & right).any() and (left | right).mean() > .7 and 43 <= len(edges(left, .01)) <= 47        # in turn, 45 a minute each
    up = KEYS & (g.Y < 100); s.trip, s.beat = 30.0, lambda dt: (0, 0, 0, 0)
    s.lamps = (1, .12); a = tick(s)[0][up & (g.X < 190)].mean(); s.lamps = (.12, 1); assert a > 1.25 * tick(s)[0][up & (g.X < 190)].mean()      # and it falls on the side it hangs on


def test_twa_flies_from_kennedy_to_paris():
    s, said, west, east, ahead, behind = Twa(1), [], [], [], [], []; s.beat = lambda dt: (0, 0, 0, 0)
    open_ = KEYS & (s.is_["open"] > .8)
    for n in range(7400):
        o, _ = tick(s, t=n * .01); (not said or said[-1] != s.info) and said.append(s.info); lum = o.mean(1)
        if n < 1200: west.append(lum[open_ & (g.X < 110)].mean()), east.append(lum[open_ & (g.X > 290)].mean()); behind.append(o[open_ & (g.Y > 160), 0].mean() - o[open_ & (g.Y < 90) & (g.X > 200), 0].mean())
        if 5600 < n < 6100: ahead.append(o[open_ & (g.Y < 90), 0].mean() - o[open_ & (g.Y > 160), 0].mean())
    assert [w.split()[-1] for w in said] == ["right", "Atlantic", "ahead", "Paris"] and s.LOOP == 75
    assert np.mean(west) > 1.4 * np.mean(east)                                       # eastbound: Long Island is on the left, the ocean on the right
    assert min(behind) > .1 and min(ahead) > .1                                      # she leaves the sunset behind and meets the morning


def test_twa_wears_the_right_paint_and_every_word_fits():
    red = Twa(1).SKIN; stripes = KEYS & (np.abs(np.abs(g.X - 203) - 19) < 5) & (g.Y > 90) & (g.Y < 140); assert red[stripes, 0].min() > .5 and red[stripes, 1:].max() < .25
    plane = _side(); row = plane["plane"][:, 20:48]
    assert row[8].min() > .85 and row[10].min() > .85 and row[9].max() < .35 and plane["plane"][6, 14:23].tolist().count(.8) == 3      # two stripes, white between them, and three windows upstairs
    for name in ("call", "logo", "end"): lost = (_title(name) * ~g.LID_MASK).sum(); assert lost <= .012 * _title(name).sum(), name
    assert (plane["plane"] * ~g.LID_MASK).sum() < .03 * plane["plane"].sum()


def test_the_airplanes_have_their_real_proportions():
    for kind, long, span in (("a320", 37.57, 35.8), ("b737", 39.47, 35.8), ("c172", 8.28, 11.0), ("g450", 27.23, 23.72), ("b747", 70.66, 64.4), ("b741", 70.66, 59.64)):
        c = CRAFT[kind]; pts = np.array([p for part in c["parts"] for p in part])
        assert pts[:, 1].max() <= c["long"] == long and 2 * pts[:, 0].max() == pytest.approx(span, abs=.05)
