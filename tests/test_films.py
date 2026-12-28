"""The films: rendered once on the GPU, only played back here. And the one thing in them that is live, the lightning."""
import math
import time
import numpy as np
import pytest
from lights import geometry as g
from lights.shows import SCENES
from lights.shows.film import DAD, FILMS, GLOW, Above, Cruise
from tests.test_engine import ctx

ALL = pytest.mark.parametrize("film", GLOW + FILMS + DAD, ids=lambda f: f.__name__.lower())
KEYS = np.flatnonzero(g.IS_KEY)


@ALL
def test_film_is_whole(film):
    s = film(1)
    assert s.keys_.shape == (len(s.lid_), g.N, 3) and s.lid_.shape == (len(s.keys_), g.LID_N) and s.keys_.dtype == s.lid_.dtype == np.uint8
    assert len(s.keys_) / s.fps == pytest.approx(film.LOOP) and s.fps == 50                     # TOUR waits for the end of the film
    k, l = s.keys_[:, KEYS] / 255, s.lid_ / 255
    assert np.quantile(k.max(2), .95) > .45 and np.quantile(l, .95) > .25, "too dark to see"
    assert k.max(2).std(1).mean() > .08 and l.std(1).mean() > .08, "flat: nothing to look at"
    dark = (k.max(2).max(1) < .15) & (l.max(1) < .15)
    longest = run = 0
    for d in np.r_[dark, dark]: run = run + 1 if d else 0; longest = max(longest, run)
    assert longest <= 3 * s.fps, f"nothing on for {longest / s.fps:.1f} s"


@ALL
def test_film_loops_without_a_jump(film):
    s = film(1)
    for q in (s.keys_[:, KEYS].astype(int), s.lid_.astype(int)):
        step = np.abs(np.diff(q, axis=0)).reshape(len(q) - 1, -1).mean(1)
        assert np.abs(q[-1] - q[0]).mean() <= max(np.quantile(step, .98) * 1.5, 1.0)


@ALL
def test_film_moves_smoothly_between_its_frames(film):
    s = film(1)
    for t in (3.0, 17.38, film.LOOP - .02):
        a, m, b = (s.frame(t + d)[0] for d in (0, .01, .02))
        assert np.abs(m - (a + b) / 2).max() < .003
        k, l = s.frame(t + film.LOOP * 3); assert np.abs(k - a).max() < .003 and k.shape == (g.N, 3) and l.shape == (g.LH, g.LW)
        assert 0 <= k.min() and k.max() <= 1 and 0 <= l.min() and l.max() <= 1 and l[~g.LID_MASK].max() == 0


@ALL
def test_playing_a_film_costs_next_to_nothing(film):
    s, best = film(1), 9.0
    for n in range(6):                                      # the best of a few rounds, so a busy PC cannot fail it
        t0 = time.perf_counter()
        for i in range(60): s.step(ctx(n + i * .01, None))
        best = min(best, (time.perf_counter() - t0) / 60)
    assert best < .0010


def storm(secs, seed=3, speed=1.0):
    s, out = Above(seed), []
    for n in range(round(secs * 100)): out.append(s.step(ctx(.01 * n * speed, None)))
    return s, out


def test_lightning_lights_the_cloud_it_is_in():
    s = Above(1); s.wait = s.quiet = 1e9
    dark = s.step(ctx(20.0, None))[0]
    for cell in range(8):
        s.fires = []; s.fire(s.now, cell, 1.4)
        lit = s.step(ctx(20.0, None))[0]; lit = s.step(ctx(20.0, None))[0]
        gain = (lit - dark).max(1); own = s.fk[s.layer(), cell].max(1) if s.fk.ndim == 4 else s.fk[s.layer(), cell]
        assert gain.min() > -1e-6 and gain.max() > .25, cell                                        # light only ever adds
        assert own[gain.argmax()] > np.quantile(own, .85), cell                                      # and it is brightest where that cell is


def test_strokes_shiver_but_never_go_dark_in_between():
    s = Above(1); s.wait = s.quiet = 1e9; s.step(ctx(20.0, None)); base = s.step(ctx(20.0, None))[0].sum()
    s.fire(s.now, 3, 1.5, [.10, .24, .40])
    glow = np.array([s.step(ctx(20.0, None))[0].sum() - base for _ in range(60)])
    assert glow.argmax() < 8 and glow[4:45].min() > glow.max() * .12


def test_storm_is_different_every_time_and_keeps_real_time():
    a, b = storm(40, 1)[0], storm(40, 2)[0]
    assert a.rng.bit_generator.state != b.rng.bit_generator.state
    def strikes(speed):
        s, n, last = Above(5), 0, None
        for i in range(6000):
            s.step(ctx(.01 * i * speed, None))
            if s.fires and s.fires[-1] is not last: last, n = s.fires[-1], n + 1
        return n
    slow, fast = strikes(.2), strikes(3.0); assert 14 < slow < 90 and 14 < fast < 90              # the speed slider moves the plane, not the weather


def test_red_sprites_follow_a_big_strike_and_stay_above_the_clouds():
    s, seen = Above(3), 0
    for n in range(30000):
        had = bool(s.sprites and s.now - s.sprites[0][0] < .7)
        out, lid = s.step(ctx(.01 * n, None))
        if s.sprites and not had and s.now < s.sprites[0][0]:
            seen += 1; assert any(p >= 1 for *_, p, again in s.fires)
        if s.sprites and .02 < s.now - s.sprites[0][0] < .1:
            red = out[:, 0] - out[:, 2]; assert red.argmax() in np.flatnonzero(g.Y < 100)
    assert 4 <= seen <= 16


def test_cruise_night_shows_eight_cars_each_in_its_own_paint():
    s = Cruise(1); row = g.IS_KEY & (np.abs(g.X - 201) < 70) & (np.abs(g.Y - 112) < 10)                # the doors
    paint = {}
    for n, car in enumerate(s.reel["cars"]):
        out, lid = s.step(ctx(n * 9 + 3.0, None)); assert s.info.endswith(car)
        paint[car[5:]] = out[row].mean(0); body = lid[g.LID_MASK]
        assert (body > .35).mean() > .12 and (body < .15).mean() > .25 and body.max() > .9, car                                  # a car, and night around it
    (r, gr, b), = [paint[c] for c in paint if "Bel Air" in c]; assert gr > .4 and b > .4 and r < gr * .7             # turquoise
    (r, gr, b), = [paint[c] for c in paint if "Corvette" in c]; assert min(r, gr, b) > .7 * max(r, gr, b)             # white
    (r, gr, b), = [paint[c] for c in paint if "Beetle" in c]; assert b > gr > r                                       # blue
    (r, gr, b), = [paint[c] for c in paint if "Thunderbird" in c]; assert r > .6 and max(gr, b) < r * .5              # red
    (r, gr, b), = [paint[c] for c in paint if "F-100" in c]; assert r > gr > b and b < r * .5 and gr > r * .4         # yellow
    (r, gr, b), = [paint[c] for c in paint if "Cadillac" in c]; assert r > b > gr                                     # pink


def test_cruise_night_cars_pull_in_from_the_right_and_leave_to_the_left():
    s = Cruise(1)
    for n in range(8):
        middle = [float((l := s.frame(n * 9 + t)[1] ** 3).sum(0) @ np.arange(g.LW) / l.sum()) for t in (.8, 1.2, 3.0, 5.9)]
        assert middle[0] > middle[1] > middle[2] and (middle[2] > middle[3] or "Mercury" in s.reel["cars"][n]), n       # the Mercury's flame outshines the car
        name = s.frame(n * 9 + 8.2)[1]; still = s.frame(n * 9 + 8.0)[1]; assert name[1:9].max() > .78 and np.abs(name - still)[:11].mean() < .06, n       # the name holds still to be read
