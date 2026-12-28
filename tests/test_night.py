"""Night lights: slow, never dark, never a blink. Checked over whole cycles."""
import math
from datetime import datetime, timezone
import numpy as np
import pytest
from lights import geometry as g
from lights.shows import SCENES
from lights.shows.base import KeyRings
from lights.shows.night import NIGHT, Embers, Fireflies, Glow, Moon, Ruby, Tide
from tests.test_engine import ctx, flashes, make

ALL = pytest.mark.parametrize("scene", NIGHT, ids=lambda s: s.__name__)


def night(scene, secs, dt=.02, seed=2, every=5):
    s, K, L = scene(seed), [], []
    for n in range(round(secs / dt)):
        c = ctx(n * dt, None); c.dt = c.real = dt; o, l = s.step(c)
        if n % every == 0: K.append(o.astype(np.float32)); L.append(l.astype(np.float32))
    return np.array(K), np.array(L)


@ALL
def test_it_glows_and_takes_its_time(scene):
    """Whole cycles, ten pictures a second."""
    assert scene.LOOP >= 60 and scene.gentle and not scene.wild and issubclass(scene, Glow)
    K, L = night(scene, scene.LOOP + 5); keys, lid = K.mean((1, 2)), L[:, g.LID_MASK].mean(1)
    assert keys.min() > .05 and keys.max() < .5 and lid.max() < .6                    # never dark, never glaring
    assert np.abs(keys[10:] - keys[:-10]).max() < .09 and np.abs(lid[10:] - lid[:-10]).max() < .09      # the room as a whole changes by less than a tenth in a second
    if scene not in (Fireflies, Tide): assert np.abs(np.diff(K, axis=0)).max() < .12 and np.abs(np.diff(L, axis=0))[:, g.LID_MASK].max() < .20      # and no single light blinks. Fireflies do, and waves break
    for lum in (keys, lid): assert len(flashes(lum)) <= 1 + len(lum) / 80
    assert K.std(0).max() > .03                                                      # but it does move


def test_red_means_only_the_red_leds():
    K, L = night(Ruby, 75); assert K[..., 1:].max() == 0 and K[..., 0].min() > .1 and L.max() < .3


def test_ruby_comes_round_exactly_once_in_its_loop():
    for t in (3.0, 40.0): a, b = Ruby(1).step(ctx(t, None)), Ruby(1).step(ctx(t + Ruby.LOOP, None)); assert np.allclose(a[0], b[0], atol=1e-6)


def test_the_moon_is_the_real_one():
    """Eclipses: the sun's happen at new moon, the moon's at full moon."""
    at = lambda *d: datetime(*d, tzinfo=timezone.utc).timestamp()
    for when, age in ((at(2026, 2, 17, 12), 0), (at(2026, 3, 3, 11, 34), .5), (at(2026, 8, 12, 17, 46), 0), (at(2026, 8, 28, 4, 13), .5), (at(2027, 8, 2, 10, 7), 0)):
        assert abs((Moon.age(when) - age + .5) % 1 - .5) < .03, when                   # within a day
    import calendar
    for when, age in (((2000, 1, 6, 18, 14), 0), ((2017, 8, 21, 18, 30), 0), ((2024, 4, 8, 18, 21), 0), ((2025, 3, 14, 6, 55), .5), ((2025, 9, 7, 18, 9), .5), ((2025, 12, 4, 23, 14), .5), ((2026, 3, 3, 11, 38), .5), ((2026, 8, 12, 17, 37), 0)):
        assert abs((Moon.age(calendar.timegm((*when, 0))) - age + .5) % 1 - .5) * 29.53 * 1440 < 10, when      # published new and full moons, six of them eclipses: within ten minutes
    for day, right in ((at(2026, 8, 20), True), (at(2026, 9, 4), False)):              # waxing: the right side is lit. Waning: the left
        s = Moon(1); c = ctx(63.0, None, clock=day); _, l = s.step(c); u = -4 + 75 * (63 / 240 + .22)
        a, b = l[4:10][:, int(u) + 1:int(u) + 5].mean(), l[4:10][:, int(u) - 4:int(u)].mean(); assert (a > 1.5 * b) == right and (b > 1.5 * a) == (not right)
        assert ("waxing" in s.info or "first" in s.info) == right


def test_your_side_of_the_moon():
    """The lid faces the other way, so a moon on its left end lies on your right."""
    for t in (10.0, 120.0):
        s = Moon(1); o, l = s.step(ctx(t, None)); u = (l * (np.arange(g.LW))).sum() / l.sum(); x = (o.mean(1) * g.IS_KEY * g.X).sum() / (o.mean(1) * g.IS_KEY).sum()
        assert (u < 33.5) == (x > 201)


def test_a_swell_breaks_every_twelve_seconds_and_the_sixth_is_the_big_one():
    K, _ = night(Tide, 72); shore = K[:, g.IS_KEY & (g.Y > 145)].max((1, 2)); peaks = [shore[n * 120 + 40:n * 120 + 119].max() for n in range(6)]
    assert min(peaks) > .4 and max(peaks) == peaks[5] and shore[:30].max() < .4


def test_a_firefly_shines_for_a_second_and_rests():
    s, on = Fireflies(3), []
    for n in range(6000): c = ctx(n * .01, None); s.step(c); on.append([n * .01 - f[2] for f in s.keys_])
    lit = (np.array(on) > 0) & (np.array(on) < s.STROKE); assert .08 < lit.mean() < .25
    for k in range(lit.shape[1]): starts = np.flatnonzero(np.diff(lit[:, k].astype(int)) == 1); assert np.diff(starts).min() > 400      # more than four seconds apart


def test_a_key_warms_up_instead_of_throwing_a_ring(tmp_path):
    k = int(np.flatnonzero(g.IS_KEY & (np.abs(g.X - 201) < 8) & (np.abs(g.Y - 131) < 2))[0]); base, lid = np.full((g.N, 3), .2), np.zeros((g.LH, g.LW)); rings, seen = KeyRings(), []
    for n in range(400):
        o, l = rings.apply(ctx(n * .01, None, [k] if n == 0 else ()), base, lid, np.array([1., .4, 0]), True); seen.append(o[k, 0]); far = np.hypot(g.X - g.X[k], g.Y - g.Y[k]) > 80
        assert np.array_equal(l, lid) and np.abs(o[far] - base[far]).max() < .02
    assert seen[0] == pytest.approx(.2) and .4 < max(seen) < .8 and np.argmax(seen) in range(8, 40) and seen[-1] < .22
    e = make(tmp_path); e.change(dict(scene="embers")); e.keys.poll = lambda: [k]; got = []; real = e.rings.apply; e.rings.apply = lambda *a: got.append(a[-1]) or real(*a); e.render(.01); assert got == [True]
    e.change(dict(scene="grid")); e.render(.01); assert got[-1] is False


def test_coal_lumps_keep_their_distance():
    d = Embers(5).lumps; gap = np.hypot(d[:, None, 0] - d[:, 0], d[:, None, 1] - d[:, 1]) + np.eye(len(d)) * 99; assert gap.min() > 1.2 and len(d) == Embers.LUMPS
