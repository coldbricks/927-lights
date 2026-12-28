"""LEVEL HORIZON: the same scenes, with the lid level with the laptop instead of tilted with the banner."""
import json
import math
import time
import numpy as np
import pytest
from lights import engine as eng, geometry as g
from lights.inputs import Analyzer
from lights.shows import SCENES
from lights.shows.film import Above, Film
from tests.test_engine import ctx, flashes, make

LEVEL = [n for n, s in SCENES.items() if s.can_level]
REELS = [n for n in LEVEL if issubclass(SCENES[n], Film)]
M, ROW, HALF = g.LID_MASK, (g.U + g.V).astype(int), (g.U - g.V).astype(int)       # the real rows and half columns of the lid


def line(lid, dark=False):
    """The row of the brightest (or darkest) light in every half column that has at least 20 rows around the middle."""
    rows = []
    for x in range(12, 42):
        at = M & (HALF == x)
        v, y = lid[at], ROW[at]
        rows.append(y[v.argmin() if dark else v.argmax()])
    return np.array(rows)


def test_the_grid_is_the_one_asus_drew():
    assert math.degrees(math.atan(g.RISE)) == pytest.approx(34.7, abs=.2)                      # ASUS's picture of the lid: 34.8
    for y in range(68): assert np.ptp(g.LV[M & (ROW == y)]) < 1e-9                              # one LED row, one height
    assert np.hypot(*(np.diff(q, axis=1)[0, 0] for q in (g.LU, g.LV))) == pytest.approx(1)      # a step along the banner stays one step
    assert np.allclose(g.LU[::-1, ::-1], 67 - g.LU) and np.allclose(g.LV[::-1, ::-1], 14 - g.LV)
    u, v = g.lid_cell(g.LU, g.LV); assert (u == g.U).all() and (v == g.V).all()
    top, low = g.lid_edges(g.LU[M]); assert (g.LV[M] >= top - .6).all() and (g.LV[M] <= low + .6).all()


def test_which_scenes_go_level():
    """The ones with a horizon, or where something falls or rises. Words, stages, airplanes, cars and everything seen from above run along the banner."""
    assert {"above", "lake", "orbit", "neon", "horizon", "outrun", "aurora", "storm", "inferno", "volcano"} | {
        "redeye", "snowday", "popcorn", "laundromat", "moon", "lava", "dusk", "tide", "fireflies", "deepsea", "bullet", "sky", "eve", "baldmountain", "towerlights", "blackout77", "redsprite", "greenflash"} == set(LEVEL)
    assert not any(SCENES[n].can_level for n in ("blinders", "keylight", "ghostlight", "walkin", "airliner", "twa", "champagneroom", "bowlingalley") if n in SCENES)


@pytest.mark.parametrize("name", LEVEL)
def test_level_view_is_valid_moving_fast_and_different(name):
    a, b, an, lid, cost = SCENES[name](1), SCENES[name](1), Analyzer(), [], 0.0
    apart, dt = 0.0, max(15, min(getattr(SCENES[name], "LOOP", 15), 125)) / 1500                 # the slow ones need their whole evening
    for n in range(1500):
        flat = a.step(ctx(n * dt, an, dt=dt))[1]
        t0 = time.perf_counter(); o, l = b.step(ctx(n * dt, an, level=True, dt=dt)); cost += time.perf_counter() - t0
        assert o.shape == (117, 3) and l.shape == (15, 68) and np.isfinite(o).all() and np.isfinite(l).all()
        lid.append(np.clip(l, 0, 1)); apart = max(apart, np.abs(np.clip(flat, 0, 1) - lid[-1])[M].mean())
    lid = np.array(lid)
    assert cost / 1500 < .005 and lid[:, M].std(0).max() > .05 and apart > .02                     # a few snowflakes on a dark lid are not much light
    assert lid[:, M].max(0).mean() > .15 and (lid[:, M].max(0) > .02).mean() > .6, "too much of the lid never lights up"


@pytest.mark.parametrize("name", LEVEL)
def test_level_view_never_strobes(name):
    s, an, top = SCENES[name](2), Analyzer(), []
    for n in range(int(max(30, getattr(s, "LOOP", 0) + 2) * 100)):
        top.append(np.clip(s.step(ctx(n * .01, an, level=True))[1], 0, 1)[M].mean())
    f = flashes(top); assert all(((f >= r) & (f < r + 100)).sum() <= 3 for r in f), f


@pytest.mark.parametrize("name", [n for n in LEVEL if n not in ("storm", "volcano", "above")])       # those three roll dice for the lid too
def test_the_keys_do_not_care(name):
    a, b, an = SCENES[name](1), SCENES[name](1), Analyzer()
    for n in range(300):
        assert np.array_equal(a.step(ctx(n * .01, an))[0], b.step(ctx(n * .01, an, level=True))[0])


def test_the_horizon_really_is_level():
    s, an = SCENES["horizon"](1), Analyzer()                                                    # wings level: the white line runs along one row
    lid = s.step(ctx(.0, an, level=True))[1] * (np.abs(g.LU - 33.5) > 8); r = line(lid)[[0, 1, 2, 3, -4, -3, -2, -1]]; assert np.ptp(r) <= 1 and abs(r.mean() - 40.5) < 1.5
    tilted = s.step(ctx(.01, an))[1] * (np.abs(g.U - 33.5) > 8); r = line(tilted); assert np.ptp(r[[0, 1, 2, 3]]) >= 2
    s = SCENES["outrun"](1); lid = s.step(ctx(5.0, an, level=True))[1]
    row = np.array([lid[M & (ROW == y) & (HALF > 14) & (HALF < 40)].mean() for y in range(36, 50)]); assert 36 + row.argmax() in (42, 43)
    s = SCENES["lake"](1); lid = s.frame(30.0, True)[1]                                          # the dark far shore
    shore = line(np.where((ROW > 26) & (ROW < 46), lid, 9.0), dark=True); assert np.ptp(np.sort(shore)[3:-3]) <= 3


@pytest.mark.parametrize("name", REELS)
def test_level_films_are_whole_loop_and_fill_the_grid(name):
    s = SCENES[name](1); q = s.upright["lid"]
    assert q.shape == (len(s.keys_), 1020) and q.dtype == np.uint8                               # as long as the film, every spot of the grid
    l = q[:, M.ravel()] / 255; assert np.quantile(l, .95) > .25 and l.std(1).mean() > .08
    corners = q[:, (~M & M[::-1, ::-1]).ravel()]; assert corners.max(0).min() > 4 and corners.max(0).mean() > 25       # FLIP LID looks at these
    assert .55 < l.mean() / (s.lid_.mean() / 255) < 1.8, "one view much brighter than the other"
    d = q.astype(int); step = np.abs(np.diff(d, axis=0)).mean(1); assert np.abs(d[-1] - d[0]).mean() <= max(np.quantile(step, .98) * 1.5, 1.0)
    for t in (3.0, 17.38, s.LOOP - .02):
        a, m, b = (s.frame(t + x, True)[1] for x in (0, .01, .02)); assert np.abs(m - (a + b) / 2).max() < .003


def test_level_lightning_adds_light_and_survives_the_switch():
    s = Above(1); s.wait = s.quiet = 1e9
    dark = s.step(ctx(20.0, None, level=True))[1]
    for cell in range(8):
        s.fires = []; s.fire(s.now, cell, 1.4); s.step(ctx(20.0, None, level=True)); lit = s.step(ctx(20.0, None, level=True))[1]
        assert (lit - dark).min() > -1e-6 and np.sort((lit - dark)[M])[-30] > .1, cell
    s.fire(s.now, 3, 1.5, [.1, .2])
    for n in range(8): out, lid = s.step(ctx(20.0, None, level=n % 2 == 0)); assert np.isfinite(lid).all() and lid.max() <= 1.001
    s = Above(3); seen = 0
    for n in range(12000):
        out, lid = s.step(ctx(.01 * n, None, level=True))
        if s.sprites and .02 < s.now - s.sprites[0][0] < .06: seen += 1
    assert seen


def test_supercell_strikes_straight_down_when_level():
    for seed in range(12):
        s, an = SCENES["storm"](seed), Analyzer(); s.wait = 1e9; s.step(ctx(0, an, level=True)); s.strike(.01, "ground", True); s.wait = 1e9
        x = g.LU[M & (s.lid > .8)]; y = g.LV[M & (s.lid > .8)]
        assert np.ptp(y) > 9 and abs(np.polyfit(y, x, 1)[0]) < 1.2, seed                         # top edge to bottom edge, more down than sideways


# ---- the switch ----------------------------------------------------------------------------------
def test_switch_is_off_by_default_remembered_and_only_for_scenes_that_can(tmp_path):
    assert eng.DEFAULTS["level"] is False and eng.clean(dict(level=True)) == dict(level=True) and eng.clean(dict(level=1)) == {}
    e = make(tmp_path); told = []; e.change(dict(scene="lake", level=True, rings=False)); e.render(.01); assert e.level
    for name in SCENES:
        e.change(dict(scene=name)); e.render(.01); assert e.level is SCENES[name].can_level, name
    assert make(tmp_path).state["level"] is True
    old = json.loads((tmp_path / "s.json").read_text()); del old["level"]; (tmp_path / "s.json").write_text(json.dumps(old))
    assert make(tmp_path).state["level"] is False                                                # settings from before the switch existed


@pytest.mark.parametrize("name", ["lake", "horizon", "above"])
def test_switching_melts_from_one_view_to_the_other(name, tmp_path):
    e = make(tmp_path); e.change(dict(scene=name, rings=False)); e.render(.01)
    if hasattr(e.scene, "wait"): e.scene.wait = 1e9                 # no lightning now: a real strike is a jump too, just not the one this is about
    for _ in range(100): old = e.render(.01)
    for want in (True, False):
        e.change(dict(level=want)); steps, was = [], old[1]
        first = e.render(.01)[1]; assert np.abs(first - was).mean() < .02                        # nothing jumps
        for _ in range(90):
            now = e.render(.01); steps.append(np.abs(now[1] - was).mean()); was = now[1]
        assert e.level is want and e.turn is None and max(steps) < .06
        old = now


def test_flip_turns_the_level_view_too_and_leaves_no_dead_corner(tmp_path):
    e = make(tmp_path); e.change(dict(scene="lake", level=True, rings=False, flip=True)); e.render(.01)
    for _ in range(100): flat = e.render(.01)[1]
    want = np.clip(e.scene.frame(e.t, True)[1], 0, 1)[14 - g.LID_V, 67 - g.LID_U]
    assert np.allclose(flat, want, atol=.02) and flat.min() > .02


def test_the_panel_knows_which_scenes_can(tmp_path):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    async def go():
        async with TestClient(TestServer(eng.make_app(make(tmp_path)))) as c:
            r = await c.get("/layout", headers={"Host": "127.0.0.1:8835"}); assert [s["id"] for s in (await r.json())["scenes"] if s["level"]] == LEVEL
            page = await (await c.get("/", headers={"Host": "127.0.0.1:8835"})).text(); assert 'id="level"' in page and "THE LID FROM BEHIND" in page
    asyncio.run(go())
