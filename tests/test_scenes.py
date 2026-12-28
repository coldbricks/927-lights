"""What each scene of the third batch promises, checked."""
import math
import numpy as np
import pytest
from lights import engine as eng, feeds as fd, geometry as g, pixels as px
from lights.inputs import Analyzer
from lights.shows import SCENES
from lights.shows import mind, epic, world, more
from lights.sheet import CLOCK, demo_feeds
from tests.test_engine import ctx, flashes, make

L = mind.LETTER


def play(s, secs, t=0.0, **k):
    """Run a scene for a while; returns the clock and the last picture."""
    an = k.pop("an", None) or Analyzer()
    for _ in range(round(secs * 100)):
        t += .01
        out = s.step(ctx(t, an, **k))
    return t, out


def lost(rows):
    """How many dots of a sign fall off the slanted ends of the lid."""
    lid = px.lines(*rows)
    return int((lid * ~g.LID_MASK).sum()) + sum(max(px.sign(r).shape[1] - g.LW, 0) * 3 for r in rows)


def test_eyes_follow_sleep_and_wake():
    s = mind.Alive(1); s.step(ctx(0, Analyzer(), mouse=(.4, .5)))
    t, _ = play(s, .5, mouse=(.95, .9)); assert s.gx > .7 and s.gy > .5
    t, _ = play(s, .5, t, mouse=(.05, .1)); assert s.gx < -.7 and s.gy < -.5
    t, _ = play(s, 27, t, mouse=(.05, .1)); assert s.open < .1 and "asleep" in s.info
    t, _ = play(s, .3, t, mouse=(.5, .5)); assert s.open > .8
    for n in range(300): t += .01; s.step(ctx(t, Analyzer(), mouse=(.5 + .2 * math.cos(n * .2), .5 + .2 * math.sin(n * .2))))
    assert s.dizzy > 0


def test_plasma_comes_to_the_finger_and_leaves_again():
    s, i = mind.Plasma(1), L["P"]
    t, _ = play(s, 1); t, (out, _) = play(s, .4, t, held=[i])
    near = np.hypot(s.tip[:, 0] - g.X[i], s.tip[:, 1] - g.Y[i]); assert (near < 8).sum() == s.ARMS - 1
    assert out[i].mean() > .6
    play(s, 1.5, t); assert (np.hypot(s.tip[:, 0] - g.X[i], s.tip[:, 1] - g.Y[i]) < 8).sum() <= 2


def test_quantum_keeps_its_probability_and_collapses_where_you_look():
    s, i = mind.Quantum(1), L["M"]
    s.wait = 99; t, _ = play(s, 3); assert (np.abs(s.psi) ** 2).sum() == pytest.approx(1, abs=1e-6)
    s.step(ctx(t + .01, Analyzer(), [i])); s.step(ctx(t + .02, Analyzer()))
    p = np.abs(s.psi) ** 2; y, x = np.unravel_index(p.argmax(), p.shape)
    assert abs(s.X0 + x * s.CELL - g.X[i]) < 12 and abs(s.Y0 + y * s.CELL - g.Y[i]) < 12 and "looked" in s.info


def test_liquid_never_blows_up_however_hard_you_type():
    s, r, t = mind.Liquid(1), np.random.default_rng(0), 0.0
    for n in range(3000):
        t += .01; s.step(ctx(t, Analyzer(), [int(i) for i in r.choice(np.flatnonzero(g.IS_KEY), 3)] if n % 4 == 0 else ()))
    assert np.isfinite(s.q).all() and np.abs(s.q[:2]).max() < 80 and s.q[2:5].max() < 30


def test_liquid_cannot_be_squeezed_but_can_swirl():
    """What makes a fluid a fluid: a push that would pile it up vanishes at once, a sideways slide carries on."""
    for wave, low, high in ((lambda s: np.cos(3 * math.tau * s.gx / s.GW), 0, .15), (lambda s: np.cos(2 * math.tau * s.gy / s.GH), .85, 1.15)):
        s = mind.Liquid(1); s.q[:] = 0; s.push = lambda *a: None
        s.q[0] = shape = 20 * wave(s); s.flow(0.0)
        assert low <= (s.q[0] * shape).sum() / (shape ** 2).sum() <= high


def test_attitude_flies_its_show_and_obeys_the_mouse():
    s = mind.Horizon(1); t, _ = play(s, sum(leg[0] for leg in s.SHOW) + 1)
    assert np.allclose(s.m @ s.m.T, np.eye(3), atol=1e-9) and np.linalg.det(s.m) == pytest.approx(1)
    s.step(ctx(t, Analyzer(), mouse=(.4, .5)))
    for n in range(300): t += .01; s.step(ctx(t, Analyzer(), mouse=(.85 + .01 * (n % 2), .5)))
    assert "right" in s.info and s.bank > .5
    for n in range(300): t += .01; s.step(ctx(t, Analyzer(), mouse=(.5 + .01 * (n % 2), .1)))
    assert s.climb > .3                                                      # mouse up, nose up


def test_burner_follows_typing_speed():
    s, t = mind.Burner(1), 0.0
    for n in range(600): t += .01; s.step(ctx(t, Analyzer(), [L["E"]] if n % 9 == 0 else ()))
    fast = s.power
    for n in range(400): t += .01; s.step(ctx(t, Analyzer(), [L["E"]] if n % 60 == 0 else ()))
    assert fast > .95 and s.power < .5


def test_the_wall_spells_your_words_and_answers():
    s, an, seen, t = mind.Wall(1), Analyzer(), "", 0.0
    s.turn = 1; s.calm = 0
    for _ in range(1500):
        t += .01; out, _ = s.step(ctx(t, an, text="Go lights"))
        if s.phase == "spell" and s.k == 0 and s.char: seen += s.char
        if s.phase == "spell" and s.char.strip() and s.k < .02: assert out[L[s.char]].max() > .8 and np.argmax(s.heat) == L[s.char]
        if s.phase == "red": break
    assert seen == "GO LIGHTS"
    s.go("glow"); s.step(ctx(t, an, [mind.ENTER])); assert s.phase == "dim" and s.text in s.ANSWERS


def test_mind_trick_holds_perfectly_still_while_you_stare():
    s, an = mind.Trick(1), Analyzer()
    a, b = s.step(ctx(5, an))[0], s.step(ctx(20, an))[0]; assert np.abs(a - b).max() < 1e-6
    after = s.step(ctx(25, an))[0]; keys = g.IS_KEY & (np.arange(g.N) != s.SPOT); assert np.ptp(after[keys]) < 1e-6      # plain white
    a, b = s.step(ctx(36 + 26, an))[0], s.step(ctx(36 + 35, an))[0]; assert np.abs(a - b).max() < 1e-6                  # really stopped


# ---- shows ---------------------------------------------------------------------------------------
def test_wopr_types_on_the_right_keys_and_nobody_ever_wins():
    s, an, seen = epic.Wopr(1), Analyzer(), ""
    for n in range(40):
        t = 4.4 + .16 * (n + 1) + .005
        if n < len(s.ASK) and s.ASK[n] in L:
            out, _ = s.step(ctx(t, an)); keys = np.flatnonzero(g.IS_KEY); assert keys[out[keys].sum(1).argmax()] == L[s.ASK[n]], s.ASK[n]
    for game in s.ties:
        assert sorted(game) == list(range(9)) and not any(set(w) <= set(side) for w in s.WINS for side in (game[::2], game[1::2]))
    out, _ = s.step(ctx(22.9, an)); assert all(out[L[ch]][0] > .7 for ch in s.CODE) and "DEFCON 1" in s.info


@pytest.mark.parametrize("name", ["outrun", "shatter", "stage"])
def test_music_scenes_hit_on_the_beat_but_never_strobe(name):
    """A normal beat must show, and a frantic double kick (8 a second) must stay at or under 3 whole-board flashes a second."""
    for every, seed in ((.5, 1), (.125, 2)):
        s, an, r, lum, bars = SCENES[name](seed), Analyzer(), np.random.default_rng(0), [], []
        for n in range(1200):
            tt = n * .01 + np.arange(480) / 48000; b = tt % every
            an.feed((.5 * np.sin(2 * np.pi * 55 * b) * np.exp(-b / .05) + .01 * r.normal(size=480)).astype(np.float32))
            out = np.clip(s.step(ctx(n * .01, an))[0], 0, 1); lum.append(out.mean()); bars.append(out[g.IS_BAR].mean())
        f = flashes(lum); assert all(((f >= x) & (f < x + 100)).sum() <= 3 for x in f), (every, f)
        if every == .5: assert len(flashes(bars, .15)) >= 18


def test_shatter_puts_the_word_back_together():
    s, an = epic.Shatter(1), Analyzer(); t, _ = play(s, 3.3, text="FOOD = ENEMY"); s.t0 = t - 2
    t, _ = play(s, 1.1, t, text="FOOD = ENEMY"); assert np.abs(s.at[:, :2] - s.home).max() < 1.2


def test_santa_snow_melts_under_your_fingers_and_he_is_where_it_is_midnight():
    s, an, i = epic.Santa(1), Analyzer(), L["B"]; t, _ = play(s, 12); before = s.snow[i]
    s.step(ctx(t, an, [i])); assert before > .3 and s.snow[i] < .1 * before
    for hour, place in ((5, "New York"), (0, "Paris"), (15, "Tokyo"), (12, "Fiji")):     # UTC
        s.step(ctx(18.5, an, clock=CLOCK - 21 * 3600 + hour * 3600)); assert place in s.info, (hour, s.info)


def test_hologram_shapes_fit_the_lid():
    s = epic.Hologram(1); s.step(ctx(0, Analyzer()))
    for n, (p, w, own) in enumerate((*s.SOLID, s.ring)):
        assert len(p) == len(w) == s.COUNT and np.isfinite(p).all() and np.abs(p[:, 1]).max() < 8.3, n


# ---- the real world ------------------------------------------------------------------------------
def test_sun_position():
    utc = lambda y, m, d, h: __import__("calendar").timegm((y, m, d, h, 0, 0))
    assert world.sun_at(utc(2026, 12, 21, 20))[1] == pytest.approx(-23.44, abs=.02) and world.sun_at(utc(2026, 6, 21, 12))[1] == pytest.approx(23.44, abs=.02)
    assert abs(world.sun_at(utc(2026, 3, 20, 15))[1]) < .1
    assert world.sun_at(1798145289)[0] == pytest.approx(227.8942 - 360, abs=.01)                                # the space station service agrees
    assert world.sun_height(-73.8, 42.75, utc(2026, 12, 24, 17)) == pytest.approx(23.8, abs=.4)                  # noon in Albany
    assert world.sun_height(-73.8, 42.75, utc(2026, 12, 24, 5)) < -60


def test_station_track():
    seen = (10.296199845881, 39.113561782428, True, 0.0)
    lon, lat = world.orbit(seen, 0.0); assert (float(lon), float(lat)) == pytest.approx((seen[1], seen[0]), abs=1e-6)
    lon, lat = world.orbit(seen, np.arange(0, 6000, 10.0)); assert np.abs(lat).max() == pytest.approx(51.64, abs=.05)
    lon, lat = world.orbit(seen, 5574.0); assert float(lat) == pytest.approx(seen[0], abs=.01) and (seen[1] - float(lon)) % 360 == pytest.approx(23.3, abs=.3)


def test_new_feeds_parse_and_skip_junk(monkeypatch):
    quake = lambda **k: dict(properties=dict(mag=5.1, time=1798e9, place="10 km S of Somewhere, Chile") | k, geometry=dict(coordinates=[-70, -30, 12]))
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    station = [dict(latitude=1.0, longitude=2.0, timestamp=5), dict(latitude=.9, longitude=2.1, timestamp=6)]
    monkeypatch.setattr(fd, "get_json", lambda url, timeout=6: dict(features=[quake(), quake(mag=None), quake(place=None), dict(properties=None, geometry=None)]) if "usgs" in url else station.pop(0))
    p = fd.Planet(); p.work(); assert [q["place"] for q in p.quakes] == ["Chile", ""] and p.station == (.9, 2.1, False, 6.0)
    for m in ({}, dict(temp=None, wdir="VRB", visib="10+", clouds=None, wxString=None, fltCat=None), dict(visib="M1/4", clouds=[1, {}])):
        w = fd.Weather.read(m); assert w["see"] == 10 and w["wdir"] == -1 and w["cat"] == "VFR"
    rows = [dict(height=n, timestamp=1, tx_count=5, id="ab" * 32, extras=dict(reward=3e8, pool=dict(name="F2Pool")) if n % 2 else None) for n in range(20, 0, -1)]
    tip = [20]
    monkeypatch.setattr(fd, "get_json", lambda url, timeout=6: tip[0] if "tip" in url else [r | dict(height=r["height"] + tip[0] - 20) for r in rows])
    c = fd.Chain(); c.work(); assert c.found == 0 and c.blocks[0]["height"] == 20 and c.blocks[0]["pool"] == "?" and c.blocks[1]["btc"] == 3
    c.work(); assert c.found == 0
    tip[0] = 21; c.work(); assert c.found == 1 and c.blocks[0]["height"] == 21
    monkeypatch.setattr(fd, "get_json", lambda url, timeout=6: [dict(Kp=2.0), dict(Kp=5.33)] if "k-index" in url else [dict(proton_speed=624)])
    s = fd.Space(); s.work(); assert (s.kp, s.wind) == (5.33, 624)


def test_new_live_scenes_wait_politely_and_every_error_is_survivable():
    empty = fd.Feeds()
    for name, word in (("earth", "waiting"), ("sky", "waiting"), ("block", "waiting"), ("aurora", "waiting")):
        s = SCENES[name](1); s.step(ctx(1, Analyzer(), feeds=empty)); assert word in s.info, s.info


def test_quake_replay_and_flight_category_and_new_block():
    e, an, feeds = world.Earth(1), Analyzer(), demo_feeds()
    feeds.planet.quakes = [dict(mag=6.5, at=CLOCK - 12 * 3600, lon=-70.0, lat=-30.0, deep=20.0, place="Chile")]
    from lights.sheet import demo_tick
    demo_tick(feeds, 1); i = px.key_at(*px.key_spot(-70, -30))
    before = e.step(ctx(12.8, an, feeds=feeds, clock=CLOCK))[0][i, 0]; after = e.step(ctx(13.2, an, feeds=feeds, clock=CLOCK))[0][i, 0]
    assert after > before + .3 and "M6.5 Chile" in e.info
    s = world.Sky(1); bar = np.flatnonzero(g.IS_BAR)[0]
    for cat, color in s.CATS.items():
        feeds.weather.now = feeds.weather.now | dict(cat=cat, wx=""); assert s.step(ctx(1, an, feeds=feeds))[0][bar].argmax() == np.argmax(color)
    b, f = world.Block(1), demo_feeds(); demo_tick(f, 0); f.chain.found = 0
    for n in range(100): b.step(ctx(n * .01, an, feeds=f))
    assert b.hit < 0; f.chain.found = 1; b.step(ctx(1.0, an, feeds=f)); out, _ = b.step(ctx(1.6, an, feeds=f)); assert b.hit == 1.0 and not b.replay
    assert np.clip(out[g.IS_KEY], 0, 1).mean(0)[0] > .6                                                         # the whole board goes gold


def test_every_sign_fits_the_lid():
    r = np.random.default_rng(0)
    for _, place in epic.Santa.PLACES: assert lost((place, "IS NEXT")) <= 4, place
    for rows in (*world.Rush.SAYS, ("AVG SPEED", "33 MPH"), ("EXIT 49", "24 MIN"), ("YOU DID", "THIS"), ("PHANTOM", "JAM"), ("SCORE", "12340"), ("YOU DIED", "14 KILLS"), ("BOOSTER", "LANDED"), ("ALTITUDE", "68 KM"),
                 ("NEW BLOCK", "981472"), ("FOUNDRY", "GOT IT"), ("NEXT ONE", "10 MIN?"), ("3,397 TX", "3.18 BTC")):
        assert lost(rows) <= 4, rows
    for n in range(300):                                                    # digits must never lose a corner and read as something else
        w = dict(temp=float(r.integers(-30, 45)), dew=1.0, wdir=float(r.integers(0, 37) * 10 - (n % 9 == 0) * 999), wind=float(r.integers(0, 60)), gust=float(r.integers(0, 80) * (n % 2)),
                 wx="", see=float(r.choice([.25, .5, 1.5, 3, 10])), sky=[("BKN", int(r.integers(1, 250)) * 100)] if n % 3 else [], cat=str(r.choice(["VFR", "MVFR", "IFR", "LIFR"])), at=CLOCK, qnh=float(r.uniform(960, 1050)))
        for page in world.Sky(1).pages(w, "ALB"): assert lost(page) == 0, page


# ---- games ---------------------------------------------------------------------------------------
def test_doom_stays_inside_the_walls_fights_and_restarts():
    s, an, t, kills = world.Doom(3), Analyzer(), 0.0, 0
    for _ in range(9000):
        t += .01; s.step(ctx(t, an)); kills = max(kills, s.kills)
        assert not s.solid(s.x, s.y) and not any(s.solid(m["x"], m["y"]) for m in s.imps)
    assert kills >= 5 and len(s.imps) == 7
    s.step(ctx(t, an, held=[more.W])); assert s.idle < 1 and s.kills == 0 and "demo" not in s.info        # your turn: fresh game
    x = s.x; t, _ = play(s, .5, t, held=[more.W]); assert s.x > x + .5
    a = s.a; t, _ = play(s, .3, t, held=[more.RIGHT]); assert s.a > a + .5
    s.imps[0].update(x=s.x + 2.5 * math.cos(s.a), y=s.y + 2.5 * math.sin(s.a), hp=1); s.shot = -9; k = s.kills
    s.step(ctx(t + .01, an, held=[s.FIRE])); assert s.kills == k + 1
    s.hp = -1; s.step(ctx(t + .02, an)); assert s.dead is not None
    t, _ = play(s, 3, t + .02); assert s.dead is None and s.hp > 90


def test_every_room_of_the_maze_can_be_reached():
    s = world.Doom(1); assert all(s.route(cell) or cell == (int(s.x), int(s.y)) for cell in s.open)


def test_chomp_eats_turns_the_tables_and_clears_the_board():
    s, an, t, cleared, ate = world.Chomp(2), Analyzer(), 0.0, 0, 0
    for _ in range(24000):
        won = s.won; t += .01; s.step(ctx(t, an))
        cleared += won is None and s.won is not None; ate = max(ate, s.combo)
    assert cleared >= 1 and ate >= 1
    s.step(ctx(t, an, [more.LEFT])); assert s.score == 0 and s.lives == 3 and len(s.dots) > 90
    n, at = len(s.dots), s.at; t, _ = play(s, 2.2, t); assert s.dir == "l" and s.at != at and len(s.dots) < n
    s.gh[0].update(at=s.at, old=s.at, out=0.0, k=0.0); s.scared = 0; s.step(ctx(t + .01, an)); assert s.dead is not None
    t, _ = play(s, 2, t + .01); assert s.dead is None and s.lives == 2


def test_rush_hour_never_crashes_and_a_tap_starts_a_jam_that_rolls_backward():
    s, an, t = world.Rush(1), Analyzer(), 0.0; ring = s.ROAD * s.SCALE
    for _ in range(9000):
        t += .01; s.step(ctx(t, an)); gap = (np.roll(np.sort(s.s), -1) - np.sort(s.s)) % ring
        assert gap.min() > 3.8 and s.v.min() >= 0 and s.v.max() < 40, gap.min()
    s = world.Rush(2); s.next = 1e9; t, _ = play(s, 6); i = L["G"]; s.step(ctx(t, an, [i])); front = []
    for n in range(1100):
        t += .01; s.step(ctx(t, an))
        if n in (250, 1050):
            slow = s.s[s.v < 5]; assert len(slow), n
            back = (s.where[i] * s.SCALE - slow + ring / 2) % ring - ring / 2; front.append(float(np.median(back)))
    assert front[1] > front[0] + 20, front                                  # meters farther back up the road


# ---- nobody gets strobed -------------------------------------------------------------------------
def test_guard_stops_a_strobe_and_leaves_normal_light_alone():
    on, off = np.ones(4), np.zeros(4)
    hard = px.Guard(on); f = flashes([hard(on if n % 10 < 5 else off, .01).mean() for n in range(1000)])        # 10 flashes a second go in
    assert len(f) >= 25 and all(((f >= r) & (f < r + 100)).sum() <= 3 for r in f), f
    easy = px.Guard(on); assert all(easy(p, .01) is p for p in (on if n % 40 < 20 else off for n in range(1000)))   # 2.5 a second: untouched


@pytest.mark.parametrize("name", [n for n, s in SCENES.items() if not s.wild])
def test_no_strobe_at_top_speed_with_both_hands_on_the_keys(name, tmp_path, monkeypatch):
    """Speed slider at its end, hammering the keyboard and shaking the mouse."""
    e, r, now, keys, lid = make(tmp_path), np.random.default_rng(1), [0], [], []
    letters = [L[c] for c in "ETAOINSHRDLUWMFYPGBVKJQXZC"]
    monkeypatch.setattr(eng, "pointer", lambda: (.5 + .45 * math.sin(now[0] * .25), .5 + .4 * math.sin(now[0] * .19)))
    e.keys.poll = lambda: [int(r.choice(letters)), mind.ENTER, L[" "]] if now[0] % 12 == 0 else []
    e.change(dict(scene=name, speed=2.5))
    for n in range(2000):
        now[0] = n; e.keys.held = {L[" "], more.W} if n % 12 < 7 else {more.LEFT}
        o, l = e.render(.01); keys.append(o.mean()), lid.append(l.mean())
    for lum in (keys, lid):
        f = flashes(lum); assert all(((f >= x) & (f < x + 100)).sum() <= 3 for x in f), f


# ---- wiring --------------------------------------------------------------------------------------
def test_engine_gives_the_pointer_only_to_scenes_that_ask(tmp_path, monkeypatch):
    asked = []; monkeypatch.setattr(eng, "pointer", lambda: asked.append(1) or (.5, .5)); e = make(tmp_path)
    for name, s in SCENES.items():
        asked.clear(); e.change(dict(scene=name)); e.render(.01); assert bool(asked) == s.mouse, name


def test_every_story_starts_at_its_beginning(tmp_path):
    e = make(tmp_path); e.change(dict(scene="grid"))
    for _ in range(2000): e.render(.01)
    for name, first in (("liftoff", "T minus 10"), ("wopr", "it is typing"), ("trick", "stare at the white H"), ("gate", "dialing")):
        e.change(dict(scene=name)); e.render(.01); assert e.t < .1 and first in e.scene.info, (name, e.scene.info)


def test_scenes_that_draw_their_own_presses_get_no_rings(tmp_path):
    e = make(tmp_path); e.keys.poll = lambda: [L["G"]]; calls = []; real = e.rings.apply
    e.rings.apply = lambda *a: calls.append(1) or real(*a)
    for name, s in SCENES.items():
        calls.clear(); e.change(dict(scene=name, rings=True)); e.render(.01); assert bool(calls) == (not s.solo and not s.game), name


def test_panel_lists_every_scene_once_under_a_heading(tmp_path):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    async def go():
        async with TestClient(TestServer(eng.make_app(make(tmp_path)))) as c:
            return await (await c.get("/layout", headers={"Host": "127.0.0.1:8835"})).json()
    rows = asyncio.run(go())["scenes"]
    assert [r["id"] for r in rows] == list(SCENES) and all(r["group"] and r["name"] and r["tag"] for r in rows)
    assert len({r["name"] for r in rows}) == len(rows) == 141
