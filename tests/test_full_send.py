"""The fourth batch: Ash Airfoil, teams and airlines, full send, and the engine's cuts, tour and stars."""
import cmath
import itertools
import math
import re
import time
import numpy as np
import pytest
from lights import cuts, feeds as fd, geometry as g, pixels as px
from lights.inputs import Analyzer
from lights.shows import SCENES
from lights.shows import ash, mind, party, teams
from lights.sheet import CLOCK, demo_feeds, demo_tick
from tests.test_engine import ctx, flashes
from tests.test_scenes import lost

L, AN = mind.LETTER, Analyzer()
NEW = [s.__name__.lower() for s in ash.ASH + teams.TEAMS + party.PARTY]


def play(s, secs, t=0.0, hits=lambda n: (), dt=.01, **k):
    """Run a scene; hits(n) says which keys go down on frame n."""
    for n in range(round(secs / dt)):
        t += dt
        out = s.step(ctx(t, k.get("an", AN), hits(n), **{a: b for a, b in k.items() if a != "an"}))
    return t, out


# ---- Ash Airfoil ---------------------------------------------------------------------------------
def test_the_air_really_flows_around_that_wing():
    A = ash.Ash
    for a in map(math.radians, (-4, 0, 6, 14)):
        skin = A.MU + A.RAD * 1.0004 * np.exp(1j * np.linspace(0, 2 * np.pi, 400)); wing = (skin + 1 / skin) * cmath.exp(-1j * a)
        _, line, speed, inside = A.flow(wing, a); assert not inside.any() and np.ptp(line) < .01                    # the skin is a streamline
        r = (1 - A.MU) * cmath.exp(-1j * a); spin = 2 * A.RAD * math.sin(a + A.BETA)
        assert abs(1 - A.RAD ** 2 / r ** 2 + 1j * spin / r) < 1e-12                                                # Kutta: smooth off the trailing edge
        assert A.flow(np.array([-400 + 0j, 300j]), a)[2] == pytest.approx([1, 1], abs=.01)                         # undisturbed far away
        assert A.flow(np.array([0j + .05]), a)[3].all()                                                            # and the middle is wing
    top, under = A.flow(np.array([-.6 + .9j, -.6 - .9j]), math.radians(8))[2]; assert top > under + .3               # faster over the top: lift


def test_pull_too_hard_and_it_stalls_burns_and_signs_its_name():
    s = ash.Ash(1); s.step(ctx(0, AN, mouse=(.5, .5))); t, _ = play(s, 1.5, mouse=(.5, .6)); assert "you are flying it" in s.info and "STALL" not in s.info
    seen = []
    for n in range(1200):
        t += .01; s.step(ctx(t, AN, mouse=(.5 + .01 * (n % 2), .05))); seen.append(s.info.split(",")[-1].strip() if "," in s.info else s.info)
    assert seen.index("STALL") < seen.index("burning up") < seen.index("Ash Airfoil")
    out = s.step(ctx(t, AN))[0]; assert all(out[L[c]].min() > .5 for c in "ASH")


def test_takeoff_is_all_about_when():
    for wait, part, streak in ((1.5, "strike", 0), (None, "over", 0), ("rotate", "fly", 1)):
        s = ash.Tailstrike(1); s.idle = 0; t = 0.0
        for n in range(1500):
            t += .01; go = wait == "rotate" and "ROTATE" in s.info or isinstance(wait, float) and abs(t - wait - .5) < .005
            s.step(ctx(t, AN, [ash.SPACE] if go else [L["G"]] if n % 300 == 0 else []))
            if s.part != "roll": break
        assert (s.part, s.streak) == (part, streak), (wait, s.part, s.v)
    t, _ = play(s, 6, t); assert s.part == "roll" and s.v < 80                                                       # next one


def test_mile_high_takes_real_typing():
    s = ash.MileHigh(1); t, _ = play(s, 40, hits=lambda n: [L["E"]] if n % 12 == 0 else []); assert s.members >= 1
    s = ash.MileHigh(1); t, _ = play(s, 4, hits=lambda n: [L["E"]] if n % 12 == 0 else []); t, _ = play(s, 3, t); high = s.alt
    t, _ = play(s, 3, t); assert high > 300 and s.alt < high - 50                                                     # stop and you sink


def test_the_nearest_airliner_gets_the_paint_and_nobody_twice_in_a_row():
    s, feeds = teams.Livery(1), demo_feeds(); demo_tick(feeds, 0); plane = feeds.traffic.planes[0]
    feeds.traffic.planes = [plane | dict(name=n) for n in ("N1N4LY", "DAL", "?", "XYZ12", "DALE55", "SWA88", "DAL42", "DAL42", "SKIER21")]
    order = [s.pick(feeds.traffic) for _ in range(4)]; assert [(p["call"], p["number"]) for p in order[:3]] == [("SOUTHWEST", "88"), ("DELTA", "42"), ("SKIER", "21")]
    assert order[0]["real"] and not order[3]["real"]                                                                  # then a legend, never a made-up flight
    empty = fd.Feeds(); assert not s.pick(empty.traffic)["real"]
    s = teams.Livery(1); t, _ = play(s, 1, feeds=empty); assert not s.now["real"]                                     # still loading: a legend
    t, _ = play(s, 3.2, t); assert s.now["real"] and s.k < 1                                                          # and the real one the moment there is one
    t, _ = play(s, 5, t); assert s.now["real"] and s.k > 5


def test_altitudes_read_like_a_radar_scope():
    f = fd.Feeds(); f.traffic.airport = f.weather.loaded = "ALB"; f.weather.at = time.monotonic(); f.weather.now = dict(qnh=1001.4)       # 29.57, a real evening at ALB
    assert f.height(16350) == "16,000" and f.height(5325) == "5,000" and f.height(100) == "0"                         # low pressure: airplanes send too much
    assert f.height(29000) == "FL290" and f.height(18000) == "FL180"                                                  # nobody corrects a flight level
    f.weather.now = dict(qnh=1030.0); assert f.height(4550) == "5,000"                                                # high pressure: too little
    f.weather.now = dict(qnh=1013.25); assert f.height(16360) == "16,400"                    # standard day: as sent
    for spoil in (lambda: setattr(f.traffic, "airport", "DEN"), lambda: setattr(f.weather, "at", time.monotonic() - 8000), lambda: setattr(f.weather, "now", dict(qnh=None)), lambda: setattr(f.weather, "now", None)):
        f.traffic.airport, f.weather.at, f.weather.now = "ALB", time.monotonic(), dict(qnh=1001.4); spoil(); assert f.height(16360) == "16,400"          # never with another place's weather, or old weather
    s, feeds = teams.Livery(1), demo_feeds(); demo_tick(feeds, 0); feeds.traffic.planes = [feeds.traffic.planes[0] | dict(name="GJS4485", alt=16360, rate=0)]
    feeds.weather.now = None; t, _ = play(s, 3, feeds=feeds); assert s.now["line"] == "16,400"
    feeds.weather.now, feeds.weather.loaded, feeds.weather.at = dict(qnh=1001.4), feeds.traffic.airport, time.monotonic(); play(s, 2, t, feeds=feeds); assert s.now["line"] == "16,000"        # the report arrives a moment later


def test_every_call_sign_and_every_tail():
    coats = {}
    for code, (call, who, *coat) in teams.AIR.items():
        pages = [re.split("[|/]", call), (who, "12345")] if re.search("[|/]", call) else [(call, "12345"), (who, "11,000"), (who, "FL360")]
        for page in pages: assert lost(page) <= (len(page) == 2 and page[-1].isalpha()), (code, page)                     # digits stay whole; a word may lose one corner dot
        c = teams.Livery.coat(*coat); assert c.shape == (g.N, 3) and 0 <= c.min() and c.max() <= 1 and np.ptp(c[g.IS_KEY], axis=0).max() > .3, code
        coats[code] = c
    for call, number, who, coat in teams.CLASSIC: assert lost((call, number)) == 0 and lost((who,)) == 0 and teams.Livery.coat(*coat).max() <= 1
    assert np.abs(coats["DAL"] - coats["UAL"]).max() > .5 and np.abs(coats["SWA"] - coats["JBU"]).max() > .5


# ---- full send -----------------------------------------------------------------------------------
def test_combo_counts_climbs_and_breaks():
    s = party.Combo(1); t, _ = play(s, 5, hits=lambda n: [L["K"]] if n % 10 == 0 else []); assert s.n == 50 and "on fire" in s.info
    t, _ = play(s, 2.1, t); assert s.n == 50
    t, _ = play(s, .4, t); assert s.n == 0 and s.best == 50
    t, _ = play(s, 30, t); assert s.best == 50 and "demo" in s.info                                                  # the demo does not set your record


def test_the_drop_comes_only_after_they_hold_it_back():
    def song(holes, secs=16):
        s, an, r, drops = party.Stage(1), Analyzer(), np.random.default_rng(0), []
        for n in range(secs * 100):
            t = n * .01; tt = t + np.arange(480) / 48000; b = tt % .5; on = not any(a < t < z for a, z in holes)
            an.feed((.5 * np.sin(2 * np.pi * 55 * b) * np.exp(-b / .1) * on + .1 * np.sin(2 * np.pi * 440 * tt) + .04 * r.normal(size=480)).astype(np.float32))
            was = s.drop; s.step(ctx(t, an)); drops += [t] if s.drop != was else []
        return drops
    assert song([]) == []
    d = song([(6.95, 10.98)]); assert len(d) == 1 and abs(d[0] - 11) < .12
    s = party.Stage(1); t, _ = play(s, 5, an=Analyzer()); assert "waiting for the music" in s.info


def test_the_slot_machine_is_honest():
    S = party.Slots; back, often = S.odds(); count = {n: S.STRIP.count(n) / 20 for n in range(6)}
    assert all(S.STRIP.count(n) == s[1] for n, s in enumerate(S.SYMBOLS)) and len(S.STRIP) == 20
    by_hand = sum(count[n] ** 3 * s[2] for n, s in enumerate(S.SYMBOLS)) + 3 * count[4] ** 2 * (1 - count[4]) * 2
    assert back == pytest.approx(by_hand) and .9 < back < 1 and often == pytest.approx(sum(p ** 3 for p in count.values()) + 3 * count[4] ** 2 * (1 - count[4]))
    s, t, coins = S(3), 0.0, 100; s.idle, s.demo = 0, False
    for n in range(40):
        s.step(ctx(t, AN, [ash.SPACE])); assert s.part == "spin"; coins += -1
        t, _ = play(s, 3.8, t); assert s.part == "show" and [S.STRIP[int(i) % 20] for i in s.stop] == s.line; coins += S.pay(*s.line); assert s.coins == coins
    kept = s.coins; t, _ = play(s, 60, t); assert s.demo and s.coins == kept                                          # the demo spends nobody's coins


def test_the_countdown_is_the_real_one():
    eve = time.mktime((2027, 1, 1, 0, 0, 0, 0, 0, -1)); s = party.Midnight(1)
    s.step(ctx(1, AN, clock=eve - 3 * 86400 - 3661)); assert "2027 is 3 days 01:01:01 away" in s.info
    for n in (9, 5, 1):
        out, _ = s.step(ctx(2, AN, clock=eve - n + .05)); assert out[L[str(n)]].min() > .9, n
    s.step(ctx(3, AN, clock=eve - .01)); before = len(s.kb.s); s.step(ctx(3.01, AN, clock=eve + .01)); assert s.info == "happy 2027" and len(s.kb.s) > before + 100
    s.step(ctx(4, AN, clock=eve + 3599)); assert s.info == "happy 2027"
    s.step(ctx(5, AN, clock=eve + 3601)); assert s.info.startswith("2028 is 364 days")


def test_the_tower_never_lies_about_a_gap():
    """If the space bar is green it works, every time. If the next one is inside five seconds it never does."""
    s, t = party.Squeeze(1), 0.0
    for n in range(30000):
        t += .01; s.idle = 0; s.step(ctx(t, AN, [ash.SPACE] if s.fits() else [])); assert s.lives == 3 and s.over is None
    assert s.ops > 60
    s, t = party.Squeeze(2), 0.0
    for n in range(60000):
        t += .01; s.idle = 0; bad = s.landing is None and s.rolling is None and s.queue and .5 < s.eta[0] < s.ROLL - .3; was = s.lives
        s.step(ctx(t, AN, [ash.SPACE] if bad else []))
        if s.over is not None: break
    assert s.lives == 0 and "0 left" in s.info
    ops = s.ops; t, _ = play(s, 5.2, t); assert s.over is None and s.lives == 3 and s.best == ops


# ---- signs ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("bahn", [True, False])
@pytest.mark.parametrize("text, font, rows", [("ROTATE", "agency", 13), ("AIRFOIL", "agency", 13), ("UNREAL", "agency", 11), ("2027", "agency", 14), ("ASH", "impact", 15)])
def test_words_fit_without_office(text, font, rows, bahn, monkeypatch):
    """Agency FB comes with Microsoft Office. GitHub's PCs do not have it, and neither does everybody else."""
    from lights import lidtext as lt
    before = px.word(text, font, rows).shape[1] if font in lt.FONTS else 99; monkeypatch.setattr(lt, "_fonts", {}); px._word.cache_clear()
    for gone in ("agency", "impact", "slab", "stencil"): monkeypatch.delitem(lt.FONTS, gone, raising=False)
    if not bahn: monkeypatch.setattr(lt, "STAND_IN", {})
    ink = px.big(text, font, rows); px._word.cache_clear(); assert ink.sum() > 40 and (ink * ~g.LID_MASK).sum() <= .03 * ink.sum(), before


@pytest.mark.parametrize("name", NEW)
def test_nothing_it_writes_falls_off_the_lid(name, monkeypatch):
    """Records every sign the scene really draws, through its whole story, played badly and played well."""
    seen, bigs = set(), set()
    for m in (ash, teams, party):
        monkeypatch.setattr(m, "lines", lambda *rows, gain=1.0, need=False: seen.add(rows) or px.lines(*rows, gain=gain, need=need), raising=False)
        monkeypatch.setattr(m, "big", lambda text, font="impact", rows=11, gain=1.0, du=0, dv=0, need=False: bigs.add((text, font, rows)) or px.big(text, font, rows, gain, du, dv, need), raising=False)
    for seed, hits in ((1, lambda n: ()), (2, lambda n: [ash.SPACE] if n % 170 == 0 else [L["AKYNG5"[n // 14 % 6]]] if n % 14 == 0 and n < 6000 else [])):
        play(SCENES[name](seed), 95, hits=hits, dt=.02)
    for rows in seen: assert lost(rows) <= 4, rows
    for text, font, rows in bigs:
        ink = px.big(text, font, rows); assert (ink * ~g.LID_MASK).sum() <= .03 * ink.sum() and px.word(text, font, rows).shape[1] <= g.LW, (text, font, rows)


# ---- cuts, tour, stars ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", cuts.KINDS)
def test_a_cut_starts_with_the_old_and_ends_with_the_new(kind):
    r = np.random.default_rng(0); old, new = (r.random((g.N, 3)), r.random((15, 68))), (r.random((g.N, 3)), r.random((15, 68)))
    c = next(c for c in (cuts.Cut(old, np.array([1, .5, 0]), seed=n) for n in range(400)) if c.kind == kind)
    first = c(1e-9, *new); assert np.allclose(first[0], old[0]) and np.allclose(first[1], old[1])
    seen = [(lambda a: (a[0].min(), a[0].max(), a[1].min(), a[1].max(), np.abs(a[0] - old[0]).max(1) > .02))(c(.01, *new)) for _ in range(40)]
    assert min(s[0] for s in seen) >= 0 and max(s[1] for s in seen) <= 1 and .1 < seen[-1][4].mean() < .95            # halfway: part old, part new
    for _ in range(60): last = c(.01, *new)
    assert c.k == 1 and np.allclose(last[0], new[0]) and np.allclose(last[1], new[1])


def ride(e, secs, dt=.05):
    seen = [e.state["scene"]]
    for _ in range(round(secs / dt)):
        for f in e.feeds.all().values(): f.at = time.monotonic()
        e.audio.an.level = .1; e.render(dt)
        if e.state["scene"] != seen[-1]: seen.append(e.state["scene"])
    return seen
