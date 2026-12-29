import json, re, time, types
from pathlib import Path
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
import asyncio
from lights import engine as eng, geometry as g
from lights.outputs import laptop as devices
from lights.inputs import Analyzer
from lights.shows import SCENES
from lights.shows.base import KeyRings
from lights.shows import more
from lights import feeds as fd
from lights import lidtext as lt
from lights.sheet import CLOCK, demo_feeds, demo_tick


FEEDS = demo_feeds()


def ctx(t, an, hits=(), held=(), feeds=None, mouse=None, text="TEST 123", clock=None, level=False, dt=.01):
    if feeds is None:
        feeds = FEEDS
        demo_tick(feeds, t)
    return types.SimpleNamespace(t=t, dt=dt, real=dt, audio=an, hits=list(hits), held=set(held), feeds=feeds, text=text,
                                 mouse=mouse, clock=CLOCK + t if clock is None else clock, level=level)


def test_other_laptops_are_left_alone(monkeypatch):
    asked = []; monkeypatch.setattr(devices.hid, "enumerate", lambda *a: asked.append(a) or []); monkeypatch.setattr(devices, "model", lambda: "ROG Zephyrus G14 GA402")
    for d in (devices.Keyboard(), devices.Lid()):
        with pytest.raises(OSError, match="G835"): d.open()
    assert not asked
    monkeypatch.setattr(devices, "model", lambda: "ROG Strix SCAR 18 G835LX_G835LX")
    with pytest.raises(OSError, match="not found"): devices.Lid().open()
    assert asked


@pytest.mark.parametrize("name", SCENES)
def test_scene_is_valid_moving_and_fast(name):
    s, an, kb, lid = SCENES[name](1), Analyzer(), [], []
    cost = time.perf_counter()
    for n in range(1500):
        o, l = s.step(ctx(n * .01, an, [50] if n % 40 == 0 else ()))
        assert o.shape == (117, 3) and l.shape == (15, 68) and np.isfinite(o).all() and np.isfinite(l).all()
        kb.append(o), lid.append(l)
    cost = (time.perf_counter() - cost) / 1500 * 1000
    assert cost < 5, f"{cost:.1f} ms"
    assert np.clip(kb, 0, 1).std(0).max() > .02 and np.clip(lid, 0, 1).std(0).max() > .05
    assert np.clip(kb, 0, 1).max() > .2


@pytest.mark.parametrize("name", SCENES)
def test_scene_still_smooth_after_three_days(name):
    s, an = SCENES[name](1), Analyzer()
    a = s.step(ctx(259200.0, an))[0]
    b = s.step(ctx(259200.01, an))[0]
    assert np.isfinite(b).all() and np.median(np.abs(np.clip(b, 0, 1) - np.clip(a, 0, 1))) < .1


def flashes(lum, swing=.1):
    """Times of each rise of at least `swing` that follows a fall of at least `swing`."""
    out, low, high, up = [], lum[0], lum[0], False
    for n, v in enumerate(lum):
        if up:
            high = max(high, v)
            if v < high - swing: up, low = False, v
        else:
            low = min(low, v)
            if v > low + swing: up, high = True, v; out.append(n)
    return np.array(out)


def test_flash_counter_counts():
    assert len(flashes(np.tile([0.] * 10 + [1.] * 10, 5))) == 5


@pytest.mark.parametrize("name", [n for n in SCENES if n != "boom"])        # boom follows the music
def test_no_strobe(name):
    """Keys or lid, the whole picture must not flash more than 3 times in any second (10% swings count). Every story plays to its end."""
    s, an = SCENES[name](2), Analyzer()
    keys, top = [], []
    for n in range(int(max(30, getattr(s, "LOOP", 0) + 2) * 100)):
        out, lid = s.step(ctx(n * .01, an))
        assert np.isfinite(out).all() and np.isfinite(lid).all(), n * .01
        keys.append(np.clip(out, 0, 1).mean()), top.append(np.clip(lid, 0, 1)[g.LID_MASK].mean())
    for lum in (keys, top):
        f = flashes(lum)
        assert all(((f >= r) & (f < r + 100)).sum() <= 3 for r in f), f


def test_bass_hits_are_counted_and_quiet_is_quiet():
    an, r = Analyzer(), np.random.default_rng(0)
    for n in range(1000):                                    # 10 s, a kick every 0.5 s over hats and noise
        tt = n * .01 + np.arange(480) / 48000
        b = tt % .5
        an.feed((.5 * np.sin(2 * np.pi * 55 * b) * np.exp(-b / .1) + .04 * r.normal(size=480)).astype(np.float32))
    assert 18 <= an.kicks <= 21
    quiet = Analyzer()
    for _ in range(300):
        quiet.feed(np.zeros(480, np.float32))
    assert quiet.kicks == 0 and quiet.bands.max() < .01


class FakeHid:
    def __init__(self): self.sent = []
    def send_feature_report(self, b): self.sent.append(bytes(b)); return len(b)
    def error(self): return ""
    def close(self): pass


def test_keyboard_sends_every_lamp(monkeypatch):
    fake = FakeHid()
    monkeypatch.setattr(devices, "_open", lambda *a: fake)
    k = devices.Keyboard(); h = k.open()
    f = np.random.default_rng(0).integers(0, 255, (117, 3)).astype(np.uint8)
    for _ in range(3): k.write(h, f)
    seen = {}
    for b in fake.sent[1:]:
        assert b[0] == 4 and 1 <= b[1] <= 8 and len(b) == 51
        for n in range(b[1]): seen[b[3 + 2 * n] | b[4 + 2 * n] << 8] = tuple(b[19 + 4 * n:22 + 4 * n])
    assert seen == {i: tuple(f[i]) for i in range(117)}
    count = len(fake.sent); k.write(h, f); assert len(fake.sent) == count      # nothing changed, nothing sent
    k.release(h); assert fake.sent[-1] == bytes([6, 1])


def test_no_lamp_starves():
    """Worst case: 97 lamps change wildly every tick while 20 creep. How long is any lamp wrong?"""
    k = devices.Keyboard(); k.shown = np.zeros((117, 3), np.int16); k.age = np.zeros(117); r = np.random.default_rng(0)
    right = np.zeros(117); worst = 0
    for n in range(600):
        f = r.integers(0, 255, (117, 3)).astype(np.uint8); f[:20] = 1 + n // 10
        ids = k.pick(f); k.shown[ids] = f[ids]; k.age[ids] = 0
        right[(k.shown == f).all(1)] = n
        worst = max(worst, (n - right).max())
    assert worst < 60, worst


def test_the_web_page_keeps_the_same_pace():
    """The pretend laptop in the browser: never more than 48 lamps per trip, 104 trips and 60 lids a second, and it always arrives."""
    from lights.pace import AT_ONCE, KEYS_HZ, LID_HZ, Pretend
    p, r = Pretend(), np.random.default_rng(3); a, b = (r.integers(1, 255, (117, 3)).astype(np.uint8) for _ in "ab"); lid = [np.full(810, k, np.uint8) for k in range(200)]
    assert ((p.step(a, lid[0], 1 / KEYS_HZ)[0] == a).all(1)).sum() == AT_ONCE
    for _ in range(2): p.step(a, lid[0], 1 / KEYS_HZ)
    assert (p.step(a, lid[0], 0)[0] == a).all()
    for hz in (30, 60, 90, 144, 240):                       # whatever the screen does
        p = Pretend(); new = sum(p.step(b if n % 2 else a, lid[n % 200], 1 / hz)[1] is lid[n % 200] for n in range(hz)); assert abs(new - min(hz, LID_HZ)) <= 1, (hz, new)


def test_lid_packets(monkeypatch):
    fake = FakeHid(); monkeypatch.setattr(devices, "_open", lambda *a: fake)
    l = devices.Lid(); h = l.open()
    heads = [b[1:4] for b in fake.sent]
    assert bytes.fromhex("c30100") in heads and bytes.fromhex("c40180") in heads     # display on, built-in off
    fake.sent.clear()
    f = (np.arange(810) % 251).astype(np.uint8); l.write(h, f)
    a, b, c = fake.sent
    assert a[:7] == bytes.fromhex("5ec0020100ea01") and b[:7] == bytes.fromhex("5ec002eb014001") and c[:3] == bytes.fromhex("5ec003")
    assert a[7:497] + b[7:327] == f.tobytes() and {len(x) for x in fake.sent} == {640}
    fake.sent.clear(); l.claimed -= 6; l.write(h, f); l.write(h, f)                 # Crate took it back: reclaim once
    assert [x[1:4] for x in fake.sent].count(bytes.fromhex("c40180")) == 1 and len(fake.sent) == 9
    l.release(h); assert fake.sent[-1][1:4] == bytes.fromhex("c40100")               # built-in back on


def make(tmp_path):
    keys = types.SimpleNamespace(poll=lambda: [], held=set(), off_pressed=lambda: False)
    audio = types.SimpleNamespace(an=Analyzer(), wanted=__import__("threading").Event(), error="")
    return eng.Engine(tmp_path / "s.json", keys, audio, demo_feeds())


def test_engine_switches_scenes_and_only_listens_when_needed(tmp_path):
    e = make(tmp_path)
    for name in list(SCENES) * 2:
        e.change(dict(scene=name))
        for _ in range(80):
            o, l = e.render(.01)
            assert o.shape == (117, 3) and l.shape == (810,) and 0 <= o.min() and o.max() <= 1 and 0 <= l.min() and l.max() <= 1
        assert e.audio.wanted.is_set() == (SCENES[name].audio or SCENES[name].hears)
        assert {n for n, f in e.feeds.all().items() if f.wanted.is_set()} == set(SCENES[name].needs + SCENES[name].likes)
    assert make(tmp_path).state["scene"] == list(SCENES)[-1]


def test_flip_turns_lid_half_way_round(tmp_path):
    e = make(tmp_path); e.change(dict(scene="approach", rings=False)); e.render(.01)
    lid = np.arange(1020.).reshape(15, 68) / 1020
    e.scene.step = lambda c: (np.zeros((117, 3)), lid)
    a = e.render(.01)[1]; e.change(dict(flip=True)); b = e.render(.01)[1]
    assert np.allclose(a, lid[g.LID_V, g.LID_U]) and np.allclose(b, lid[14 - g.LID_V, 67 - g.LID_U])


def test_bad_settings_are_ignored():
    assert eng.clean(dict(scene="nope", bright=float("nan"), speed=99, on=1, text="a\nb" * 60, junk=1)) == dict(speed=2.5, text=("ab" * 60)[:60])


def test_server_rejects_other_sites(tmp_path):
    async def go():
        e = make(tmp_path)
        async with TestClient(TestServer(eng.make_app(e))) as c:
            ok = {"Host": "127.0.0.1:8835"}
            assert (await c.get("/layout", headers=ok)).status == 200
            assert (await c.get("/layout", headers={"Host": "evil.example"})).status == 403
            for bad in ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}):
                assert (await c.post("/set", json={}, headers=ok | bad)).status == 403
                assert (await c.get("/ws", headers=ok | bad)).status == 403
            r = await c.post("/set", json=dict(scene="storm"), headers=ok | {"Origin": "http://127.0.0.1:8835"})
            assert r.status == 200 and e.state["scene"] == "storm"
            assert (await c.post("/set", data="[1]", headers=ok)).status == 400
    asyncio.run(go())


def test_whose_laptop_is_it(monkeypatch):
    for argv, name, mine in ((), "ROG Strix SCAR 18 G835LX", True), (("--no-laptop",), "ROG Strix SCAR 18 G835LX", False), ((), "HP Pavilion", False), (("--any-laptop",), "ROG Strix SCAR 16 G635LX", True):
        monkeypatch.setattr(devices, "model", lambda: name); monkeypatch.setattr(devices.sys, "argv", ["lights", *argv]); assert devices.ours() is mine, (argv, name)


def test_on_any_other_pc_the_lights_around_it_play(tmp_path, monkeypatch):
    def no(*a): raise AssertionError("somebody else's laptop was touched")
    monkeypatch.setattr(devices, "model", lambda: "HP Pavilion"); monkeypatch.setattr(devices, "Keyboard", no); monkeypatch.setattr(devices, "Lid", no); monkeypatch.setattr(devices.hid, "enumerate", no)
    e = make(tmp_path); seen = []; e.rig = types.SimpleNamespace(sent={}, lit=False, paint=lambda out, *a: seen.append(out.max()), settle=lambda: None, stop=lambda: None, colors=lambda: b"", status=lambda: [])
    e.change(dict(scene="aurora")); e.start(); time.sleep(.8); s = e.status(); e.quit.set(); e.join(3)
    assert s["laptop"] is False and s["error"] == "" and (s["kb"], s["lid"]) == (0, 0) and s["info"] and len(seen) > 20 and max(seen) > .1 and e.rig.lit is False
    assert make(tmp_path).laptop is False


def test_putting_things_back_works_on_any_pc(monkeypatch, capsys):
    monkeypatch.setattr(devices, "model", lambda: "HP Pavilion"); monkeypatch.setattr(eng.sys, "argv", ["lights", "--release"]); monkeypatch.setattr(eng, "hand_back", lambda: iter(["all back"]))
    monkeypatch.setattr(devices.hid, "enumerate", lambda *a: 1 / 0); eng.main(); assert capsys.readouterr().out.strip() == "all back"


def test_a_pc_out_of_memory_does_not_stop_the_show(tmp_path, monkeypatch):
    """Seen on 2026-12-27: something else took 44 GB, Windows had no timer left for time.sleep, and the lights would have frozen."""
    from lights import clock
    def refuse(s): raise OSError(1450, "Insufficient system resources exist to complete the requested service")
    monkeypatch.setattr(devices, "Keyboard", devices.Nobody); monkeypatch.setattr(devices, "Lid", devices.Nobody); real = time.sleep
    monkeypatch.setattr(clock, "time", types.SimpleNamespace(sleep=refuse)); t = time.perf_counter(); clock.nap(.05); assert time.perf_counter() - t > .04
    e = make(tmp_path); e.change(dict(scene="aurora")); shown = []; draw = e.render; e.render = lambda dt: shown.append(dt) or draw(dt); e.start(); real(1.2)
    assert e.is_alive() and len(shown) > 20 and not e.error; e.quit.set(); e.join(3); assert not e.is_alive()
    here = Path(__file__).parents[1] / "lights"; assert not [f.name for f in here.rglob("*.py") if f.name != "clock.py" and re.search(r"\btime\.sleep\(", f.read_text(encoding="utf8"))]


def test_off_means_idle_and_a_restart_means_on(tmp_path, monkeypatch):
    class Dev:
        fps, error, frame = 60, "", None
        def start(self): pass
        def stop(self): Dev.stopped = True
    monkeypatch.setattr(devices, "Keyboard", Dev); monkeypatch.setattr(devices, "Lid", Dev)
    e = make(tmp_path); e.change(dict(scene="tape")); e.start(); time.sleep(.5)
    assert e.kb and e.feeds.btc.wanted.is_set() and any(e.preview)
    e.change(dict(on=False)); time.sleep(.4)
    frames = []; e.render = lambda dt: frames.append(1)
    time.sleep(.5)
    assert not frames and e.kb is None and Dev.stopped and not e.feeds.btc.wanted.is_set() and not any(e.preview)
    del e.render; e.change(dict(on=True)); time.sleep(.4)
    assert e.kb and e.feeds.btc.wanted.is_set()
    e.keys.off_pressed = lambda: True; time.sleep(.3)                     # the hotkey goes dark at once
    assert e.kb is None and e.is_alive() and not e.feeds.btc.wanted.is_set()
    e.leaving -= 11; e.join(2); assert not e.is_alive()                   # and never lingers
    assert make(tmp_path).state["on"]


def test_snake_steers_eats_and_dies():
    s, an = more.Snake(1), Analyzer()
    s.step(ctx(0, an, [more.DOWN])); t = 0
    while len(s.body) < 4:
        t += .01; s.step(ctx(t, an))
    assert s.dir == "d" and s.idle < 12
    s.food = more.wrap(s.body[-1], "d"); score = s.score
    for _ in range(25): t += .01; s.step(ctx(t, an))
    assert s.score == score + 1
    while len(s.body) < 6: t += .01; s.step(ctx(t, an))
    s.clock = 9; s.step(ctx(t, an, [more.UP])); assert s.dir == "d" and s.dead is None       # no U-turn into its own neck
    s.body[0], s.want, s.grow, s.clock = more.wrap(s.body[-1], "d"), [], 0, 9
    s.food = next(i for i in more.CELLS if i not in s.body and i != s.body[0])
    s.step(ctx(t, an)); assert s.dead is None                                  # the tail moved away in time
    s.body[1], s.clock = more.wrap(s.body[-1], "d"), 9
    s.step(ctx(t, an)); assert s.dead is not None
    for _ in range(200): t += .01; s.step(ctx(t, an))
    assert s.dead is None and s.score == 0


def test_every_key_can_be_reached_and_left():
    seen, todo = set(), [more.CELLS[0]]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i); todo += [more.wrap(i, d) for d in "lrud"]
    assert seen == set(more.CELLS) and len(seen) > 90


def test_pong_paddles_follow_keys_and_someone_scores():
    p, an = more.Pong(1), Analyzer()
    for n in range(100): p.step(ctx(n * .01, an, held=[more.W, more.DOWN]))
    assert p.pad[0] < 3 and p.pad[1] > 11 and p.info.endswith("two players")
    for n in range(100, 4000): p.step(ctx(n * .01, an, held=[more.W, more.DOWN]))
    assert sum(p.score) > 0


def test_kitt_scans_in_silence_and_talks_with_sound():
    k, an, r = more.Kitt(1), Analyzer(), np.random.default_rng(0)
    for n in range(100): k.step(ctx(n * .01, an))
    assert k.talk < .01
    for n in range(100, 200):
        an.feed((.1 * r.normal(size=480)).astype(np.float32)); k.step(ctx(n * .01, an))
    assert k.talk > .95


def test_live_scenes_say_so_when_there_is_no_data():
    for name in ("traffic", "tape"):
        s = SCENES[name](1); s.step(ctx(1, Analyzer(), feeds=fd.Feeds())); assert "waiting" in s.info


def test_traffic_parses_and_skips_junk(monkeypatch):
    rows = [dict(lat=42.8, lon=-73.8, alt_baro=36000, track=90, gs=360, flight="DAL42  ", t="B738"), dict(lat=42.7, lon=-73.8, alt_baro="ground"),
            dict(flight="NOPOS"), dict(lat="x", lon=1, alt_baro=100), dict(lat=42.75, lon=-73.8, alt_baro=2000, squawk="7700", hex="abc")]
    monkeypatch.setattr(fd, "get_json", lambda url: dict(ac=rows))
    f = fd.Traffic(); f.work()                                      # not wanted, so it does not wait afterwards
    assert [p["name"] for p in f.planes] == ["abc", "DAL42"] and f.planes[0]["sos"] and not f.planes[1]["sos"]
    assert abs(f.planes[1]["vx"] - .1) < 1e-6 and f.loaded == "JFK"


def test_btc_jolt_needs_a_real_jolt():
    b, r = fd.Btc(), np.random.default_rng(0)
    for _ in range(200): b.add(47000 + float(r.normal(0, 3)))
    assert b.jolts == 0
    for n in range(12): b.add(47000 + 30.0 * n)
    assert b.jolts == 1


def test_feed_survives_errors_and_sleeps_when_unwanted():
    class Bad(fd.Feed):
        n = 0
        def work(self): self.n += 1; raise OSError("no network")
    b = Bad(); b.start(); time.sleep(.2); assert b.n == 0
    b.wanted.set(); time.sleep(.3); assert b.n == 1 and "OSError" in b.error


def test_toggle_sees_a_running_engine_at_once():
    import socket, toggle
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.listen()
        assert toggle.is_running(port)
    t = time.perf_counter(); assert not toggle.is_running(port) and time.perf_counter() - t < .2


@pytest.fixture
def style():
    yield lambda **k: lt.now.update(lt.STYLE | k)
    lt.now.update(lt.STYLE)


def test_words_drop_the_waiting_text_when_data_arrives(style):
    style(fx="solid"); w = lt.Words(1)
    for _ in range(200): w.draw(.01, "SCANNING", False)
    w.draw(.01, "DAL42", True); assert len(w.passes) == 1 and w.passes[0][1] < 1


@pytest.mark.parametrize("font", lt.FONTS)
def test_every_font_is_readable_height_and_different(font, style):
    style(font=font)
    for rows in (7, 12):
        g = lt.text_image("HIM", rows); tall = np.flatnonzero(g.max(1) > .35)
        assert abs(len(tall) - rows) <= 1 and abs((tall[0] + tall[-1]) / 2 - 7) <= 1, (rows, tall)
    others = []
    for f in lt.FONTS:
        if f != font: style(font=f); others.append(lt.text_image("BRICKS 42", 12))
    style(font=font); me = lt.text_image("BRICKS 42", 12)
    assert all(o.shape != me.shape or np.abs(o - me).max() > .3 for o in others)


@pytest.mark.parametrize("fx", lt.EFFECTS)
def test_every_effect_with_every_motion(fx, style):
    for motion in lt.MOTIONS:
        style(fx=fx, motion=motion, font="impact", slant=True, weight=.5); w, seen = lt.Words(1), []
        for n in range(700): seen.append(w.draw(.01, "FOOD = ENEMY"))
        seen = np.array(seen); assert np.isfinite(seen).all() and seen.min() >= 0 and seen.max() > .5, motion
        assert motion == "still" or np.abs(np.diff(seen, axis=0)).max() > .02
        for odd in ("", "   ", "= -", "W" * 60, "\u98db\u6a5f"): w.draw(.01, odd)
    f = flashes([a.mean() for a in seen]); assert len(f) <= 3 * 7


def test_scrolling_goes_the_right_way_and_speed_counts(style):
    def middle(motion, speed, secs):
        style(fx="solid", motion=motion, tspeed=speed); w = lt.Words(1)
        for _ in range(int(secs * 100)): g = w.draw(.01, "I")
        return (g.sum(0) * np.arange(68)).sum() / g.sum()
    assert middle("left", 20, 2) - middle("left", 20, 1) == pytest.approx(-20, abs=1)
    assert middle("right", 20, 2) - middle("right", 20, 1) == pytest.approx(20, abs=1)
    assert middle("left", 40, 1) == pytest.approx(middle("left", 20, 2), abs=1)


def test_words_on_every_scene_and_style_reaches_the_lid(tmp_path):
    one, two = [*lt.FONTS][:2]                                                                                # not every PC has every font
    e = make(tmp_path); e.change(dict(scene="grid", textall=True, text="hi", motion="still", fx="solid", font=one, rings=False))
    for _ in range(80): a = e.render(.01)[1]
    lt.now.update(font=one); want = lt.centered("HI")[g.LID_V, g.LID_U]
    assert np.allclose(a, want, atol=.02)
    e.change(dict(font=two)); assert np.abs(e.render(.01)[1] - want).max() > .3
    assert make(tmp_path).state["font"] == two and eng.clean(dict(font="nope", fx=3, motion=[], size=99)) == dict(size=15.0)
    lt.now.update(lt.STYLE)


def test_recolor():
    red = np.array([[1., 0, 0], [.5, .5, .5]])
    assert np.allclose(eng.recolor(red, 0, 1), red) and np.allclose(eng.recolor(red, 120, 1), [[0, 1, 0], [.5, .5, .5]], atol=1e-6)
    gray = eng.recolor(red, 77, 0); assert np.allclose(gray, gray[:, :1])


def test_storm_timing_is_really_random():
    s = SCENES["storm"](5); g = np.array([s.gap() for _ in range(4000)])
    assert g.min() >= 1.6 and g.max() <= 45
    for lo, hi, least in ((0, 4, .25), (8, 16, .15), (16, 45, .12), (30, 45, .02)):
        assert ((g >= lo) & (g < hi)).mean() > least, (lo, hi)


def test_storm_never_strobes_even_at_its_busiest():
    for seed, kind in enumerate(SCENES["storm"].KINDS):
        s, an, lum, shapes = SCENES["storm"](seed), Analyzer(), [], []
        for n in range(1200):
            if n % 160 == 20:
                s.strike(n * .01, kind); s.wait = 1e9; shapes.append(s.kb.copy())
            lum.append(np.clip(s.step(ctx(n * .01, an))[0], 0, 1).mean())
        f = flashes(lum)
        assert all(((f >= r) & (f < r + 100)).sum() <= 3 for r in f), (kind, f)
        assert min(np.abs(a - b).max() for a, b in zip(shapes, shapes[1:])) > .3      # no two alike


def test_storm_waits_are_real_seconds_at_any_speed(tmp_path):
    e = make(tmp_path); e.change(dict(scene="storm", speed=2.5)); e.render(.01)
    e.scene.wait = 5.0; before = e.scene.t0
    for _ in range(480): e.render(.01)
    assert e.scene.t0 == before
    for _ in range(40): e.render(.01)
    assert e.scene.t0 > before


def test_panel_stream_is_paced_by_the_renderer(tmp_path, monkeypatch):
    dev = lambda: types.SimpleNamespace(fps=60, error="", frame=None, start=lambda: None, stop=lambda: None)
    monkeypatch.setattr(devices, "Keyboard", dev); monkeypatch.setattr(devices, "Lid", dev)

    async def count(ws, secs):
        n, end = 0, time.monotonic() + secs
        while time.monotonic() < end:
            try: n += isinstance((await ws.receive(timeout=end - time.monotonic() + .01)).data, bytes)
            except asyncio.TimeoutError: break
        return n / secs

    async def go():
        e = make(tmp_path); e.start()
        async with TestClient(TestServer(eng.make_app(e))) as c:
            ws = await c.ws_connect("/ws", headers={"Host": "127.0.0.1:8835"})
            assert 25 <= await count(ws, 1.5) <= 60
            e.change(dict(on=False)); await asyncio.sleep(.4)
            assert 0 < await count(ws, 1.5) <= 6                            # lights off: only a heartbeat
            await ws.close(); await asyncio.sleep(.2); assert not e.panels
        e.quit.set(); e.join(2)
    asyncio.run(go())


@pytest.mark.parametrize("free, calls", [(3, 1), (99, 0)])
def test_the_hotkey_waits_for_the_one_before(monkeypatch, caplog, free, calls):
    """Off and on again at once: the program that is just closing still holds Ctrl+Alt+N until the room is dark."""
    tries, heard, pressed = [], [0x0312, 0x0113], []
    class User:
        def RegisterHotKey(self, *a): tries.append(a); return len(tries) >= free
        def GetMessageW(self, m, *a):
            if heard: m._obj.message = heard.pop(0); return 1
            return 0
    monkeypatch.setattr(eng.ctypes.windll, "user32", User()); monkeypatch.setattr(eng, "nap", lambda s: None)
    eng.hotkeys(types.SimpleNamespace(next_scene=lambda: pressed.append(1))); assert len(tries) == min(free, 20) and len(pressed) == calls and ("is taken" in caplog.text) == (not calls)
