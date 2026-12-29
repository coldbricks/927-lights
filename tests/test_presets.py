"""Presets, fades, bedtime and the keyboard's own dimmer: what one press does to every fader, and that nobody gets blinded on the way."""
import asyncio, json, time, types
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from lights import engine as eng, geometry as g, levels, outputs, presets
from lights.outputs import laptop as devices
from lights.rig import KINDS
from lights.shows import SCENES
from tests.test_engine import FakeHid, make

now = lambda e: [p["id"] for p in e.status()["presets"] if p["now"]]
run = lambda e, seconds, dt=.01: [e.render(dt) for _ in range(round(seconds / dt))]


@pytest.fixture(autouse=True)
def own_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(outputs, "BEFORE", tmp_path / "before.json")


class Own:
    """The keyboard's own dimmer, made up. ASUS's service takes a moment, like the real one."""
    FULL, at, pressed = 3, 3, []
    step = lambda self: Own.at
    set = lambda self, want: (Own.pressed.append(want), setattr(Own, "at", want))[1] or want


@pytest.fixture
def own(monkeypatch):
    Own.at, Own.pressed = 3, []
    monkeypatch.setattr(devices, "Dimmer", Own); return Own


def test_a_fade_is_even_and_arrives_on_time():
    f = levels.Faders(dict(levels.SETTINGS, bright=1.0)); f.fade(dict(bright=.04, master=.5), 2); seen = []
    for _ in range(200): f.step(.01); seen.append((f["bright"] ** .5, f["master"]))
    a = np.array(seen); assert np.allclose(np.diff(a[:, 0]), -.8 / 200, atol=1e-6) and np.allclose(np.diff(a[:, 1]), -.5 / 200, atol=1e-6) and f["bright"] == .04 and f["master"] == .5 and not f.way
    f.fade(dict(bright=1.0, room=1.0), 1); [f.step(.01) for _ in range(50)]; f.take(dict(bright=.2)); [f.step(.01) for _ in range(60)]; assert f["bright"] == .2 and f["room"] == 1.0          # a finger on the way counts more
    f.fade(dict(room=.5), 0); f.step(.01); assert f["room"] == .5; f.fade(dict(room=.5), 5); assert not f.way


def test_the_ready_ones(tmp_path):
    e = make(tmp_path); e.change(dict(scene="aurora", govee=True)); assert now(e) == ["normal"] and list(presets.READY)[0] == "normal" and presets.ready("normal") == {k: eng.DEFAULTS[k] for k in levels.LIMITS}
    for name, (title, about, moved) in presets.READY.items():
        keep = presets.ready(name); assert set(keep) == set(levels.LIMITS) and eng.clean(keep) == keep and title.isupper() and about          # every fader, and none out of reach
        assert keep["ceiling"] <= .3 and keep["face"] <= .15                                 # a 400 watt lamp overhead and a light in your eyes: never full by surprise
        e.play(name); assert now(e) == [name] and e.state["scene"] == "aurora" and e.state["govee"] and not e.state["dark"]
    dim = [presets.ready(n)["bright"] for n in ("showtime", "work", "movie", "night")]; assert dim == sorted(dim, reverse=True) and 0 < dim[-1] < .02


def test_a_preset_fades_and_undo_brings_it_back(tmp_path):
    e = make(tmp_path); e.change(dict(scene="aurora", bright=.9, lid=.7, dark=True)); run(e, .5); assert not e.status()["undo"]
    e.play("night"); s = e.status(); assert s["fading"] and s["undo"] and e.state["bright"] == .015 and e.faders["bright"] == .9 and not e.state["dark"]                  # who picks a preset wants to see it
    run(e, 1); half = e.faders["bright"] ** .5; assert half == pytest.approx((.9 ** .5 + .015 ** .5) / 2, abs=.01); run(e, 1.1); assert e.faders["bright"] == .015 and not e.status()["fading"]
    e.play("undo"); run(e, 2.1); assert e.state["bright"] == e.faders["bright"] == .9 and e.faders["lid"] == .7 and e.state["dark"]; e.play("undo"); assert now(e) == ["night"]            # and the other way round
    e.play("showtime", fade=0); assert e.faders["bright"] == 1 == e.faders["lid"] and not e.faders.way; assert not e.play("nope") and not make(tmp_path).play("undo")
    e.change(dict(fade=0.0)); e.play("movie"); assert e.faders["bright"] == .06


def test_a_fade_is_never_a_flash(tmp_path):
    """Full, dark, full, dark, as fast as somebody can press."""
    e = make(tmp_path); e.change(dict(scene="bricks")); run(e, 1); out, lid = np.ones((g.N, 3)), np.ones(g.LID_N); seen = []
    for n in range(600):
        if n % 12 == 0: e.play(("night", "showtime")[n // 12 % 2])
        e.render(.01); seen.append(e.bytes(out, lid)[0].max() / 255)
    assert max(abs(b - a) for a, b in zip(seen, seen[1:])) < .03 and max(np.diff(seen[-300:])) * 100 < 1.2                   # what is left of the light moves by less than all of it in a second


def test_your_own(tmp_path):
    e = make(tmp_path); A, B = "AA:1", "AA:2"; e.change(dict(scene="aurora", hue=40, text="HI", bright=.33, govee=True, places={A: dict(on=True, at=20, trim=1.2, name="Sofa"), B: dict(at=90)}))
    assert e.save("  Movie\n night  ") and [p["name"] for p in e.state["presets"]] == ["Movie night"]; p = e.state["presets"][0]; assert p["parts"] == list(presets.PARTS) and set(p["keep"]) == {*presets.FADERS, *presets.SHOW, *KINDS, "places"} and now(e) == [p["id"]]
    e.change(dict(scene="storm", hue=0, text="X", bright=.9, govee=False, places={A: dict(on=False, at=180, trim=1.0, name="Couch"), B: dict(on=True)})); assert now(e) == []
    e.play(p["id"]); assert (e.state["scene"], e.state["hue"], e.state["text"], e.state["bright"], e.state["govee"]) == ("aurora", 40, "HI", .33, True) and now(e) == [p["id"]]
    assert e.state["places"] == {A: dict(on=True, at=180, trim=1.2, name="Couch"), B: dict(on=False, at=90, trim=1.0)}                   # where a lamp stands and what it is called is your room, not a look
    e.play("undo"); assert e.state["scene"] == "storm" and e.state["places"][A]["on"] is False and e.state["places"][B]["on"] is True and e.state["places"][A]["name"] == "Couch"
    assert e.save("Only faders", ["levels"]); q = e.state["presets"][1]; assert set(q["keep"]) == set(presets.FADERS) and [x["about"] for x in e.status()["presets"]][-2:] == ["FADERS + SHOW + LIGHTS", "FADERS"]
    e.change(dict(bright=.5)); assert e.save("only FADERS", ["levels"]) and len(e.state["presets"]) == 2 and e.state["presets"][1]["id"] == q["id"] and e.state["presets"][1]["keep"]["bright"] == .5        # the same name: that one again
    e.change(dict(bright=.6)); assert e.save("", (), q["id"]) and e.state["presets"][1]["keep"]["bright"] == .6 and e.state["presets"][1]["name"] == "only FADERS"; e.rename(q["id"], "Quiet"); e.rename(q["id"], "  "); assert e.state["presets"][1]["name"] == "Quiet"
    again = make(tmp_path); assert again.state["presets"] == e.state["presets"] and "presets" not in again.status()["state"]
    again.change(dict(start=q["id"])); again.forget(q["id"]); assert [x["id"] for x in again.state["presets"]] == [p["id"]] and again.state["start"] == ""
    with pytest.MonkeyPatch.context() as same: same.setattr(presets.time, "time_ns", lambda: 5_000_000); [again.save(f"No {n}") for n in range(60)]                                # all of them in the same millisecond
    assert len({x["id"] for x in again.state["presets"]}) == presets.MOST
    assert len(again.state["presets"]) == presets.MOST and not again.save("One more") and again.save("No 5")


def test_a_preset_file_from_somebody_else(tmp_path):
    bad = [dict(id="a", name="x" * 99, keep=dict(bright=9, scene="nope", evil=1, on=False, dark=True, speed=2)), dict(id="a", keep={}), dict(id="night", keep={}), dict(id=3, keep={}), "no", dict(id="b", keep=[]), dict(id="c", parts=["show", "x"], keep=dict(places={"L": dict(on=True, at=5, evil=1)}))]
    out = eng.clean(dict(presets=bad))["presets"]; assert out == [dict(id="a", name="x" * 24, parts=list(presets.PARTS), keep=dict(bright=1.0, speed=2.0)), dict(id="c", name="NO NAME", parts=["show"], keep=dict(places={"L": dict(on=True, at=5)}))]
    assert eng.clean(dict(presets=3))["presets"] == [] and eng.clean(dict(presets=[dict(id=f"i{n}", keep={}) for n in range(99)]))["presets"][-1]["id"] == "i39"
    e = make(tmp_path); e.change(dict(presets=bad)); e.play("a"); assert e.state["bright"] == 1 and e.state["speed"] == 2 and e.state["on"] and not e.state["dark"]


def test_how_it_starts(tmp_path):
    e = make(tmp_path); e.change(dict(bright=.02, start="normal")); again = make(tmp_path); assert again.state["bright"] == again.faders["bright"] == 1.0 and not again.faders.way
    e = make(tmp_path); e.change(dict(scene="storm", master=.3)); e.save("Mine"); i = e.state["presets"][0]["id"]; e.change(dict(start=i, scene="aurora", master=0)); again = make(tmp_path); assert again.state["scene"] == "storm" and again.master.gain == pytest.approx(.09)
    again.change(dict(start="gone")); assert make(tmp_path).state["scene"] == "storm"
    if private := next((k for k, s in SCENES.items() if s.private), None):                  # never in front of other people, not even as a preset
        e = make(tmp_path); e.change(dict(scene=private)); e.save("Late"); e.change(dict(start=e.state["presets"][-1]["id"], scene="aurora")); assert not SCENES[make(tmp_path).state["scene"]].private


def test_everything_back_to_normal(tmp_path):
    e = make(tmp_path); e.change(dict(scene="storm", text="MINE", stars=["koi"], govee=True, places={"L": dict(at=9)}, speed=2, hue=9, tour=True, after="before", boards="dark", font="block" if "block" in eng.lidtext.FONTS else e.state["font"], bright=.1, stay=99)); e.save("Keep me"); was = dict(e.state)
    e.play("factory"); yours = {"scene", "text", "stars", "govee", "places", "presets"}; assert {k: e.state[k] for k in yours} == {k: was[k] for k in yours} and all(e.state[k] == eng.DEFAULTS[k] for k in eng.FACTORY) and {"speed", "hue", "tour", "after", "boards", "bright", "stay"} <= set(eng.FACTORY)
    e.play("undo"); assert e.state == was


def test_bedtime(tmp_path, monkeypatch, own):
    """Black that slowly, then the show is over, and it stays dark whatever the switches say."""
    ended = []
    class Dev:
        fps, error, frame, dark = 60, "", None, False
        def start(self): pass
        def stop(self): ended.append(self.dark)
    monkeypatch.setattr(devices, "Keyboard", Dev); monkeypatch.setattr(devices, "Lid", Dev)
    e = make(tmp_path); e.change(dict(scene="aurora", after="before")); run(e, .5); e.bedtime(1); assert e.status()["bedtime"] == 60; seen = [(e.render(.05), e.master.gain ** .5)[1] for _ in range(1190)]
    assert seen == sorted(seen, reverse=True) and seen[599] == pytest.approx(.5, abs=.01) and seen[-1] < .02 and e.status()["bedtime"] == 1; e.bedtime(0); assert not e.status()["bedtime"]; run(e, 3); assert e.master.gain == 1          # not yet: the light comes back
    e.bedtime(30); run(e, 1); e.play("night"); run(e, 3); assert e.faders["rest"] == 1 and not e.tired                          # and so it does when you pick something
    ends = []; stop = e.rig.stop; e.rig.stop = lambda *a: (ends.append((e.state["after"], e.state["boards"])), stop(*a)); e.start(); time.sleep(.3); e.bedtime(.6 / 60); e.join(4)
    assert not e.is_alive() and ends == [("dark", "dark")] and ended == [True, False] and make(tmp_path).state["after"] == "before" and make(tmp_path).state["boards"] == "own"            # only tonight


def test_the_keyboards_own_dimmer(tmp_path, own):
    e = make(tmp_path); e.render(.01); assert e.status()["own"] is None; e.watch(.2); assert e.status()["own"] == 3 and e.others == 1; k, l = np.ones((g.N, 3)), np.ones(g.LID_N)
    own.at = 1; [e.watch(.05) for _ in range(40)]; assert e.status()["own"] == 1 and e.others == 1 and e.bytes(k, l)[1].max() == round(255 * .8)                                       # only the keys: the lid stays
    full = np.full((g.N, 3), 255, np.uint8); assert e.meters(full, np.zeros(g.LID_N))[1] == round(255 * (1 / 3) ** .5)                    # the meter says what comes out, not what we sent
    e.change(dict(along=True)); seen = [(e.watch(.01), e.others)[1] for _ in range(100)]; assert seen == sorted(seen, reverse=True) and seen[0] > .8 and e.others == pytest.approx(1 / 3) and e.bytes(k, l)[1].max() == round(255 * .8 / 3) and e.bytes(k, l)[0].max() == 255
    own.at = 0; [e.watch(.05) for _ in range(60)]; assert e.others == 0 and not e.bytes(k, l)[1].any()
    own.step = lambda self: None
    try: [e.watch(.05) for _ in range(60)]; assert e.status()["own"] is None and e.others == 1                                           # an ASUS without that note, or no ASUS: as before
    finally: own.step = lambda self: Own.at


def test_presses_its_keys_until_it_is_there(monkeypatch):
    d = devices.Dimmer(); at, keys = [3], []; monkeypatch.setattr(d, "step", lambda: at[0]); monkeypatch.setattr(d, "press", lambda k: (keys.append(k), at.__setitem__(0, at[0] + (1 if k == d.BRIGHTER else -1))))
    assert d.set(1) == 1 and keys == [d.DARKER] * 2 and d.set(3) == 3 and keys[2:] == [d.BRIGHTER] * 2 and d.set(3) == 3 and len(keys) == 4
    monkeypatch.setattr(d, "press", keys.append); monkeypatch.setattr(devices, "nap", lambda s: None); assert d.set(0) == 3 and len(keys) == 4 + 6             # nobody listens: it gives up, and says where it is


def test_keys_that_end_in_the_dark_come_back(monkeypatch, own):
    monkeypatch.setattr(devices, "_open", lambda *a: FakeHid()); k = devices.Keyboard(); h = k.open(); k.release(h); assert own.at == 3 and not own.pressed and h.sent[-1][:2] == bytes([6, 1])             # its own light, as always
    k.dark = True; own.at = 2; h = k.open(); k.release(h); assert own.at == 0 and h.sent[-1][:2] == bytes([6, 1]) and outputs.asleep("keys") == dict(step=2) and not outputs.waiting(); outputs.forget_dark(); assert outputs.asleep("keys")
    devices.Keyboard().open(); assert own.at == 2 and outputs.asleep("keys") is None                                                       # the next show
    own.at = 3; k = devices.Keyboard(); k.dark = True; k.release(k.open()); own.at = 1; devices.Keyboard().open(); assert own.at == 1 and not outputs._read()             # you brought it back yourself: it stays the way you made it
    own.at = 0; k = devices.Keyboard(); k.dark = True; k.release(k.open()); assert not outputs._read()                                     # it was dark already


def test_the_addresses(tmp_path, own):
    async def go():
        e = make(tmp_path)
        async with TestClient(TestServer(eng.make_app(e))) as c:
            ok = {"Host": "127.0.0.1:8835"}; say = lambda path, **b: c.post(path, json=b, headers=ok)
            r = await say("/preset", play="night"); assert r.status == 200 and next(p for p in (await r.json())["presets"] if p["id"] == "night")["now"]
            r = await say("/preset", save="Mine", parts=["levels"]); i = (await r.json())["presets"][-1]["id"]; assert (await say("/preset", rename=i, name="Yours")).status == 200 and e.state["presets"][0]["name"] == "Yours" and (await say("/preset", update=i)).status == 200
            assert (await say("/preset", play=i, fade=0)).status == 200 and (await say("/preset", forget=i)).status == 200 and not e.state["presets"]
            for bad in (dict(play=i), dict(play=3), dict(forget="night"), dict(rename="night", name="x"), dict(update="night"), {}): assert (await say("/preset", **bad)).status == 400, bad
            assert (await say("/bedtime", minutes=20)).status == 200 and e.tired and (await say("/bedtime", minutes=0)).status == 200 and not e.tired
            for bad in (dict(minutes=-1), dict(minutes=True), dict(minutes=1e9), {}): assert (await say("/bedtime", **bad)).status == 400, bad
            r = await say("/own", step=1); assert (await r.json())["own"] == 1 == own.at
            for bad in (dict(step=4), dict(step=True), dict(step="1"), {}): assert (await say("/own", **bad)).status == 400, bad
            for path in ("/preset", "/bedtime", "/own"): assert (await c.post(path, json={}, headers=ok | {"Origin": "https://evil.example"})).status == 403 and (await c.post(path, data="[1]", headers=ok)).status == 400
            e.dimmer = None; assert (await say("/own", step=1)).status == 400
    asyncio.run(go())
