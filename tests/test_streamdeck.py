"""The Stream Deck plugin on a made-up deck, with the real engine behind it. Needs Node.js, like the plugin itself."""
import asyncio, base64, io, json, re, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import pytest
from aiohttp import web
from PIL import Image
from lights import engine as eng, presets
from lights.outputs import laptop as devices
from lights.shows import SCENES
from tests.test_engine import make

sys.path.insert(0, str(Path(__file__).parents[1] / "streamdeck"))
from pages import DIALS, NAME, PAGES, PLUGIN, PRESETS, PROFILE, SHOWS, profile  # noqa: E402
from pretend import Deck  # noqa: E402
node = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not here")


def play(tmp_path, monkeypatch, page, story):
    """The engine without any lights, a deck in front of it, and something happens."""
    monkeypatch.setattr(devices, "Keyboard", devices.Nobody); monkeypatch.setattr(devices, "Lid", devices.Nobody); e, taps = make(tmp_path), []

    class Listening(type(e)):
        taps = property(lambda s: s.kept, lambda s, new: (setattr(s, "kept", new), taps.extend(new[-1:])))
    e.kept = []; del e.__dict__["taps"]; e.__class__ = Listening; e.change(dict(scene="aurora"))

    async def go():
        runner = web.AppRunner(eng.make_app(e)); await runner.setup(); site = web.TCPSite(runner, "127.0.0.1", 0); await site.start(); port = site._server.sockets[0].getsockname()[1]
        monkeypatch.setattr(eng, "HOSTS", {*eng.HOSTS, f"127.0.0.1:{port}"}); e.start()
        try:
            async with Deck(page, port) as deck:
                for _ in range(160):
                    if len(deck.picture) + len(deck.strip) == len(deck.places) and all("picture" in s for s in deck.strip.values()): break
                    await asyncio.sleep(.05)
                await asyncio.sleep(1); await story(e, deck, taps)          # the show begins in the dark
        finally: e.quit.set(); await runner.cleanup()
    asyncio.run(go()); e.join(3)


went = lambda deck: [q["payload"] for q in deck.heard if q["event"] == "switchToProfile"]
pixels = lambda url: np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB")).astype(float)


@node
def test_every_key_is_picture_and_not_a_word(tmp_path, monkeypatch):
    async def story(e, deck, taps):
        im = {at: pixels(u) for at, u in deck.now()[0].items()}; assert len(im) == 36 and max(p.max() for p in im.values()) > 60
        across = [np.abs(im[f"{c},{r}"][:, -1] - im[f"{c + 1},{r}"][:, 0]).mean() for c in range(8) for r in range(4)]; far = [np.abs(im[f"{c},0"] - im[f"{8 - c},3"]).mean() for c in range(9)]
        assert np.median(across) < .6 * np.median(far)                                      # one picture: it goes on behind the gaps
        assert deck.title["8,3"] == "HOLD\nTO GO\nBACK" and not any(t for at, t in deck.title.items() if at != "8,3") and all(s["name"] == s["value"] == "" and s["bar"]["enabled"] is False for s in deck.strip.values())
        await asyncio.sleep(3.6); assert not any(deck.title.values())                      # the one hint there is goes away by itself
        await deck.send("keyDown", "2,1"); await asyncio.sleep(.15); await deck.send("keyUp", "2,1"); await asyncio.sleep(.8); assert len(taps) == 1 and not went(deck)               # a press is a ring
        await deck.send("keyDown", "5,2"); await asyncio.sleep(1); assert went(deck) == [{}]                                                                                        # holding it is the way back
        await deck.send("dialRotate", "dial 1", ticks=-2); await asyncio.sleep(.4); d = deck.strip["dial 1"]; assert (d["name"], d["value"], d["bar"]["enabled"]) == ("MASTER", "92%", True) and e.state["master"] == pytest.approx(.92)
        assert not any(s["name"] for at, s in deck.strip.items() if at != "dial 1"); await asyncio.sleep(2.7); assert deck.strip["dial 1"]["name"] == "" and deck.strip["dial 1"]["bar"]["enabled"] is False
        await deck.send("dialDown", "dial 1"); await asyncio.sleep(3.2); assert e.state["dark"] and e.master.gain == 0 and deck.strip["dial 1"]["value"] == "BLACKOUT" and max(pixels(u).max() for u in deck.now()[0].values()) < 3                                   # dark, and the one word that says why stays
        await deck.send("dialDown", "dial 1"); await asyncio.sleep(1); assert not e.state["dark"] and e.master.gain > .8 and max(pixels(u).max() for u in deck.now()[0].values()) > 60
    play(tmp_path, monkeypatch, "picture", story)


@node
def test_the_controls_do_what_they_say(tmp_path, monkeypatch):
    async def story(e, deck, taps):
        press = lambda at: deck.send("keyDown", at); assert all(deck.title[at] for at, p in deck.places.items() if p[2] in ("show", "switch", "deck", "preset")) and not any(deck.title.get(at) for at, p in deck.places.items() if p[2] == "picture")
        await press("5,2"); await press("1,3"); await asyncio.sleep(.6); assert e.state["scene"] == SHOWS[5] and e.state["tour"] and deck.title["1,3"] == "TOUR\nON" and deck.strip["dial 0"]["value"] == SCENES[SHOWS[5]].name
        e.change(dict(fade=.3)); assert deck.title["6,2"] == "NORMAL" and deck.title["8,2"] == "BEDTIME\n20 MIN"; await press("7,2"); await asyncio.sleep(.8); assert deck.title["7,2"] == "NIGHT" and [p["id"] for p in e.status()["presets"] if p["now"]] == ["night"] and e.state["scene"] == SHOWS[5]
        await press("8,2"); await asyncio.sleep(.6); assert e.tired and deck.title["8,2"] == "DARK IN\n20 MIN"; await press("8,2"); await asyncio.sleep(.6); assert not e.tired and deck.title["8,2"] == "BEDTIME\n20 MIN"; await press("6,2"); await asyncio.sleep(.8); assert e.faders["bright"] == 1
        await press("6,3"); await press("7,3"); await asyncio.sleep(.3); assert went(deck) == [dict(profile=PROFILE, page=0), {}]
        await deck.send("dialRotate", "dial 2", ticks=2); await asyncio.sleep(.3); assert e.state["contrast"] == pytest.approx(1.1) and deck.strip["dial 2"]["value"] == "1.10"; await deck.send("dialDown", "dial 2"); await asyncio.sleep(.3); assert e.state["contrast"] == 1
        await deck.send("dialRotate", "dial 5", ticks=-20); await asyncio.sleep(.3); assert e.state["ceiling"] == 0 and deck.strip["dial 5"]["value"] == "0.0%"; await deck.send("dialRotate", "dial 5", ticks=1); await asyncio.sleep(.3); assert 0 < e.state["ceiling"] < .002                    # fine steps in the dark
        await deck.send("keyDown", "0,0"); await asyncio.sleep(1); assert len(taps) == 1 and len(went(deck)) == 2                                                                  # holding a key only means something on the other page
    play(tmp_path, monkeypatch, "controls", story)


@node
def test_a_dial_of_somebody_else_keeps_its_place(tmp_path, monkeypatch):
    """The first dial does something else, and the picture on the rest of the strip stays where it is. A small screen dims more gently than a lamp, or it would just be black. And a long name still fits."""
    async def story(e, deck, taps):
        e.change(dict(speed=.25)); strip = lambda d: {at: pixels(s["picture"]) for at, s in d.strip.items()}; light = lambda: np.mean([p.mean() for p in strip(deck).values()])
        async with Deck("controls", deck.port, dials=(None, *DIALS[1:])) as other:
            await asyncio.sleep(2); ours, theirs = strip(deck), strip(other); assert set(theirs) == set(ours) - {"dial 0"} and max(np.abs(ours[at] - p).mean() for at, p in theirs.items()) < 5 < np.abs(ours["dial 0"] - ours["dial 5"]).mean()
        full = light(); e.change(dict(master=.14)); await asyncio.sleep(1); assert .4 < light() / full < .75; e.change(dict(dark=True)); await asyncio.sleep(1.2); assert light() < 1
        e.change(dict(dark=False, scene="mathtest")); await asyncio.sleep(.6); assert deck.strip["dial 0"]["value"] == SCENES["mathtest"].name and deck.strip["dial 0"]["size"] < 15 and deck.strip["dial 1"]["size"] == 24
    play(tmp_path, monkeypatch, "controls", story)


@node
def test_an_empty_file_makes_it_write_down_how_fast_it_is(tmp_path, monkeypatch):
    import pretend
    there = tmp_path / "plugin"; shutil.copytree(PLUGIN, there); monkeypatch.setattr(pretend, "PLUGIN", there); monkeypatch.delenv("LIGHTS_LOG", raising=False); log = there / "log.txt"

    async def story(e, deck, taps):
        await asyncio.sleep(4.5); assert not log.exists(); log.touch(); await asyncio.sleep(5.5); said = log.read_text(encoding="utf8"); assert re.search(r"\d+\.\d pictures/s, \d+ keys/s", said) and "ERROR" not in said
    play(tmp_path, monkeypatch, "picture", story)


def test_the_pages_fit_the_plugin_and_the_deck(tmp_path):
    profile(); m = json.loads((PLUGIN / "manifest.json").read_text(encoding="utf8")); have = {a["UUID"]: a for a in m["Actions"]}
    assert [p["Name"] for p in m["Profiles"]] == [PROFILE] and m["Profiles"][0]["DeviceType"] == 13 and m["Profiles"][0]["AutoInstall"] is False                                # it does not touch your pages until you ask for it
    with zipfile.ZipFile(PLUGIN / f"{PROFILE}.streamDeckProfile") as z:
        files = {n: json.loads(z.read(n)) for n in z.namelist()}; top = next(v for n, v in files.items() if n.count("/") == 2); page = {n.split("/")[3].lower(): v for n, v in files.items() if n.count("/") == 4}
    assert [page[i]["Name"].lower() for i in top["Pages"]["Pages"]] == list(PAGES) and top["Pages"]["Default"] in page and top["Pages"]["Default"] not in top["Pages"]["Pages"]
    order = re.search(r"PAGE = \{(.+?)\}", (PLUGIN / "plugin.js").read_text(encoding="utf8"))[1]; assert [w.split(":")[0].strip() for w in order.split(",")] == list(PAGES)
    for i in top["Pages"]["Pages"]:
        dials, keys = (next(c["Actions"] for c in page[i]["Controllers"] if c["Type"] == t) for t in ("Encoder", "Keypad")); assert set(dials) == {f"{c},0" for c in range(6)} and set(keys) == {f"{c},{r}" for c in range(9) for r in range(4)}
        for kind, all_ in (("Encoder", dials), ("Keypad", keys)):
            for a in all_.values(): assert kind in have[a["UUID"]]["Controllers"] and a["UUID"].startswith(NAME)
        assert len({a["ActionID"] for a in [*dials.values(), *keys.values()]}) == 42
    assert set(SHOWS) <= set(SCENES) and {p for p in PRESETS if not p.startswith("bed ")} <= set(presets.READY)
    inspector = (PLUGIN / "inspector.html").read_text(encoding="utf8"); assert all(f"['{k}','{v[0]}']" in inspector for k, v in presets.READY.items())          # its own list, for when the lights are off


@node
@pytest.mark.parametrize("name", ["plugin.js", "picture.js", "socket.js"])
def test_the_code_can_be_read(name): assert subprocess.run(["node", "--check", str(PLUGIN / name)], capture_output=True).returncode == 0


def test_every_picture_the_plugin_names_is_there():
    """Without one, the Stream Deck app shows an empty square, and says nothing."""
    home = Path(__file__).parents[1] / "streamdeck" / "com.coldbricks.lights927.sdPlugin"; named = re.findall(r'"(?:Icon|Image|CategoryIcon)": *"([^"]+)"', (home / "manifest.json").read_text(encoding="utf8")); assert len(named) > 6
    assert not [n for n in named if not any((home / (n + end)).exists() for end in (".svg", ".png"))]
