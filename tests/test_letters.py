"""No show writes a word by itself, except what it cannot do without: live numbers, flights, scores, and what you typed."""
import json, math, types
import numpy as np
import pytest
from lights import engine as eng, geometry as g, pixels
from lights.inputs import Analyzer
from lights.sheet import CLOCK, demo_feeds, demo_tick
from lights.shows import SCENES
from tests.test_engine import flashes, make

NEEDS = {"redline", "sky", "block", "combo", "midnight", "squeeze", "mind", "snake", "hologram", "traffic", "tape", "livery", "milehigh"}       # may write without being asked


@pytest.fixture
def written(monkeypatch):
    """Every text that really gets onto the lid."""
    seen = []
    for name in ("sign", "word"):
        real = getattr(pixels, name)
        def spy(text, *a, real=real, **k):
            img = real(text, *a, **k)
            if img.any(): seen.append(text)
            return img
        monkeypatch.setattr(pixels, name, spy)
        for m in {type(s).__module__ and s.__module__ for s in SCENES.values()}:
            mod = __import__(m, fromlist=["x"])
            if getattr(mod, name, None) is real: monkeypatch.setattr(mod, name, spy)
    return seen


def play(e, name, mode, seconds, dt=.04):
    e.change(dict(scene=name, letters=mode, rings=False)); keys = np.random.default_rng(1); sc, lids = SCENES[name], []
    e.keys.poll = lambda: [int(keys.integers(22, 90))] if sc.keys and keys.random() < .06 else []
    for n in range(int(seconds / dt)):
        demo_tick(e.feeds, n * dt)
        if sc.audio or sc.hears:
            tt = n * dt + np.arange(1920) / 48000; e.audio.an.feed((.5 * np.sin(2 * math.pi * 55 * (tt % .5)) * np.exp(-(tt % .5) / .12)).astype(np.float32))
        lids.append(e.render(dt)[1])
    return np.array(lids)


@pytest.mark.parametrize("name", SCENES)
def test_no_caption_by_itself(name, tmp_path, written):
    e = make(tmp_path); assert e.state["letters"] == "need"
    lids = play(e, name, "need", max(30, getattr(SCENES[name], "LOOP", 0) + 1))
    assert name in NEEDS or not written, sorted(set(written))[:9]
    assert not any(ch.isalpha() for w in written for ch in w) or name in NEEDS
    lum = lids.mean(1); f = flashes(lum)
    assert all(((f >= a) & (f < a + 25)).sum() <= 3 for a in f)                                          # and what fills the gap never strobes


@pytest.mark.parametrize("name", sorted(NEEDS & set(SCENES) - {"hologram"}))
def test_nothing_at_all_when_asked(name, tmp_path, written):
    play(make(tmp_path), name, "none", 20); assert not written


def test_the_car_film_has_a_take_without_letters(tmp_path):
    """The year and the name after each car are part of the film, on the lid and on the keys. Without captions the other take plays, and the cars themselves are the same."""
    e = make(tmp_path); a, b = ([], [])
    for mode, out in (("all", a), ("need", b)):
        s = SCENES["cruise"](1); pixels.allowed[0] = pixels.LETTERS[mode]
        for n in range(720): out.append(s.step(types.SimpleNamespace(t=n * .1, level=False)))
    keys, lid = (np.array([[np.abs(x[k] - y[k]).max() for x, y in zip(a, b)]]).ravel() for k in (0, 1)); s = np.arange(720) * .1 % 9
    assert keys[s < 5.9].max() == 0 == lid[s < 5.9].max()                                  # the same cars
    assert (keys[(s > 6.6) & (s < 8.5)] > .3).mean() > .9 and (lid[(s > 6.6) & (s < 8.5)] > .5).mean() > .9        # and there the letters were
    quiet = np.array([l[1:12].max() for _, l in b])[(s > 6.6) & (s < 8.5)]; assert quiet.max() < .2           # now an empty street
    pixels.allowed[0] = 1


def test_games_can_be_played_from_the_keys(tmp_path):
    """The lid looks the other way, so what a player has to know is on the keys: when to pull, and how long the popcorn still has."""
    from lights.shows.ash import Tailstrike
    from lights.shows.day import Popcorn
    from lights.shows.more import LAMP
    from tests.test_engine import ctx
    s = Tailstrike(1); s.idle = 0; seen = []
    for n in range(1400):
        k, _ = s.step(ctx(n * .01, None, dt=.01)); s.idle = 0
        if s.part != "roll": break
        seen.append((s.v >= s.VR, k[LAMP[0x2C]].min() > .95))
    assert any(a for a, _ in seen) and all(a == b for a, b in seen)
    s = Popcorn(1); s.hands = 99; s.left = 8.7; k, _ = s.step(ctx(0, None, dt=.01)); pad = [LAMP[0x58 + d] for d in range(1, 10)]; assert int(k[pad].sum(1).argmax()) + 1 == 9
    s.left = .8; k, _ = s.step(ctx(0, None, dt=.01)); assert int(k[pad].sum(1).argmax()) + 1 == 1


def test_the_picture_carries_on(tmp_path):
    """Where a caption is left out and nothing else is on the lid, the light of the keys plays there. Softly in, softly out."""
    for name in ("firealarm", "y2k", "popcorn", "wopr", "rush"):
        lids = play(make(tmp_path), name, "need", 45); lum = lids.mean(1); run = np.convolve(lum < .008, np.ones(50), "valid"); assert run.max() < 50, (name, run.max())


def test_captions_come_back(tmp_path, written):
    play(make(tmp_path), "baldmountain", "all", 50); assert any("BALD" in w for w in written)
    e = make(tmp_path); e.change(dict(letters="none")); assert make(tmp_path).state["letters"] == "none"; e.change(dict(letters="loud")); assert e.state["letters"] == "none"


def test_your_own_words_always_show(tmp_path):
    a, b = (play(make(tmp_path), "bricks", mode, 3)[-1] for mode in ("none", "all")); assert a.max() > .5 and b.max() > .5
