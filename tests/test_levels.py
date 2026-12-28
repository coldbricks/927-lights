"""The desk: master, blackout, how dark and how bright a zone gets, contrast."""
import json
import numpy as np
import pytest
from lights import engine as eng, geometry as g, levels
from lights.shows import SCENES
from tests.test_engine import flashes, make


def test_the_master_follows_the_square_law_and_glides():
    s = dict(levels.SETTINGS, master=.5); m = levels.Master(s); assert m.gain == .25                          # right from the first picture: no blink of full light at the start
    s["master"] = 1.0; seen = [m.step(s, .01) for _ in range(100)]; assert seen == sorted(seen) and seen[0] < .4 and seen[-1] == 1
    s["dark"] = True; seen = [m.step(s, .01) for _ in range(100)]; assert seen[-1] == 0 and seen[20] < .06; s["dark"] = False; assert [m.step(s, .01) for _ in range(100)][-1] == 1          # the fader was still up


def test_contrast_keeps_the_color():
    c = np.array([[1, .5, 0], [.5, .25, 0], [.1, 0, .1], [0, 0, 0]]); assert levels.steeper(c, 1) is c
    two = levels.steeper(c, 2); assert np.allclose(two, [[1, .5, 0], [.25, .125, 0], [.01, 0, .01], [0, 0, 0]]); half = levels.steeper(c, .5); assert np.allclose(half[1], [.7071, .3536, 0], atol=1e-3) and not half[3].any()


def test_a_zone_goes_from_its_darkest_to_its_brightest():
    r = levels.Range(); c = np.array([[1, 0, 0], [.5, 0, 0], [0, 0, 0]], float); assert np.allclose(r(c, 0, .4)[:, 0], [.4, .2, 0])
    now = r(c, .1, .5); assert np.allclose(now[:2, 0], [.5, .3]) and np.allclose(now[2], np.array(levels.WARM) * .1)                       # never had a color: warm white
    now = r(np.zeros((3, 3)), .1, .5); assert np.allclose(now[:2], [[.1, 0, 0]] * 2)                          # black in the picture: the darkest, still red
    assert levels.span(dict(levels.SETTINGS, room=.1, room_low=.3), "room") == (.3, .3)


def test_the_laptop_obeys_the_desk(tmp_path):
    e = make(tmp_path); e.change(dict(scene="inferno", lid=1.0)); out, lid = [e.render(.01) for _ in range(200)][-1]; full = [a.astype(float) for a in e.bytes(out, lid)]; assert full[0].max() > 200 and full[1].max() > 200
    e.change(dict(master=.5)); [e.render(.01) for _ in range(100)]; for_real = e.bytes(out, lid); assert all(np.abs(a - .25 * b).max() <= 1 for a, b in zip(for_real, full))
    e.change(dict(dark=True)); [e.render(.01) for _ in range(100)]; assert not any(a.any() for a in e.bytes(out, lid)) and e.state["master"] == .5
    e.change(dict(dark=False, master=1.0, keys_low=.2, lid_low=.1)); [e.render(.01) for _ in range(100)]; k, l = e.bytes(np.zeros((117, 3)), np.zeros(g.LID_N)); assert (k.max(1) == 51).all() and (l == 26).all()          # you can read the keys in every show
    e.change(dict(keys_low=0, lid_low=0, contrast=2.0)); dim = e.render(.01)[0]; e.change(dict(contrast=1.0)); again = e.render(.0)[0]; assert np.abs(dim.max(1) - again.max(1) ** 2).max() < .05 and dim.sum() < again.sum()


def test_meters_say_what_went_out(tmp_path):
    e = make(tmp_path); e.change(dict(master=.5)); keys = np.zeros((117, 3), np.uint8); keys[:, 1] = 64; [e.render(.01) for _ in range(100)]
    m = e.meters(keys, np.zeros(810, np.uint8)); assert len(m) == eng.METERS == 13 and m[0] == m[1] == round(255 * (64 / 255) ** .5) and not any(m[2:12]) and m[12] == round(255 * .5)


def test_starting_means_light(tmp_path):
    e = make(tmp_path); e.change(dict(master=0, dark=True, ceiling=.05, ceiling_low=.01, contrast=9, lid_contrast=-1)); assert e.state["contrast"] == 3 and e.state["lid_contrast"] == .3
    again = make(tmp_path); assert again.state["master"] == 1 and again.state["dark"] is False and again.state["ceiling_low"] == .01 and again.master.gain == 1
    assert {k for z in levels.ZONES for k in (levels.ZONES[z][1], f"{z}_low", f"{z}_contrast")} | {"master", "contrast"} == set(levels.LIMITS) <= set(eng.LIMITS) and set(levels.SETTINGS) <= set(eng.DEFAULTS)


@pytest.mark.parametrize("contrast", [.3, 3.0])
@pytest.mark.parametrize("name", [n for n in ("storm", "blinders", "lasers", "inferno", "supercell", "fireworks") if n in SCENES])
def test_contrast_never_makes_a_strobe(name, contrast, tmp_path):
    e = make(tmp_path); e.change(dict(scene=name, contrast=contrast, keys_contrast=contrast, lid_contrast=contrast)); seen = []
    for _ in range(1500): out, lid = e.render(.01); seen.append((out.mean(), lid.mean()))
    if not e.scene.wild:
        for part in np.array(seen).T:
            f = flashes(part); assert all(((f >= a) & (f < a + 100)).sum() <= 3 for a in f), (name, contrast)
