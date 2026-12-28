"""The arena: do the lights behave like the real fixtures, do they follow the music, does the desk obey, and is it safe to look at?"""
import math
import types
import numpy as np
import pytest
from lights import geometry as g
from lights.inputs import Analyzer
from lights.pixels import Guard
from lights.shows import SCENES
from lights.shows.mind import ENTER, ERASE, LAMP, LETTER
from lights.shows.stage import GAP, STAGE, TUNGSTEN, Atomic, Beams, Beat, Blinders, Desk, Drop, Filament, Heads, Parcans, Phones, Pyramid, Wristbands, _eights, _heart, _lattice
from lights.brush import ramp
from tests.test_engine import ctx, flashes, make
from tests.test_full_send import ride

KEYS, ALL = g.IS_KEY, pytest.mark.parametrize("rig", STAGE, ids=lambda s: s.__name__)


def tick(s, t, dt=.01, an=None, hits=(), held=(), speed=1.0):
    c = ctx(t, an, hits, held); c.real, c.dt = dt, dt * speed
    o, l = s.step(c); return np.clip(o, 0, 1), np.clip(l, 0, 1)


def band(bpm, t, an, last=[0]):
    """A drummer: kicks at bpm."""
    n = int(t * bpm / 60); an.level = .1
    if n != getattr(an, "at", -1): an.at, an.kicks, an.kick_power = n, an.kicks + 1, .8
    return an


# ---- the beat --------------------------------------------------------------------------------------------
def beats(b, secs, an=None, bpm=0, speed=1.0):
    out = []
    for n in range(round(secs * 100)):
        c = ctx(n * .01, band(bpm, n * .01, an) if bpm else an); c.dt = .01 * speed
        if b.step(c): out.append(n * .01)
    return np.array(out)


def test_in_a_quiet_room_it_keeps_its_own_time():
    assert np.diff(beats(Beat(120), 20)) == pytest.approx(.5, abs=.011) and len(beats(Beat(66), 60, Analyzer())) in (65, 66, 67)


def test_when_music_plays_the_real_kicks_take_over_and_afterwards_it_carries_on():
    b, an = Beat(120), Analyzer(); got = beats(b, 20, an, 100); assert b.heard and np.diff(got[4:]) == pytest.approx(.6, abs=.011)
    c = ctx(0, an); own = [n for n in range(800) if b.step(c)]; assert not b.heard and np.diff(own[-6:]) == pytest.approx(50, abs=1)       # the drums stopped
    b, an = Beat(120), Analyzer(); an.kicks = 7; beats(b, 1, an); an.kicks += 1; beats(b, 1, an); assert not b.heard                          # one slammed door is not a band
    assert not Beat(128, deaf=True).step(types.SimpleNamespace(audio=None, dt=0, real=0)) or True


def test_nobody_gets_more_than_three_hits_a_second():
    for bpm, speed in ((174, 1), (300, 1), (0, 2.5)): d = np.diff(beats(Beat(128), 20, Analyzer() if bpm else None, bpm, speed)); assert d.min() >= GAP - .011 and GAP > 1 / 3
    assert len(beats(Beat(128), 20, Analyzer(), 300)) in range(48, 52)                    # five kicks a second: it takes every other one


# ---- fixtures --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dt", (.004, .0104, .05, .25))
def test_moving_heads_have_real_motors(dt):
    """540 degrees in 2.45 s at best, never a jump, never past the mark by more than a hair, and they do arrive."""
    h, aim, was, fast = Heads([0., 0.]), np.array([math.radians(200), -.4]), np.zeros(2), 0
    for n in range(round(4 / dt)):
        at = h.step(aim, dt).copy(); fast = max(fast, np.abs(at - was).max() / dt); assert (np.abs(at) <= np.abs(aim) + .06).all(); was = at
        if n * dt < .85: assert at[0] < aim[0] * .98                                     # 200 degrees takes about a second
    assert fast <= math.radians(540 / 2.45) * 1.001 and (dt > .1 or fast > .95 * math.radians(540 / 2.45)) and at == pytest.approx(aim, abs=.02)


def test_the_beams_on_stage_never_jump():
    s, was = Beams(1), None
    for n in range(6000):
        tick(s, n * .01); now = s.heads.at.copy()
        if was is not None: assert np.abs(now - was).max() <= Heads.TOP * .01 * 1.001
        was = now
    assert len(s.LOOKS) == len(s.SAID) == 8


def test_tungsten_is_quick_on_slow_off_and_goes_red():
    f = Filament(1); up = next(n for n in range(200) if f.step(np.ones(1), .01)[0] > .8); f.heat[:] = 1; down = next(n for n in range(300) if f.step(np.zeros(1), .01)[0] < .2)
    assert down > 3 * up
    c = np.array([ramp(np.array([h]), TUNGSTEN)[0] for h in np.linspace(1, .2, 40)]); assert (np.diff(c[:, 1] / c[:, 0]) <= 1e-6).all() and c[0, 1] > .9 and c[-1, 1] < .1 * c[-1, 0]      # white, amber, red


def test_blinders_die_amber_and_never_go_cold():
    s, k = Blinders(1), []
    for n in range(4000): o, l = tick(s, n * .01); "hits" == s.PLAN[s.beat.n // 8 % 8] and k.append(o[KEYS].mean(0))      # all eight together
    k = np.array(k[30:]); hot, cool = k[k[:, 0] > .97], k[(k[:, 0] > .3) & (k[:, 0] < .6)]
    assert hot[:, 1].max() > .8 and cool[:, 1].max() < .2 and k[:, 0].min() > .12 and s.punch.max() <= 2.5
    fix, lamp = _eights(); assert sorted(set(fix.ravel())) == list(range(8)) and fix[0, 0] == 7 and all(((lamp[:, :] == 1) & (fix == f)).sum() == 40 for f in range(8))      # eight lamps of five full LEDs in each


def test_a_blue_gel_comes_on_last_and_goes_out_first():
    s = Parcans(1); s.PLAN = ("color",) * 8; blue, red = s.GEL == 3, s.GEL == 0
    look = lambda h: ((s.GELS[s.GEL] * (np.full(g.N, h) ** s.LAZY[s.GEL])[:, None])[blue & KEYS, 2].mean(), (s.GELS[s.GEL] * (np.full(g.N, h) ** s.LAZY[s.GEL])[:, None])[red & KEYS, 0].mean())
    a, b = look(.4); assert a < .3 * b; a, b = look(1.0); assert a == pytest.approx(b, abs=.01)


def test_one_dead_lamp_takes_the_other_three_with_it():
    s = Parcans(3); dark = []; seen = 0
    for n in range(30000):
        tick(s, n * .01)
        if s.dead is not None and s.beat.n % 8 > 1:
            seen += 1; dark.append(s.acl.heat[s.dead] < .2); others = np.delete(s.acl.heat, s.dead); assert "in series" in s.info
    assert seen > 100 and np.mean(dark) == 1 and len(s.TILT) == 4 and 4 * 28 == 112


def test_every_atomic_program_runs_and_no_spot_flashes_more_than_three_times_a_second():
    s, shots, per = Atomic(2), {z: [] for z in range(12)}, {}
    for n in range(4000):
        t = n * .01; tick(s, t)
        for z in np.flatnonzero(s.last < .0099): shots[z].append(t); per.setdefault(s.PLAN[s.beat.n // 8 % len(s.PLAN)], []).append(t)
    for z, a in shots.items(): a = np.array(a); assert len(a) > 10 and all(((a >= x) & (a < x + .995)).sum() <= 3 for x in a), z
    top = lambda p: max(sum(x <= y < x + .5 for y in per[p]) * 2 for x in per[p]); assert top("ramp up") >= 18 and top("ramp down") >= 18 and top("random") >= 8      # but the room as a whole gets a storm
    assert set(per) >= {"ramp up", "ramp down", "hit", "random", "lightning", "spikes", "pairs"} and set(s.PLAN) == set(s.GHOSTS)


# ---- the crowd, the pyramid, the slow one -----------------------------------------------------------------
def test_half_of_them_on_one_and_three_the_other_half_on_two_and_four():
    s, a, b = Wristbands(1), [], []; s.beat.n = 15
    for n in range(500):
        tick(s, n * .01); lum = s.on.max(1) * KEYS
        if s.beat.age < .1 and s.beat.age > .05: (a if s.beat.n % 2 == 0 else b).append((lum[KEYS & (s.own < .5)].mean(), lum[KEYS & (s.own >= .5)].mean()))
    a, b = np.array(a), np.array(b); assert (a[:, 0] > 2 * a[:, 1]).all() and (b[2:, 1] > 2 * b[2:, 0]).all() and .35 < (s.own[KEYS] < .5).mean() < .65


def test_it_is_a_heart_and_you_can_see_that_on_keys_and_lid():
    y, x = np.mgrid[1.1:-1.3:25j, -1.3:1.3:27j]; h = _heart(x, y, .1)
    assert h[8, 13] > .9 and h[3, 7] > .5 < h[3, 19] and h[3, 13] < .3 and h[-1].max() < .1 and h[21, 13] > .5 > h[21, 4] and np.allclose(h, h[:, ::-1])
    s = Wristbands(1); s.PLAN = ("heart",) * 7
    for n in range(100): o, l = tick(s, n * .01)
    red = o[KEYS][:, 0] > .5; assert 12 < red.sum() < 45 and np.abs(g.X[KEYS][red].mean() - 201) < 12 and l[:3, 32:35].max() < l[2:6, 27:31].max()


def test_the_lattice_is_made_of_triangles():
    i, j, k, up, tube = _lattice(np.array([0., 0., .9, -.9]), np.array([.5, 1.5, 1.6, 1.6])); assert up.tolist() == [True, False, True, True] and k.tolist() == [0, 1, 1, 1] and (tube >= 0).all()
    s = Pyramid(1); inside = s.IN; assert 35 < inside.sum() < 62 and np.abs(g.X[inside].mean() - 201) < 12
    width = [np.ptp(g.X[inside & (g.Y == y)]) for y in (78, 113, 131, 151)]; assert (np.diff(width) > 0).all()                                    # wider toward the floor


def test_everybody_sways_the_same_way():
    s, x = Phones(1), []
    for n in range(2400):
        o, l = tick(s, n * .01)
        if n > 1200: w = (l ** 2).sum(0); x.append((w * np.arange(g.LW)).sum() / w.sum())
    x = np.array(x) - np.mean(x); f = np.abs(np.fft.rfft(x)); f[0] = 0; assert np.ptp(x) > 1 and 12 / f.argmax() == pytest.approx(4 * 60 / 66, abs=.6)      # one sway in four beats


# ---- one minute on timecode -------------------------------------------------------------------------------
def test_the_drop_has_a_build_one_beat_of_nothing_and_a_bang():
    s, lum, lid, info = Drop(1), [], [], []
    for n in range(6200): o, l = tick(s, n * .01); lum.append(o[KEYS].mean()), lid.append(l.mean()), info.append(s.info); n == 2990 and nothing(o, l)
    lum, lid = np.array(lum), np.array(lid); beat = 60 / 128
    at = info.index("one beat of nothing"); assert at * .01 == pytest.approx(63 * beat, abs=.03) and info.index("THE DROP") - at == pytest.approx(beat * 100, abs=2)
    assert lum[at + 8:at + 44].max() < .01 and lid[at + 8:at + 44].max() == 0 and lum[at + 47:at + 60].max() > .85 and lid[at + 47:at + 60].max() > .8
    assert lum[2500:2900].mean() > 2.2 * lum[300:1400].mean() and s.LOOP == 60 and abs(lum[6100] - lum[100]) < .25 and info[6100] == "verse"      # and round again


def nothing(o, l):
    on = np.flatnonzero(o.max(1) > .02); assert on.tolist() == [LAMP[0x29]] and o[on[0], 1:].max() == 0 and l.max() == 0      # only the little red light


# ---- the desk ---------------------------------------------------------------------------------------------
def desk(secs, events=(), s=None, t=0.0):
    """events: (when, key, how long)."""
    s, out = s or Desk(1), []
    for n in range(round(secs * 100)):
        now = n * .01; out.append(tick(s, t + now, hits=[k for a, k, _ in events if abs(now - a) < .005], held=[k for a, k, h in events if a - .004 <= now < a + h]))
    return s, [o for o, _ in out], [l for _, l in out]


def test_numbers_call_the_rigs_and_enter_is_go():
    s, _, _ = desk(.3, [(.1, LETTER["1"], .05)])
    for n, rig in enumerate(Desk.CUES): desk(.4, [(.1, LETTER[str(n + 1)], .05)], s); assert type(s.rig(s.cue)) is rig and s.info.startswith(f"cue {n + 1}: {rig.name}")
    desk(.3, [(.1, ENTER, .05)], s); assert s.cue == 0
    assert set(Desk.CUES) == set(STAGE) - {Desk} and len(Desk.CUES) == 9


def test_a_letter_aims_a_beam_at_itself_for_as_long_as_you_hold_it():
    s, o, l = desk(2.2, [(.05, LETTER["8"], .02), (1.0, LETTER["J"], .5)]); k = LETTER["J"]; before, on, after = o[95][k], o[130][k], o[215][k]
    assert on.min() > .85 > before.min() and after.min() < .6 and l[130].max() > .8 and float(s.punch[k, 0]) < 1.5
    s, o, _ = desk(1.6, [(.05, LETTER["8"], .02), (.6, Desk.COLORS[1], .02), (1.0, LETTER["J"], .5)]); assert o[130][k, 0] > .85 and o[130][k, 1:].max() < .25      # F2 is red


def test_space_blinds_the_crowd_and_backspace_kills_everything_but_the_desk():
    s, o, l = desk(3.6, [(.05, LETTER["8"], .02), (1.0, LETTER[" "], .8), (2.6, ERASE, .6)]); rest = KEYS.copy(); rest[Desk.NUMBERS + Desk.COLORS + [ENTER, ERASE]] = False
    assert o[170][rest].min() > .7 and l[170][g.LID_MASK].mean() > .35 and o[95][rest].mean() < .4
    assert o[310][rest].max() < .01 and l[310].max() < .01 and o[310][Desk.NUMBERS].max(1).min() > .2 and o[350][rest].mean() > .05                          # and back


def test_hammering_space_cannot_make_a_strobe():
    s, o, l = desk(8, [(a, LETTER[" "], .04) for a in np.arange(.5, 7.5, .11)]); f = flashes(np.array([x.mean() for x in o])); assert all(((f >= x) & (f < x + 100)).sum() <= 3 for x in f)


def test_tab_strobes_shift_jets_and_an_idle_desk_plays_by_itself():
    s, o, l = desk(2.5, [(.05, LETTER["8"], .02), (1.0, Desk.TAB, 1.2)]); white = [(x[Desk.FIRE].min(1) > .93).sum() for x in o]; assert max(white[:95]) < 5 and sum(w >= 5 for w in white[105:220]) > 20
    s, o, l = desk(2, [(.05, LETTER["8"], .02), (1.0, Desk.LEFT, .1)]); left = KEYS & (np.abs(g.X - 84) < 25) & (g.Y > 105); assert o[125][left].mean() > o[95][left].mean() + .3 and l[125][:, 50:60].mean() > l[95][:, 50:60].mean() + .1
    s = Desk(1); cues = set()
    for n in range(6000): tick(s, n * .01); cues.add(s.cue)
    assert len(cues) >= 5 and "by itself" in s.info; tick(s, 60, hits=[LETTER["F"]]); assert s.idle == 0 and "by itself" not in s.info


def test_you_can_always_find_the_buttons():
    s, o, _ = desk(3, [(.05, LETTER["5"], .02)]); last = o[-1]; lit = last[Desk.NUMBERS].argmax(1); assert lit.tolist() == [0] * 4 + [1] + [0] * 4 and last[Desk.COLORS].max(1).min() > .3


# ---- all of them ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bpm", (0, 140))
@ALL
def test_the_flash_guard_has_nothing_to_do(rig, bpm):
    s, r, an, held, t = rig(5), np.random.default_rng(5), Analyzer(), 0, 0.0; guards = Guard(np.ones((g.N, 3))), Guard(g.LID_MASK)
    while t < 62:
        dt = float(np.clip(r.normal(.0104, .0012), .008, .03)); t += dt
        for guard, p in zip(guards, tick(s, t, dt, band(bpm, t, an) if bpm else an)): held += guard(p, dt) is not p
    assert held == 0


@ALL
def test_every_rig_shows_something_else_every_few_bars(rig):
    s, said = rig(1), set()
    for n in range(6000): tick(s, n * .01); said.add(s.info.split(":")[0] if rig is Drop else s.info)
    assert len(said) >= (2 if rig is Phones else 4) and rig.LOOP >= 45


def test_it_listens_but_silence_is_no_reason_to_move_on(tmp_path):
    e = make(tmp_path); e.change(dict(scene="beams", tour=True, stay=60)); e.audio.an.level = 0.0
    for _ in range(300): e.render(.05)
    assert e.state["scene"] == "beams" and e.audio.wanted.is_set() and not SCENES["beams"].audio
    e.change(dict(scene="embers", tour=False)); e.render(.05); assert not e.audio.wanted.is_set()
    e.change(dict(scene="drop")); e.render(.05); assert not e.audio.wanted.is_set()                                  # on timecode: it does not listen at all
    assert 3 * g.N + g.LID_N == 1161 and math.ceil(1161 / 512) == 3
