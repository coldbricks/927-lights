"""Twelve themes out of the Finally VR player: does every joke land where it should?"""
import numpy as np
from lights import geometry as g
from lights.shows import SCENES
from lights.shows.finally_vr import BacklightsBack, Blackout77, BowlingAlley, DaBaUi, GlowGlow, GreenFlash, HostOutage, RedSprite, RollerParty, Ticket847, Uvb76, Y2k
from lights.shows.more import LAMP
from lights.shows.stage import ROW
from tests.test_signal import KEYS, at, tick

def run(s, a, b, dt=.02, **k):
    s.frame = 0; return [tick(s, a + n * dt, dt, **k) for n in range(int((b - a) / dt))]


# ---- music ------------------------------------------------------------------------------------------------
def test_everybody_goes_around_the_same_way_and_then_reverse():
    s = RollerParty(1); run(s, 20, 21); a = s.go; run(s, 21, 25); assert s.go > a + .3; run(s, 72, 73); a = s.go; run(s, 73, 77); assert s.go < a - .3


def test_the_backlight_really_goes_out_first():
    s = BacklightsBack(1); assert at(s, 3.0)[0][KEYS].max(1).min() > .4
    for t in (10.0, 12.0, 16.0, 20.0, 22.5): o, _ = at(s, t); assert o.max() < .01, t
    assert at(s, 23.2)[0].mean() > .5


def test_five_of_them_in_formation():
    s = BacklightsBack(2); run(s, 30, 34); assert len(s.at) == 5 and (np.diff(s.at) > 20).all() and np.ptp(s.at) > 180


def test_a_green_key_dies_and_turns_blue_again():
    s = DaBaUi(1); s.next = 1e9; k = LAMP[0x0A]; run(s, 5, 6); tick(s, 6.0, hits=[k]); o = run(s, 6.02, 14)
    c = np.array([x[0][k] for x in o]); assert c[8, 1] > .8 and c[8, 2] < .4 and c[60:150].max() < .12 and c[-1, 2] > c[-1, 1]


def test_the_key_you_tap_picks_the_color():
    s = GlowGlow(1); run(s, 12, 13); tick(s, 13, hits=[LAMP[0x0A]]); o = run(s, 13.02, 15)[-1][0][KEYS]; want = s.DAY[s.flood[-1][2]]
    assert (o @ want / (np.linalg.norm(o, axis=1) * np.linalg.norm(want)) > .97).mean() > .9 and at(GlowGlow(2), .5)[0][KEYS & (g.X > 130)].max() < .05            # and before that it is dark


# ---- misc -------------------------------------------------------------------------------------------------
def test_the_number_pad_is_the_rack():
    s = BowlingAlley(1); assert len(set(s.pin)) == 10 and (g.X[s.pin] > 310).all()
    up = lambda t: np.flatnonzero(at(s, t)[0][s.pin].min(1) > .6).tolist()
    for n in range(6): assert up(n * 13 + .5) == (list(range(10)) if n != 4 else [6, 9])
    assert [up(n * 13 + 8) for n in range(6)] == [[], [], [], [6, 9], [6, 9], list(range(10))]      # three strikes, the split, right through it, and the gutter
    last = np.flatnonzero(KEYS & (g.X > 360)); seven, ten = s.pin[[6, 9]]; assert g.Y[seven] == g.Y[last][g.Y[last] > 70].min() and g.Y[ten] == g.Y[last].max()


def test_your_number_never_comes_up():
    s = Ticket847(1); assert s.mine == [LAMP[0x25], LAMP[0x21], LAMP[0x24]] and "847" not in [c[1] for c in s.CALLS]
    for t in range(1, 84, 3): assert at(s, float(t))[0][s.mine, 0].min() > .3, t
    assert [c[1] for c in s.CALLS][3:5] == ["846", "848"] and LAMP[0x2C] not in s.seat


def test_nothing_happens():
    s = Y2k(1); _, a = at(s, 29.5); _, b = at(s, 28.5); assert (np.abs(a - b) > .3).any() and "here it comes" in s.info
    assert at(s, 31.0)[0][KEYS].max() < .05 and at(s, 31.0)[1].max() == 0 and at(s, 33.5)[1].max() > .9
    o = at(s, 45.0)[0][KEYS]; assert o.std(0).max() < .06 and o.mean() > .15                          # it is a keyboard


def test_the_city_goes_out_in_three_strikes_and_comes_back_a_day_later():
    s = Blackout77(1); lit = KEYS & (s.lit > .2); part = [lit & (g.X > a) & (g.X <= b) for _, a, b in s.STRIKES]
    level = lambda t: [at(s, t)[0][p].max(1).mean() for p in part]
    full, one, two, out, back = (level(t) for t in (6, 12.5, 17, 20.4, 100)); assert one[0] < .2 * full[0] and one[1] > .8 * full[1] and two[1] < .2 * full[1] and two[2] > .8 * full[2]
    assert max(out) < .1 and min(np.array(back) / full) > .8


def test_the_record_turns_at_33_and_a_third():
    s = Blackout77(2); a = [at(s, 48 + k * 60 / 33.3 / 4)[1] for k in range(3)]; like = lambda p, q: np.corrcoef(p[g.LID_MASK], q[g.LID_MASK])[0, 1]
    assert like(a[0], a[2]) > max(.8, like(a[0], a[1]) + .15)                                              # half a turn looks the same, the shine has two sides. A quarter does not


# ---- ops --------------------------------------------------------------------------------------------------
def test_ten_airplanes_do_not_care_about_your_computer():
    s = HostOutage(1); t = np.arange(0, 91, .1); x, y = np.array([s.at(v) for v in t]).transpose(1, 0, 2)
    d = np.abs(np.diff(x, axis=0)); assert (np.minimum(d, 382 - d) < 1).all() and np.abs(np.diff(y, axis=0)).max() < .1       # nobody jumps, not when it dies and not when it is back
    o = at(s, 40.0)[0]; px, py = s.at(40.0); near = np.hypot(g.X[:, None] - px, g.Y[:, None] - py).min(1); assert o[KEYS & (near < 7)].max(1).min() > .3 and o[KEYS & (near > 45)].max() < .15


# ---- signal -----------------------------------------------------------------------------------------------
def test_it_buzzes_25_times_a_minute_and_does_not_take_requests():
    a, b, on = Uvb76(1), Uvb76(1), []
    for n in range(6000):
        t = n * .01; p, q = tick(a, t), tick(b, t, hits=[40] if n % 100 == 0 else ()); assert (p[0] == q[0]).all(); on.append(p[0][g.IS_LOGO][0, 0])
    on = np.array(on); assert ((on[1:] > .5) & (on[:-1] <= .5)).sum() == 25
    s = Uvb76(2); [tick(s, 10 + n * .05, hits=[40]) for n in range(12)]; assert s.no > 0                                      # keep asking and it tells you


def test_the_sprite_is_red_above_the_storm_and_gone():
    s = RedSprite(1); high, low = KEYS & (g.Y < 100), KEYS & (g.Y > 145)
    for n in s.SPRITES:
        o = run(s, s.BOLTS[n][0], s.BOLTS[n][0] + 1.4, .01); red = np.array([(p[0][high, 0] - p[0][high, 1]).max() for p in o]); assert red.max() > .6 and (red > .3).sum() * .01 < .5
    quiet = [k for k in range(12) if k not in s.SPRITES]; o = run(s, s.BOLTS[quiet[0]][0], s.BOLTS[quiet[0]][0] + 1); assert max((p[0][high, 0] - p[0][high, 1]).max() for p in o) < .2


def test_green_for_one_second_exactly():
    s = GreenFlash(1); o = [p[0] for p in run(s, 45, 56, .01)]; green = np.array([((p[KEYS, 1] > .7) & (p[KEYS, 0] < .3)).any() for p in o]); assert abs(green.sum() * .01 - 1) < .04 and abs(np.flatnonzero(green)[0] * .01 - 5) < .04
    sun = at(s, 49.0)[0]; assert sun[KEYS, 0].max() > .5                                                                        # the last edge is still there right before
    for level in (True, False): _, l = at(s, 20.0, level=level); r, v = (l > .8), g.lid_grid(level)[1]; assert v[r & g.LID_MASK].max() < 13
