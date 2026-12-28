"""CALM ONES ONLY on the web page is a promise: in these shows nothing flashes more than once in a second. Measured, not guessed."""
import ast
import re
import sys
import threading
import types
from pathlib import Path
import numpy as np
import pytest
from lights import engine
from lights import geometry as g
from lights.inputs import Analyzer
from lights.sheet import demo_feeds, demo_tick
sys.path.insert(0, str(Path(__file__).parents[1] / "web"))
import build  # noqa: E402
from lights.shows import SCENES


LIVELY = ast.literal_eval(re.search(r"^LIVELY = (\{.*\})$", (build.HERE / "shim.py").read_text(encoding="utf8"), re.M).group(1))
CALM = [k for k, s in SCENES.items() if k not in build.LEFT_OUT and (s.gentle or getattr(s, "FILE", "")) and k not in LIVELY]


def turns(y, step=.10):
    """When the light turned around by at least a tenth of full brightness. Two of these make one flash (WCAG 2)."""
    out, lo, hi, way = [], y[0], y[0], 0
    for i, v in enumerate(y):
        if way >= 0:
            hi = max(hi, v)
            if hi - v >= step: out.append(i); way, lo = -1, v
        if way <= 0:
            lo = min(lo, v)
            if v - lo >= step: out.append(i); way, hi = 1, v
    return np.array(out)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("name", CALM)
def test_the_calm_list_is_calm(name, seed, tmp_path, monkeypatch):
    """Keys, light bar and lid, whole and in quarters, from beginning to end and with other dice every time: nowhere more than one flash in a second."""
    dice = np.random.default_rng; monkeypatch.setattr(np.random, "default_rng", lambda s=None: dice(seed if s is None else s))
    e = engine.Engine(tmp_path / "state.json", types.SimpleNamespace(held=set(), off_pressed=lambda: False, poll=lambda: []), types.SimpleNamespace(an=Analyzer(), wanted=threading.Event(), error=""), demo_feeds())
    e.change(dict(scene=name, airport="JFK", level=bool(seed % 2))); quarter = [g.IS_KEY & (g.X >= x) & (g.X < x + 100) for x in (0, 100, 200, 300)]; seen = []
    for n in range(int(30 * min(max(getattr(SCENES[name], "LOOP", 0) or 0, 50), 125))):
        demo_tick(e.feeds, e.t); o, l = e.render(1 / 30); y = np.clip(o, 0, 1) ** 1.8 @ (.2126, .7152, .0722); q = np.clip(l, 0, 1) ** 1.6
        seen.append([y[g.IS_KEY].mean(), y[g.IS_BAR].mean(), q.mean()] + [y[k].mean() for k in quarter] + [q[(g.LID_U >= u) & (g.LID_U < u + 17)].mean() for u in (0, 17, 34, 51)])
    for y in np.array(seen)[120:].T: t = turns(y); assert not len(t) or max(((t >= a) & (t < a + 30)).sum() for a in t) <= 2


def test_calm_is_a_real_choice(): assert len(CALM) >= 25 and "halfhour" in CALM and not {"slit", "above", "firealarm", "atomic"} & set(CALM)
