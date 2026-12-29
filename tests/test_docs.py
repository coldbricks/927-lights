"""The README and docs/ say what is true: counts, links, pictures, settings and code examples are checked against the code itself."""
import base64, io, json, re, sys, time, types, zipfile
from pathlib import Path
import numpy as np
import pytest
from lights import engine, geometry as g, outputs, pace
from lights.outputs import govee, laptop
from lights import desk, levels
from lights.outputs import dmx
from lights.rig import KINDS
from lights.shows import SCENES
from tests.test_engine import ctx, make

ROOT = Path(__file__).parents[1]
HOME = ROOT / "web" / "public" if (ROOT / "web" / "public").exists() else ROOT          # in the private project the public pages live over there
sys.path.insert(0, str(ROOT / "web"))
import build, gallery  # noqa: E402
PAGES = {p.relative_to(HOME).as_posix(): p.read_text(encoding="utf8") for p in [*HOME.glob("*.md"), *(HOME / "docs").glob("*.md")]}
OUT = set(gallery.LEFT_OUT)
SHOWS = {k: s for k, s in SCENES.items() if k not in OUT}


def test_counts():
    text = PAGES["README.md"]
    assert g.IS_KEY.sum() == 104 and g.IS_BAR.sum() == 12 and g.IS_LOGO.sum() == 1 and g.LID_N == 810 and g.N + g.LID_N == 927
    for page in ("README.md", "docs/shows.md", "CHANGELOG.md"): assert {int(n) for n in re.findall(r"(?:There are|All|^|\s)(1\d\d)(?= (?:shows|of them))", PAGES[page])} == {len(SHOWS)}, page
    assert "104 keys, 12 lamps around the bottom edge, the logo, and 810 white LEDs" in text and "keys 104/s, lid 60/s" in text and (pace.KEYS_HZ, pace.LID_HZ, pace.AT_ONCE) == (104, 60, 48)
    assert laptop.Lid.period == 1 / 60 and govee.Govee.period == 1 / 20 and engine.TICK == .01
    page = (ROOT / "web" / "page.html").read_text(encoding="utf8"); assert page.count(f"{len(SHOWS)} light shows") == 2


def test_every_link_and_picture_is_there():
    for page, text in PAGES.items():
        for to in re.findall(r"\]\((?!https?:|#)([^)#]+)[^)]*\)", text) + re.findall(r'src="(?!https?:)([^"]+)"', text):
            assert ((HOME / page).parent / to).exists(), (page, to)
    for page, text in PAGES.items():                        # and the shows they point at exist
        for name in re.findall(r"927-lights/#(\w+)", text): assert name in SHOWS, (page, name)


def test_links_inside_a_page():
    ids = {p: {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", t, re.M)} for p, t in PAGES.items()}
    for page, text in PAGES.items():
        for to, what in re.findall(r"\]\((?!https?:)([^)#]*)#([^)]+)\)", text):
            target = page if not to else (Path(page).parent / to).as_posix(); assert what in ids[target], (page, to, what)


def test_it_says_how_much_was_wrong():
    wrong = PAGES["docs/accuracy.md"].split("## What we got wrong", 1)[1]; n = len(re.findall(r"^- ", wrong, re.M))
    assert f"and {'zero one two three four five six seven eight nine ten eleven twelve'.split()[n]} were wrong" in PAGES["CHANGELOG.md"]


def test_every_fact_says_where_it_comes_from():                          # or that the code works it out, or it is about this project itself
    for row in re.findall(r"^\|(.+)\|$", PAGES["docs/accuracy.md"], re.M):
        cells = [c.strip() for c in row.split("|")]
        if len(cells) == 3 and not cells[1]: assert cells[2] in ("computed", ""), row


def test_the_dmx_page_is_the_patch_sheet():
    """Somebody types these numbers into a real light."""
    text = PAGES["docs/dmx.md"]; out, inn = text.split("## DMX out")[1].split("## DMX in")[0], text.split("## DMX in")[1]; rows = [(int(a), int(b or a), n) for a, b, n in re.findall(r"^\| (\d+)(?: to (\d+))? \| ([A-Z ,]+) \|", inn, re.M)]
    names = [n for n, _ in desk.CHANNELS]; assert [n for _, _, ns in rows for n in ns.split(", ")] == names and rows[0][0] == 1 and rows[-1][1] == len(names) and all(b - a + 1 == len(ns.split(", ")) for a, b, ns in rows)
    at = {n: int(c) for c, n in re.findall(r"^\| 4 / (\d+)(?: to \d+)? \| ([\w ]+?) \|", out, re.M)}; ring = np.zeros((8, 3)); where = {"a lamp straight ahead of you": 0, "front right": 45, "right": 90, "back right": 135, "behind you": 180, "back left": 225, "left": 270, "front left": 315}
    for name, angle in where.items(): ring[:] = 0; ring[dmx.AROUND.index(angle), 0] = 1; u = dmx.room(ring, np.zeros(3), 0, 2700); assert u[at[name] - 1] == 255 and sum(u[:100]) == 255, name
    u = dmx.room(ring * 0, np.array([1, 0, 0]), .5, 6500); assert u[at["the ceiling"] - 1] == 255 and u[at["the light on you"] - 1] == 128 and u[at["the light on you"]] == 255 and u[149 - 1] == u[149] == 255                                # 149: where a STORM in profile 26 goes
    assert f"{3 * g.N + g.LID_N:,} channels" in text and desk.Desk(None).first == 0 and make_state()["desk_universe"] == 11 and make_state()["dmx_universe"] == 1


def make_state():
    from lights.engine import DEFAULTS
    return DEFAULTS


def test_the_gallery_is_up_to_date(): assert PAGES["docs/shows.md"] == gallery.text(), "python web/gallery.py"


@pytest.mark.parametrize("page", ["README.md", "docs/make-a-show.md"])
def test_the_example_is_a_real_show(page):
    code = re.search(r"```python\n(.*?)```", PAGES[page], re.S)[1]; space = {}; exec(code, space); s = space["Lighthouse"](1)
    for t in np.arange(0, 16, .5):
        keys, lid = s.step(ctx(t, None)); assert np.shape(keys) == (117, 3) and np.shape(lid) == (15, 68) and np.isfinite(keys).all() and np.isfinite(lid).all()


def test_the_api_page_knows_every_setting(tmp_path):
    text = PAGES["docs/api.md"]; e = make(tmp_path)
    for word in re.findall(r"^\| `(?:GET|POST) (/\w+)", text, re.M): assert f'"{word}"' in (ROOT / "lights" / "engine.py").read_text(encoding="utf8"), word
    known = {w for row in re.findall(r"^\| ((?:`\w+`(?:, )?)+) \|", text, re.M) for w in re.findall(r"`(\w+)`", row)}
    assert known >= {"scene", "on", "tour", "level", "bright", "lid", "speed", "hue", "sat", "places", "letters", "text", "stars", "room", "ceiling", "face"} | set(KINDS)
    status = {"state", "kb", "lid", "ms", "laptop", "own", "info", "error", "room", "desk", "presets", "fading", "undo", "bedtime"}
    for name in known - status: assert name in e.state, name
    assert set(levels.SETTINGS) | {"desk", "desk_universe", "dmx_universe", "dmx_to"} | {"boards", "along", "fade", "start", "after"} <= known and set(e.status()) == status <= known
    body = re.search(r'-d "(.+)"$', text, re.M)[1].replace('\\"', '"'); e.change(json.loads(body)); assert e.state["scene"] == "aurora"


@pytest.mark.skipif(bool(build.PRIVATE), reason="the finished page only exists in the public copy")
def test_the_page_is_built_from_this_code():
    page, again = (ROOT / "index.html").read_text(encoding="utf8"), "run python web/build.py"
    for name in ("worker.js", "room.js"): assert (build.HERE / name).read_text(encoding="utf8") in page, (name, again)
    for piece in re.split(r"/\*(?:WORKER|ROOM|PACK)\*/", (build.HERE / "page.html").read_text(encoding="utf8").split("</head>", 1)[1]): assert piece in page, ("page.html", again)
    pack = zipfile.ZipFile(io.BytesIO(base64.b64decode(re.search(r'window\.ENGINE="([^"]+)"', page)[1])))
    for name, text in (build.sources() | {"shim.py": (build.HERE / "shim.py").read_text(encoding="utf8")}).items(): assert pack.read(name).decode("utf8") == text, (name, again)


def test_github_runs_every_test_file():
    run = re.findall(r"test_\w+\.py", (HOME / ".github" / "workflows" / "tests.yml").read_text(encoding="utf8")); here = {p.name for p in (ROOT / "tests").glob("test_*.py")} - ({"test_web.py"} if build.PRIVATE else set())
    assert len(run) == len(set(run)) and set(run) == here


def test_everything_under_a_lamp_is_in_the_layout():
    lay = g.panel_layout(); assert {"keys", "bar", "logo", "lid"} <= set(lay) and len(lay["lid"]) == 810 and sorted([k["i"] for k in lay["keys"] + lay["bar"]] + lay["logo"]) == list(range(117))


@pytest.mark.parametrize("dark", [True, False])
def test_add_a_light(dark, tmp_path, monkeypatch):
    """The class in the guide, word for word, with a lamp that is made up."""
    monkeypatch.setattr(outputs, "BEFORE", tmp_path / "before.json"); now = dict(color="white"); was = dict(now)
    lamp = types.SimpleNamespace(read=lambda: dict(now), set=lambda v: now.update(v), off=lambda: now.update(color="off"), close=lambda: None); space = dict(connect_somehow=lambda: lamp)
    exec(re.search(r"## Add a light.*?```python\n(.*?)```", (HOME / "docs" / "hardware.md").read_text(encoding="utf8"), re.S)[1], space); o = space["MyLamp"](); o.frame = dict(color="red"); o.start(); end = time.monotonic() + 3
    while now["color"] != "red" and time.monotonic() < end: time.sleep(.01)
    assert now["color"] == "red" and not o.error, o.error
    o.leave(dark=dark); o.join(3); assert not o.is_alive() and now == (dict(color="off") if dark else was) and not outputs.waiting()
