"""Builds the web version: the real engine and the real scenes, running in a browser.

python web/build.py             writes index.html. The page gets Python (WebAssembly) and three.js from cdn.jsdelivr.net.

With a private.json next to this file it builds a preview into web/site/ instead, which opens without a server: some scenes are left out, some lines are swapped, and the build stops if a forbidden
word is found in the result.
"""
import ast
import base64
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
PRIVATE = json.loads((HERE / "private.json").read_text(encoding="utf8")) if (HERE / "private.json").exists() else {}
ROOT, SITE = HERE.parent, HERE / "site" if PRIVATE else HERE.parent
CODE = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "lights").rglob("*.py") if p.parent.name != "outputs" and p.name not in ("__main__.py", "desk.py", "sacn.py"))      # everything that draws; what talks to hardware stays out
# Somebody else's logo or character, a school, or a word list without a clear license
LEFT_OUT, FORBIDDEN = PRIVATE.get("left_out", []), PRIVATE.get("forbidden", [])
FONTS = dict(highway="BarlowSemiCondensed-Bold", impact="Anton-Regular", black="ArchivoBlack-Regular", cockpit="ShareTechMono-Regular", terminal="JetBrainsMono", agency="BebasNeue-Regular",
             stencil="BlackOpsOne-Regular", slab="AlfaSlabOne-Regular", broadway="Limelight-Regular", bauhaus="Righteous-Regular", showcard="Bangers-Regular", comic="ComicNeue-Bold")


def swap(text, *pairs):
    for a, b in pairs:
        assert text.count(a) == 1, (text.count(a), a)
        text = text.replace(a, b)
    return text


def without(text):
    """The same module minus the scenes that stay home, and minus comments."""
    tree, gone = ast.parse(text), set()
    for n in list(tree.body):
        if isinstance(n, ast.ClassDef) and n.name.lower() in LEFT_OUT:
            gone.add(n.name)
            tree.body.remove(n)
    if gone:
        tree.body = [n for n in tree.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
        for n in ast.walk(tree):
            if isinstance(n, ast.Tuple):
                n.elts = [e for e in n.elts if not (isinstance(e, ast.Name) and e.id in gone)]
    left = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} & gone
    assert not left, f"still used: {left}"
    return ast.unparse(tree)


def sources():
    """The Python files, with the lines that only make sense on one PC taken out."""
    code = {n: (ROOT / n).read_text(encoding="utf8") for n in CODE}
    code["lights/lidtext.py"] = swap(code["lights/lidtext.py"], ('_DIR = Path("C:/Windows/Fonts")', '_DIR = Path(__file__).parent / "fonts"'))
    code["lights/lidtext.py"] = re.sub(r'(\w+)=\(("[^"]+"), "[^"]+\.(?:ttf|TTF)", (?:None|"Bold"), ("[^"]+")\)', lambda m: f'{m[1]}=({m[2]}, "{m[1]}.ttf", None, {m[3]})', code["lights/lidtext.py"])
    for n, pairs in PRIVATE.get("cuts", {}).items():
        for pattern, to in pairs:
            code[n], hits = re.subn(pattern, to, code[n])
            assert hits == 1, pattern
    for n, pairs in PRIVATE.get("swaps", {}).items():
        code[n] = swap(code[n], *pairs)
    return {n: without(text) for n, text in code.items()}


def font(name):
    """Only the letters the lid can show: a tenth of the size."""
    from fontTools import subset
    from fontTools.ttLib import TTFont
    f = TTFont(HERE / "fonts" / f"{name}.ttf", recalcTimestamp=False)
    if "fvar" in f:
        from fontTools.varLib import instancer
        f = instancer.instantiateVariableFont(f, dict(wght=700))
    s = subset.Subsetter(subset.Options(layout_features=[], name_IDs=[0, 1, 2, 13, 14], hinting=False))
    s.populate(unicodes=list(range(32, 127)) + [0xB0, 0xB7, 0x2013, 0x2019, 0x20BF, 0x2192])
    s.subset(f)
    out = io.BytesIO()
    f.save(out)
    return out.getvalue()


def pack():
    """Everything Python needs, as one zip. No time in it, so the same code makes the same page."""
    code, box = sources(), io.BytesIO()
    with zipfile.ZipFile(box, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def put(name, what):
            z.writestr(zipfile.ZipInfo(name, (2027, 1, 1, 0, 0, 0)), what, zipfile.ZIP_DEFLATED)
        for n, text in code.items():
            put(n, text)
        put("shim.py", (HERE / "shim.py").read_text(encoding="utf8"))
        put("left_out.json", json.dumps(LEFT_OUT))
        for n in ("lamps", "keychron_q6_max"):
            put(f"lights/data/{n}.json", json.dumps(json.loads((ROOT / "lights" / "data" / f"{n}.json").read_text(encoding="utf8")), separators=(",", ":")))
        put("lights/data/world.png", (ROOT / "lights" / "data" / "world.png").read_bytes())
        for k, name in FONTS.items():
            put(f"lights/fonts/{k}.ttf", font(name))
        for n in ("words", "pairs") if "lights/mindread.py" in CODE else ():
            put(f"lights/data/{n}.txt", "the\t1\n" if n == "words" else "the the\t1\n")
    everything = "\n".join(code.values())
    found = [(w, m[0], everything[max(m.start() - 40, 0):m.end() + 40]) for w in FORBIDDEN for m in re.finditer(w, everything, re.I)]
    return box.getvalue(), found


RECORD = """
import sys, json, zlib, base64
sys.path.insert(0, sys.argv[1])
import shim
if sys.argv[2] == "layout":
    print(shim.layout())
else:                                   # the opening: twelve seconds of HALF HOUR, each frame as the difference to the one before
    shim.tell(json.dumps(dict(scene="halfhour")))
    frames = [bytes(shim.frame(1 / 25, [], [], -1, -1)) for _ in range(325)][25:]
    out = bytearray(frames[0])
    for a, b in zip(frames, frames[1:]):
        out += bytes((y - x) & 255 for x, y in zip(a, b))
    print(json.dumps(dict(fps=25, data=base64.b64encode(zlib.compress(bytes(out), 9)).decode())))
"""


def ask(folder, what):
    """Run the packed engine right here and get JSON back."""
    r = subprocess.run([sys.executable, "-c", RECORD, str(folder), what], capture_output=True, text=True, encoding="utf8")
    assert r.returncode == 0, r.stderr[-900:]
    return json.loads(r.stdout)


def theme(html):
    """The Coldbricks themes. They come from a folder outside this project; theme.json keeps the last result, so the page can be built without it."""
    kept, style = HERE / "theme.json", ROOT.parent / "coldbricks_style"
    if not PRIVATE or not style.exists():
        t = json.loads(kept.read_text(encoding="utf8"))
        return html.replace("</head>", t["head"] + "</head>", 1)
    sys.path.insert(0, str(style))
    import apply
    names = "bg panel recess card border borderHi text muted dim brand bright second ok caution alarm info".split()
    apply.TOKENS = json.loads(apply.read("tokens.json"))
    page = dict(skin="aura_sim.css", own=[], vars={f"--{n}": n for n in names}, text="--text", layer="#list", windows=".window,#now,#list", titles=".title", buttons="button,select", picked="button[aria-pressed=true]",
                size16="p,button,select,#says,h2,.title,.title *", size24="h1,#name", size48="")
    read = apply.read
    apply.read = lambda *p: (HERE / "skin.css").read_text(encoding="utf8") if p[-1] == "aura_sim.css" else read(*p)
    done = apply.put(apply.put(html, "style", apply.css(page), "</head>"), "script", apply.js(page), "</head>")
    a, b = html.split("</head>", 1)
    assert done.startswith(a) and done.endswith("</head>" + b)
    kept.write_text(json.dumps(dict(head=done[len(a):len(done) - len("</head>" + b)])), encoding="utf8")
    return done


if __name__ == "__main__":
    blob, found = pack()
    print(f"engine pack {len(blob) / 1000:.0f} KB")
    for f in found:
        print("  FORBIDDEN", f)
    if found:
        sys.exit("not built")
    (SITE / "films").mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            z.extractall(tmp)
        shutil.copytree(ROOT / "films", Path(tmp) / "films", ignore=shutil.ignore_patterns("*.png", "*_level.npz"))
        lay, opening = ask(tmp, "layout"), ask(tmp, "opening")
    for name in sorted({s["film"] + end for s in lay["scenes"] if s["film"] for end in (("", "_level") if s["level"] else ("",))}) if PRIVATE else ():      # without a server a page can only read scripts
        to = SITE / "films" / f"{name}.js"
        raw = (ROOT / "films" / f"{name}.npz")
        if not to.exists() or to.stat().st_mtime < raw.stat().st_mtime:
            to.write_text(f'FILM("{name}","{base64.b64encode(raw.read_bytes()).decode()}")', encoding="ascii")
    letters = base64.b64encode(font(FONTS["highway"])).decode()
    html = (HERE / "page.html").read_text(encoding="utf8")
    html = html.replace("<style>", f'<style>\n@font-face{{font-family:"927";font-weight:700;src:url(data:font/ttf;base64,{letters})}}', 1)
    html = theme(html)
    for mark, text in (("/*WORKER*/", (HERE / "worker.js").read_text(encoding="utf8")), ("/*ROOM*/", (HERE / "room.js").read_text(encoding="utf8")),
                       ("/*PACK*/", f'window.LAYOUT={json.dumps(lay, separators=(",", ":"))};window.OPENING={json.dumps(opening)};window.ENGINE="{base64.b64encode(blob).decode()}";')):
        assert html.count(mark) == 1, mark
        html = html.replace(mark, text)
    plain = re.sub(r"[A-Za-z0-9+/=]{400,}", "", html)       # the packed parts were searched before they were packed
    found = [(w, plain[max(m.start() - 40, 0):m.end() + 40]) for w in FORBIDDEN for m in re.finditer(w, plain, re.I)]
    if found:
        sys.exit(f"not built, private words in the page: {found}")
    (SITE / "index.html").write_text(html, encoding="utf8", newline="\n")
    films = sum(f.stat().st_size for f in (SITE / "films").glob("*.js" if PRIVATE else "*.npz"))
    print(f'{len(lay["scenes"])} scenes, page {len(html) / 1000:.0f} KB, films {films / 1e6:.0f} MB, each fetched when it is wanted')
    print(SITE / "index.html")
