"""Writes docs/shows.md: every show with its picture, straight from the code. The pictures come from web/shots.py.

python web/gallery.py
"""
import json
import re
import sys
from html import escape
from pathlib import Path

HERE, ROOT = Path(__file__).parent, Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from lights.shows import GROUPS  # noqa: E402

PRIVATE = HERE / "private.json"
LEFT_OUT = json.loads(PRIVATE.read_text(encoding="utf8"))["left_out"] if PRIVATE.exists() else []
PAGE, ACROSS = "https://coldbricks.github.io/927-lights/", 3


def heading(h):
    h = h.split(": ", 1)[-1] if h.startswith("JUST ADDED") else h
    return re.sub(r"\b(finally|airfoil|dad|rtx)\b", lambda m: m[0].upper() if m[0] == "rtx" else m[0].capitalize(), h.capitalize()) if h.isupper() else h


def text():
    groups = [(heading(h), [(k, s) for k, s in group.items() if k not in LEFT_OUT]) for h, group in GROUPS.items()]
    groups = [(h, shows) for h, shows in groups if shows]
    from lights.desk import shows as numbered
    number = {k: n for n, k in enumerate((k for k in numbered() if k not in LEFT_OUT), 1)}
    out = ["# All the shows", "", f"{sum(len(s) for _, s in groups)} of them. Every picture is one second out of the [page]({PAGE}); click it, and the show plays.", "", "On the left your seat, on the right what everybody else sees. The small number is what a lighting desk sends to play it: [DMX](dmx.md).", ""]
    for h, shows in groups:
        out += [f"## {h}", "", "<table>"]
        for k in range(0, len(shows), ACROSS):
            out.append("<tr>")
            for name, s in shows[k:k + ACROSS]:
                out.append(f'<td width="33%" valign="top"><a href="{PAGE}#{name}"><img src="shows/{name}.webp" width="100%" alt="{escape(s.name, True)}"></a><br><b>{escape(s.name)}</b><br>{escape(s.tag)}<br><sub>{number[name]}</sub></td>')
            out.append("</tr>")
        out += ["</table>", ""]
    return "\n".join(out)


if __name__ == "__main__":
    to = ROOT / ("web/public/docs" if PRIVATE.exists() else "docs") / "shows.md"
    to.write_text(text(), encoding="utf8", newline="\n")
    print(to)
