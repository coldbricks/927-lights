"""Builds the Stream Deck plugin: two ready-made pages for a Stream Deck + XL, the icons, and one file to double-click.

python streamdeck/build.py              makes 927-lights.streamDeckPlugin
python streamdeck/build.py --install    and hands it to the Stream Deck app, which asks before it installs
"""
import os
import sys
import zipfile
from PIL import Image, ImageDraw
from pages import HERE, PLUGIN, profile

OUT = HERE / "927-lights.streamDeckPlugin"


def icons():
    """A dark key with the lid's lights on it, colored like a sunset, and white line art for the list of actions."""
    for name, size in (("plugin", 256), ("plugin@2x", 512), ("key", 72), ("key@2x", 144)):
        im = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0)); d = ImageDraw.Draw(im); w = size * 2
        d.rounded_rectangle([0, 0, w - 1, w - 1], w * .18 if "plugin" in name else 0, fill=(7, 12, 18, 255))
        if "plugin" in name:
            for r in range(7):
                for c in range(7):
                    if -3 < c - r < 4:
                        x, y, k = w * (.17 + .11 * c), w * (.17 + .11 * r), (r + c) / 12
                        d.ellipse([x - w * .038, y - w * .038, x + w * .038, y + w * .038], fill=(int(86 + 160 * k), int(204 - 22 * k), int(230 - 178 * k), 255))
        im.resize((size, size), Image.LANCZOS).save(PLUGIN / "imgs" / f"{name}.png", optimize=True)
    art = dict(category='<path d="M4 20 20 4m-9 20L24 11" stroke-width="4"/>', show='<path d="M10 7v14l12-7z" fill="#fff"/>', switch='<path d="M14 4v10"/><path d="M8.5 8a8.5 8.5 0 1 0 11 0"/>',
               picture='<rect x="4" y="4" width="8" height="8" rx="1"/><rect x="16" y="4" width="8" height="8" rx="1"/><rect x="4" y="16" width="8" height="8" rx="1"/><rect x="16" y="16" width="8" height="8" rx="1"/>',
               preset='<path d="M7 4v20M14 4v20M21 4v20" stroke-opacity=".5"/><path d="M4 17h6M11 9h6M18 20h6" stroke-width="4"/>',
               dial='<circle cx="14" cy="14" r="9"/><path d="M14 14V7"/>', deck='<rect x="3" y="6" width="22" height="16" rx="2"/><path d="M3 12h22M10.5 6v16M17.5 6v16"/>')
    for name, inside in art.items():
        (PLUGIN / "imgs" / f"{name}.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 28 28" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round">{inside}</svg>\n', encoding="utf8", newline="\n")


def pack():
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(PLUGIN.rglob("*")):
            if p.is_file() and p.name != "log.txt":
                z.writestr(zipfile.ZipInfo(p.relative_to(HERE).as_posix(), (2027, 1, 1, 0, 0, 0)), p.read_bytes(), zipfile.ZIP_DEFLATED)
    return OUT


if __name__ == "__main__":
    profile(), icons()
    print(f"{pack()}: {OUT.stat().st_size / 1024:.0f} KB")
    if "--install" in sys.argv:
        os.startfile(OUT)
