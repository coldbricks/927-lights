"""Takes the pictures in docs/ from the page itself, in a Chrome or Edge that stays out of sight. Two minutes for everything.

python web/shots.py [stills | small | hero | card]        everything, or only one kind

shots.js holds what is taken and when.
"""
import http.server
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

HERE, ROOT = Path(__file__).parent, Path(__file__).parents[1]
DOCS = ROOT / "docs"
raw, done = Path(tempfile.mkdtemp(prefix="927_shots_")), threading.Event()
BROWSERS = r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a):
        super().__init__(*a, directory=str(ROOT))

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.split("?")[0] != "/shots.html":
            return super().do_GET()
        page = (ROOT / "index.html").read_text(encoding="utf8").replace("</body>", f'<script type="module">{(HERE / "shots.js").read_text(encoding="utf8")}</script></body>').encode()
        self.send_response(200), self.send_header("Content-Type", "text/html; charset=utf-8"), self.send_header("Content-Length", str(len(page))), self.end_headers()
        self.wfile.write(page)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        name = self.path.strip("/")
        self.send_response(200), self.send_header("Content-Length", "0"), self.end_headers()
        if name == "done":
            done.set()
        elif name == "say":
            print(body.decode(), flush=True)
        elif m := re.fullmatch(r"(shows|card)/([\w-]+)\.rgba\?(\d+)x(\d+)", name):          # one picture
            (raw / m[1]).mkdir(exist_ok=True)
            Image.frombytes("RGBA", (int(m[3]), int(m[4])), body).convert("RGB").save(raw / m[1] / f"{m[2]}.{'webp' if m[1] == 'shows' else 'jpg'}", quality=88 if m[1] == "shows" else 92, method=6 if m[1] == "shows" else 0)
        elif re.fullmatch(r"[\w-]+\.(rgba|json)", name):               # the next picture of one that moves, or the list of them
            with open(raw / name, "ab") as f:
                f.write(body)


def moving(name, fps, width, quality, size):
    """A pile of pictures becomes one that moves. Every picture is stored whole: reusing parts of the one before leaves blocks where it is dark."""
    w, h = size
    with open(raw / f"{name}.rgba", "rb") as f:
        pictures = [Image.frombytes("RGBA", (w, h), p).convert("RGB").resize((width, round(h * width / w)), Image.LANCZOS) for p in iter(lambda: f.read(4 * w * h), b"")]
    pictures[0].save(DOCS / f"{name}.webp", save_all=True, append_images=pictures[1:], duration=round(1000 / fps), loop=0, quality=quality, method=4, kmax=1)
    print(f"{name}.webp: {len(pictures)} pictures, {(DOCS / f'{name}.webp').stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)          # any free port, so several kinds can run at once
    threading.Thread(target=server.serve_forever, daemon=True).start()
    browser = subprocess.Popen([next(b for b in BROWSERS if Path(b).exists()), "--headless=new", f"--user-data-dir={raw / 'profile'}", "--no-first-run", "--mute-audio", "--use-angle=d3d11", "--ignore-gpu-blocklist", "--window-size=1600,900",
                                f"http://127.0.0.1:{server.server_port}/shots.html" + (f"?only={sys.argv[1]}" if len(sys.argv) > 1 else "")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not done.wait(900):
            sys.exit("nothing came back in time")
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(browser.pid)], capture_output=True)
    (DOCS / "shows").mkdir(parents=True, exist_ok=True)
    for f in [*raw.glob("shows/*.webp"), *raw.glob("card/*.jpg")]:
        shutil.copyfile(f, DOCS / "shows" / f.name if f.suffix == ".webp" else DOCS / f.name)
    with ThreadPoolExecutor() as side_by_side:
        list(side_by_side.map(lambda film: moving(film[0], **film[1]), json.loads((raw / "films.json").read_text()).items()))
    shutil.rmtree(raw, ignore_errors=True)
    print("DONE", flush=True)
