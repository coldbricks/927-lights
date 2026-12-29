"""A Stream Deck without a Stream Deck: plays Elgato's app for the plugin, measures how fast it is, and can film what a + XL would show.

python streamdeck/pretend.py                               measures the page that is all picture, for five seconds
python streamdeck/pretend.py controls                      the other page
python streamdeck/pretend.py deck.webp aurora koi beams    films these shows, one after the other

The program has to run (python -m lights, on any PC). Needs Node.js; the real app brings its own.
"""
import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from aiohttp import ClientSession, WSMsgType, web
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).parent))
from pages import DIALS, NAME, PAGES, PLUGIN  # noqa: E402

SIZE, GAP, FPS, PORT = 120, 34, 15, os.environ.get("LIGHTS_PORT", "8835")


def font(size):
    return ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", size)


class Deck:
    """Elgato's side of the conversation, with one of the two pages on the deck. A dial that is None belongs to somebody else."""

    def __init__(self, page="picture", port=PORT, dials=DIALS):
        keys, special = PAGES[page]
        self.places = {f"{c},{r}": (c, r, *what) for (c, r), what in keys.items()} | {f"dial {c}": (c, 0, "dial", dict(what=w) | special) for c, w in enumerate(dials) if w}
        self.port, self.picture, self.title, self.strip, self.heard = str(port), {}, {}, {}, []
        self.count = dict(deck=0, keys=0, bytes=0)

    async def __aenter__(self):
        self.here, server = asyncio.get_running_loop().create_future(), web.Application()
        server.router.add_get("/", self.app)
        self.runner = web.AppRunner(server)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        info = dict(devices=[dict(id="deck", name="Stream Deck + XL", type=13, size=dict(columns=9, rows=4))])
        self.plugin = subprocess.Popen(["node", "plugin.js", "-port", str(site._server.sockets[0].getsockname()[1]), "-pluginUUID", "plugin", "-registerEvent", "registerPlugin", "-info", json.dumps(info)],
                                       cwd=PLUGIN, env=os.environ | dict(LIGHTS_PORT=self.port), creationflags=subprocess.CREATE_NO_WINDOW)
        self.ws = await asyncio.wait_for(self.here, 10)
        for at, (c, r, action, settings) in self.places.items():
            await self.send("willAppear", at, settings=settings, coordinates=dict(column=c, row=r), controller="Encoder" if action == "dial" else "Keypad")
        return self

    async def __aexit__(self, *_):
        self.plugin.kill()
        await self.runner.cleanup()

    async def send(self, event, at, **payload):
        """Something happens on the deck: keyDown, keyUp, dialRotate (ticks=1), dialDown, touchTap."""
        await self.ws.send_json(dict(event=event, action=f"{NAME}.{self.places[at][2]}", context=at, device="deck", payload=payload))

    async def app(self, request):
        ws = web.WebSocketResponse(max_msg_size=0)
        await ws.prepare(request)
        self.here.set_result(ws)
        async for m in ws:
            if m.type != WSMsgType.TEXT:
                continue
            q = json.loads(m.data)
            event, at, what = q["event"], q.get("context"), q.get("payload", {})
            self.count["bytes"] += len(m.data)
            if event == "setImage":
                self.picture[at] = what["image"]
                self.count["keys"] += 1
            elif event == "setFeedback":
                if isinstance(what.get("value"), dict):                 # words with a size of their own
                    what |= dict(value=what["value"]["value"], size=what["value"]["font"]["size"])
                self.strip[at] = self.strip.get(at, {}) | what
            elif event == "setTitle":
                self.title[at] = what["title"]
            elif event == "getGlobalSettings":                          # the plugin asks once after every picture, to hear when the app is done with it
                self.count["deck"] += 1
                await ws.send_json(dict(event="didReceiveGlobalSettings", payload=dict(settings={})))
            else:
                self.heard.append(q)
        return ws

    def now(self):
        return dict(self.picture), dict(self.title), {k: dict(v) for k, v in self.strip.items()}

    def draw(self, picture, title, strip):
        """The whole deck, the way the app would put it together."""
        im = Image.new("RGB", (9 * SIZE + 10 * GAP, 4 * SIZE + 6 * GAP + 100), (18, 18, 20))
        d, load = ImageDraw.Draw(im), lambda url: Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB")
        round_ = Image.new("L", (SIZE, SIZE))
        ImageDraw.Draw(round_).rounded_rectangle([0, 0, SIZE - 1, SIZE - 1], 9, fill=255)
        for at, (c, r, action, _) in self.places.items():
            if action != "dial":
                x, y = GAP + c * (SIZE + GAP), GAP + r * (SIZE + GAP)
                if at in picture:
                    im.paste(load(picture[at]).resize((SIZE, SIZE), Image.BICUBIC), (x, y), round_)
                d.multiline_text((x + SIZE / 2, y + SIZE / 2 - 4), title.get(at) or "", font=font(17), fill="white", anchor="mm", align="center", stroke_width=2, stroke_fill="black", spacing=2)
                continue
            f, x, y = strip.get(at, {}), (im.width - 1200) // 2 + 200 * c, GAP + 4 * (SIZE + GAP)
            bar = f.get("bar", 0)
            small = bar if isinstance(bar, dict) else dict(value=bar)
            if "picture" in f:
                im.paste(load(f["picture"]), (x, y))
            d.text((x + 10, y + 8), f.get("name", ""), font=font(14), fill="#e6edee")
            d.text((x + 10, y + 50), str(f.get("value", "")), font=font(f.get("size", 24) - 1), fill="white", anchor="lm")
            if small.get("enabled", True):
                d.rectangle([x + 10, y + 78, x + 190, y + 88], fill="#25323b")
                d.rectangle([x + 10, y + 78, x + 10 + 1.8 * small.get("value", 0), y + 88], fill="#F6B634")
        return im


async def main(args):
    film, shows = next((a for a in args if a.endswith(".webp")), ""), [a for a in args if not a.endswith(".webp") and a not in PAGES]
    async with Deck("controls" if "controls" in args else "picture") as deck:
        await asyncio.sleep(3)
        if not deck.count["deck"]:
            sys.exit("no picture came. Does the program run? (python -m lights)")
        before, start = dict(deck.count), time.perf_counter()
        await asyncio.sleep(5)
        took = time.perf_counter() - start
        rate = {k: (deck.count[k] - before[k]) / took for k in before}
        print(f"{rate['deck']:.1f} pictures of the whole deck a second, {rate['keys']:.0f} keys, {rate['bytes'] / 1e6:.1f} MB")
        shots = []
        for show in shows or [None] if film else ():
            if show:
                async with ClientSession() as s:
                    await s.post(f"http://127.0.0.1:{PORT}/set", json=dict(scene=show))
                await asyncio.sleep(2.5)
            for _ in range(3 * FPS):
                shots.append(deck.now())
                await asyncio.sleep(1 / FPS)
    if film:
        frames = [deck.draw(*s).resize((900, 497), Image.LANCZOS) for s in shots]
        frames[0].save(film, save_all=True, append_images=frames[1:], duration=round(1000 / FPS), loop=0, quality=82, method=4, kmax=1)
        print(f"{film}: {os.path.getsize(film) / 1e6:.1f} MB")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
