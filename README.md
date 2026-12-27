# 927 Lights

The ROG Strix SCAR 18 has 927 lights that can be driven one by one: 104 keys, 12 around the bottom edge, the logo, and 810 white LEDs on the lid. This plays them as one picture, up to 100 times a second. There are 141 shows.

**You do not need the laptop.** Every show runs in your browser, on a 3D model of it: **https://coldbricks.github.io/927-lights/**

![Nine of the shows](docs/shows.jpg)

> **Flashing lights.** Some shows are made of strobes. On the page, nothing ever flashes the whole keyboard or the whole lid more than three times in a second, and CALM ONES ONLY leaves just the slow ones. If flashing lights can give you a seizure, please skip this.

## Start with these

| Show | What happens |
|---|---|
| RED-EYE 4AM | Window seat. The strobe lights up the cloud, everybody is asleep, and then the sun |
| SOUNDCHECK | One drum at a time in an empty arena. The sound needs a quarter of a second to the back wall, and you see it come home |
| BALD MOUNTAIN, BRUNSWICK, NY | A real hill with real towers. The photocell clicks, and 738 feet of slow red come on |
| ABOVE THE STORM | A night flight over ray-traced clouds, with live lightning inside them |
| TOWER LIGHTS 2AM | Twelve towers, each on its own clock. Wait two minutes and all of them blink at once |
| QRST | A real heartbeat runs across the keys. Then the alarm goes off, and he is only brushing his teeth |
| POPCORN 1AM | Everybody is asleep. Hit the space bar at 0:01, before it beeps |
| HALF HOUR | The doors are still closed. Nothing happens, beautifully |

Play it some music (YOUR SONG on the page) and the arena shows follow the kick drum.

## What is real about them

Most shows are built on something true, and the top of each `scenes_*.py` file says what and where it comes from. The A320's strobes fire at the times in their maker's datasheet. The lid of FM RADIO is the spectrum of a real FM station, one kilohertz a column. A stubbed toe hurts in three waves, at 55, 15 and 1.2 meters a second.

## On a SCAR 18

Windows 11 and Python 3.12. **Tested on exactly one laptop, a G835LX.** It reads the model name first and leaves every other laptop alone.

```
git clone https://github.com/coldbricks/927-lights
cd 927-lights
powershell -ExecutionPolicy Bypass -File setup.ps1
```

- **Ctrl+Alt+A** turns it on and off, **Ctrl+Alt+N** plays the next show. Everything else is in the panel at http://127.0.0.1:8835/, which only your own machine can open.
- Off means closed. Nothing keeps running, nothing starts with Windows, and the lights go back to Armoury Crate.
- After a crash: `.venv\Scripts\python engine.py --release`
- Got another ROG laptop with the same lid? `engine.py --any-laptop` skips the model check. Nobody has tried it, so that is at your own risk.
- On the laptop, two shows that follow the sound (BOOM and KITT) are exempt from the limit of three flashes a second.

## How it works

- **Keys, bar and logo** are a standard HID LampArray, the thing behind Windows Dynamic Lighting (USB 0B05:19B6). Sending all 117 every time gives about 50 updates a second. Sending the 48 that changed the most gives about 100.
- **The lid** (USB 0B05:193B) takes three packets a picture, 60 times a second. It is a slanted banner of 15 rows and 68 columns, and from behind it falls 35 degrees. Words run along it; anything with a horizon is drawn level with the laptop instead (`geometry.py`).
- **A show** is a small class. Its `step` returns 117 colors and one 15 x 68 picture.
- **The films** in `films/` were ray-traced or simulated once on an RTX 5090. Every light in every frame is the average of up to hundreds of rays. Playing one costs next to nothing. The scripts are in `bake/`.
- **The page** runs the very same Python in your browser, with Pyodide, and draws the laptop with three.js. `python web/build.py` builds `index.html` (it needs `pip install fonttools`). To try it at home: `python -m http.server`, then open http://localhost:8000/.

## Make your own

```python
from geometry import IS_KEY, U, V, X
from scenes import TAU, Scene, gauss, paint, rgb
import numpy as np


class Lighthouse(Scene):
    """A beam that goes around."""
    name, tag, accent = "LIGHTHOUSE", "a beam that goes around", rgb("#FFF0C0")

    def step(self, c):
        beam = 200 + 240 * np.sin(c.t * TAU / 8)                      # millimeters from the left edge
        keys = paint(gauss(X - beam, 30) * IS_KEY, self.accent)
        lid = gauss((U - 33.5) - (beam - 200) / 6, 5)
        return keys, lid
```

Put it in a `scenes_*.py` file, add it to a group in `scenes.py`, and look at it without any hardware: `python sheet.py out.png lighthouse`. Tests: `python run_tests.py`.

## Privacy

- Shows that react to typing use your keys as places on the board, in memory only. Nothing is saved or sent.
- Shows that react to music listen to what your speakers play, never to the microphone, and only while they are on.
- Live shows ask public services, only while they are on: adsb.lol and aviationweather.gov about the airport you picked, usgs.gov, wheretheiss.at, noaa.gov, mempool.space and Coinbase.
- The page gets Python and three.js from cdn.jsdelivr.net. It has no analytics and no cookies.

## Thanks

- [G-Helper](https://github.com/seerge/g-helper) and [asusctl](https://gitlab.com/asus-linux/asusctl), whose code shows how these lids talk.
- City lights: NASA Earth Observatory, Black Marble 2016. Coastlines: Natural Earth. Both are public domain.
- Fonts: see `web/fonts/README.md`.

ROG, SCAR and AniMe Vision are trademarks of ASUS, which has nothing to do with this. Airlines, airplanes and shows that appear here are tributes and belong to their owners. Code and films: MIT license.
