# 927 Lights

[![tests](https://github.com/coldbricks/927-lights/actions/workflows/tests.yml/badge.svg)](https://github.com/coldbricks/927-lights/actions/workflows/tests.yml)

**One laptop has 927 lights, and this plays them as one picture.** 104 keys, 12 lamps around the bottom edge, the logo, and 810 white LEDs on the lid of a ROG Strix SCAR 18. There are 141 shows, and the other lights around your desk can join in.

[![Eight of the shows, with a second keyboard and the lights of a room](docs/hero.webp)](https://coldbricks.github.io/927-lights/)

### [Watch it in your browser](https://coldbricks.github.io/927-lights/)

You do not need the laptop. The page runs the real program on a 3D model, and the model gets the same bytes the laptop gets, at the same pace. Press **THE ROOM**, and a second keyboard, eight lamps and the ceiling play along.

> **Flashing lights.** Some shows are made of strobes. Nothing on the page flashes the whole keyboard or the whole lid more than three times in a second, and CALM ONES ONLY leaves just the slow ones. If flashing lights can give you a seizure, please skip this.

## It plays on your other lights, too

| | What it does | How it talks |
|---|---|---|
| **Keychron Q6 Max** | every key plays what the same key on the laptop does | USB, with the firmware it comes with. Nothing flashed, nothing saved |
| **Govee lights** | lamps around you: the light bar of the laptop, only bigger | your own network. No cloud, no account, no key |
| **Aputure and amaran** | the ceiling becomes the sky over the picture | the amaran Desktop app on your PC |
| **Logitech Litra Glow** | the light on your face, as warm and as bright as the show | USB |
| **Stream Deck** (new, not tried on a real one yet) | every key and the strip become one living picture, and a second page runs everything | a plugin for Elgato's app |
| **Anything with DMX** (new, tried against another program, not on a real light yet) | the show as four DMX universes, 44 times a second, for stage lights, nodes and WLED. And a lighting desk can run the show | [sACN (E1.31)](docs/dmx.md) on your own network |
| **Anything else** | the running show, 100 pictures a second, for your own program | [HTTP and WebSocket](docs/api.md), or [a small Python class](docs/hardware.md#add-a-light) |

All of it is off until you switch it on. Switch a lamp off again, or end the show, and **it goes dark**. Or it goes back to exactly how it was before, if you like that better: one switch in the panel. If the PC crashes in between, one command puts everything back. Speeds, limits and what it was tried on: [docs/hardware.md](docs/hardware.md).

![The whole Stream Deck + XL as one picture: AURORA, KOI POND, INFERNO, CHRISTMAS EVE](docs/streamdeck.webp)

*What the plugin draws on a Stream Deck + XL, 60 times a second. No icons, no words: press a key and a ring runs through the picture, hold it and your own page is back.*

## With presets and a desk

![The top of the panel: presets, bedtime, and a desk with a master, a blackout and a fader for every zone](docs/desk.webp)

**One press for everything.** NORMAL, SHOWTIME, WORK, MOVIE and NIGHT fade in, and UNDO takes it back. Save your own: only the faders, or the show and the lamps that play as well. Pick one of them, and that is how the lights start.

**BEDTIME** lets it all sink to black over 5 to 60 minutes. Then the show ends and stays dark, the keyboards too.

**The desk.** One master over everything and a blackout. For the keys, the lid, the lights around you, the ceiling and the light on your face: how bright, how dark, and how much contrast in between. A trim for every lamp, because it depends on the room. The two light keys on the laptop, Fn+F2 and Fn+F3, work while a show plays, and one switch lets them dim the whole room. And if you own a real lighting desk, [it can take over](docs/dmx.md).

## Start with these

<table>
<tr>
<td width="50%" valign="top"><a href="https://coldbricks.github.io/927-lights/#baldmountain"><img src="docs/baldmountain.webp" width="100%" alt="BALD MOUNTAIN"></a><br><b>BALD MOUNTAIN.</b> A real hill with real towers. The photocell clicks, and 738 feet of slow red come on</td>
<td width="50%" valign="top"><a href="https://coldbricks.github.io/927-lights/#qrst"><img src="docs/qrst.webp" width="100%" alt="QRST"></a><br><b>QRST.</b> A real heartbeat runs across the keys. Then the alarm goes off, and he is only brushing his teeth</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://coldbricks.github.io/927-lights/#cruise"><img src="docs/cruise.webp" width="100%" alt="CRUISE NIGHT"></a><br><b>CRUISE NIGHT.</b> Eight cars of the 1950s, drawn from their real dimensions. Guess the car</td>
<td width="50%" valign="top"><a href="https://coldbricks.github.io/927-lights/#popcorn"><img src="docs/popcorn.webp" width="100%" alt="POPCORN 1AM"></a><br><b>POPCORN 1AM.</b> Everybody is asleep. Hit the space bar at 0:01, before it beeps</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://coldbricks.github.io/927-lights/#halfhour"><img src="docs/halfhour.webp" width="100%" alt="HALF HOUR"></a><br><b>HALF HOUR.</b> The doors are still closed. Nothing happens, beautifully</td>
<td width="50%" valign="top"><a href="https://coldbricks.github.io/927-lights/#tide"><img src="docs/tide.webp" width="100%" alt="GLOW TIDE"></a><br><b>GLOW TIDE.</b> A bay full of glowing plankton. Only moving water shines</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://coldbricks.github.io/927-lights/#ghostlight"><img src="docs/ghostlight.webp" width="100%" alt="GHOST LIGHT"></a><br><b>GHOST LIGHT.</b> Everybody went home. One bulb stays on, in case somebody is still here</td>
<td width="50%" valign="top"><a href="https://coldbricks.github.io/927-lights/#cherenkov"><img src="docs/cherenkov.webp" width="100%" alt="CHERENKOV"></a><br><b>CHERENKOV.</b> The blue at the bottom of a reactor pool</td>
</tr>
</table>

**[All 141 shows, with pictures](docs/shows.md)**

No show writes a word on the lid by itself, except where the numbers are the point: a flight, a price, a score. Your own words always show. Captions are one switch away.

## How true is it?

A show about something real has to be right. The approach lights run toward the runway twice a second and stop 1,000 feet before it. The A320 flashes at the times in its strobe maker's chart. The moon is in tonight's phase, to within ten minutes. A stubbed toe arrives in three waves: touch at 55 meters a second, sharp pain at 15, dull pain at 1.2.

**[Every claim, where it comes from, and how sure it is](docs/accuracy.md)**, with a list of what we got wrong. A wrong number is a bug, so please report it like one.

## Run it

Windows 11 and Python 3.12.

- **On a ROG Strix SCAR 18** it plays the laptop and everything around it. Tried on one, a G835LX.
- **On any other PC** it plays on the lights around it: Keychron, Govee, Aputure, Litra, Stream Deck. It reads the model name first, and never touches the lights of a laptop it does not know. (Tried with the laptop part switched off, not on another PC yet.)

```
git clone https://github.com/coldbricks/927-lights
cd 927-lights
powershell -ExecutionPolicy Bypass -File setup.ps1
```

- **Ctrl+Alt+A** turns it on and off, **Ctrl+Alt+N** plays the next show. Everything else is in the panel at http://127.0.0.1:8835/, which only your own machine can open.
- Off means closed. Nothing keeps running, nothing starts with Windows, and the lights go back to Armoury Crate. If you would rather have the keyboards dark then, that is a switch in the panel.
- After a crash, this puts every light back: `.venv\Scripts\python -m lights --release`
- **Two shows may flash faster than three times a second on the laptop itself:** BOOM and KITT follow your music. On the page they may not.

## How it works

```mermaid
flowchart LR
    show["a show<br>117 colors + a 15 x 68 picture"] --> engine["the engine<br>100 pictures a second"]
    engine --> guard["the guard<br>at most 3 flashes a second"]
    guard --> desk["the desk<br>master, zones, trims"]
    desk --> laptop["the laptop<br>keys 104/s, lid 60/s"]
    desk --> room["the room<br>which light sees what"]
    room --> more["Keychron, Govee,<br>Aputure, Litra, DMX"]
    dmx["a lighting desk<br>DMX, 44/s"] -.-> desk
    guard --> page["panel, Stream Deck,<br>your own program"]
```

- **A show** is a small class in `lights/shows/`. It gets the time, the music, the keys you press and live data, and returns 117 colors and one white picture.
- **The films** in `films/` were ray-traced or simulated once on an RTX 5090 (`bake/`). Every light in every frame is the average of up to hundreds of rays. Playing one costs next to nothing.
- **The web page** is the same Python, running in your browser with Pyodide, and three.js draws the laptop. `python web/build.py` builds it.

## Make your own

```python
import numpy as np
from lights.brush import TAU, gauss, paint, rgb
from lights.geometry import IS_KEY, U, X
from lights.shows.base import Scene


class Lighthouse(Scene):
    """A beam that goes around."""
    name, tag, accent = "LIGHTHOUSE", "a beam that goes around", rgb("#FFF0C0")

    def step(self, c):
        beam = 200 + 240 * np.sin(c.t * TAU / 8)                      # millimeters from the left edge
        keys = paint(gauss(X - beam, 30) * IS_KEY, self.accent)
        lid = gauss((U - 33.5) - (beam - 200) / 6, 5)
        return keys, lid
```

[docs/make-a-show.md](docs/make-a-show.md) takes it from there, and you can see the result without any hardware. Tests: `python -m tests`.

## Privacy

- Shows that react to typing use your keys as places on the board, in memory only. Nothing is saved or sent.
- Shows that react to music listen to what your speakers play, never to the microphone, and only while they are on.
- Live shows ask public services, only while they are on: adsb.lol and aviationweather.gov about the airport you picked, usgs.gov, wheretheiss.at, noaa.gov, mempool.space and Coinbase.
- The page gets Python and three.js from cdn.jsdelivr.net. It has no analytics and no cookies.

## Thanks

- [G-Helper](https://github.com/seerge/g-helper) and [asusctl](https://gitlab.com/asus-linux/asusctl), whose code shows how these lids talk. Keychron, for open firmware.
- City lights: NASA Earth Observatory, Black Marble 2016. Coastlines: Natural Earth. Both are public domain.
- Fonts: see `web/fonts/README.md`.

ROG, SCAR and AniMe Vision are trademarks of ASUS. Keychron, Govee, Aputure, amaran, Logitech, Litra, Elgato and Stream Deck belong to their owners. None of them has anything to do with this. Airlines, airplanes and shows that appear here are tributes. Code and films: MIT license.
