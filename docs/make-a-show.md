# Make a show

A show is a small Python class. Its `step` runs up to 100 times a second and returns two pictures:

- **lamps**, an array of `(117, 3)`: red, green and blue of every colored lamp, 0 to 1
- **lid**, an array of `(15, 68)`: white light, 0 to 1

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

## See it

1. Save it as `lights/shows/lighthouse.py`.
2. In `lights/shows/__init__.py`, import it and add it to a group. The name of the class, in small letters, becomes its `id`.
3. Look at it live, in the panel: `python -m lights --open` runs on any Windows PC. Or without the program: `python -m lights.sheet out.png lighthouse`. Or build the page with `python web/build.py`, run `python -m http.server` and open http://localhost:8000/#lighthouse.
4. `python -m tests` checks every show: right shapes, no jumps, no more than three flashes a second.

## Where things are

`lights/geometry.py` knows where every light is:

| | |
|---|---|
| `X`, `Y` | millimeters, for the 117 lamps. X runs from left to right, Y from the hinge to your palms |
| `IS_KEY`, `IS_BAR`, `IS_LOGO` | which lamp is what |
| `U`, `V` | column 0 to 67 and row 0 to 14 of the lid, as seen from behind |
| `LU`, `LV` | the same, level with the laptop. For anything with an up and a down: say `can_level = True`, measure with `lid_grid(c.level)`, and add your show to the list in `tests/test_level.py` |

`lights/brush.py` has the paint: `gauss`, `noise`, `fbm`, `ramp`, `hue`, `rgb`, `paint`. `lights/pixels.py` has what sits on top: sparks, small pictures, lettering.

## What you get

`c` is everything a show may know:

| | |
|---|---|
| `c.t`, `c.dt` | seconds since the show began, and since the last picture. The speed slider changes both |
| `c.real` | seconds since the last picture by the clock on the wall |
| `c.hits`, `c.held` | lamp numbers of the keys that were just pressed, and of those held down. Set `keys = True` |
| `c.audio` | the music: level, bass, kicks, spectrum. Set `audio = True` |
| `c.feeds` | live data. Name what you need: `needs = ("weather",)` |
| `c.mouse` | where the mouse is, 0 to 1. Set `mouse = True` |
| `c.clock` | the time of day |

## House rules

- **Say what is true.** If a show is about something real, put the numbers and where they come from at the top of the file, and add a line to [accuracy.md](accuracy.md).
- **No words by themselves.** Lettering goes through `sign`, `word`, `lines` or `big` in `lights/pixels.py`, and those stay dark unless captions are on. If the show makes no sense without it (a price, a score, a flight), say `need=True`.
- **No strobes.** The engine holds everything to three flashes a second. A show that runs into that limit looks broken, so stay below it.
- **Fill the whole grid**, all 15 x 68 of it, corners too. FLIP LID turns the picture around, and holes would show.
- **Two lines of lettering:** the long one on top (9 letters), the short one below (7), or the slanted ends cut the corners off.
- **Real seconds for real things.** Strobes, waves and heartbeats use `c.real`, so the speed slider does not make them wrong.
