# What changed

## 2.0.1, December 2026

When the show ends, the lamps around you go dark, also when you shut Windows down or sign out in the middle of it. If you want them back the way they were before the show, that is one switch in the panel. A keyboard always gets its own lighting back.

## 2.0, December 2026

**More lights.** The show can now leave the laptop: Keychron Q6 Max, Govee lights over your own network, Aputure and amaran lights through amaran Desktop, Logitech Litra Glow, and a plugin that turns a whole Stream Deck + XL into one picture (new, not tried on a real one yet). Each one is off until you switch it on, and goes back to how it was when the show ends. The panel has a map of your room for them.

**A lighting desk.** One master over everything, a blackout, and for every zone how bright it gets, how dark it gets, and the contrast in between. A trim for every lamp. A lamp you switch off goes dark instead of back to what it was. The web page has the master and the contrast, too.

**DMX, both ways.** The show goes out as four universes of sACN (E1.31) for stage lights, DMX nodes and WLED. And a real lighting desk can run the show, or paint every lamp itself. Tried against another sACN program, not on a real light yet. [docs/dmx.md](docs/dmx.md)

**It runs on any Windows PC.** Without a SCAR 18 it plays on the lights around it, and leaves the laptop's own lights alone.

**The numbers were checked again at their sources**, and ten were wrong. [docs/accuracy.md](docs/accuracy.md) has every claim with its source, how sure it is, and what we got wrong.

**No show writes a word by itself any more**, except where the numbers are the point. THE SHOWS MAY WRITE in the panel and CAPTIONS on the web page bring the words back.

**The web page is honest about speed.** It used to show every lamp at once. Now it gets the bytes the laptop gets, at the pace its USB allows. New: THE ROOM.

**For your own programs:** 100 pictures a second over a WebSocket, and touching the picture. [docs/api.md](docs/api.md)

**The code moved** into one package. `python engine.py` is now `python -m lights`, and `python run_tests.py` is `python -m tests`. Run `setup.ps1` once after updating.

## 1.0, December 2026

141 shows for the keyboard, light bar and lid of a ROG Strix SCAR 18, and a page that plays them all.
