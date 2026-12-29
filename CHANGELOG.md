# What changed

## 2.1.1, December 2026

**The Stream Deck, on a real one now.** On a Stream Deck + XL the first version of the plugin managed about 31 pictures a second. Elgato's app draws about a thousand keys a second, whatever is on them, and the whole deck wants 2,500. Now the plugin sends the keys where something moves and leaves out what no eye can see: 57 to 59 pictures a second, and less work for the app. [docs/hardware.md](docs/hardware.md#stream-deck)

**It dims more gently.** With the master turned far down a lamp still shines, but the deck was just black. Now it only goes that dark with a blackout and at the end of bedtime.

**On a page of your own.** The picture on the strip stays in place when a dial belongs to another plugin, every show key glows in the color of its show, and long names fit.

## 2.1, December 2026

**Presets.** One press moves every fader, faded in: NORMAL, SHOWTIME, WORK, MOVIE, NIGHT, or one you saved yourself, with the show and the lamps that play if you like. UNDO takes it back, and one of them can be how the lights start. ALL SETTINGS BACK TO NORMAL is there, too, and leaves everything alone that is yours.

**Bedtime.** Everything sinks to black over 5 to 60 minutes. Then the show ends and stays dark.

**The keyboard's own dimmer.** Fn+F2 and Fn+F3 always worked on top of a show, but the panel did not know. Now it shows the step, changes it, and lets the whole room go along with those two keys. When the show ends, the keyboards can go dark as well.

**The Stream Deck plugin** has a key for presets and bedtime, and both are on the page with the controls.

**The Keychron, right this time.** A camera over the keys found two mistakes. Four rows of its map were in the wrong place, so 76 of its 108 keys showed what a neighbor should have shown. And it was thought to have one brightness for the whole board, so it never got darker with the rest. Now every key has its own color and its own brightness, 60 times a second, and it goes dark without a flicker. [docs/hardware.md](docs/hardware.md#keychron-q6-max)

**Govee lights that were off stay off.** With LAMPS GO BACK TO HOW THEY WERE, a light that was off before the show could stay on after it: a color or a brightness switches these lights on again, and the last of several commands can get lost. Now it is only switched off, and after every change of brightness the light is asked whether it arrived.

**The same camera on the laptop:** what each step of the dimmer leaves, and where all 104 keys sit. [docs/hardware.md](docs/hardware.md#the-laptop)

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
