# What it plays on

How fast is measured on the real thing, not promised. Where nobody has tried it yet, it says so.

| | What it does | How it talks | Pictures a second | Tried on |
|---|---|---|---|---|
| **ROG Strix SCAR 18** | the whole show: 104 keys, light bar, logo, and the lid | USB: Windows' own LampArray for the keys, ASUS's protocol for the lid | 104 (keys), 60 (lid) | G835LX |
| **Keychron Q6 Max** | every key plays what the same key on the laptop does | USB, a raw channel in the firmware it comes with | 50 | Q6 Max ANSI, firmware 1.1.1 |
| **Govee lights** | lamps around you: the light bar, only bigger | Govee's LAN interface. No account, no cloud, no key | 20 | H6006, H6046, H6076, H61E5, H61E6 |
| **Aputure and amaran** | the ceiling is the sky over the picture | the WebSocket of the amaran Desktop app, on your own PC | 5 | two STORM 400x |
| **Logitech Litra Glow** | the light on your face, as warm and as bright as the show | USB, HID++ | 10 | Litra Glow |
| **Stream Deck** | the whole deck is one picture, and six dials run the show | a plugin for Elgato's app | 60, against a stand-in for the app | not on a real one yet |
| **DMX** | the show as four universes for stage lights, DMX nodes and WLED, and a lighting desk may run it: [docs/dmx.md](dmx.md) | sACN (E1.31) on your own network | 44 | another sACN program, both ways. No real light yet |
| **Yours** | everything above goes through one small class, and the running show is there for any program | [Python](#add-a-light) or [HTTP and WebSocket](api.md) | 100 | |

## Nothing stays behind

- Everything except the laptop is **off until you switch it on** in the panel. A lamp in the room only plays if you picked it.
- **Switched off means dark.** A lamp that you take out of a running show, or a whole kind that you switch off, goes black and stays black. It does not jump back to bright white in the middle of the night.
- Before the first change, the program asks a light how it is set and **writes that to disk**. When the show ends, the lamps go dark and a keyboard gets its own lighting back. Shutting Windows down or signing out ends the show first. Pick LAMPS GO BACK TO HOW THEY WERE in the panel, and the lamps get their old light back too. Where a light can answer, the program checks that it did. If the PC crashes in between, the note is still there: `python -m lights --release` puts everything back.
- Every zone has a brightness limit of its own, and the limits start low: 30 percent around you, 10 percent at the ceiling, 10 percent in your face. [The desk](dmx.md#the-desk) has a fader for each, a trim for every lamp, and one master over all of them.
- No lamp comes up more than **three times in a second**. Each one counts by itself, because a lamp next to you lights a whole wall.
- One light that is asleep, unplugged or slow never holds up the others. Each kind runs on a thread of its own.

## The laptop

The keys, the bar and the logo are a standard HID LampArray (USB 0B05:19B6), the thing behind Windows Dynamic Lighting. All 117 lamps at once fit through 50 times a second. The 48 that changed the most fit 104 times, and a lamp that has to wait moves up in line, so none is forgotten (`lights/pace.py`).

The lid (USB 0B05:193B) takes three packets a picture. Its 810 LEDs are a slanted banner of 15 rows and 68 columns, and from behind it falls 35 degrees. Words run along it. Anything with a horizon can be drawn level with the laptop instead: LEVEL HORIZON in the panel.

**No SCAR 18?** The program reads the model name first. On any other PC it leaves the laptop's own lights alone, and plays on everything else on this page. The panel shows the picture either way. On a SCAR 18, `--no-laptop` does the same.

If you have another ROG laptop with the same lid, `python -m lights --any-laptop` skips the check. Nobody has tried it.

## Keychron Q6 Max

Keychron's firmware is open source, and its own web page sets colors over a raw USB channel (usage page 0xFF60). This uses the same commands. **Nothing is flashed and nothing is saved**: only the keyboard's memory changes, and unplugging it brings its own lighting back. It needs the cable; over Bluetooth that channel does not exist.

One honest limit: the firmware takes a color from every key, but **one brightness for the whole board**. So a key is either lit or black, and the board as a whole gets brighter and darker. The program picks which keys are worth lighting. The web page shows exactly that when you press THE ROOM.

Other Keychrons with the same commands are recognized and left alone, because there is no map of their keys yet. A map is one small JSON file: `lights/data/keychron_q6_max.json`.

## Govee lights

Switch on **LAN Control** once for every light: Govee Home app, the light, settings, LAN Control. Then turn on GOVEE in the panel, and every light that answers appears on a map of the room. Drag it to where it really stands, give it a name, and switch it on.

![The map of the room in the panel: every lamp where it really stands, in the color it shows right now](room.webp)


- Only one program on a PC can hear Govee's answers (port 4002). If another one has that port, this one leaves the lights alone, because it could not put them back.
- A light that was playing one of Govee's own scenes comes back in a plain color. The interface tells the color of a light, but not which scene it plays.

## Aputure and amaran lights

Keep the **amaran Desktop** app open on this PC, with the lights connected. It has a WebSocket for other programs on the same machine and passes everything on by Bluetooth ([its description](https://tools.sidus.link/openapi/docs/protocol)). One light takes one command every 200 milliseconds, so this is for slow light: skies, sunsets, the glow of a storm. These are powerful lamps. Mind the CEILING fader.

## Litra Glow

White only, 20 to 250 lumens and 2700 to 6500 kelvin. It takes the brightness of the whole picture and is as warm or as cold as its colors. Because it points at your eyes, it starts at a tenth of its power.

## Stream Deck

Get `927-lights.streamDeckPlugin` from the [latest release](https://github.com/coldbricks/927-lights/releases/latest) and double-click it. The Stream Deck app asks before it installs. Or build it yourself: `python streamdeck/build.py --install`. It needs no packages, and it only talks to the program on your own PC.

![The whole Stream Deck + XL as one picture](streamdeck.webp)

- **Whole deck** turns a Stream Deck + XL into one picture: all 36 keys, the strip, and what would be behind the gaps. There is not a word on it. Press a key and a ring runs out from there. Hold it, and your own page is back. A dial says what it does while you turn it. The same key can open a second page instead, with the lid on two rows, nine shows and the switches. The app installs both pages when you press it for the first time, and asks first.
- **Picture**: a key as a window into the show, for your own pages. Put it on many keys and they become one picture, the lid or the keyboard.
- **Show**, **Switch** and **Dial** run everything the panel runs. A dial can be the master: turn it for the brightness of everything, the deck included, and push it for a blackout. What a key says is what the light really does: on its way is cyan, on is green, trouble is amber.

**Trouble?** Put an empty file called `log.txt` into `%APPDATA%\Elgato\StreamDeck\Plugins\com.coldbricks.lights927.sdPlugin`. The plugin then writes down how fast it is and what goes wrong.

**No Stream Deck?** `python streamdeck/pretend.py` plays Elgato's side, measures the plugin and films what a deck would show. It counts 60 pictures of the whole deck a second. What the real app and the real deck make of that is not measured yet.

## Add a light

A light is a class with three jobs: open it, write one picture, and end it, dark or the way it was.

```python
from lights.outputs import Output, forget, remember, stays_dark


class MyLamp(Output):
    period = 1 / 30                                 # how often it can take a new picture

    def open(self):
        lamp = connect_somehow()
        self.before = remember("mylamp", lamp.read())        # a dict with how it is set now, on disk before anything changes
        return lamp

    def write(self, lamp, frame):                   # frame: whatever the rig hands over, newest picture only
        lamp.set(frame)

    def release(self, lamp):                        # somebody switched it off, or the show is over
        if self.dark:
            lamp.off()
            return stays_dark("mylamp")             # how it was is kept, in case it plays again
        lamp.set(self.before)
        forget("mylamp")
```

`lights/rig.py` decides what each kind of light gets to see, and `lights/room.py` does the arithmetic: `Room.step` turns the 117 lamps of the laptop into one color per lamp around you, one for the sky and one for the light on you.
