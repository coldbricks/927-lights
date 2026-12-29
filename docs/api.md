# Talk to the running show

The program listens on `http://127.0.0.1:8835`, on your own machine only. The panel, the Stream Deck plugin and everything here use the same eight addresses.

A web page from somewhere else cannot use it: requests that carry a foreign `Host` or `Origin` get a 403.

| Address | What it does |
|---|---|
| `GET /layout` | everything that does not change: where every key, lamp and lid LED sits, all shows with name, tag line and colors, the limits and defaults of every slider |
| `GET /ws` | WebSocket: 50 pictures a second, and the status four times a second. `/ws?every=1`: 100 pictures |
| `POST /set` | change settings. Send only what changes, get the status back |
| `POST /preset` | `{"play": "night"}` fades to a preset, and `{"play": "undo"}` takes the last one back. `{"play": "factory"}` puts every setting back to normal that is not yours. With `"fade": 10` it takes that many seconds. `{"save": "Friday", "parts": ["levels", "show", "lights"]}` keeps how it is now, and the same name again replaces that one. `{"update": id}`, `{"rename": id, "name": "Attic"}` and `{"forget": id}` are for your own ones |
| `POST /bedtime` | `{"minutes": 20}`: everything sinks to black that slowly, then the show ends and stays dark. `{"minutes": 0}`: not yet, and the light comes back |
| `POST /own` | `{"step": 1}`: the keyboard's own dimmer, 0 (dark) to 3 (full), the one on Fn+F2 and Fn+F3 |
| `POST /tap` | touch the picture: `{"x": 0.5, "y": 0.5}`, from the upper left key to the lower right one. A ring runs out from there |
| `POST /stop` | lights off. The program puts everything back and closes |

## A picture

Binary messages on the WebSocket are pictures, one byte per value, 0 to 255:

| Bytes | What |
|---|---|
| 0 to 350 | red, green and blue of the 117 lamps, in the order of `/layout` (`keys`, `bar` and `logo` carry their number in `i`) |
| 351 to 1160 | the 810 LEDs of the lid. `lid` in `/layout` has column and row of each |
| from 1161 | red, green and blue of every Govee and every ceiling lamp, in the order of `room` in the status. A lamp that does not play is black |
| the last 13 | the meters: average and peak of each zone, in the order of `zones` in `/layout`, then the master. This is what the lights really got, as the square root of the light |

The colors are as drawn, for a screen, before anybody turned them down. The lamps themselves get them after a curve (`value ** 1.8` for keys, `value ** 1.6` for the lid), the range of their zone and the master.

## The status

Text messages are JSON, and `/set` answers with the same thing:

| Field | Means |
|---|---|
| `state` | all settings as they are now |
| `kb`, `lid` | pictures a second that really reach the keys and the lid |
| `ms` | what one picture costs, in milliseconds |
| `laptop` | false on any PC that is not a SCAR 18: then only the lights around it play |
| `own` | the step of the keyboard's own dimmer, 0 to 3, or null when the PC does not say |
| `presets` | what comes with the program, then your own: `id`, `name`, what it is `about`, its `parts`, is it your `own`, and is everything like that right `now` |
| `fading`, `undo`, `bedtime` | is a preset on its way, can the last one be taken back, and how many seconds are left until dark, or 0 |
| `info` | what the show says right now |
| `error` | what is wrong, or empty |
| `room` | every kind of light: is it wanted, is it there, when was it last heard, and its lamps |
| `desk` | DMX in: is it wanted, is a lighting desk there, its name, when was it last heard, and does it paint a picture |

## Settings

| Name | Values |
|---|---|
| `scene` | the `id` of a show, from `/layout` |
| `on`, `tour`, `level`, `rings`, `flip` | true or false. `level`: draw horizons level with the laptop. `rings`: a ring from every key you press |
| `speed`, `hue`, `sat` | numbers. The limits are in `/layout` |
| `keychron`, `govee`, `sky`, `litra`, `dmx` | true or false |
| `master`, `contrast` | one fader over everything, 0 to 1, and how steep it is between dark and bright, 0.3 to 3 |
| `dark` | true is a blackout |
| `bright`, `lid`, `board`, `room`, `ceiling`, `face` | how bright a zone gets, 0 to 1: the keys, the lid, the Keychron, the lights around you, the ceiling, the light on you |
| `keys_low`, `lid_low`, `board_low`, `room_low`, `ceiling_low`, `face_low` | how dark it gets, 0 to 1 |
| `keys_contrast`, `lid_contrast`, `board_contrast`, `room_contrast`, `ceiling_contrast`, `face_contrast` | the contrast of one zone, 0.3 to 3 |
| `places` | your lamps: `{"<id>": {"at": 90, "on": true, "trim": 1.2, "name": "Shelf"}}`. `at` is degrees around the laptop, 0 is straight ahead, 90 is to the right. `trim` is how much it gets against the others, 0 to 2 |
| `dmx_universe`, `dmx_to` | the first of four universes that go out, and the one address that gets them, or nothing for everybody |
| `desk`, `desk_universe` | true: a lighting desk may run the show. The first of the universes it uses |
| `after` | what the lamps do when the show ends: `dark` (the default) or `before`, back to how they were |
| `boards` | what both keyboards do then: `own` (the default), their own light again, or `dark` |
| `along` | true: the lid and the lamps go along with the keyboard's own dimmer |
| `fade` | how many seconds a preset takes, 0 to 10 |
| `start` | the `id` of the preset it starts with, or nothing for the way you left it |
| `letters` | what the shows may write on the lid: `none`, `need` (live numbers and flights; the default) or `all` (captions too) |
| `text` | your own words, up to 60 characters |
| `stars` | a list of shows for the tour |

Anything unknown is ignored, and numbers are cut to their limits.

## Examples

```
curl http://127.0.0.1:8835/set -H "Content-Type: application/json" -d "{\"scene\": \"aurora\"}"
```

```python
import asyncio, json
import aiohttp


async def main():
    async with aiohttp.ClientSession() as s, s.ws_connect("http://127.0.0.1:8835/ws?every=1") as ws:
        async for m in ws:
            if m.type == aiohttp.WSMsgType.BINARY:
                keys, lid = m.data[:351], m.data[351:1161]
                print("space bar row, first key:", tuple(keys[:3]), "brightest LED on the lid:", max(lid))
            else:
                print(json.loads(m.data)["info"])

asyncio.run(main())
```
