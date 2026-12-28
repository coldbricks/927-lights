# Talk to the running show

The program listens on `http://127.0.0.1:8835`, on your own machine only. The panel, the Stream Deck plugin and everything here use the same five addresses.

A web page from somewhere else cannot use it: requests that carry a foreign `Host` or `Origin` get a 403.

| Address | What it does |
|---|---|
| `GET /layout` | everything that does not change: where every key, lamp and lid LED sits, all shows with name, tag line and colors, the limits and defaults of every slider |
| `GET /ws` | WebSocket: 50 pictures a second, and the status four times a second. `/ws?every=1`: 100 pictures |
| `POST /set` | change settings. Send only what changes, get the status back |
| `POST /tap` | touch the picture: `{"x": 0.5, "y": 0.5}`, from the upper left key to the lower right one. A ring runs out from there |
| `POST /stop` | lights off. The program puts everything back and closes |

## A picture

Binary messages on the WebSocket are pictures, one byte per value, 0 to 255:

| Bytes | What |
|---|---|
| 0 to 350 | red, green and blue of the 117 lamps, in the order of `/layout` (`keys`, `bar` and `logo` carry their number in `i`) |
| 351 to 1160 | the 810 LEDs of the lid. `lid` in `/layout` has column and row of each |
| from 1161 | red, green and blue of every Govee and every ceiling lamp, in the order of `room` in the status. A lamp that does not play is black |

These are the colors as drawn, for a screen. The lamps themselves get them after a curve: `value ** 1.8` for keys, `value ** 1.6` for the lid.

## The status

Text messages are JSON, and `/set` answers with the same thing:

| Field | Means |
|---|---|
| `state` | all settings as they are now |
| `kb`, `lid` | pictures a second that really reach the keys and the lid |
| `ms` | what one picture costs, in milliseconds |
| `laptop` | false on any PC that is not a SCAR 18: then only the lights around it play |
| `info` | what the show says right now |
| `error` | what is wrong, or empty |
| `room` | every kind of light: is it wanted, is it there, when was it last heard, and its lamps |

## Settings

| Name | Values |
|---|---|
| `scene` | the `id` of a show, from `/layout` |
| `on`, `tour`, `level`, `rings`, `flip` | true or false. `level`: draw horizons level with the laptop. `rings`: a ring from every key you press |
| `bright`, `lid`, `speed`, `hue`, `sat` | numbers. The limits are in `/layout` |
| `keychron`, `govee`, `sky`, `litra` | true or false |
| `room`, `ceiling`, `face` | how bright those lights may get at most, 0 to 1 |
| `places` | your lamps: `{"<id>": {"at": 90, "on": true, "name": "Shelf"}}`. `at` is degrees around the laptop, 0 is straight ahead, 90 is to the right |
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
