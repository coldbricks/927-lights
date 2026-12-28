# A lighting desk, and DMX

## The desk

The panel opens with a lighting desk. Everything that shines goes through it, in this order: contrast, the range of the zone, the trim of the lamp, the master.

![The desk in the panel: a master with a blackout, and a fader for every zone](desk.webp)

| | What it does |
|---|---|
| **MASTER** | one fader over everything. It follows the square law, so half way up is a quarter of the light, which looks about half as bright. It glides, so a step of a slider is never a step in the light |
| **BLACKOUT** | everything dark at once. The faders stay where they are and count again when you switch it off |
| **Brightest** (amber) | what full in the picture becomes. The scale is what the eye sees, the number is what the lamp is told: at 10%, an Aputure light gets 10%. On the keys, the strobe of an airplane may flash above it, as it does in the sky |
| **Darkest** (cyan) | what black in the picture becomes. Zero is black. Above zero, a lamp keeps glowing in its last color, and you can read your keys in every show |
| **CONTRAST** | how steep it is in between. At 2 the dark parts get much darker, and the bright ones stay. There is one for every zone, and one over all of them |
| **Trim** | one lamp against the others: the mouse wheel over a lamp on the map, 0 to 200% |
| **The green bar** | what the zone sends out right now, average and peak. Not what it should be: what the lamps got |

There are six zones: the keys, the lid, a second keyboard, the lights around you, the ceiling, and the light on your face. A click on a fader never jumps, because these can be very bright lights.

Contrast comes before the flash limit, and everything after it can only make the steps between dark and bright smaller. So no setting on the desk turns a show into a strobe.

## DMX out

DMX is what stage lights speak: 512 channels in a block, called a universe, up to 44 times a second. **sACN** (ANSI E1.31) is the same thing as network packets. Desks, DMX nodes with real sockets, WLED controllers and most lighting software understand it.

Switch on **DMX OUT** in the panel, and the show goes out as four universes, 44 pictures a second:

| Universe / channel | What | |
|---|---|---|
| 1 / 1 to 351 | the keys, the light bar, the logo | 117 lamps, red green blue, in the order of [`/layout`](api.md) |
| 2 / 1 to 512 | the lid | the first 512 of its 810 LEDs, one channel each |
| 3 / 1 to 298 | the lid | the other 298 |
| 4 / 1 | a lamp straight ahead of you | red green blue |
| 4 / 4 | front right | red green blue |
| 4 / 7 | right | red green blue |
| 4 / 10 | back right | red green blue |
| 4 / 13 | behind you | red green blue |
| 4 / 16 | back left | red green blue |
| 4 / 19 | left | red green blue |
| 4 / 22 | front left | red green blue |
| 4 / 25 | the ceiling | red green blue |
| 4 / 28 | the light on you | brightness, then 2700 to 6500 kelvin |
| 4 / 101 to 154 | the nine colors of 1 to 27 again | 16 bits: coarse, then fine, for every color |

**So with any RGB light:** set it to its plain three-channel mode, give it the address of the place where it stands, done. A PAR on your right gets universe 4, address 7. An Aputure STORM 400x at the ceiling has that mode as DMX profile 25 (red, green, blue, 8 bits; address 25) and as profile 26 (16 bits; address 149), from firmware 1.5 on, says [Aputure's DMX sheet](https://docs.aputure.com/hubfs/Knowledge%20Base/Aputure/STORM%20700x/documents/STORM%20700x%20400x%20DMX%20Profile%20Specification%201.1.pdf).

- FIRST UNIVERSE moves all four.
- SEND TO is empty for multicast: everybody who listens gets it. Or type the address of one node. That is much easier on a Wi-Fi network. Only addresses in your own network are taken.
- When it ends, everything goes to zero and then the stream says goodbye, so no light stays on with its last picture.
- The brightest and darkest of AROUND YOU, CEILING and YOUR FACE count here too, and so does the master.

## DMX in

Switch on **DMX IN**, and a lighting desk runs the show. It starts at universe 11, so it does not meet what goes out.

| Channel | What | |
|---|---|---|
| 1 | MASTER | 0 is dark, 255 is full |
| 2 | BLACKOUT | from 128 on |
| 3 | SHOW | 0 leaves it, then the number under the picture in [the list](shows.md) |
| 4 | SPEED | 0 leaves it, 1 to 255 is 0.25 to 2.5 times |
| 5 | HUE | 0 leaves it, 1 to 255 is once around |
| 6 | COLOR | 0 leaves it, 1 to 255 is none to 150% |
| 7 | CONTRAST | 0 leaves it, 1 to 255 is 0.3 to 3 |
| 8 to 13 | KEYS, LID, KEYCHRON, AROUND YOU, CEILING, YOUR FACE | 0 leaves it, 1 to 255 is how bright it gets |
| 14 | TOUR | 0 leaves it, 1 to 127 off, from 128 on |
| 15 | RING | a ring goes out every time it comes up over 127 |

**The next three universes are a picture.** If a desk or a pixel mapper sends them, it paints every lamp itself: universe 12 like universe 1 above, 13 and 14 like 2 and 3. That makes the laptop a fixture with 1,161 channels. When it stops, the show is back.

- The last one who moves something wins, the desk or the panel. What a desk sets is not saved.
- With two desks, the one with the higher sACN priority runs the show. With the same priority it is the one that was there first.
- A desk that says nothing for 2.5 seconds is gone, and everything stays the way it left it.
- A painted picture goes through the flash limit like every show: at most three flashes a second.

## What was tried

| | |
|---|---|
| The packets | the same, byte for byte, as those of a second implementation (the Python package `sacn`) |
| Out | that package receives all four universes over multicast, 44.0 a second, none missing, none out of order |
| In | with that package as the desk: master, show and a painted picture arrive exactly, and the show comes back after it says goodbye |
| A real desk, a real DMX light, WLED | **not yet.** If you have one, [tell us](https://github.com/coldbricks/927-lights/issues) how it went |

The layout of the packets and the timing follow [ETC's open source sACN library](https://github.com/ETCLabs/sACN). There is no Art-Net, because its owner wants every maker to apply for a code of his own. Any lighting software turns one into the other.
