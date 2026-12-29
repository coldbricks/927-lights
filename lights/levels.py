"""How bright everything gets, the way a lighting desk does it.

  MASTER      one fader over everything. Half way up should look half as bright, so it follows the square law: that is a quarter of the light
  BLACKOUT    everything dark at once. The faders stay where they are, and count again when it is switched off
  a zone      the keys, the lid, a second keyboard, the lights around you, the ceiling, the light on your face. Each has a brightest and a darkest:
              full in the picture becomes the brightest, black becomes the darkest, and everything else is spread over that range
  contrast    how steep it is in between. 1 is the show as it is. 2 makes the dark parts much darker and leaves the bright ones alone
  a trim      one lamp against the others: a lamp behind the sofa needs more than one next to your eye
  a fade      a preset does not jump, it takes its time. So does bedtime: everything sinks to black over many minutes

The order is the one of a desk: contrast, range of the zone, trim of the lamp, master. Nothing in here can make a flash: contrast comes before the flash limit, and everything after it only makes the steps between dark and bright smaller.
"""
import math
import numpy as np

ZONES = dict(keys=("KEYS", "bright", 1.0), lid=("LID", "lid", .8), board=("KEYCHRON", "board", 1.0), room=("AROUND YOU", "room", .3), ceiling=("CEILING", "ceiling", .1), face=("YOUR FACE", "face", .1))          # name, the setting for its brightest, and where that starts
CONTRAST = .3, 3.0
SETTINGS = dict(master=1.0, contrast=1.0, dark=False) | {top: start for _, top, start in ZONES.values()} | {f"{z}_low": 0.0 for z in ZONES} | {f"{z}_contrast": 1.0 for z in ZONES}
LIMITS = dict(master=(0.0, 1.0), contrast=CONTRAST) | {top: (0.0, 1.0) for _, top, _ in ZONES.values()} | {f"{z}_low": (0.0, 1.0) for z in ZONES} | {f"{z}_contrast": CONTRAST for z in ZONES}
EVEN = {top for _, top, _ in ZONES.values()} | {f"{z}_low" for z in ZONES}
WARM = 1.0, .55, .25                                        # a lamp that never had a color yet


def span(state, zone):
    """(darkest, brightest) of a zone."""
    low, high = state[f"{zone}_low"], state[ZONES[zone][1]]
    return low, max(low, high)


def steepness(state, zone):
    """The contrast of a zone and the one for everything, together."""
    return min(max(state["contrast"] * state[f"{zone}_contrast"], .2), 6.0)


def steeper(light, k):
    """Contrast for colors, (n, 3): the strongest channel goes to the power of k and takes the other two along. So a dark red gets darker, and stays red."""
    return light if np.all(k == 1) else light * np.maximum(light.max(-1, keepdims=True), 1e-6) ** (k - 1)


class Range:
    """Spreads a picture over what a zone may show. With a darkest above zero a lamp needs a color even where the picture is black: it keeps its last one."""

    def __init__(self):
        self.tint = np.zeros((0, 3))

    def __call__(self, light, low, high):
        """light: (n, 3), 0..1. The strobe of an airplane is more than 1: it may flash above the brightest, the way it does in the sky."""
        if not low:
            return light * high
        top = light.max(-1, keepdims=True)
        if len(self.tint) != len(light):
            self.tint = np.tile(WARM, (len(light), 1))
        self.tint = np.where(top > .004, light / np.maximum(top, 1e-9), self.tint)
        return self.tint * (low + (high - low) * top)


class Faders(dict):
    """Where every fader stands right now. One you move is there at once. A preset takes its time, and a fader you touch on the way is yours again.
    One more than on the panel: "rest", which only bedtime moves. It is how much of everything is left."""

    def __init__(self, state):
        super().__init__({k: state[k] for k in SETTINGS} | dict(rest=1.0))
        self.way = {}                                       # fader -> (where it goes, seconds until it is there)

    def take(self, change):
        """Moved by hand, or by a lighting desk."""
        for k in change.keys() & SETTINGS.keys():
            self[k] = change[k]
            self.way.pop(k, None)

    def fade(self, change, seconds):
        """All of them set out now, and arrive together."""
        self.way |= {k: (v, seconds) for k, v in change.items() if self[k] != v}
        for k in change.keys() - self.way.keys():
            self.way.pop(k, None)

    def step(self, real):
        """A fade that looks even: the brightness of a zone is light, and an eye goes by its square root. The master and "rest" already do."""
        for k, (to, left) in tuple(self.way.items()):
            if real >= left:
                self[k] = to
                del self.way[k]
                continue
            power = 2 if k in EVEN else 1
            a, b = self[k] ** (1 / power), to ** (1 / power)
            self[k], self.way[k] = (a + (b - a) * real / left) ** power, (to, left - real)


class Master:
    """The one fader. It glides, so a step of the slider or of a dial is never a step in the light."""
    GLIDE = .07                                             # seconds

    def __init__(self, state):
        self.gain = self.wanted(state)                      # from the first picture on: no flash of a full light when it starts

    @staticmethod
    def wanted(state):
        return 0.0 if state["dark"] else (state["master"] * state.get("rest", 1.0)) ** 2

    def step(self, state, real):
        want = self.wanted(state)
        self.gain += (want - self.gain) * (1 - math.exp(-real / self.GLIDE))
        if abs(want - self.gain) < 1e-4:
            self.gain = want
        return self.gain


def meter(light):
    """(average, peak) of what a zone sends out, for a meter: the square root of the light, which is about how bright it looks."""
    light = np.asarray(light, float).ravel()
    return (float(np.sqrt(np.mean(light))), float(np.sqrt(light.max()))) if light.size else (0.0, 0.0)
