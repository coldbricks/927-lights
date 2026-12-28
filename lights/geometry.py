"""Physical layout of the SCAR 18 (G835L) lights. No device access in here."""
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
LAMPS = json.loads((HERE / "data" / "lamps.json").read_text())       # read from the LampArray itself
N = len(LAMPS)
X = np.array([l["x"] for l in LAMPS], float)             # mm, left to right
Y = np.array([l["y"] for l in LAMPS], float)             # mm, hinge to palm rest
USAGE = np.array([l["key"] for l in LAMPS])
IS_KEY = np.array([l["purpose"] == 1 for l in LAMPS])
IS_LOGO = np.array([l["purpose"] == 4 for l in LAMPS])
IS_BAR = np.array([l["purpose"] == 2 for l in LAMPS])
IS_FRONT = IS_BAR & (Y > 145)
IS_REAR = IS_BAR & (Y < 145)

# The lid is 810 LEDs in 68 staggered rows, a slanted strip. Turned 45 degrees it is a plain
# grid: U runs 0..67 along the strip, V runs 0..14 across it, with both ends cut at a slant.
LW, LH, LID_N = 68, 15, 810


def _lid_index():
    us, vs = [], []
    for y in range(68):
        count = y // 2 + 1 if y < 28 else 15
        first = 0 if y < 28 else (y - 28) // 2
        for i in range(count):
            half_x = (first + i) * 2 + y % 2
            us.append((half_x + y) // 2)
            vs.append((y - half_x) // 2)
    return np.array(us), np.array(vs)


LID_U, LID_V = _lid_index()
LID_MASK = np.zeros((LH, LW), bool)
LID_MASK[LID_V, LID_U] = True
V, U = np.mgrid[0:LH, 0:LW].astype(float)

# The strip falls 35 degrees from left to right (from behind, lid open), but its LED rows are level with the laptop:
# half a column across is one row down, and rows are .693 as far apart (ASUS's own numbers, config.ini of the G835).
# LU and LV are U and V for a picture that is level with the laptop. Same middle, same size, so a scene can use either pair.
RISE = 12.825 / 18.5
STEP = math.hypot(1, RISE)                               # one LED along the strip, in half columns
LU, LV = 33.5 + (U - V - 26.5) / STEP, 7 + (U + V - 40.5) * RISE / STEP


def lid_edges(lu):
    """Top and bottom of the strip straight above and below a point of the level picture, as LV."""
    x = 26.5 + (np.asarray(lu, float) - 33.5) * STEP
    return tuple(7 + (row - 40.5) * RISE / STEP for row in (np.clip(x, 0, 67), np.clip(x + 28, 0, 67)))


def lid_cell(lu, lv):
    """The LED nearest to a spot of the level picture, as whole U and V. It can lie outside the lid."""
    x, y = 26.5 + (np.asarray(lu, float) - 33.5) * STEP, 40.5 + (np.asarray(lv, float) - 7) * STEP / RISE
    return np.rint((y + x) / 2).astype(int), np.rint((y - x) / 2).astype(int)


def lid_spot_level(u, v):
    """The other way around: where a spot of the banner is in the level picture."""
    x, y = np.asarray(u, float) - v, np.asarray(u, float) + v
    return 33.5 + (x - 26.5) / STEP, 7 + (y - 40.5) * RISE / STEP


def lid_grid(level):
    """What a scene measures the lid with: along the banner, or level with the laptop."""
    return (LU, LV) if level else (U, V)


_NAMES = {0x28: "ENTER", 0x29: "ESC", 0x2A: "BKSP", 0x2B: "TAB", 0x2C: "", 0x2D: "-", 0x2E: "=", 0x2F: "[",
          0x30: "]", 0x31: "\\", 0x33: ";", 0x34: "'", 0x35: "`", 0x36: ",", 0x37: ".", 0x38: "/", 0x39: "CAPS",
          0x46: "PRT", 0x48: "PAUSE", 0x4A: "HOME", 0x4C: "DEL", 0x4F: "\u25b6", 0x50: "\u25c0", 0x51: "\u25bc", 0x52: "\u25b2", 0x53: "NUM", 0x54: "/",
          0x55: "*", 0x56: "-", 0x57: "+", 0x58: "", 0x62: "0", 0x63: ".", 0xE0: "CTRL", 0xE1: "SHIFT",
          0xE2: "ALT", 0xE3: "WIN", 0xE4: "CTRL", 0xE5: "SHIFT", 0xE6: "ALT"}
_NAMES |= {0x04 + i: chr(65 + i) for i in range(26)}
_NAMES |= {0x1E + i: "1234567890"[i] for i in range(10)}
_NAMES |= {0x3A + i: f"F{i + 1}" for i in range(12)}
_NAMES |= {0x59 + i: str(i + 1) for i in range(9)}
_WIDE = {0x2A, 0x2B, 0x31, 0x39, 0x28, 0xE1, 0xE5, 0x2C}

# HID usage -> Windows virtual key, so a key press can be placed on the board
VK = {0x28: 0x0D, 0x29: 0x1B, 0x2A: 0x08, 0x2B: 0x09, 0x2C: 0x20, 0x2D: 0xBD, 0x2E: 0xBB, 0x2F: 0xDB, 0x30: 0xDD,
      0x31: 0xDC, 0x33: 0xBA, 0x34: 0xDE, 0x35: 0xC0, 0x36: 0xBC, 0x37: 0xBE, 0x38: 0xBF, 0x39: 0x14, 0x46: 0x2C,
      0x48: 0x13, 0x4A: 0x24, 0x4C: 0x2E, 0x4F: 0x27, 0x50: 0x25, 0x51: 0x28, 0x52: 0x26, 0x53: 0x90, 0x54: 0x6F,
      0x55: 0x6A, 0x56: 0x6D, 0x57: 0x6B, 0x62: 0x60, 0x63: 0x6E, 0xE0: 0xA2, 0xE1: 0xA0, 0xE2: 0xA4, 0xE3: 0x5B,
      0xE4: 0xA3, 0xE5: 0xA1, 0xE6: 0xA5}
VK |= {0x04 + i: 0x41 + i for i in range(26)}
VK |= {0x1E + i: ord("1234567890"[i]) for i in range(10)}
VK |= {0x3A + i: 0x70 + i for i in range(12)}
VK |= {0x59 + i: 0x61 + i for i in range(9)}


def panel_layout():
    """Key boxes for the on-screen preview."""
    keys = []
    for i in np.flatnonzero(IS_KEY):
        row = [j for j in np.flatnonzero(IS_KEY) if abs(Y[j] - Y[i]) < 3 and j != i]
        w = 15.0 if X[i] > 310 else 17.5
        if int(USAGE[i]) in _WIDE:
            w = 2 * min([abs(float(X[j] - X[i])) - (8 if X[j] > 310 else 9.5) for j in row] + [50])
        h = 34.0 if int(USAGE[i]) in (0x57, 0x58) else (13.0 if Y[i] < 85 else 16.5)
        keys.append(dict(i=int(i), x=float(X[i]), y=float(Y[i]), w=round(w, 1), h=h, n=_NAMES.get(int(USAGE[i]), "")))
    return dict(keys=keys, logo=[int(i) for i in np.flatnonzero(IS_LOGO)],
                bar=[dict(i=int(i), x=float(X[i]), y=float(Y[i])) for i in np.flatnonzero(IS_BAR)],
                lid=[[int(u), int(v)] for u, v in zip(LID_U, LID_V)])
