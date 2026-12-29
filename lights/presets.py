"""Presets: the whole desk with one press, faded in. Five come with the program, and you save your own.

  The ready ones only move faders: your show goes on, and only the lamps you picked play. NORMAL is how the program comes.
  Your own ones remember what you want them to: the faders, the show with its colors and words, which lights play.
"""
import time
from lights import levels, lidtext
from lights.rig import KINDS

# How bright each zone gets, as light: a fader that stands at half is a quarter. Overhead and in your eyes stays low even at a party: these can be 400 watts.
READY = dict(
    normal=("NORMAL", "The way it comes", {}),
    showtime=("SHOWTIME", "Everything up", dict(lid=1.0, room=1.0, ceiling=.3, face=.15)),
    work=("WORK", "Keys you can read, a quiet room", dict(bright=.5, keys_low=.04, lid=.3, board=.5, board_low=.04, room=.12, ceiling=.05, face=.05, contrast=.8)),
    movie=("MOVIE", "A little glow, nothing overhead", dict(bright=.06, lid=.06, board=.06, room=.05, ceiling=0.0, face=0.0)),
    night=("NIGHT", "Keys you can just find", dict(bright=.015, lid=.01, board=.015, room=.01, ceiling=0.0, face=0.0)))
FADERS = tuple(levels.LIMITS)
SHOW = "scene", "speed", "hue", "sat", "rings", "tour", "airport", "text", "textall", *lidtext.STYLE
PARTS = dict(levels="FADERS", show="SHOW", lights="LIGHTS")
MOST, LONG = 40, 24                                         # so many of your own, and so long a name


def ready(name):
    """Every fader of one that comes with the program. All of them, so it always looks the same, whatever was before."""
    return {k: levels.SETTINGS[k] for k in FADERS} | READY[name][2]


def kept(state, parts):
    """What a preset with these parts remembers, the way it is right now."""
    out = {k: round(state[k], 4) for k in FADERS} if "levels" in parts else {}
    out |= {k: state[k] for k in SHOW} if "show" in parts else {}
    if "lights" in parts:                                   # not where a lamp stands and what it is called: that is your room, not a look
        out |= {k: state[k] for k in KINDS} | dict(places={i: dict(on=p.get("on", False), trim=p.get("trim", 1.0)) for i, p in state["places"].items()})
    return out


def shows(state, keep):
    """Is it like that right now?"""
    def alike(a, b):
        return abs(a - b) < 6e-4 if isinstance(b, float) and isinstance(a, (int, float)) else a == b
    return all(alike(state["places"].get(i, {}).get(k, none), v[k]) for i, v in keep.get("places", {}).items() for k, none in (("on", False), ("trim", 1.0)) if k in v) and all(
        alike(state.get(k), v) for k, v in keep.items() if k != "places")


def name(text):
    """What you may call one."""
    return " ".join("".join(ch for ch in str(text) if ch.isprintable()).split())[:LONG]


def new(state, text, parts):
    """One more of your own, or the one with this name again."""
    parts = [p for p in PARTS if p in parts] or list(PARTS)
    old = next((p for p in state["presets"] if p["name"].casefold() == name(text).casefold()), None)
    n, taken = time.time_ns() // 1_000_000, {p["id"] for p in state["presets"]}
    while f"p{n}" in taken:                                 # two in the same millisecond
        n += 1
    return dict(id=old["id"] if old else f"p{n}", name=name(text) or "NO NAME", parts=parts, keep=kept(state, parts))


def clean(items, sane):
    """From the file, or from another program: only what is one. sane: the engine's own check of settings."""
    out = []
    for p in items[:MOST] if isinstance(items, list) else ():
        if isinstance(p, dict) and isinstance(p.get("id"), str) and isinstance(p.get("keep"), dict) and p["id"] not in READY and p["id"] not in [o["id"] for o in out]:
            parts = [x for x in PARTS if x in (p.get("parts") or ())]
            out.append(dict(id=p["id"][:40], name=name(p.get("name", "")) or "NO NAME", parts=parts or list(PARTS), keep={k: v for k, v in sane(p["keep"]).items() if k in {*FADERS, *SHOW, *KINDS, "places"}}))
    return out


def every(state):
    """All of them, for the panel: what comes with the program first."""
    return [dict(id=i, name=n, about=about, parts=["levels"], own=False, now=shows(state, ready(i))) for i, (n, about, _) in READY.items()] + [
        dict(id=p["id"], name=p["name"], about=" + ".join(PARTS[x] for x in p["parts"]), parts=p["parts"], own=True, now=shows(state, p["keep"])) for p in state["presets"]]


def find(state, which):
    """Everything it sets, or None."""
    return ready(which) if which in READY else next((p["keep"] for p in state["presets"] if p["id"] == which), None)
