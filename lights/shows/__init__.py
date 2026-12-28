"""All the shows, and the order they come in."""
from lights.shows.base import KeyRings, Scene
from lights.shows.first import FIRST
from lights.shows.more import MORE
from lights.shows.mind import MIND
from lights.shows.epic import EPIC, MUSIC
from lights.shows.world import LIVE, PLAY
from lights.shows.ash import ASH
from lights.shows.teams import TEAMS
from lights.shows.party import PARTY
from lights.shows.film import DAD, FILMS, GLOW
from lights.shows.aircraft import LIGHTS
from lights.shows.night import NIGHT
from lights.shows.stage import STAGE
from lights.shows.house import HOUSE
from lights.shows.day import DAY
from lights.shows.signal import SIGNALS
from lights.shows.body import BODY
from lights.shows.finally_vr import FINALLY


def _ids(classes):
    return {s.__name__.lower(): s for s in classes}


# The panel shows them in this order under these headings, and Ctrl+Alt+N walks through them the same way.
GROUPS = {
    "TOWERS AND RADIO": _ids(SIGNALS),
    "HEART, BRAIN, NERVES AND BAD DECISIONS": _ids(BODY),
    "FROM FINALLY, JUST THE GOOD ONES": _ids(FINALLY),
    "LOW KEY, ONE ORDINARY DAY": _ids(DAY),
    "BEFORE THE CROWD, ONE DAY IN AN EMPTY ARENA": _ids(HOUSE),
    "THE ARENA": _ids(STAGE),
    "NIGHT LIGHTS, SLOW AND WARM": _ids(NIGHT),
    "AIRCRAFT LIGHTS": _ids(LIGHTS),
    "CLASSIC CARS": _ids(DAD),
    "PURE LIGHT": _ids(GLOW),
    "RENDERED ON AN RTX 5090": _ids(FILMS),
    "ASH AIRFOIL": _ids(ASH),
    "TEAMS + AIRLINES": _ids(TEAMS),
    "FULL SEND": _ids(PARTY),
    "IT REACTS TO YOU": _ids(MIND),
    "BIG SHOWS": _ids(EPIC),
    "YOUR MUSIC DRIVES IT": _ids(MUSIC),
    "THE REAL WORLD, LIVE": _ids(LIVE),
    "GAMES": _ids(PLAY),
    "SHOWS": _ids(FIRST) | {k: MORE[k] for k in ("finally1", "grid", "hole", "deepsea")},
    "LIVE": {k: MORE[k] for k in ("traffic", "tape", "redline", "kitt")},
    "PLAY": {k: MORE[k] for k in ("snake", "pong")}}
SCENES = {k: s for group in GROUPS.values() for k, s in group.items()}
