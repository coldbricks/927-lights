"""What is on the Stream Deck: two pages for a + XL.

  picture     every key and the whole strip are one picture, and there is not a word on it. Press a key for a ring, hold it to go back. The dials say what they do while you turn them
  controls    the lid on two rows of keys, six shows, three presets, the switches, and six dials
"""
import json
import uuid
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME, PROFILE = "com.coldbricks.lights927", "927 Lights + XL"
PLUGIN = HERE / f"{NAME}.sdPlugin"
SHOWS = "bricks", "lake", "aurora", "storm", "blinders", "embers"
PRESETS = "normal", "night", "bed 20"
SWITCHES = "on", "tour", "keychron", "govee", "sky", "litra"
DIALS = "show", "master", "contrast", "speed", "room", "ceiling"
# The first page is all picture. The second one is for running things: the lid on two rows, shows and presets, the switches
PICTURE = {(c, r): ("picture", dict(part="keys", hold="back") | (dict(hint=True) if (c, r) == (8, 3) else {})) for r in range(4) for c in range(9)}
KEYS = {(c, r): ("picture", dict(part="lid")) for r in (0, 1) for c in range(9)} | {(c, 2): ("show", dict(show=s)) for c, s in enumerate(SHOWS)} | {(6 + c, 2): ("preset", dict(preset=p)) for c, p in enumerate(PRESETS)}
KEYS |= {(c, 3): ("switch", dict(what=w)) for c, w in enumerate(SWITCHES)} | {(6, 3): ("deck", dict(go="picture")), (7, 3): ("deck", dict(go="back")), (8, 3): ("switch", dict(what="next"))}
PAGES = dict(picture=(PICTURE, dict(quiet=True)), controls=(KEYS, {}))                # what is on the keys, and what is special about the dials


def profile():
    """Both pages as one profile. The app installs it when a WHOLE DECK key is pressed for the first time, and asks first."""
    def id(what):
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"https://github.com/coldbricks/927-lights/{what}"))         # the same page every time

    def key(page, at, action, **settings):
        look = dict(FontFamily="", FontSize=10, FontStyle="Bold", FontUnderline=False, OutlineThickness=2, ShowTitle=True, Title="", TitleAlignment="middle", TitleColor="#ffffff")
        return at, dict(ActionID=id(f"{page}/{action}/{at}"), LinkedTitle=True, Name=action.capitalize(), Plugin=dict(Name="927 Lights", UUID=NAME, Version="1.1.0.0"),
                        Resources=None, Settings=settings, State=0, States=[look], UUID=f"{NAME}.{action}")
    root, blank = f"Profiles/{id('profile').upper()}.sdProfile", id("blank")
    files = {"package.json": dict(AppVersion="7.0.0.0", DeviceModel="20GBX9901", DeviceSettings=None, FormatVersion=1, OSType="Windows", OSVersion="10.0.19045", RequiredPlugins=[NAME]),
             f"{root}/manifest.json": dict(Device=dict(Model="20GBX9901", UUID=""), Name=PROFILE, Pages=dict(Current=id("picture"), Default=blank, Pages=[id(p) for p in PAGES]), Version="3.0")}
    for page, (keys, special) in PAGES.items():
        dials = dict(key(page, f"{c},0", "dial", what=w, **special) for c, w in enumerate(DIALS))
        files[f"{root}/Profiles/{id(page).upper()}/manifest.json"] = dict(Controllers=[dict(Type="Encoder", Actions=dials), dict(Type="Keypad", Actions=dict(key(page, f"{c},{r}", action, **settings) for (c, r), (action, settings) in keys.items()))], Icon="", Name=page.upper())
    files[f"{root}/Profiles/{blank.upper()}/manifest.json"] = dict(Controllers=[dict(Actions=None, Type="Keypad"), dict(Actions=None, Type="Encoder")], Icon="", Name="")         # must exist and must not be in the list of pages, or an import loses a page
    with zipfile.ZipFile(PLUGIN / f"{PROFILE}.streamDeckProfile", "w", zipfile.ZIP_DEFLATED) as z:
        for name, what in files.items():
            z.writestr(zipfile.ZipInfo(name, (2027, 1, 1, 0, 0, 0)), json.dumps(what))
