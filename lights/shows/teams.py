"""Fourth batch, part two: whoever is flying over right now."""
import re
import numpy as np
from lights.geometry import N, X, Y, U, V, LW, LH, IS_KEY
from lights.pixels import key_at, pose, sign, stamp, word
from lights.brush import AMBER, CYAN, gauss, GOLD, GREEN, ICE, noise, paint, RED, rgb, WARM, WHITE
from lights.shows.base import Scene
from lights.shows.ash import JET
from lights.shows.more import BLANK

# ICAO code: what the controllers call it (| = two lines, / = one word on two lines), who it is, then its paint: body, belly, stripe, tail pattern, tail colors.
_W, _S = "#FFFFFF", "#C8D4E4"
AIR = dict(
    DAL=("DELTA", "DELTA", _W, "#0A2A90", None, "wedge", "#E01030 #0A2A90 #E01030"), AAL=("AMERICAN", "AMERICAN", _S, _S, None, "flag", "#E01020 #FFFFFF #1060FF"),
    UAL=("UNITED", "UNITED", _W, "#8090A8", "#0050E0", "globe", "#0040E0 #50A0FF"), SWA=("SOUTHWEST", "SOUTHWEST", "#1838E8", "#1838E8", "#FFB000", "sweep", "#1838E8 #F01020 #FFB000"),
    JBU=("JETBLUE", "JETBLUE", _W, "#0020C0", None, "mosaic", "#0030E0 #30A0FF #0010A0 #60D0FF"), NKS=("SPIRIT|WINGS", "SPIRIT", "#FFE000", "#FFE000", "#101010", "mosaic", "#FFE000 #FFE000 #202020"),
    FFT=("FRONTIER|FLIGHT", "FRONTIER", _W, _W, "#00A040", "sweep", "#00A040 #009038 #80E040"), ASA=("ALASKA", "ALASKA", _W, "#003880", "#40C0B0", "sweep", "#003880 #00A0A0 #A0F040"),
    HAL=("HAWAIIAN", "HAWAIIAN", _W, _W, "#8020D0", "sweep", "#6010C0 #E01090 #FF40A0"), AAY=("ALLEGIANT", "ALLEGIANT", _W, "#0050B0", None, "globe", "#0050C0 #FF9000"),
    SCX=("SUN|COUNTRY", "SUN CTRY", _W, "#0040A0", "#FF6A00", "globe", "#FF5A00 #0040B0"), MXY=("MOXY", "BREEZE", "#50B0FF", "#0050D0", None, "sweep", "#0040C0 #50B0FF #FFFFFF"),
    VXP=("AVELO", "AVELO", _W, _W, "#8030E0", "sweep", "#8030E0 #FFC000 #00C060"), RPA=("BRICKYARD", "REPUBLIC", _S, _S, None, "flag", "#E01020 #FFFFFF #1060FF"),
    EDV=("ENDEAVOR", "ENDEAVOR", _W, "#0A2A90", None, "wedge", "#E01030 #0A2A90 #E01030"), JIA=("BLUE|STREAK", "PSA", _S, _S, None, "flag", "#E01020 #FFFFFF #1060FF"),
    PDT=("PIEDMONT", "PIEDMONT", _S, _S, None, "flag", "#E01020 #FFFFFF #1060FF"), ENY=("ENVOY", "ENVOY", _S, _S, None, "flag", "#E01020 #FFFFFF #1060FF"),
    SKW=("SKYWEST", "SKYWEST", _W, "#0A2A90", None, "wedge", "#E01030 #0A2A90 #E01030"), GJS=("LINDBERGH", "GOJET", _W, "#8090A8", "#0050E0", "globe", "#0040E0 #50A0FF"),
    UCA=("COMMUTAIR", "COMMUTAIR", _W, "#8090A8", "#0050E0", "globe", "#0040E0 #50A0FF"), ASH=("AIR|SHUTTLE", "MESA", _W, "#8090A8", "#0050E0", "globe", "#0040E0 #50A0FF"),
    ACA=("AIR|CANADA", "AIRCANADA", _W, "#202020", None, "globe", "#202020 #FF1010"), JZA=("JAZZ", "JAZZ", _W, "#202020", None, "globe", "#202020 #FF1010"),
    WJA=("WESTJET", "WESTJET", _W, _W, "#00A0A0", "sweep", "#0050A0 #00B0A0 #FFFFFF"), POE=("PORTER", "PORTER", _W, "#0030A0", None, "sweep", "#0030A0 #FFFFFF #0030A0"),
    BAW=("SPEEDBIRD", "BRITISH", _W, "#0A1A80", None, "flag", "#E01020 #FFFFFF #1030C0"), VIR=("VIRGIN", "VIRGIN", _W, "#6010A0", None, "sweep", "#E00020 #FF1030 #A00020"),
    DLH=("LUFTHANSA", "LUFTHANSA", _W, _W, None, "globe", "#0A1A70 #FFFFFF"), AFR=("AIRFRANS", "AIRFRANCE", _W, _W, None, "sweep", "#1030C0 #FFFFFF #F01020"),
    KLM=("KLM", "KLM", "#30A8FF", _W, "#0A2A90", "globe", "#FFFFFF #30A8FF"), EIN=("SHAMROCK", "AERLINGUS", "#00A070", _W, None, "globe", "#008060 #60FF60"),
    UAE=("EMIRATES", "EMIRATES", _W, _W, None, "flag", "#F01010 #FFFFFF #00A030"), THY=("TURKISH", "TURKISH", _W, _W, None, "globe", "#F00820 #FFFFFF"),
    FDX=("FEDEX", "FEDEX", _W, "#5010B0", None, "sweep", "#6010C0 #6010C0 #FF6000"), UPS=("UPS", "UPS", _W, "#6A3000", None, "globe", "#7A3600 #FFB000"),
    GTI=("GIANT", "ATLAS AIR", _W, "#0A2A80", None, "globe", "#0A2A80 #FFC020"), EJA=("EXECJET", "NETJETS", _W, _W, "#A01030", "sweep", "#FFFFFF #A01030 #FFFFFF"),
    LXJ=("FLEXJET", "FLEXJET", _S, "#A01020", None, "sweep", "#C8D4E4 #C01020 #C8D4E4"),
    # long haul over the Northeast
    ANA=("ALL|NIPPON", "ANA", _W, _S, "#0060E0", "sweep", "#1040C0 #00A0F0 #1040C0"), JAL=("JAPANAIR", "JAPAN AIR", _W, _W, None, "globe", "#FFFFFF #F00010"),
    KAL=("KOREANAIR", "KOREAN", "#60B8F0", _W, None, "globe", "#60B8F0 #F01030"), AAR=("ASIANA", "ASIANA", _W, _S, None, "mosaic", "#E01020 #FFC000 #1050C0 #C8D4E4"),
    CPA=("CATHAY", "CATHAY", _W, _S, None, "sweep", "#007A68 #FFFFFF #007A68"), CAL=("DYNASTY", "CHINA AIR", _W, _S, "#2050C0", "globe", "#E0C0F0 #FF2080"),
    EVA=("EVA", "EVA AIR", _W, "#007A40", None, "globe", "#007A40 #FF8A00"), CCA=("AIR CHINA", "AIR CHINA", _W, _W, "#1050C0", "globe", "#FFFFFF #F00010"),
    SIA=("SINGAPORE", "SINGAPORE", _W, _W, "#0A2080", "globe", "#0A2080 #FFB020"), QTR=("QATARI", "QATAR", _W, _S, None, "sweep", "#C8D4E4 #8A0040 #C8D4E4"),
    ETD=("ETIHAD", "ETIHAD", _W, _W, None, "mosaic", "#C89048 #FFD080 #A06020"), AIC=("AIRINDIA", "AIR INDIA", _W, "#D00020", None, "sweep", "#A00030 #FFB030 #6A1080"),
    SWR=("SWISS", "SWISS", _W, _W, None, "globe", "#F00010 #FFFFFF"), AUA=("AUSTRIAN", "AUSTRIAN", _W, _W, None, "sweep", "#F00010 #FFFFFF #F00010"),
    SAS=("SCANDI/NAVIAN", "SAS", _W, _W, None, "sweep", "#0A20A0 #2050E0 #0A20A0"), FIN=("FINNAIR", "FINNAIR", _W, _W, None, "sweep", "#FFFFFF #0A2A90 #FFFFFF"),
    ICE=("ICEAIR", "ICELAND", _W, "#0A2080", None, "sweep", "#0A2080 #FFD000 #0A2080"), IBE=("IBERIA", "IBERIA", _W, _W, None, "sweep", "#F01020 #FFC000 #F01020"),
    ITY=("ITARROW", "ITA", "#0058D0", "#0058D0", None, "flag", "#00A040 #FFFFFF #F01020"), LOT=("LOT", "LOT", _W, _W, "#1030A0", "globe", "#1030A0 #FFFFFF"),
    AMX=("AERO/MEXICO", "MEXICO", _W, "#0A2A80", None, "globe", "#0A2A80 #FFFFFF"), AVA=("AVIANCA", "AVIANCA", _W, _W, None, "sweep", "#F00020 #F00020 #FFFFFF"),
    QFA=("QANTAS", "QANTAS", _W, _W, None, "globe", "#F00010 #FFFFFF"), TSC=("AIR|TRANSAT", "TRANSAT", _W, _W, "#00A0E8", "sweep", "#00A0E8 #FFFFFF #0058B0"),
    FLE=("FLAIR", "FLAIR", _W, "#202020", None, "sweep", "#A0F020 #202020 #A0F020"), DJT=("DREAMJET", "LA COMPAG", _W, _W, None, "sweep", "#2070C0 #60B0F0 #2070C0"),
    # boxes
    CKS=("CONNIE", "KALITTA", _W, _W, "#F00010", "sweep", "#F00010 #FFFFFF #F00010"), CLX=("CARGOLUX", "CARGOLUX", _W, _S, None, "mosaic", "#F01020 #FFFFFF #2050D0 #FFFFFF"),
    PAC=("POLAR", "POLAR", _W, _W, None, "sweep", "#0A2A90 #FFFFFF #F01020"), CJT=("CARGOJET", "CARGOJET", _W, _W, None, "sweep", "#FFD000 #F01020 #202020"),
    # little ones around ALB, and the Guard's ski birds from Schenectady with their orange tails
    EJM=("JETSPEED", "EXEC JET", _W, _S, "#808890", "sweep", "#FFFFFF #808890 #FFFFFF"), CNS=("CHRONOS", "PC-12", _W, _W, "#0050C0", "sweep", "#0050C0 #FFFFFF #0050C0"),
    GPD=("GOODSPEED", "TRADEWIND", _W, _W, "#1060C0", "sweep", "#1060C0 #FFFFFF #1060C0"), KAP=("CAIR", "CAPE AIR", _W, "#1070D0", None, "sweep", "#1070D0 #FFD040 #1070D0"),
    RCH=("REACH", "AIR FORCE", "#8898A8", "#404C5C", None, "sweep", "#8898A8 #FFD000 #8898A8"), SKIER=("SKIER", "109TH AW", "#8090A0", "#607080", None, "sweep", "#FF4A00 #FF4A00 #8090A0"))
CLASSIC = (("CLIPPER", "1", "PAN AM", (_W, _W, "#1070FF", "globe", "#FFFFFF #1070FF")), ("CACTUS", "1549", "EVERYBODY", (_W, "#0A1A70", "#E01020", "flag", "#0A1A80 #FFFFFF #E01020")),
           ("SPEEDBIRD", "CONC 1", "CONCORDE", (_W, _W, None, "flag", "#E01020 #FFFFFF #1030C0")), ("BRANIFF", "1", "JELLYBEAN", ("#FF5A00", "#FF5A00", "#FFB000", "sweep", "#FF5A00 #FFB000 #FF2000")),
           ("TWA", "1", "ST LOUIS", (_W, _W, "#F01020", "sweep", "#F01020 #FFFFFF #F01020")), ("EASTERN", "1", "SHUTTLE", (_S, _S, "#1070FF", "sweep", "#0A30C0 #40A0FF #0A30C0")),
           ("ASH 1", "HEAVY", "AIRFOIL", ("#201008", "#FF5A10", "#FFB000", "sweep", "#FF2A00 #FF8A10 #FFD060")))


class Livery(Scene):
    """The nearest real airliner flies across the lid and repaints the keyboard in its colors. Then you get its call sign, the way a controller says it."""
    name, tag, accent, needs = "AIRLINES", "the nearest real airliner repaints your keyboard", rgb("#50A8FF"), ("traffic",)
    likes = ("weather",)                                    # for the altimeter setting
    HOLD, PASS = 10.5, 1.8
    TX, TY = (X - 314) / 60, (Y - 78) / 91

    def __init__(self, seed=None):
        super().__init__(seed)
        self.k, self.now, self.old, self.done, self.turn = 99.0, None, np.zeros((N, 3)), [], int(self.rng.integers(len(CLASSIC)))
        self.blind = False

    @classmethod
    def coat(cls, body, belly, stripe, pattern, tail):
        """The whole airplane, nose to the left, laid over the keys: roof, windows, belly, and the tail on the number pad."""
        body, belly, tail = rgb(body), rgb(belly), [rgb(h) for h in tail.split()]
        out = np.where((Y < 140)[:, None], body, belly).astype(float) * np.where(Y < 86, .55, .90)[:, None]
        if stripe:
            out[np.abs(Y - 131) < 6] = rgb(stripe)
        x, y, on = cls.TX, cls.TY, (X > 311) & IS_KEY
        if pattern == "flag":
            n = np.rint(y * 5).astype(int)
            paint_ = np.where((n % 2 == 1)[:, None], tail[1], np.where((x < .5)[:, None], tail[2], tail[0]))
        elif pattern == "globe":
            d = np.hypot((x - .48) * 1.1, y - .44)
            paint_ = np.where((d < .34)[:, None], tail[1], tail[0])
        elif pattern == "wedge":
            paint_ = np.where((np.abs(x - .5) < (y - .1) * .75)[:, None], tail[0], tail[1])
        elif pattern == "mosaic":
            paint_ = np.stack(tail)[np.random.default_rng(5).integers(len(tail), size=N)]
        else:
            paint_ = np.stack(tail)[np.clip(((x * .55 + (1 - y) * .75) * len(tail)).astype(int), 0, len(tail) - 1)]
        out[on] = paint_[on]
        return out * IS_KEY[:, None]

    @staticmethod
    def fresh(traffic):
        return traffic.loaded == traffic.airport and traffic.age < 60

    def pick(self, traffic):
        """The closest airliner we have not just shown. If the sky is empty, a legend."""
        self.blind = not self.fresh(traffic)
        for p in () if self.blind else traffic.planes:
            m = re.fullmatch(r"([A-Z]+)(\d\w*)", p["name"])
            code, number = m.groups() if m else ("", "")
            if code in AIR and p["name"] not in self.done:
                self.done = (self.done + [p["name"]])[-6:]
                call, who, *coat = AIR[code]
                return dict(call=call, number=number[:6], who=who, line="", alt=p["alt"], move=(p["rate"] > 300) - (p["rate"] < -300), real=True, coat=self.coat(*coat), tint=rgb(coat[4].split()[0]))
        self.turn = (self.turn + 1) % len(CLASSIC)
        call, number, who, coat = CLASSIC[self.turn]
        self.done = self.done[-2:]
        return dict(call=call, number=number, who=who, line={"CACTUS": "GOT OUT", "SPEEDBIRD": "MACH 2"}.get(call, ""), move=0, real=False, coat=self.coat(*coat), tint=rgb(coat[4].split()[0]))

    def flaps(self, top, bottom, k):
        """A split-flap board: every letter tumbles until it lands."""
        lid, r = np.zeros((LH, LW)), self.rng
        for row, text in enumerate((top, bottom)):
            u = (LW - 6 * len(text) + 1) // 2
            for n, ch in enumerate(text):
                land = .15 + .07 * n + .25 * row
                if k < land and ch != " ":
                    ch = "ABCDEFGHJKLMNPRSTUVXYZ0123456789"[int(r.integers(32))]
                g = sign(ch, need=self.now["real"])          # a real flight, so its call sign may stand there. Legends only with captions on
                stamp(lid, g, u + 6 * n + (5 - g.shape[1]) // 2, 8 * row, 1.0 if k >= land else .5)
        return lid

    def step(self, c):
        t = c.t
        self.k += c.dt
        if self.k > self.HOLD or (self.blind and self.k > 4 and self.fresh(c.feeds.traffic)):     # the live list just arrived: no need to finish the legend
            self.old = self.now["coat"] if self.now else self.old
            self.now, self.k = self.pick(c.feeds.traffic), 0.0
        p, k = self.now, self.k
        if p["real"] and k < 6.2:                           # settled by the time it goes up on the board
            p["line"] = c.feeds.height(p["alt"])
        front = 420 - 470 * k / self.PASS                   # the airplane passes right to left, paint follows it
        new = np.clip((X - front) / 16, 0, 1)
        out = self.old * (1 - new)[:, None] + p["coat"] * new[:, None]
        cabin = (np.abs(Y - 94) < 4) & (X < 311) & IS_KEY
        lit = (.35 + .65 * (noise(X / 3.1, 1, t * .25) > .38)) * (np.arange(N) % 2 == 0)
        out = np.where(cabin[:, None], out * .25 + paint(lit * new, WARM), out)
        fan = (np.hypot(X - 150, (Y - 160) * 1.3) < 27) & IS_KEY
        turn = .5 + .5 * np.cos(np.arctan2(Y - 160, X - 150) * 3 - t * 16)
        out = np.where(fan[:, None], paint(.25 + .75 * turn, p["tint"] * .6 + .4) * new[:, None] + out * (1 - new)[:, None], out)
        out += paint(IS_KEY * gauss(X - front, 20) * (k < self.PASS) * .95, WHITE)
        shine = gauss((X * .8 + Y - t * 210) % 1100 - 200, 42)
        out += paint(shine * .28 * IS_KEY, WHITE)
        blink = t * .95 % 1
        out[IS_KEY & (Y < 70)] = RED * (.10 + .9 * (blink < .16))
        port = X < 200                                      # nose to the left, so the near wing tip is the red one
        out = np.where(~IS_KEY[:, None], np.where(port[:, None], RED, GREEN) * .75 + paint(np.full(N, .8 * (blink < .08)), WHITE), out)
        if k < self.PASS + .5:
            u = 72 - 108 * k / self.PASS
            lid = pose(JET[:, ::-1], u, 3, 0, (0, 0))
            trail = (U > u + 29) * np.exp(-np.maximum(U - u - 29, 0) / 30) * (np.abs(V - 8.4) < 1.6)
            lid += trail * (.35 + .4 * noise(U / 4 + t * 8, V, t * 3)) + (np.random.default_rng(3).random((LH, LW)) > .985) * .35 * (lid < .1)
        elif k < 6.2:
            words = re.split("[|/]", p["call"])
            lid = self.flaps(*(words if len(words) == 2 else (p["call"], p["number"])), k - self.PASS - .5)
        else:
            two = len(re.split("[|/]", p["call"])) == 2
            lid = self.flaps(p["who"], p["number"] if two else p["line"], k - 6.2)
            if p["move"] and not two:                       # climbing or on the way down
                lid = np.maximum(lid, ((np.abs(U - 52) <= (V - 9 if p["move"] > 0 else 13 - V)) & (V >= 9) & (V <= 13)) * .9)
        self.info = f"{p['call'].replace('|', ' ').replace('/', '')} {p['number']}, {p['who'].title()}" + (f", {p['line']}" if p["line"] else "") + ("" if p["real"] else "  (a legend, between the real ones)")
        return out, lid


TEAMS = (Livery,)
