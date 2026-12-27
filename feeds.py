"""Live data for scenes. Each feed sleeps until a scene that needs it is on screen."""
import ctypes as C
import json
import math
import threading
import time
import urllib.request
from collections import deque

AIRPORTS = dict(ALB=(42.748, -73.803), ATL=(33.637, -84.428), BDL=(41.939, -72.683), BOS=(42.364, -71.005),
                DEN=(39.862, -104.673), DFW=(32.897, -97.038), EWR=(40.692, -74.169), ISP=(40.795, -73.100),
                JFK=(40.640, -73.779), LAS=(36.080, -115.152), LAX=(33.943, -118.408), LGA=(40.777, -73.873),
                MIA=(25.793, -80.291), ORD=(41.979, -87.905), SFO=(37.619, -122.375), SWF=(41.504, -74.105),
                SYR=(43.111, -76.106))
RANGE_NM = 60


def get_json(url, timeout=6):
    req = urllib.request.Request(url, headers={"User-Agent": "led-lights/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read(4_000_000))


class Feed(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.wanted, self.error, self.at = threading.Event(), "", 0.0

    @property
    def age(self):
        return time.monotonic() - self.at if self.at else 1e9

    def rest(self, secs):
        """Wait between requests, but not once the scene is gone."""
        end = time.monotonic() + secs
        while self.wanted.is_set() and time.monotonic() < end:
            time.sleep(.5)

    def run(self):
        wait = 1
        while True:
            self.wanted.wait()
            try:
                self.work()
                self.error, wait = "", 1
            except Exception as e:                      # network or device trouble: say so, back off, retry
                self.error = f"{type(self).__name__.lower()}: {type(e).__name__}"
                time.sleep(wait)
                wait = min(wait * 2, 30)


class Traffic(Feed):
    """Real aircraft from adsb.lol. Asks only about the chosen airport, never about this computer's location."""

    def __init__(self):
        super().__init__()
        self.airport, self.loaded, self.planes = "JFK", "", []

    def work(self):
        code = self.airport
        lat0, lon0 = AIRPORTS[code]
        rows = get_json(f"https://api.adsb.lol/v2/point/{lat0}/{lon0}/{RANGE_NM}").get("ac") or []
        now, out = time.monotonic(), []
        for a in rows:
            lat, lon, alt = a.get("lat"), a.get("lon"), a.get("alt_baro")
            if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)) or alt in (None, "ground"):
                continue
            tr = math.radians(a.get("track") or 0)
            gs = (a.get("gs") or 0) / 3600
            out.append(dict(x=(lon - lon0) * 60 * math.cos(math.radians(lat0)), y=(lat - lat0) * 60, vx=gs * math.sin(tr),
                            vy=gs * math.cos(tr), t=now - min(float(a.get("seen_pos") or 0), 30), alt=int(alt), rate=a.get("baro_rate") or 0,
                            name=str(a.get("flight") or a.get("r") or a.get("hex") or "?").strip()[:8], type=str(a.get("t") or "")[:4],
                            sos=str(a.get("squawk")) in ("7500", "7600", "7700")))
        out.sort(key=lambda p: math.hypot(p["x"], p["y"]))
        self.planes, self.loaded, self.at = out[:40], code, now
        for _ in range(20):                             # every 10 s, sooner if the airport changes
            if self.airport != code or not self.wanted.is_set():
                break
            time.sleep(.5)


class Btc(Feed):
    """The Bitcoin price, once a second, from Coinbase's public page for it."""
    PRICE = "https://api.exchange.coinbase.com/products/BTC-USD/"

    def __init__(self):
        super().__init__()
        self.price, self.ticks, self.minutes, self.jolts, self.up = 0.0, deque(maxlen=600), [], 0, True

    def add(self, price):
        self.up = price >= self.price if self.price and price != self.price else self.up
        self.price, self.at = price, time.monotonic()
        self.ticks.append(price)
        p = list(self.ticks)
        if len(p) > 60:                                 # a jolt = a 10 s move far outside its own recent size
            moves = [abs(b - a) for a, b in zip(p[:-10], p[10:])]
            usual = sum(moves[:-10]) / max(len(moves) - 10, 1)
            usual = max(usual, price * 1e-5)
            if moves[-1] > 4 * usual and max(moves[-10:-1]) <= 4 * usual:
                self.jolts += 1

    def work(self):
        self.minutes = [float(r[4]) for r in sorted(get_json(self.PRICE + "candles?granularity=60"))[-60:]]
        self.ticks.clear()                              # a gap in the data is not a price move
        minute = int(time.time() // 60)
        while self.wanted.is_set():
            self.add(float(get_json(self.PRICE + "ticker")["price"]))
            if int(time.time() // 60) != minute:
                minute, self.minutes = int(time.time() // 60), (self.minutes + [self.price])[-60:]
            self.rest(1)


class Planet(Feed):
    """Earthquakes of the last day (USGS) and where the space station is. The same question from everybody: nothing about us."""
    QUAKES = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson"
    STATION = "https://api.wheretheiss.at/v1/satellites/25544"

    def __init__(self):
        super().__init__()
        self.quakes, self.station, self.due = [], None, 0.0

    def work(self):
        if time.monotonic() >= self.due:
            out = []
            for f in get_json(self.QUAKES).get("features") or []:
                p, spot = f.get("properties") or {}, (f.get("geometry") or {}).get("coordinates") or ()
                if isinstance(p.get("mag"), (int, float)) and isinstance(p.get("time"), (int, float)) and len(spot) == 3:
                    out.append(dict(mag=float(p["mag"]), at=p["time"] / 1000, lon=float(spot[0]), lat=float(spot[1]), deep=float(spot[2] or 0),
                                    place=str(p.get("place") or "").rpartition(" of ")[2].rpartition(", ")[2][:24]))
            self.quakes, self.due = sorted(out, key=lambda q: q["at"])[-160:], time.monotonic() + 300
        a = get_json(self.STATION)
        time.sleep(1.2)
        b = get_json(self.STATION)                          # two looks tell which way it is going
        self.station = float(b["latitude"]), float(b["longitude"]), float(b["latitude"]) >= float(a["latitude"]), float(b["timestamp"])
        self.at = time.monotonic()
        self.rest(60)


class Weather(Feed):
    """The official airport report (METAR) for the airport chosen in the panel, never for this computer's location."""

    def __init__(self):
        super().__init__()
        self.airport, self.loaded, self.now = "JFK", "", None

    @staticmethod
    def read(m):
        """Just the parts we draw, whatever is missing or odd."""
        num = lambda k, d=0.0: float(m[k]) if isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool) else d
        sky = [(str(c.get("cover")), c.get("base") or 0) for c in m.get("clouds") or [] if isinstance(c, dict)]
        see = str(m.get("visib") or "10").rstrip("+")
        return dict(temp=num("temp", None), dew=num("dewp", None), wdir=num("wdir", -1.0), wind=num("wspd"), gust=num("wgst"), wx=str(m.get("wxString") or ""),
                    see=float(see) if see.replace(".", "", 1).isdigit() else 10.0, sky=sky, cat=str(m.get("fltCat") or "VFR"),
                    at=num("obsTime"), qnh=num("altim", None))

    def work(self):
        code = self.airport
        rows = get_json(f"https://aviationweather.gov/api/data/metar?ids=K{code}&format=json", 12)
        if not rows:
            raise ValueError("no report")
        self.now, self.loaded, self.at = self.read(rows[0]), code, time.monotonic()
        for _ in range(480):                                # every 4 minutes, sooner if the airport changes
            if self.airport != code or not self.wanted.is_set():
                break
            time.sleep(.5)


class Chain(Feed):
    """Bitcoin blocks as they are found, from mempool.space."""
    API = "https://mempool.space/api"

    def __init__(self):
        super().__init__()
        self.blocks, self.found = [], 0                     # newest first; how many arrived while we watched

    def work(self):
        tip = int(get_json(self.API + "/blocks/tip/height"))
        if not self.blocks or tip != self.blocks[0]["height"]:
            old, new = self.blocks, []
            for b in get_json(self.API + "/v1/blocks"):
                x = b.get("extras") or {}
                new.append(dict(height=int(b["height"]), at=float(b["timestamp"]), tx=int(b.get("tx_count") or 0), btc=float(x.get("reward") or 0) / 1e8,
                                pool=str((x.get("pool") or {}).get("name") or "?")[:16], id=str(b.get("id") or "")))
            self.blocks = new[:15]
            self.found += bool(old and new and new[0]["height"] > old[0]["height"])
        self.at = time.monotonic()
        self.rest(15)


class Space(Feed):
    """How active the northern lights are: the Kp index and the solar wind, from NOAA."""
    API = "https://services.swpc.noaa.gov/products/"

    def __init__(self):
        super().__init__()
        self.kp, self.wind = 0.0, 0.0

    def work(self):
        self.kp = float(get_json(self.API + "noaa-planetary-k-index.json")[-1]["Kp"])
        self.wind = float(get_json(self.API + "summary/solar-wind-speed.json")[0]["proton_speed"])
        self.at = time.monotonic()
        self.rest(600)


class Load(Feed):
    """CPU load, and what the graphics card says about itself."""

    def __init__(self):
        super().__init__()
        self.cpu = self.gpu = self.watts = 0.0
        self.gpu_c, self.cpu_c, self.nv = 0, 0, None

    def work(self):
        import psutil
        if self.nv is None:
            nv, h = C.WinDLL(r"C:\Windows\System32\nvml.dll"), C.c_void_p()
            if nv.nvmlInit_v2() or nv.nvmlDeviceGetHandleByIndex_v2(0, C.byref(h)):
                raise OSError("nvml")
            limit = C.c_uint()
            nv.nvmlDeviceGetEnforcedPowerLimit(h, C.byref(limit))
            self.nv, self.h, self.limit = nv, h, max(limit.value, 1)
        v = C.c_uint()
        self.nv.nvmlDeviceGetPowerUsage(self.h, C.byref(v))
        self.watts, self.gpu = v.value / 1000, min(v.value / self.limit, 1)
        self.nv.nvmlDeviceGetTemperature(self.h, 0, C.byref(v))
        self.gpu_c, self.cpu = v.value, psutil.cpu_percent() / 100
        self.at = time.monotonic()
        time.sleep(.25)


class Feeds:
    def __init__(self):
        self.traffic, self.btc, self.load = Traffic(), Btc(), Load()
        self.planet, self.weather, self.chain, self.space = Planet(), Weather(), Chain(), Space()

    def all(self):
        return dict(traffic=self.traffic, btc=self.btc, load=self.load, planet=self.planet, weather=self.weather, chain=self.chain, space=self.space)

    def start(self):
        for f in self.all().values():
            f.start()

    def height(self, alt):
        """Airplanes send their altitude uncorrected. Read it like a radar scope does: local altimeter below 18,000 feet, flight levels above."""
        w = self.weather
        if alt >= 18000:
            return f"FL{alt // 100}"
        if w.now and w.now["qnh"] and w.loaded == self.traffic.airport and w.age < 7200:
            alt -= 145366.45 * (1 - (w.now["qnh"] / 1013.25) ** .190284)
        return f"{max(round(alt / 100), 0) * 100:,}"

    def want(self, names):
        for n, f in self.all().items():
            (f.wanted.set if n in names else f.wanted.clear)()
