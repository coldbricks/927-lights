"""Offline preview: renders every scene to one PNG without touching the hardware.

python sheet.py out.png [scene ...]           the lid straightened out, as the panel shows it
python sheet.py --level out.png [scene ...]   level with the laptop, the lid where it really is
"""
import sys, math, types
import numpy as np
from PIL import Image, ImageDraw
from lights import geometry as g
from lights.inputs import Analyzer
from lights.shows import SCENES
from lights.shows.base import KeyRings
from lights.feeds import Feeds
S = 1.55
LAY = g.panel_layout()


CLOCK = 1798146000.0                                # the pretend time: Christmas Eve 2026, 21:00 UTC


def draw(rgb, lid, label, level=False):
    im = Image.new("RGB", (640, 520), (8, 12, 18)); d = ImageDraw.Draw(im)
    c = (np.clip(rgb, 0, 1) * 255).astype(int)
    for k in LAY["keys"]:
        x, y, w, h = k["x"] * S, k["y"] * S - 60, k["w"] * S, k["h"] * S
        d.rounded_rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 3, fill=tuple(c[k["i"]]))
    for b in LAY["bar"]:
        x, y = b["x"] * S, 8 if b["y"] < 145 else 232
        x = {0: 10, 6: 70}.get(b["x"], {394: 560, 400: 618}.get(b["x"], x)); 
        if b["y"] in (6, 284): y = 40 if b["y"] == 6 else 200
        d.rectangle([x - 14, y - 4, x + 14, y + 4], fill=tuple(c[b["i"]]))
    L = (np.clip(lid, 0, 1) * 255).astype(int)
    for u, v in LAY["lid"]:
        q = L[v, u]; x, y, r = (150 + (u - v) * 4.7, 262 + (u + v) * 4.7 * g.RISE, 2.6) if level else (24 + u * 8.8, 280 + v * 12, 3.6)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(max(q, 16),) * 3)
    d.text((14, 490), label, fill=(246, 182, 52)); return im


def demo_feeds():
    """Made-up live data, for previews and tests. Its threads never start, so no network."""
    f, r = Feeds(), np.random.default_rng(3)
    walk = 47000 + np.cumsum(r.normal(0, 30, 700))
    f.btc.minutes, f.btc.price = [float(v) for v in walk[:60]], float(walk[59])
    f.path, f.n = walk[60:], 0
    f.planet.quakes = [dict(mag=float(2.5 + r.exponential(.9)), at=CLOCK - 3600 * float(h), lon=float(lon + r.normal(0, 4)), lat=float(lat + r.normal(0, 4)), deep=float(d), place=p)
                       for h, (lon, lat, d, p) in zip(np.linspace(23, .5, 24), [(142, 38, 40, "Japan"), (-72, -33, 60, "Chile"), (-152, 60, 90, "Alaska"), (122, -8, 400, "Indonesia"),
                                                                                (28, 38, 10, "Turkey"), (-118, 35, 9, "California"), (178, -18, 560, "Fiji"), (-90, 14, 30, "Guatemala")] * 3)]
    f.planet.station = 10.3, 39.1, True, CLOCK - 700.0
    f.weather.now = dict(temp=3.0, dew=2.0, wdir=290.0, wind=18.0, gust=31.0, wx="+TSRA", see=3.0, sky=[("SCT", 1200), ("BKN", 2500)], cat="MVFR", at=CLOCK - 900.0, qnh=1009.0)
    f.chain.blocks = [dict(height=981472 - n, at=CLOCK - 60.0 - 560 * n, tx=3300 + 31 * n, btc=3.18, pool=("Foundry USA", "AntPool", "ViaBTC", "F2Pool")[n % 4],
                           id="".join(r.choice(list("0123456789abcdef"), 64))) for n in range(15)]
    f.space.kp, f.space.wind = 5.3, 641.0
    return f


def demo_tick(f, t):
    import time
    now = time.monotonic()
    b, l, q = f.btc, f.load, f.traffic
    if int(t) >= f.n:
        b.price, f.n = float(f.path[f.n % 600]), f.n + 1
    b.at = l.at = q.at = f.planet.at = f.weather.at = f.chain.at = f.space.at = now
    f.weather.loaded, f.chain.found = f.weather.airport, int(t // 25)
    b.jolts = int(t // 6)
    l.cpu, l.gpu = .5 + .5 * math.sin(t * .9), .5 + .48 * math.sin(t * .5)
    l.watts, l.cpu_c, l.gpu_c = 175 * l.gpu, int(50 + 45 * l.cpu), int(45 + 30 * l.gpu)
    q.loaded = q.airport
    q.planes = [dict(x=a, y=b2, vx=.1, vy=.05, t=now - t, alt=alt, rate=rate, name=nm, type="B738", sos=False)
                for a, b2, alt, rate, nm in ((-40, 25, 36000, 0, "DAL42"), (12, -14, 4200, -900, "JBU917"), (30, 20, 9000, 1500, "N1N4LY"), (-15, -5, 11000, 0, "UPS1013"))]


def run(name, at, seed=4, level=False):
    sc, an, rings, out = SCENES[name](seed), Analyzer(), KeyRings(), []
    r = np.random.default_rng(1); dt = .01; fd = demo_feeds()
    for n in range(int(max(at) / dt) + 1):
        t = n * dt
        if sc.audio:
            tt = t + np.arange(480) / 48000; b = tt % .5
            an.feed((.5 * np.sin(2 * math.pi * 55 * b) * np.exp(-b / .12) + .05 * np.sin(2 * math.pi * 440 * tt) + .03 * r.normal(size=480)).astype(np.float32))
        demo_tick(fd, t)
        hits = [int(r.integers(22, 90))] if name == "shock" and n % 14 == 0 else []
        c = types.SimpleNamespace(t=t, dt=dt, real=dt, audio=an, hits=hits, held=set(), feeds=fd, text="COLDBRICKS", mouse=None, clock=CLOCK + t, level=level)
        f = sc.step(c)
        if getattr(sc, "rings", False) is True: f = rings.apply(c, *f, sc.accent)
        if any(abs(t - a) < dt / 2 for a in at): out.append(draw(*f, f"{sc.name}  t={t:.2f}", level))
    return out


if __name__ == "__main__":
    T = dict(approach=(.25, 3.0, 8.2), radar=(3, 5, 7), inferno=(1, 2, 3), warp=(3, 7.1, 9), storm=(1.22, 1.5, 3), boom=(2.02, 2.12, 2.4), shock=(.5, 1.5, 3), bricks=(3.2, 4.4, 5.6),
             traffic=(4, 6, 9), tape=(3, 6.2, 12), redline=(1.7, 3.5, 6), kitt=(.4, 1.1, 2.02), snake=(3, 10, 22), pong=(1.5, 4, 9),
             finally1=(2.6, 3.6, 13.2), grid=(1, 2.4, 4), hole=(6, 13, 15.4), deepsea=(4, 23, 25.5),
             alive=(1, 4, 27), plasma=(2, 4, 6), quantum=(3, 9, 15), liquid=(2, 6, 10), burner=(1, 4, 7), horizon=(3, 9, 16), wall=(3, 7.2, 11), trick=(10, 25, 45),
             liftoff=(8, 13, 24.6), wopr=(6.5, 17, 34), gate=(9.5, 17.2, 21.6), dragon=(3, 15.4, 17.5), volcano=(11, 14, 27), bullet=(4, 11, 16.6), hologram=(11, 17.2, 41),
             santa=(6, 14, 33.5), outrun=(2.02, 5, 9), shatter=(2.04, 2.12, 2.45), earth=(4, 10, 18), sky=(4, 7, 16), block=(3, 6.5, 16), aurora=(4, 18, 31), doom=(2.4, 9.6, 14.95),
             chomp=(3, 9, 14), rush=(3, 11, 17),
             ash=(5, 13, 18), tailstrike=(6.4, 8.2, 20), milehigh=(5, 12, 17), 
             livery=(.9, 3.6, 24.6), combo=(8, 13, 24), stage=(3.1, 6.02, 9.3), slots=(3.7, 14.5, 25), midnight=(4, 19.5, 29), squeeze=(6, 9, 16),
             above=(8, 21, 44), event=(10, 26, 40), lake=(6, 22, 45), orbit=(16, 24, 46), diamond=(4, 15, 30), powder=(2.6, 11.2, 37), jupiter=(8, 17, 28), nebula=(10, 24, 50),
             cruise=(3, 17.2, 50.9), eve=(9, 17, 53), koi=(14, 38, 50), totality=(14, 26.8, 34), chrome=(8, 14, 60), prism=(12, 24.6, 42), slit=(4, 36, 66), neon=(3, 7.4, 40), soap=(12, 28, 43))
    T |= dict(baldmountain=(4, 55, 80.3), towerlights=(1.2, 33.4, 70), graveyardcab=(26, 60.2, 77), amradio=(6, 17, 46), fmradio=(12, 50, 92), modulation=(16, 60, 74), harmony=(9, 52, 88))
    T |= dict(qrst=(4.6, 20, 47), brainwaves=(18, 52.3, 80), emg=(18.55, 54, 66), stubbedtoe=(11.44, 13.3, 36), eightdifficult=(9, 58.1, 81), champagneroom=(11, 47, 92))
    T |= dict(rollerparty=(10, 52, 80), backlightsback=(11.8, 23.3, 34), dabaui=(4, 21, 44), glowglow=(2, 16, 40), bowlingalley=(2.6, 5, 45), ticket847=(8, 40, 75), y2k=(24, 33.6, 40), blackout77=(6, 14.3, 48),
              hostoutage=(20, 40, 71), uvb76=(4, 30, 70), redsprite=(9.45, 20.7, 23), greenflash=(20, 46, 50.4))
    T |= dict(snowday=(9, 17.5, 66.8), mathtest=(11, 31.6, 68), copyroom=(2.6, 9.4, 27.4), firealarm=(4, 12.01, 24.02), phantomjam=(18, 33, 51), motelpool=(12, 47.1, 72), dialup=(10, 13.4, 40),
              popcorn=(23.6, 34, 40.2), laundromat=(8, 27.7, 55), redeye=(34.12, 74, 96))
    T |= dict(loadin=(8, 15.5, 58), houselights=(22, 50, 66.3), channels=(9.3, 30.2, 76), focus=(4.3, 12.8, 61), poweralley=(4.5, 18.5, 32.5), soundcheck=(2.78, 13.25, 57.45),
              halfhour=(10, 75, 135), ghostlight=(10, 57, 80))
    T |= dict(beams=(2.9, 9.5, 20.9), lasers=(5.6, 12, 16.9), blinders=(4.3, 5.05, 21), parcans=(1.6, 10.9, 20.2), atomic=(2.95, 9.3, 15.52), wristbands=(2, 33, 51.8), pyramid=(4.2, 12.6, 21.3),
              phones=(9, 14.3, 25), drop=(23, 29.8, 34.1), desk=(2.9, 7.75, 14.2), b747=(1.8, 2.05, 2.48), twa=(5.2, 10.48, 64), g450=(1.02, 1.66, 30.75))
    T |= dict(wheel=(5, 50, 140), embers=(6, 36, 60), ruby=(5, 38, 60), cherenkov=(3, 30, 60), moon=(20, 70, 120), tubes=(3, 20, 62), lava=(4, 48, 80), dusk=(4, 58, 218), velvet=(4, 45, 80),
              tide=(4, 7, 67), fireflies=(6.5, 12.2, 30.7))
    T |= dict(a320=(.77, .83, 1.3), b737=(1.19, 1.5, 1.95), skyhawk=(1.09, 1.35, 1.6), soup=(1.77, 6.77, 9.3), push=(3.6, 18.9, 40.7))
    level = "--level" in sys.argv; sys.argv = [a for a in sys.argv if a != "--level"]
    names = sys.argv[2:] or [n for n in T if SCENES[n].can_level or not level]; rows = [run(n, T.get(n, (3, 8, 15)), level=level) for n in names]
    sheet = Image.new("RGB", (1920, 520 * len(rows)))
    for y, row in enumerate(rows):
        for x, im in enumerate(row): sheet.paste(im, (640 * x, 520 * y))
    sheet.save(sys.argv[1])
