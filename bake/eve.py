"""CHRISTMAS EVE. A tree full of old-fashioned colored bulbs, filmed through a fast lens. The focus drifts: sharp points
melt into big soft discs of color and back. Snow falls in front. Every light goes through a real thin-lens blur."""
from studio import *

SECS = 72
rng = np.random.default_rng(1224)
COL = [rgb(h) for h in ("#FF1008", "#FF5A00", "#FFB400", "#10E030", "#1040FF", "#FF1478", "#FFD890")]
_n = 150
_h = rng.random(_n) ** .72                                  # more lights near the bottom of the tree
_a = np.arange(_n) * 2.39996 + rng.normal(0, .25, _n)
_r = (1 - _h) * 4.6 + .25
BULB = torch.tensor(np.stack([_r * np.cos(_a), -2.7 + _h * 6.2, _r * np.sin(_a) * .8], 1), dtype=torch.float32, device=D)
KIND = torch.tensor(rng.choice(7, _n, p=[.18, .08, .13, .25, .22, .07, .07]), device=D)
TINT = torch.stack(COL)[KIND]
RATE = torch.tensor(np.round(rng.uniform(2, 13, _n)), dtype=torch.float32, device=D)
PHASE = torch.tensor(rng.random(_n) * TAU, dtype=torch.float32, device=D)
_f = 90
FLAKE = torch.tensor(np.stack([rng.uniform(-1, 1, _f), rng.random(_f), rng.uniform(1.6, 9.5, _f)], 1), dtype=torch.float32, device=D)     # x, start of the fall, distance
DRIFT = torch.tensor(np.stack([np.round(rng.uniform(4, 9, _f)), np.round(rng.uniform(1, 4, _f)), rng.random(_f) * TAU, rng.uniform(.04, .16, _f)], 1), dtype=torch.float32, device=D)
#        time, focus distance, camera distance, camera height, look height, pan
SHOT = [(0, 3.2, 7.2, .1, .1, .0), (9, 7.4, 7.2, .1, .1, .1), (17, 7.6, 6.2, .4, .5, .4), (26, 3.7, 5.4, .2, .3, .2), (36, 3.3, 5.0, -.4, -.3, -.4), (45, 6.0, 6.0, -.2, .0, -.3),
        (53, 8.6, 9.0, .3, .4, .0), (62, 5.0, 8.4, .3, .3, .1), (72, 3.2, 7.2, .1, .1, .0)]
_t = np.arange(0, SECS, .02)
_w = np.exp(-(np.arange(-150, 151) * .02 / 1.2) ** 2)
CAM = torch.tensor(np.stack([np.convolve(np.r_[v[-150:], v, v[:150]], _w / _w.sum(), "valid") for v in (np.interp(_t, [s[0] for s in SHOT], [s[k] for s in SHOT]) for k in range(1, 6))], 1), dtype=torch.float32, device=D)


def scene(t, focal, sharp, lens_):
    """Everything the lens sees at one moment: positions, blur sizes, colors. Units are the light coordinates."""
    focus, far, high, aim, pan = CAM[int(t / .02) % len(CAM)]
    a = TAU * t / SECS                                      # the tree turns once
    c, s = math.cos(a), math.sin(a)
    x, y, z = BULB[:, 0] * c - BULB[:, 2] * s, BULB[:, 1], BULB[:, 0] * s + BULB[:, 2] * c
    depth = far - z
    px, py = (x - pan) / depth * focal, (y - high) / depth * focal + (high - aim) * .2
    blur = lens_ * (1 / depth - 1 / focus).abs() * focal
    size = torch.sqrt((sharp * 7 / depth) ** 2 + blur ** 2)
    glow = .70 + .30 * torch.sin(TAU * RATE * t / SECS + PHASE)
    behind = 1 - .72 * smooth(-z, .3, 3.4)                  # needles hide the far side
    pts = [(px, py, size, blur / size, TINT * (glow * behind)[:, None], torch.ones_like(px))]
    fall = (FLAKE[:, 1] + DRIFT[:, 0] * t / SECS).frac()
    fz = FLAKE[:, 2]
    fx = (FLAKE[:, 0] + DRIFT[:, 3] * torch.sin(TAU * DRIFT[:, 1] * t / SECS + DRIFT[:, 2])) * 5.2 * fz / focal
    fy = (1 - 2 * fall) * 1.9 * fz / focal
    fb = lens_ * (1 / fz - 1 / focus).abs() * focal
    fs = torch.sqrt((sharp * 2.6 / fz) ** 2 + fb ** 2)
    pts.append((fx / fz * focal, fy / fz * focal, fs, fb / fs, torch.tensor([.55, .70, 1.0], device=D).expand(_f, 3) * .17, torch.zeros(_f, device=D)))
    return [torch.cat(q) for q in zip(*pts)]


def see(P, t, focal, sharp, lens_, gain):
    """Add up every disc over every sample point. Out-of-focus light spreads: same energy, bigger disc, with the bright rim real lenses have."""
    px, py, size, soft, col, bulb = scene(t, focal, sharp, lens_)
    d = torch.hypot(P[:, 0:1] - px[None], P[:, 1:2] - py[None]) / size[None]
    disc = smooth(-d, -1.10, -.90) * (.72 + .45 * smooth(d, .55, .95))
    core = torch.exp(-(d * 1.15) ** 2)
    a = core + (disc - core) * smooth(soft, .55, .95)[None]
    amp = gain * (sharp / size) ** 1.15 * smooth(size, 0, .02)
    halo = .055 * torch.exp(-torch.hypot(P[:, 0:1] - px[None], P[:, 1:2] - py[None]) / .22) * bulb[None]
    w = (a * amp[None] + halo).clamp_min(1e-6)
    return ((w ** 3) @ (col.clamp_min(1e-5) ** 3)) ** (1 / 3)      # the strongest color wins; plain adding turns a full tree white


def film(points, size, spp, focal, sharp, lens_, gain):
    T = SECS * FPS
    out = torch.zeros(T, len(points), 3, device=D)
    size = size if torch.is_tensor(size) else torch.full((len(points),), size, device=D)
    for f in range(T):
        P = points[:, None] + (torch.rand(len(points), spp, 2, device=D) * 2 - 1) * size[:, None, None]
        out[f] = see(P.reshape(-1, 2), f / FPS, focal, sharp, lens_, gain).reshape(len(points), spp, 3).mean(1)
    return out


def film_level(spp, how, at=(-.15, -.10)):
    """The lid once more, level with the laptop: the tree stands up straight, and the slanted banner is the window you see it through."""
    L = torch.zeros(SECS * FPS, len(LEVEL), 3, device=D)
    for f in range(len(L)):
        L[f] = see(level_rays(1, spp, at)[0].reshape(-1, 2), f / FPS, **how).reshape(len(LEVEL), spp, 3).mean(1)
    return L


KEY = dict(focal=4.6, sharp=.14, lens_=1.05, gain=2.3)
TOP = dict(focal=5.4, sharp=.055, lens_=.80, gain=1.5)

if __name__ == "__main__":
    t0 = time.perf_counter()
    if len(sys.argv) > 1 and sys.argv[1] == "still":
        for n, t in enumerate((1, 9, 17, 26, 45, 53)):
            still(f"{sys.argv[2]}/eve_k{n}.png", lambda p, tt: torch.cat([see(q, t, **KEY) for q in p.split(20000)]), t, (3.4, 1.2), 480)
            still(f"{sys.argv[2]}/eve_l{n}.png", lambda p, tt: torch.cat([see(q, t, **TOP) for q in p.split(20000)]).mean(-1), t, (4.5, 1.0), 480, gray=True)
        print("stills", round(time.perf_counter() - t0, 1))
    elif "level" in sys.argv:
        finish_level("eve", film_level(24, TOP) @ torch.tensor([.36, .40, .24], device=D) * 1.25, look=dict(lid_power=1.15, lid_gain=3.0))
        print("eve level:", round(time.perf_counter() - t0, 1), "s")
    else:
        K = film(KEYS, KSIZE, 40, **KEY)
        L = film(LID, LSIZE, 12, **TOP) @ torch.tensor([.36, .40, .24], device=D)
        finish("eve", vivid(K, 1.25), L * 1.25, burn=11.0, look=dict(sat=1.7, power=1.4, gain=1.75, lid_power=1.15, lid_gain=3.0))
        print("eve:", round(time.perf_counter() - t0, 1), "s")
