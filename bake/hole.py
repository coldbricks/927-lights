"""EVENT HORIZON. Light rays bent by a real black hole (the Schwarzschild metric), traced backward from every light.
The disk orbits at the speed gravity demands: the side coming at you is brighter and bluer. Then you fall in."""
from studio import *

SECS = 57
#        t     r    height deg, around deg, roll deg
PATH = [(0, 21.0, 5.0, 0, 5), (12, 16.0, 6.5, 32, 2), (21, 13.5, 24, 62, -7), (28, 11.0, 15, 92, -4), (33, 8.6, 2.0, 116, 3), (37, 6.8, -7, 138, 9),
        (41, 4.4, -13, 172, 14), (43.4, 2.7, -12, 205, 16), (44.8, 1.75, -8, 235, 12), (45.8, 1.22, -3, 265, 8), (46.3, 1.16, 1, 280, 6),
        (47.0, 1.5, 3, 296, 5), (48.0, 3.4, 4, 316, 4), (50.0, 9.5, 5, 336, 4), (53, 17.0, 5, 350, 5), (57, 21.0, 5.0, 360, 5)]
_t = np.arange(0, SECS, .02)
_w = np.exp(-(np.arange(-120, 121) * .02 / .8) ** 2)
_p = []
for c in range(1, 5):
    v = np.interp(_t, [k[0] for k in PATH], [math.log(k[c] - .9) if c == 1 else k[c] for k in PATH])
    lap = 360 if c == 3 else 0
    v = np.convolve(np.r_[v[-120:] - lap, v, v[:120] + lap], _w / _w.sum(), "valid")
    _p.append(np.exp(v) + .9 if c == 1 else np.radians(v))
CAM = torch.tensor(np.stack(_p, 1), dtype=torch.float32, device=D)
GAS = [(0, "#120000"), (.30, "#8A0E00"), (.52, "#FF3A00"), (.78, "#FF8A18"), (1.05, "#FFD070"), (1.35, "#FFF4E0"), (1.8, "#A8C8FF")]
IN, OUT = 2.7, 12.5


def disk(x, y, r, t, g_):
    """Hot gas in streaks. Inner rings lap the outer ones, so two copies fade over each other before either winds up."""
    a, w = torch.atan2(y, x), 5.2 * torch.sqrt(.5 / r ** 3)
    streak = 0
    for k in (0.0, .5):
        age = (t / 12 + k).frac() * 12
        b = a - w * (age - 6)
        f = n2(torch.cos(b) * r * .055 + r * .045, torch.sin(b) * r * .055 + k, r * .10 + .2, 1) * .55 + n2(torch.cos(b) * .07 + r * .16, torch.sin(b) * .07 + .5, r * .30 + k, 3) * .45
        streak = streak + f * (1 - (2 * (t / 12 + k).frac() - 1).abs())
    streak = smooth(streak, .36, .66)
    edge = smooth(r, IN, IN + .5) * smooth(-r, -OUT, -OUT * .66)
    heat = (r / 3.2) ** -.72 * g_
    light = (r / 3.2) ** -1.15 * g_ ** 2.6 * (.20 + 1.35 * streak)
    return ramp(heat, GAS) * (light * edge)[:, None] * 2.3, (edge * (.35 + .6 * streak)).clamp(0, .97)


def space(d, t):
    """The sky behind it: stars and a violet river of the galaxy, both bent by the hole."""
    az, el = torch.atan2(d[:, 1], d[:, 0]), torch.asin(d[:, 2].clamp(-1, 1))
    v = d[:, 2] * .80 + d[:, 0] * .45 - d[:, 1] * .25
    n = tex(noises(), d * .42 + .3)
    band = bump(v + (n[:, 0] - .5) * .5, .34) * (.25 + 1.3 * smooth(n[:, 1], .40, .75))
    c = band[:, None] * mix(rgb("#2038FF"), rgb("#C030E0"), smooth(n[:, 2], .35, .7)[:, None]) * .62
    s, who = stars(az * 5.4, el * 6, 2.0, .16, .5, t)
    return c + (s * 2.6)[:, None] * mix(rgb("#90B4FF"), rgb("#FFE8D0"), who[:, None])


def trace(p, t, focal, steps=300):
    i = (t / .02) % len(CAM)
    a = i.long()
    r0, el, az, roll = mix(CAM[a % len(CAM)], torch.where((a + 1 >= len(CAM))[:, None], CAM[0] + torch.tensor([0, 0, TAU, 0], device=D), CAM[(a + 1) % len(CAM)]), (i - a)[:, None]).unbind(-1)
    out_ = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)
    right = torch.stack([-torch.sin(az), torch.cos(az), 0 * az], -1)
    up = torch.linalg.cross(right, -out_)
    up = up * torch.sign(up[:, 2:3] + 1e-6)
    cr, sr = torch.cos(roll)[:, None], torch.sin(roll)[:, None]
    n = unit(-out_ + (right * cr + up * sr) * (p[:, :1] * focal) + (up * cr - right * sr) * (p[:, 1:] * focal))
    nr = (n * out_).sum(-1, keepdim=True)                   # what a hovering observer calls straight is not straight on the map
    v = nr * out_ + (n - nr * out_) / torch.sqrt(1 - 1 / r0)[:, None]
    x = out_ * r0[:, None]
    h2 = (torch.linalg.cross(x, v) ** 2).sum(-1, keepdim=True)
    lz = -(x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0])           # the photon really travels the other way
    blue = (1 / torch.sqrt(1 - 1 / r0)).clamp_max(1.7)
    total, who = torch.zeros_like(x), torch.arange(len(t), device=D)
    light, clear, r = torch.zeros_like(x), torch.ones_like(t), r0.clone()
    for k in range(steps):
        dt = (.055 * r).clamp(.012, 1.6)[:, None]
        r2 = (x * x).sum(-1, keepdim=True)
        v = v - 1.5 * h2 * x / r2 ** 2.5 * dt / 2
        x1 = x + v * dt
        r2 = (x1 * x1).sum(-1, keepdim=True)
        v = v - 1.5 * h2 * x1 / r2 ** 2.5 * dt / 2
        cross = x[:, 2] * x1[:, 2] < 0
        if cross.any():
            f = x[:, 2] / (x[:, 2] - x1[:, 2] + 1e-9)
            q = x + (x1 - x) * f[:, None]
            rq = torch.hypot(q[:, 0], q[:, 1]).clamp_min(1.6)
            g_ = (torch.sqrt((1 - 1.5 / rq).clamp_min(.02)) / (1 - torch.sqrt(.5 / rq ** 3) * lz).clamp_min(.25) * blue).clamp(.15, 2.4)
            c, al = disk(q[:, 0], q[:, 1], rq, t, g_)
            hit = cross & (rq > IN) & (rq < OUT)
            light = light + c * (clear * hit)[:, None]
            clear = clear * (1 - al * hit)
        x, r = x1, r2[:, 0].sqrt()
        if k % 12 == 11 or k == steps - 1:                  # rays that fell in or got away are done: stop paying for them
            away = (r > 30) & ((x * v).sum(-1) > 0) & ((x[:, 2] * v[:, 2] > 0) | (r > 60))
            done = (r < 1.02) | away | (clear < .02) | (k == steps - 1)
            d = done.nonzero()[:, 0]
            if len(d):
                total[who[d]] = light[d] + space(unit(v[d]), t[d]) * (clear[d] * (r[d] > 6))[:, None]
                s = (~done).nonzero()[:, 0]
                if not len(s):
                    break
                x, v, r, light, clear, h2, lz, blue, t, who = (q[s] for q in (x, v, r, light, clear, h2, lz, blue, t, who))
    return total


def keys(p, t):
    return trace(p, t, .265)


def lid(p, t):
    return (trace(p, t, .222) * torch.tensor([.45, .42, .13], device=D)).sum(-1) ** 1.25 * .95


if __name__ == "__main__":
    if "still" in sys.argv:
        t0 = time.perf_counter()
        for n, t in enumerate((2, 14, 22, 33, 40, 44)):
            still(f"{sys.argv[2]}/hole_k{n}.png", keys, t, (3.3, 1.15), 480)
            still(f"{sys.argv[2]}/hole_l{n}.png", lid, t, (4.5, 1.0), 480, gray=True)
        print("stills", round(time.perf_counter() - t0, 1))
    else:
        shoot("hole", SECS, keys, lid, spp=72, lspp=36, batch=40)
