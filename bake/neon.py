"""NEON RAIN. The keys are a wet street at night: the signs above it, mirrored in the water, torn up by every raindrop.
The rings are real waves, and each ray bounces off the exact slope of the water it hits. The lid is the city."""
from studio import *

SECS, WALK = 60, 20.0                                       # you walk this far down the street; it repeats every 10
rng = np.random.default_rng(77)
ND = 900
DROP = torch.tensor(np.stack([rng.uniform(-4.4, 4.4, ND), rng.uniform(-1.6, 1.6, ND), rng.uniform(0, SECS, ND), rng.uniform(.5, 1.25, ND)], 1), dtype=torch.float32, device=D)
LIFE = 1.9
#        x, width, bottom, top, color, strength, flicker seed
SIGN = [(-3.05, .30, .1, 1.7, "#FF0A6E", 2.3, 0), (-2.25, .20, .5, 2.7, "#00C8FF", 2.0, 0), (-1.50, .34, .0, .9, "#FF5A00", 1.7, 3), (-.72, .16, .7, 3.2, "#8A14FF", 2.6, 0), (.02, .38, .2, 1.3, "#FF0A3C", 2.1, 0),
        (.82, .18, .4, 2.5, "#00FFB4", 1.9, 5), (1.45, .30, .0, 1.1, "#FFB400", 1.7, 0), (2.18, .20, .6, 3.0, "#1450FF", 2.7, 0), (2.92, .32, .2, 1.8, "#FF14C8", 2.2, 7), (3.75, .22, .2, 2.4, "#00DCFF", 1.9, 0),
        (4.45, .30, .1, 1.5, "#FF3000", 2.0, 0), (-4.75, .18, .4, 2.8, "#30FF50", 1.8, 0), (-3.95, .24, .3, 2.0, "#6A20FF", 2.6, 9)]


def slope(p, t):
    """Slope of the water from every ring on it."""
    sx, sy = 9 * torch.cos(p[:, 0] * 2.1 + t * TAU / SECS * 34) * .006, 9 * torch.cos(p[:, 1] * 3.3 - t * TAU / SECS * 41 + p[:, 0]) * .008
    f = int(t[0] * FPS)
    now = f / FPS
    age = (now - DROP[:, 2]) % SECS
    x, y, t0, m = DROP[(age < LIFE + .1).nonzero()[:, 0]].T[:, None]
    a = (t[:, None] - t0) % SECS
    a = torch.where(a > SECS / 2, a - SECS, a).clamp_min(0)
    dx, dy = p[:, :1] - x, (p[:, 1:] - y) * 1.25
    r = torch.hypot(dx, dy).clamp_min(1e-3)
    q = (r - .95 * a) / .105
    amp = 1.5 * m * torch.exp(-q * q) * torch.sin(q * 3.6) * torch.exp(-a / .55) * smooth(a, 0, .06) * smooth(LIFE - a, 0, .3) / (1 + 1.2 * r)
    return sx + (amp * dx / r).sum(1), sy + (amp * dy / r).sum(1)


def buzz(t, seed):
    """Neon with a bad transformer: it dims for an instant now and then. Never all of them."""
    if not seed:
        return torch.ones_like(t)
    return 1 - .55 * smooth(n2(t * .31 + seed * .13, t * 0 + seed * .07, .5, 3), .60, .70)


def signs(x, h, t):
    """The street front: x along it, h up."""
    c = torch.zeros(len(x), 3, device=D)
    for sx, w, lo, hi, col, amp, seed in SIGN:
        away = torch.remainder(x + WALK * t / SECS - sx + 5, 10) - 5
        tube = smooth(w - away.abs(), -.05, .05) * smooth(h, lo - .05, lo + .05) * smooth(hi - h, -.05, .05)
        bars = .55 + .45 * smooth(torch.cos((h - lo) * TAU / .42), -.3, .4)
        c = c + (tube * bars * amp * buzz(t, seed) + .07 * amp * torch.exp(-(away / (w * 2.6)) ** 2) * torch.exp(-(h - (lo + hi) / 2).abs() / 1.2))[:, None] * rgb(col)
    # a car goes by now and then: white one way, red the other
    for t0, v, col, y0 in ((6, 3.4, "#FFF4E0", .16), (21, -3.0, "#FF1008", .20), (33, 3.9, "#FFF4E0", .16), (48, -3.6, "#FF1008", .20)):
        a = t - t0
        cx = -np.sign(v) * 5.4 + v * a
        for o in (-.17, .17):
            c = c + (torch.exp(-(((x - cx - o) / .10) ** 2 + ((h - y0) / .09) ** 2)) * 5 + torch.exp(-(x - cx).abs() / .5) * torch.exp(-(h - y0).abs() / .35) * .5)[:, None] * rgb(col)
    return c


def keys(p, t):
    sx, sy = slope(p, t)
    far = (p[:, 1] + 1.35) / 2.7                            # top row: far down the street, close to the signs' feet
    h = .10 + (1 - far) * 2.5 + sy * 2.6 + .25 * (torch.rand_like(t) - .5)
    x = p[:, 0] * (1.0 + .10 * (1 - far)) + sx * 1.35 + .05 * (torch.rand_like(t) - .5)
    wet = .78 + .30 * smooth(n2(p[:, 0] * .16, p[:, 1] * .22, .2, 1), .35, .6)
    glint = (sx * .8 + sy).clamp_min(0) ** 2 * 1.4
    return vivid(signs(x, h, t), 1.25) * wet[:, None] * 1.15 + glint[:, None] * rgb("#9AB8FF")


_b = [(float(x), float(w), float(h)) for x, w, h in zip(np.linspace(-4.7, 4.7, 19) + rng.uniform(-.12, .12, 19), rng.uniform(.20, .34, 19), rng.uniform(-.25, .72, 19))]


def lid(p, t):
    x, y = p[:, 0], p[:, 1]
    out = .045 * smooth(-y, -1, .6)
    for layer, (dim, shift, up, pace) in enumerate(((.34, 3.1, .12, .5), (1.0, 0.0, -.12, 1.0))):
        gone = pace * WALK * float(t[0]) / SECS
        for bx, w, h in _b:
            xx = (bx + shift - gone + 5) % 10 - 5
            top = h * (1 if layer else .8) + up
            inside = (smooth(w - (x - xx).abs(), -.02, .02) * smooth(top - y, -.03, .03))
            cu, cv = ((x - xx) / .1334).floor(), (y / .1334).floor()
            lit = hash1(cu + round(bx * 31), cv + layer * 9)
            on = (lit > .72) * (.20 + .60 * hash1(cu + 5, cv + round(bx * 17))) * smooth(top - y, .08, .14)
            slow = .85 + .15 * torch.sin(t * TAU / SECS * (3 + (cu.abs() % 5)) + cv)
            out = out * (1 - inside) + inside * (.012 + on * slow * .62 * dim)
    for sx, w, lo, hi, amp, seed in ((-2.6, .20, -.75, .35, 1.7, 3), (.35, .60, -.35, -.02, 1.6, 0), (2.7, .18, -.6, .62, 1.7, 7)):      # big signs
        sx = (sx - WALK * float(t[0]) / SECS + 5) % 10 - 5
        edge = torch.maximum(((x - sx).abs() - w), torch.maximum(lo - y, y - hi))
        inn = smooth(-edge, -.03, .03)
        frame = bump(edge + .05, .05)
        letters = smooth(torch.sin((y if hi - lo > 2 * w else x - sx) * TAU / .40) + .5 * torch.sin((x - sx if hi - lo > 2 * w else y) * TAU / .23), .1, .6)
        out = out * (1 - inn) + buzz(t, seed) * (inn * (.10 + .75 * letters) + frame) * amp * .8 + .10 * torch.exp(-edge.clamp_min(0) / .22) * amp
    # rain, two depths
    for n, (dens, sp, ln, br) in enumerate(((4.6, 5.0, .42, .62), (7.7, 3.7, .26, .30))):
        q = (x + y * .06) * dens
        col = q.floor()
        r1, r2 = hash1(col, col * 0 + n), hash1(col + 9, col * 0 + n)
        turns = torch.round((sp * (.8 + .4 * r1)) * SECS / 1.9)
        yy = ((y + 1.3) / 1.9 + turns * t / SECS + r2) % 1 * 1.9
        out = out + br * smooth(ln - yy, 0, ln) * bump(q - col - .5, .28) * (r1 > .28) * 1.6
    return out * 1.25


AT = (0.0, .15)                                             # where the level lid looks

if __name__ == "__main__":
    t0 = time.perf_counter()
    if "level" in sys.argv:
        shoot_level("neon", SECS, lid, AT, spp=32, batch=1)
    elif len(sys.argv) > 1 and sys.argv[1] == "still":
        for n, t in enumerate((3, 7.4, 15, 22.4, 40, 52)):
            still(f"{sys.argv[2]}/neo_k{n}.png", keys, t, (3.4, 1.2), 480)
            still(f"{sys.argv[2]}/neo_l{n}.png", lid, t, (4.5, 1.0), 480, gray=True)
        print("stills", round(time.perf_counter() - t0, 1))
    else:
        shoot("neon", SECS, keys, lid, spp=96, lspp=32, batch=1, burn=12.0, look=dict(sat=1.3, power=1.35, gain=1.25))
