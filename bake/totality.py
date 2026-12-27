"""TOTALITY. A total solar eclipse. The lid is the telescope: the bite, the beads, the diamond ring, the corona. The keys
are the whole sky as a fisheye lens sees it: sunset glowing on every horizon at once, stars at noon, the black sun overhead."""
from studio import *

SECS = 78
#   first bite .. second contact .. third contact .. last bite
C1, C2, C3, C4 = 3.0, 27.0, 55.0, 76.0
MOON = 1.045                                                # a little bigger than the sun: that is why it can happen at all


def moon_at(t):
    """Center of the moon in sun radii."""
    u = torch.where(t < C2, -(1 + MOON) + (1 + MOON - (MOON - 1)) * ((t - C1) / (C2 - C1)).clamp(0, 1),
                    torch.where(t < C3, -(MOON - 1) + 2 * (MOON - 1) * (t - C2) / (C3 - C2), (MOON - 1) + (1 + MOON - (MOON - 1)) * ((t - C3) / (C4 - C3)).clamp(0, 1)))
    return u, -.30 * u


def cover(t):
    """How much of the sun is left, 1 .. 0, as an area."""
    x, y = moon_at(t)
    d = torch.hypot(x, y).clamp(1e-4, 1 + MOON - 1e-4)
    a = torch.acos(((d * d + 1 - MOON ** 2) / (2 * d)).clamp(-1, 1))
    b = torch.acos(((d * d + MOON ** 2 - 1) / (2 * d * MOON)).clamp(-1, 1))
    s = a + MOON ** 2 * b - .5 * torch.sqrt(((-d + 1 + MOON) * (d + 1 - MOON) * (d - 1 + MOON) * (d + 1 + MOON)).clamp_min(0))
    return (1 - s / math.pi).clamp(0, 1)


def corona(x, y, t):
    """Pearl light combed out by the sun's magnetic field: long streamers at the equator, short plumes at the poles."""
    r, a = torch.hypot(x, y).clamp_min(1e-3), torch.atan2(y, x) + .22
    c, s = torch.cos(a), torch.sin(a)
    w = t * TAU / SECS
    bend = (r - 1).clamp_min(0) * .10
    f = n2(c * .55 + .5, s * .55 + .5 + bend, .30 + .012 * torch.sin(w), 1)
    g_ = n2(c * 1.9 + bend, s * 1.9, .62 + .02 * torch.sin(w * 2 + 1), 3)
    belt = .36 + .64 * c.abs() ** 1.6                       # stretched along the equator
    reach = .30 + 1.55 * belt * smooth(f, .34, .68)
    fine = .55 + .9 * smooth(g_, .36, .66)
    out = torch.exp(-(r - 1).clamp_min(0) / reach) * fine * (.9 + .1 * torch.sin(w * 6 + 5 * a))
    return out * (r > .9) + 1.3 * torch.exp(-(r - 1).clamp_min(0) / .07)


def beads(x, y, t):
    """The last sunlight shines through valleys on the edge of the moon."""
    mx, my = moon_at(t)
    a = torch.atan2(y - my, x - mx)
    rough = (n2(torch.cos(a) * 1.3, torch.sin(a) * 1.3, .4, 3) - .5) * .045 + (n2(torch.cos(a) * 3.1, torch.sin(a) * 3.1, .8, 3) - .5) * .03
    return torch.hypot(x - mx, y - my) - MOON - rough


def sun(x, y, t, px):
    """Linear light of the sun, the moon and everything around it, in sun radii. px is how big one light is."""
    r = torch.hypot(x, y)
    edge = beads(x, y, t)
    left = cover(t)
    disk = smooth(-r, -1 - px, -1 + px) * smooth(edge, -px, px)
    face = disk * (.75 + .25 * torch.sqrt((1 - r * r).clamp_min(0)))
    night = smooth(-left, -.10, -.0005)                     # the corona only shows once the glare is gone
    veil = smooth(edge, -px, px)
    cor = corona(x, y, t) * night * veil
    a = torch.atan2(y, x)
    prom = 0
    for at, h, w in ((.62, .20, .10), (2.35, .15, .14), (-1.1, .24, .08), (-2.6, .13, .12), (1.45, .10, .09)):
        d = torch.remainder(a - at + math.pi, TAU) - math.pi
        arch = bump(torch.hypot(d / w, (r - 1.02 - h * .5) / (h * .5)) - .9, .34)
        prom = torch.maximum(prom if torch.is_tensor(prom) else 0 * r, arch * veil * night)
    # the diamond: a point of raw sunlight on the edge, with its glare
    da, db = bump(t - C2 + .25, .85), bump(t - C3 - .25, .85)
    ax, ay = math.cos(-.29), math.sin(-.29)
    gx, gy = torch.where(t < (C2 + C3) / 2, x - ax, x + ax), torch.where(t < (C2 + C3) / 2, y - ay, y + ay)
    gr = torch.hypot(gx, gy)
    ring = (da + db)
    glare = ring * (9 * torch.exp(-(gr / .13) ** 2) + 1.7 * torch.exp(-gr / .30) + .9 * torch.exp(-gx.abs() / .9) * bump(gy, .06) + .5 * torch.exp(-gy.abs() / .5) * bump(gx, .06))
    return face, cor, prom, glare


def lid(p, t):
    w = t * TAU / SECS
    zoom = .62 - .13 * smooth(t, C2 - 1, C2 + 9) * smooth(-t, -C3 - 1, -C3 + 9)       # step back when the corona comes out
    x, y = p[:, 0] / zoom, p[:, 1] / zoom
    face, cor, prom, glare = sun(x, y, t, .10)
    st, _ = stars(p[:, 0], p[:, 1], 1.5, .10, .35, t)
    dark = smooth(-cover(t), -.05, -.001)
    return face * 1.25 + cor * .92 + prom * 1.1 + glare + st * .9 * dark * smooth(torch.hypot(x, y), 2.0, 3.2)


SKY = [(0, "#0A2A90"), (.35, "#1458D8"), (.70, "#3C90FF"), (1.0, "#90C8FF")]
DUSK = [(0, "#02030E"), (.34, "#080A3A"), (.55, "#30107A"), (.70, "#A01878"), (.82, "#FF3A1C"), (.93, "#FF8A18"), (1.0, "#FFC040")]


def keys(p, t):
    x, y = p[:, 0], p[:, 1]
    # the whole sky: 0 straight up, 1 at the horizon. The keyboard is wide, so the sky is an oval.
    q = (torch.hypot(x / 3.45, y / 1.22) ** 2.6 * .75 + torch.maximum(x.abs() / 3.45, y.abs() / 1.22) ** 5 * .30).clamp(0, 1)
    left = cover(t)
    # the shadow comes from the west at 2,000 mph, and leaves to the east
    front = (t - C2 + 1.1) / 1.6 * 8.4 - 4.2
    back = (t - C3 + .5) / 1.6 * 8.4 - 4.2
    lag = .35 * (n2(y * .2, t * .01, .3) - .5)
    dark = smooth(front - x + lag, -1.7, 1.3) * (1 - smooth(back - x + lag, -1.7, 1.3))
    day = left ** .55 * (1 - dark)
    cool = mix(rgb("#C8D4FF"), torch.ones(3, device=D), smooth(left, .02, .5)[:, None])
    c = ramp(q ** 1.2, SKY) * cool * (.05 + .95 * day)[:, None] * 1.1
    puff = smooth(n2(x * .10 + t / SECS, y * .22 + .2, .41, 1), .56, .72) * smooth(q, .1, .5)
    c = c + (puff * day * .55)[:, None] * torch.ones(3, device=D)
    fire = ramp((q + .10 * (n2(x * .16 + t / SECS * 1.0, y * .3, .13, 1) - .5)).clamp(0, 1), DUSK) * (.85 + .5 * n2(x * .3, y * .3, t * TAU / SECS * .03 + .2, 1))[:, None] * 1.5
    c = mix(c, fire, dark[:, None])
    st, who = stars(x + .2, y, 2.6, .26, .26, t)
    c = c + (st * dark * smooth(-q, -.62, -.35) * 1.7)[:, None] * mix(rgb("#A8C8FF"), rgb("#FFF0DC"), who[:, None])
    for sx, sy, m in ((1.52, .28, 1.5), (-1.62, -.20, .9)):                          # Venus and Jupiter come out
        c = c + (bump(torch.hypot(x - sx, y - sy), .15) * dark * m * 2.2)[:, None] * rgb("#FFF4E0")
    zoom = .335
    face, cor, prom, glare = sun((x - 0) / zoom, (y - .03) / zoom, t, .22)
    up = mix(.0, 1.0, smooth(-left, -.35, -.0))
    c = c + (face * 5.0)[:, None] * mix(rgb("#FFF8E0"), rgb("#FFD890"), smooth(-left, -.3, 0)[:, None]) + (cor ** 1.7 * 1.5)[:, None] * mix(rgb("#3048FF"), rgb("#EEF4FF"), smooth(cor, .25, 1.0)[:, None]) + (prom * 2.4)[:, None] * rgb("#FF1840") + (glare * 1.2)[:, None] * rgb("#FFF8F0")
    hole = smooth(-torch.hypot(x, y - .03) / zoom, -1.02, -.72) * dark
    c = c * (1 - hole)[:, None]
    # everything lights up at once when the sun comes back
    return c + (bump(t - C3 - .5, .8) * .30 * torch.exp(-torch.hypot(x, y) / 1.8))[:, None]


if __name__ == "__main__":
    t0 = time.perf_counter()
    if len(sys.argv) > 1 and sys.argv[1] == "still":
        for n, t in enumerate((14, 25.2, 26.8, 32, 42, 56)):
            still(f"{sys.argv[2]}/tot_k{n}.png", keys, t, (3.4, 1.2), 480)
            still(f"{sys.argv[2]}/tot_l{n}.png", lid, t, (4.5, 1.0), 480, gray=True)
        print("stills", round(time.perf_counter() - t0, 1))
    else:
        shoot("totality", SECS, keys, lid, spp=128, lspp=64, batch=16, burn=8.0, look=dict(sat=1.25, power=1.15, gain=1.3, lid_gain=1.9))
