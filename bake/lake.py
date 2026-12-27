"""SACANDAGA. Sunset, afterglow, Milky Way and dawn over the lake. The sky is real light scattering: air, haze and ozone."""
from studio import *

SECS = 72
RE, RA = 6371.0, 6471.0                                     # km
BR, BM, BO = torch.tensor([5.8e-3, 13.56e-3, 33.1e-3], device=D), 5.0e-3, torch.tensor([.65e-3, 1.88e-3, .085e-3], device=D)
AT = [(0, 19), (7, 10), (16, 3.6), (23, .4), (28, -1.9), (35, -5.2), (42, -13), (55, -13), (60, -5), (64.5, -.6), (68, 6), (72, 19)]
_t = np.arange(0, SECS, .02)
_e = np.interp(_t, *zip(*AT))
_w = np.exp(-(np.arange(-150, 151) * .02 / 1.0) ** 2)
ELEV = torch.tensor(np.convolve(np.r_[_e[-150:], _e, _e[:150]], _w / _w.sum(), "valid"), dtype=torch.float32, device=D)


def at(table, t):
    i = (t / .02) % len(table)
    a = i.long()
    return mix(table[a % len(table)], table[(a + 1) % len(table)], i - a)


def air(alt):
    return torch.exp(-alt / 8), torch.exp(-alt / 1.2), (1 - (alt - 25).abs() / 15).clamp_min(0)


def scatter(el, az, sun, steps=20, lsteps=7):
    """Sky light for elevation and azimuth (degrees) with the sun at elevation `sun`, azimuth 0."""
    el, az, sun = (torch.deg2rad(v) for v in (el.clamp_min(.15), az, sun))
    d = torch.stack([torch.cos(el) * torch.sin(az), torch.sin(el), torch.cos(el) * torch.cos(az)], -1)
    s = torch.stack([torch.zeros_like(sun), torch.sin(sun), torch.cos(sun)], -1)
    o = torch.tensor([0, RE + .3, 0], device=D)
    b = d[..., 1] * o[1]
    far = -b + torch.sqrt(b * b - o[1] ** 2 + RA ** 2)
    mu = (d * s).sum(-1)
    pr, pm = .0597 * (1 + mu * mu), .1194 * (1 - .78 ** 2) * (1 + mu * mu) / ((2 + .78 ** 2) * (1 + .78 ** 2 - 2 * .78 * mu) ** 1.5)
    deep, out, last = torch.zeros(*el.shape, 3, device=D), 0, 0
    for k in range(steps):
        a, b2 = (k / steps) ** 2, ((k + 1) / steps) ** 2
        ds, p = far * (b2 - a), o + d * (far * (a + b2) / 2)[..., None]
        r, m, z = air(p.norm(dim=-1) - RE)
        ext = BR * r[..., None] + (BM * 1.1 * m)[..., None] + BO * z[..., None]
        deep = deep + ext * ds[..., None]
        q = (p * s).sum(-1)
        reach = -q + torch.sqrt((q * q - (p * p).sum(-1) + RA ** 2).clamp_min(0))
        low = (p + s * (-q).clamp_min(0)[..., None]).norm(dim=-1)          # how close the sunlight came to the ground
        lit = torch.where(q < 0, smooth(low, RE - 6, RE + 14), torch.ones_like(q))
        tau = 0
        for j in range(lsteps):
            u, w = ((j + .5) / lsteps) ** 1.6, ((j + 1) / lsteps) ** 1.6 - (j / lsteps) ** 1.6
            r2, m2, z2 = air((p + s * (reach * u)[..., None]).norm(dim=-1).clamp_min(RE) - RE)
            tau = tau + (BR * r2[..., None] + (BM * 1.1 * m2)[..., None] + BO * z2[..., None]) * (reach * w)[..., None]
        out = out + torch.exp(-deep - tau) * (BR * (r * pr)[..., None] + (BM * m * pm)[..., None]) * (lit * ds)[..., None]
    return out


# The sky for every sun height, looked up instead of worked out again for each ray
_S, _E, _A = torch.linspace(-19, 25, 89, device=D), torch.linspace(0, 1, 48, device=D) ** 2 * 40, torch.linspace(0, 110, 56, device=D)
SKY = torch.stack([scatter(_E[:, None].expand(48, 56), _A[None].expand(48, 56), s.expand(48, 56)) for s in _S]).permute(3, 0, 1, 2)[None]


def sky(el, az, sun):
    q = torch.stack([az.abs() / 110, (el.clamp(0, 40) / 40).sqrt(), (sun + 19) / 44], -1) * 2 - 1
    return F.grid_sample(SKY, q[None, None, None], align_corners=True, padding_mode="border")[0, :, 0, 0].T


# How bright the sky is at each sun height, so the camera can open up as it gets dark, like an eye does. At night it stops trying.
_se = torch.linspace(-18, 24, 85, device=D)
_lum = torch.stack([scatter(torch.linspace(1, 30, 24, device=D), torch.linspace(-50, 50, 24, device=D), v.expand(24)).mean() for v in _se])
_gain = .60 / _lum.clamp_min(float(_lum[int((18 - 8) * 2)])) ** .92
_gain = _gain * .6 / (_gain * _lum)[int((18 + 3) * 2)]
FIRE = [(-7, "#000000"), (-5, "#3a1038"), (-3.2, "#C01C60"), (-1.2, "#FF3A20"), (1, "#FF7A28"), (5, "#FFC080"), (14, "#FFF2E4")]


def curve(e, xs, ys):
    i = ((e - xs[0]) / (xs[1] - xs[0])).clamp(0, len(xs) - 1.001)
    a = i.long()
    return mix(ys[a], ys[a + 1], i - a)


def sunx(t, e):
    return torch.where(t < 48, .55 - .035 * e, -.45 + .028 * e)


def night(x, y, t):
    """Stars and the Milky Way, turning slowly."""
    a = .55 + t * .006
    u, v = x * math.cos(.62) + y * math.sin(.62) - t * .012, -x * math.sin(.62) + y * math.cos(.62) + .25 - .012 * (t - 48)
    wob = n2(u * .20, v * .3 + 3.3, 0.7) - .5
    band = bump(v + wob * .5, .52)
    dust = smooth(n2(u * .33 + 5, v * .8, 2.2, 1), .44, .66) * bump(v + wob * .7 - .04, .26)
    glow = band * (.30 + 1.1 * (n2(u * .5, v * .7, 4.4) - .32).clamp_min(0)) * (1 - .92 * dust)
    core = bump(v, .30) * bump(u - .7, 1.2)
    c = glow[:, None] * mix(rgb("#5A74FF"), rgb("#C070E8"), smooth(n2(u * .4, v * .4, 7.7), .4, .65)[:, None]) * .85 + (core * (1 - .85 * dust))[:, None] * rgb("#FFB070") * .85
    s, who = stars(u, v, 4.2, .20, .42, t)
    s2, _ = stars(u + 9, v, 8.5, .22, .30 + .4 * 0, t)
    return c + (s * 3.2 + s2 * (.6 + 1.6 * band))[:, None] * mix(rgb("#A8C4FF"), rgb("#FFE0C0"), who[:, None])


METEORS = [(44.6, -2.6, 1.0, 2.2, -.75), (49.7, 2.7, .95, -2.0, -.55), (53.2, -.6, 1.05, 1.5, -.9)]


def world(x, y, t, scale, thick, air=1.0):
    """Everything above the water line. y is height over the horizon in units of `scale` degrees."""
    e = at(ELEV, t)
    sx = sunx(t, e)
    el = y * scale
    base = sky(el, (x - sx) * scale * .85, e) * curve(e, _se, _gain)[:, None]
    dark = smooth(-e, 4.5, 11)
    c = vivid(base, 2.1) ** 1.3 * .80
    c = c / (1 + .28 * c.amax(-1, keepdim=True)) * air + night(x, y, t) * (dark * smooth(y, -.02, .22))[:, None] + rgb("#070D22") * dark[:, None] * .8
    # high thin clouds that catch the sun from below, long after the lake has lost it
    m = n2(x * .16 + t * .0035, y * .55 + .3, .4 + t * .0012) * .65 + n2(x * .42 + t * .006, y * 1.5, 3.0) * .35
    m = smooth(m, .50, .70) * smooth(y, .02, .22) * (1 - .55 * dark)
    near = bump(x - sx, 2.6)
    lit = ramp(e, FIRE) * (.55 + 1.15 * near)[:, None] * (1.5 - .55 * smooth(e, 2, 14))[:, None]
    c = mix(c, lit * (.35 + .65 * air) + c * .35 + rgb("#05070f") * dark[:, None], (m * .82)[:, None])
    # the sun itself
    r = torch.hypot(x - sx, (y - e / scale) * (1 + .22 * bump(e, 3)))
    sun = ramp(e, [(-1, "#FF2A08"), (1.5, "#FF5A14"), (5, "#FFA83C"), (12, "#FFE8C0")])
    up = smooth(-r, -thick * 1.12, -thick * .88)
    c = c + sun * (up * (1.9 + 3.4 * smooth(e, 3, 14)) + 1.1 * torch.exp(-r / (thick * 1.5)) * smooth(e, -3, 1))[:, None]
    for t0, x0, y0, dx, dy in METEORS:
        k = (t - t0) / .75
        px, py, l = x - x0 - dx * k, y - y0 + .1 - dy * k, math.hypot(dx, dy)
        along, off = (px * dx + py * dy) / l, (px * dy - py * dx) / l
        tail = torch.exp((along.clamp_max(0)) / .55) * (along < .04) * bump(off, .045)
        c = c + (tail * 9 * smooth(k, 0, .15) * smooth(-k, -1.15, -.6))[:, None] * mix(rgb("#60FFC8"), torch.ones(3, device=D), torch.exp(along.clamp_max(0) / .2)[:, None])
    return c, e, sx


def ridge(x, seed, rough, tall=1.0):
    return (n2(x * .11 + seed, torch.full_like(x, .37 + seed), seed, 0) * .30 + n2(x * .5 + seed, torch.full_like(x, .11), seed + .5, 1) * rough) * tall


def lake(x, y, t, hz, scale, thick, air=1.0):
    up = y >= hz
    # water: what the waves mirror. Slopes grow toward the viewer; the random part is glitter
    near = (hz - y).clamp_min(0)
    swell = (n2(x * .35, near * 1.8 - t * .10, t * .05) - .5) * .30 + (n2(x * 1.3 + 4, near * 4.2 - t * .26, t * .16) - .5) * .22
    ry = near * .95 + (swell + torch.randn_like(x) * .16) * (.10 + near) * 1.1
    rx = x + (swell * .5 + torch.randn_like(x) * .07) * (.12 + near)
    c, e, sx = world(torch.where(up, x, rx), torch.where(up, y - hz, ry.abs() + .01), t, scale, thick, air)
    h = torch.where(up, y - hz, ry.abs())
    xx = torch.where(up, x, rx)
    haze = sky(torch.full_like(x, 2.0), (x - sx) * scale * .85, e) * curve(e, _se, _gain)[:, None] * air
    for seed, rough, lift, dim in ((1.3, .10, -.035, .30), (4.1, .16, -.10, .07)):
        c = torch.where((h < ridge(xx, seed, rough, 1 if air == 1 else 1.7) * (.55 + .5 * smooth(xx.abs(), .4, 2.8)) + lift)[:, None], haze * dim + rgb("#02040A") * .5, c)
    spark = .72 + 1.0 * smooth(n2(x * 1.9, near * 7 - t * .33, t * .45, 3), .5, .74)
    wet = c * (mix(torch.full_like(x, .95), torch.full_like(x, .55), smooth(near, .1, 1.1)) * spark)[:, None] + rgb("#021018") * smooth(e, -4, 8)[:, None]
    return torch.where(up[:, None], c, wet)


def plane(x, y, t):
    """A small airplane crosses the sun on the lid. Side view, nose to the right."""
    k = (t - 9.5) / 13
    px, py = (x - (-5.0 + 10.2 * k)) / 1.7, (y - (.18 + .20 * k)) / 1.7
    body = (px.abs() < .50) & (py.abs() < .062 * (1.25 - (px + .1).abs()))
    tail = (px > -.52) & (px < -.36) & (py > 0) & (py < .24) & (px < -.30 - py * .55)
    wing = (px > -.10) & (px < .16) & ((py - .10).abs() < .035)
    return (body | tail | wing) & (k > 0) & (k < 1)


def keys(p, t):
    return lake(p[:, 0], p[:, 1], t, -.17, 26.0, .23) * 1.05


def lid(p, t):
    x, y = p[:, 0], p[:, 1]
    c = lake(x * .92, y, t, -.36, 15.0, .30, .24) * torch.where(y < -.36, .62, 1.0)[:, None]
    l = (c * torch.tensor([.42, .43, .15], device=D)).sum(-1)
    e = at(ELEV, t)
    l = l * (1.15 + .5 * smooth(-e, 5, 11))
    return torch.where(plane(x, y, t), l * .02, l)


AT = (.7, -.55)                                            # where the level lid looks

if __name__ == "__main__":
    if "level" in sys.argv:
        shoot_level("lake", SECS, lid, AT, spp=80, batch=10, blend=3.0)
    elif "still" in sys.argv:
        for n, t in enumerate((4, 15, 23, 29, 34, 50, 62, 66)):
            still(f"{sys.argv[2]}/lake_{n}.png", keys, t, (3.3, 1.15), 640)
            still(f"{sys.argv[2]}/lakelid_{n}.png", lid, t, (4.5, 1.0), 640, gray=True)
    else:
        shoot("lake", SECS, keys, lid, spp=144, lspp=80, batch=12, burn=11.0, blend=3.0)
