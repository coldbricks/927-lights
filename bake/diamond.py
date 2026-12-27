"""DIAMOND. A round brilliant cut with its real 73 facets and the real refractive index of diamond. White light goes in,
bounces around inside, and comes out split into colors. The keys are the wall the sparkles land on, the lid is the stone."""
from studio import *

SECS = 60


def facets():
    """Every face as (normal, distance), after the classic Tolkowsky proportions. Girdle radius 1, z up through the table."""
    out = []
    def face(tilt, turn, through):                          # tilt from straight up, degrees; the plane passes through a point given as (radius, angle, z)
        a, b = math.radians(tilt), math.radians(turn)
        n = np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)])
        r, c, z = through
        c = math.radians(c)
        out.append((*n, n @ np.array([r * math.cos(c), r * math.sin(c), z])))
    crown, table, waist = 34.5, .56, .03
    top = waist + (1 - table) * math.tan(math.radians(crown))
    face(0, 0, (0, 0, top))
    for k in range(8):
        a = 45 * k
        face(crown, a, (1, a, waist))                                                   # kites
        face(22.0, a + 22.5, (table, a, top))                                           # stars
        face(180 - 40.75, a, (1, a, -waist))                                            # pavilion mains
        for s in (-1, 1):
            face(41.5, a + s * 11.9, (1, a + s * 22.5, waist))                          # upper halves
            face(180 - 42.2, a + s * 11.9, (1, a + s * 22.5, -waist))                   # lower halves
    for k in range(16):
        face(90, 22.5 * k + 11.25, (1, 22.5 * k, 0))
    return torch.tensor(np.array(out), dtype=torch.float32, device=D)


CUT = facets()
NORM, DIST = CUT[:, :3], CUT[:, 3]


def index(um):
    """Sellmeier's formula for diamond."""
    q = um * um
    return torch.sqrt(1 + .3306 * q / (q - .1750 ** 2) + 4.3356 * q / (q - .1060 ** 2))


def spectrum(um):
    """Wavelength to linear rgb, pushed to what these LEDs can show."""
    nm = um * 1000
    r = bump(nm - 612, 38) + .30 * bump(nm - 440, 22)
    g_ = bump(nm - 545, 38)
    b = bump(nm - 458, 26)
    return torch.stack([r * 1.05, g_ * .95, b * 1.25], -1)


def leave(o, d):
    """From inside: which facet the ray hits, and where."""
    dn = d @ NORM.T
    s = torch.where(dn > 1e-6, (DIST - o @ NORM.T) / dn.clamp_min(1e-6), 1e9).clamp_min(0)
    s, i = s.min(-1)
    return o + d * s[:, None], NORM[i]


def enter(o, d):
    """From outside: the point where the ray first touches the stone, its facet, and whether it does."""
    dn, off = d @ NORM.T, DIST - o @ NORM.T
    s = off / torch.where(dn.abs() < 1e-7, 1e-7, dn)
    a, i = torch.where(dn < 0, s, -1e9).max(-1)
    b = torch.where(dn > 0, s, 1e9).min(-1).values
    return o + d * a[:, None], NORM[i], a < b


def fresnel(ci, n1, n2):
    s2 = (n1 / n2) ** 2 * (1 - ci * ci)
    ct = torch.sqrt((1 - s2).clamp_min(0))
    rs, rp = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct), (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
    return torch.where(s2 >= 1, 1.0, .5 * (rs * rs + rp * rp)), ct


def pose(t):
    """How the stone is turned: slowly, three eighths of a turn per film (it looks the same every eighth), with a wobble."""
    a, b, c = t * TAU / SECS * .375, .34 * torch.sin(t * TAU / 30), -1.22 + .16 * torch.sin(t * TAU / 20 + 1)
    z = torch.zeros_like(t)
    o = torch.ones_like(t)
    spin = torch.stack([torch.cos(a), -torch.sin(a), z, torch.sin(a), torch.cos(a), z, z, z, o], -1).reshape(-1, 3, 3)
    lean = torch.stack([o, z, z, z, torch.cos(c), -torch.sin(c), z, torch.sin(c), torch.cos(c)], -1).reshape(-1, 3, 3)
    side = torch.stack([torch.cos(b), z, torch.sin(b), z, o, z, -torch.sin(b), z, torch.cos(b)], -1).reshape(-1, 3, 3)
    return side @ lean @ spin


# where the lamps hang, in room coordinates: x right, y up, z toward you
LAMPS = unit(torch.tensor([[-.5, -.9, .55], [.62, -.7, .75], [.05, -1, .25], [.2, -.55, 1.0], [-.75, -.3, .8]], device=D))
GW, GH, REACH = 176, 64, 13.0                                 # the wall is this far away, in stone radii


def sparkle(T, rays=700_000, batch=4):
    """Follow light from the lamps through the stone to the wall. Returns linear light for the keys, and brightness for the lid's sides."""
    KM, LM = lens(KEYS, KSIZE, (3.96, 1.44), (GH, GW)), lens(LID, LSIZE, (4.95, 1.80), (GH, GW))
    out, side = torch.zeros(T, g.N, 3, device=D), torch.zeros(T, g.LID_N, device=D)
    for f0 in range(0, T, batch):
        n = min(batch, T - f0)
        m = rays * n
        f = torch.randint(0, n, (m,), device=D)
        t = (f0 + f + torch.rand(m, device=D) - .5) / FPS
        R = pose(t)
        d = LAMPS[torch.randint(0, len(LAMPS), (m,), device=D)] + torch.randn(m, 3, device=D) * .0035
        d = unit(d)
        a, b = torch.rand(m, device=D).sqrt() * 1.03, torch.rand(m, device=D) * TAU
        u = unit(torch.linalg.cross(d, torch.tensor([0.3, .2, .9], device=D).expand_as(d)))
        w = torch.linalg.cross(d, u)
        o = -d * 4 + u * (a * torch.cos(b))[:, None] + w * (a * torch.sin(b))[:, None]
        um = .405 + .275 * torch.rand(m, device=D)
        lo, ld = (R.transpose(1, 2) @ o[..., None])[..., 0], (R.transpose(1, 2) @ d[..., None])[..., 0]
        p, nn, hit = enter(lo, ld)
        keep = hit.nonzero()[:, 0]
        p, nn, ld, um, R, f = p[keep], nn[keep], ld[keep], um[keep], R[keep], f[keep]
        n1 = index(um)
        ci = -(ld * nn).sum(-1)
        rf, ct = fresnel(ci, 1.0, n1)
        ins = unit(ld / n1[:, None] + nn * ((ci / n1 - ct))[:, None])
        e, col = 1 - rf, spectrum(um)
        acc = torch.zeros(n * GH * GW, 3, device=D)
        for _ in range(7):
            p, nn = leave(p, ins)
            ci = (ins * nn).sum(-1).clamp(0, 1)
            rf, ct = fresnel(ci, n1, 1.0)
            ex = ins * n1[:, None] + nn * (ct - n1 * ci)[:, None]
            ex = (R @ ex[..., None])[..., 0]
            sx, sy = ex[:, 0] / ex[:, 2].clamp_min(.05) * REACH, ex[:, 1] / ex[:, 2].clamp_min(.05) * REACH
            ix, iy = ((sx + 4.95) / 9.9 * GW).long(), ((1.8 - sy) / 3.6 * GH).long()
            ok = ((ex[:, 2] > .1) & (rf < .999) & (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)).nonzero()[:, 0]
            acc.index_add_(0, f[ok] * GH * GW + iy[ok] * GW + ix[ok], col[ok] * (e * (1 - rf))[ok][:, None])
            ins = ins - nn * (2 * ci)[:, None]
            e = e * rf
        img = acc.reshape(n, GH, GW, 3) / rays * GH * GW
        lum = (img * torch.tensor([.35, .5, .15], device=D)).sum(-1).reshape(n, -1)
        side[f0:f0 + n] = lum @ LM.T
        ky = F.interpolate(img.permute(0, 3, 1, 2), size=(GH, GW), mode="bilinear")
        ky = F.interpolate(ky[:, :, 6:58, 18:158], size=(GH, GW), mode="bilinear", align_corners=False)
        out[f0:f0 + n] = (ky.reshape(n, 3, -1) @ KM.T).transpose(1, 2)
    return out, side


SKY = unit(torch.tensor([[-.5, .9, .5], [.6, .75, .6], [0., 1, .1], [-.9, .3, .7], [.95, .2, .5], [.25, .5, 1.], [-.2, .6, 1.], [.5, .9, -.4], [-.7, -.2, .9], [.8, -.4, .7], [-.4, .95, -.3]], device=D))
WIDE = torch.tensor([.985, .99, .975, .99, .985, .993, .99, .98, .994, .994, .985], device=D)


def room(d):
    """What the stone mirrors: a dark room with a few small bright lamps."""
    c = d @ SKY.T
    return (smooth(c, WIDE - .012, WIDE) * 7).amax(-1) + .10 * smooth(d[:, 1], .1, .95) + .012


def stone(p, t):
    """The diamond itself, seen a little from above, through all its reflections."""
    x, y = p[:, 0] / 1.50, p[:, 1] / 1.50 - .27
    R = pose(t)
    o = torch.stack([x, y, torch.full_like(x, 5.0)], -1)
    d = unit(torch.stack([x * .02, y * .02, -torch.ones_like(x)], -1))
    lo, ld = (R.transpose(1, 2) @ o[..., None])[..., 0], (R.transpose(1, 2) @ d[..., None])[..., 0]
    q, nn, hit = enter(lo, ld)
    n1 = 2.417
    ci = -(ld * nn).sum(-1)
    rf, ct = fresnel(ci, 1.0, torch.full_like(ci, n1))
    mirror = ld + nn * (2 * ci)[:, None]
    light = rf * room((R @ mirror[..., None])[..., 0])
    ins, e = unit(ld / n1 + nn * (ci / n1 - ct)[:, None]), 1 - rf
    for _ in range(6):
        q, nn = leave(q, ins)
        ci = (ins * nn).sum(-1).clamp(0, 1)
        rf, ct = fresnel(ci, torch.full_like(ci, n1), 1.0)
        ex = ins * n1 + nn * (ct - n1 * ci)[:, None]
        light = light + e * (1 - rf) * room((R @ unit(ex)[..., None])[..., 0])
        ins, e = ins - nn * (2 * ci)[:, None], e * rf
    return torch.where(hit, light, 0.0), hit


if __name__ == "__main__":
    t0 = time.perf_counter()
    if "still" in sys.argv:
        for n, t in enumerate((2, 9, 21, 40)):
            still(f"{sys.argv[2]}/dia_l{n}.png", lambda q, tt: stone(q, tt)[0], t, (4.5, 1.0), 560, gray=True)
        print("stills", round(time.perf_counter() - t0, 1))
    else:
        T = SECS * FPS
        K, side = sparkle(T)
        _, S = shoot("diamond", SECS, lambda p, t: torch.zeros(len(p), 3, device=D), lambda p, t: stone(p, t)[0], spp=1, lspp=64, batch=24, save=False)
        # a real flash off a facet throws a cross of light: spread the brightest dots along their row and column
        pic = torch.zeros(T, g.LH, g.LW, device=D)
        v, u = torch.tensor(g.LID_V, device=D), torch.tensor(g.LID_U, device=D)
        pic[:, v, u] = (S - 2.2).clamp(0, 5)
        reach = torch.exp(-torch.arange(-15, 16, device=D).abs() / 3.4)
        flare = F.conv2d(pic[:, None], reach[None, None, None], padding=(0, 15)) * .16 + F.conv2d(pic[:, None], reach[None, None, 9:22, None], padding=(6, 0)) * .13
        out = .5 * side / side.flatten()[::11].quantile(.995) * smooth(LID[:, 0].abs(), 1.3, 2.3)
        kk = K / K.amax(-1).flatten()[::3].quantile(.975)                           # keep the pure streaks, drop the gray haze between them
        kk = vivid(kk, 2.0) * smooth(kk.amax(-1, keepdim=True), .06, .50)
        finish("diamond", kk * 2.2, .46 * S ** 1.25 + flare[:, 0][:, v, u] + out, FPS, burn=14.0)
        print("diamond:", round(time.perf_counter() - t0, 1), "s,", f"{7e5 * T / 1e9:.1f} billion light paths")
