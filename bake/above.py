"""ABOVE THE STORM. A night flight over real 3D clouds: moonlight marched through the volume. Every lightning source is
rendered as its own layer of light, so the player can fire them live, in real storm timing, and no two minutes match."""
from studio import *

SECS, LEN, SIGMA = 64, 64.0, 2.0                            # one lap: 64 km of cloud, then it repeats without a seam
NX, NY, NZ, WX, TOP = 400, 400, 112, 32.0, 14.0
MOON = unit(torch.tensor([-.50, .85, .13], device=D))       # where you see it
BEAM = unit(torch.tensor([-.50, .80, .40], device=D))       # where it lights from: a little higher, so valleys are not all black
SLOTS, SRC = 8, 32
AT = (-.6, -.7)                                             # where the level lid looks


def height(x, y):
    u, v = x / LEN, y / LEN
    lane = smooth(x.abs(), 1.5, 6.5)                        # nothing tall right in front of the nose
    tower = smooth(n2(u * 2 + .7, v * 2, .31, 0), .55, .76) * (.25 + .75 * lane)
    return 1.4 + 5.6 * smooth(n2(u + .2, v, .13, 0), .36, .66) + 6.2 * tower + 2.4 * (n2(u * 3 + .3, v * 3, .5) - .5)


def cloud(p):
    x, y, z = p.unbind(-1)
    q = p / LEN
    puff = tex(noises(), q * 6)[..., 2] - .5
    wisp = tex(noises(), q * 17 + .3)[..., 2] - .5
    return smooth((height(x, y) - z) / 2.1 + puff * 2.2 + wisp * .9, .0, .55) * smooth(z, .9, 2.0)


gx, gy, gz = ((torch.arange(NX, device=D) + .5) / NX * 2 - 1) * WX, (torch.arange(NY, device=D) + .5) / NY * LEN, (torch.arange(NZ, device=D) + .5) / NZ * TOP
grid = lambda k: torch.stack(torch.broadcast_tensors(gx[None, None], gy[None, :, None], gz[k][:, None, None]), -1)
RHO = torch.cat([cloud(grid(k)) for k in torch.arange(NZ, device=D).split(14)])[None]


def read(vol, p):
    """World block at p in km: repeats along y, empty air above, whatever is at the rim beyond the sides."""
    q = torch.stack([p[..., 0] / WX, ((p[..., 1] / LEN).frac() + (p[..., 1] < 0)) * 2 - 1, p[..., 2] / TOP * 2 - 1], -1)
    out = F.grid_sample(vol, q.reshape(1, 1, 1, -1, 3), align_corners=False, padding_mode="border")
    return out.reshape(vol.shape[1], *p.shape[:-1]) * (p[..., 2] < TOP)


def through(p, d, length, steps):
    """Cloud between p and p + d * length, as optical depth."""
    tau, ds = 0, length / steps
    for k in range(steps):
        tau = tau + read(RHO[None], p + d * (ds[..., None] if torch.is_tensor(ds) else ds) * (k + .5))[0]
    return tau * SIGMA * ds


shade = []
for k in torch.arange(NZ, device=D).split(14):
    tau = through(grid(k), BEAM, 12.0, 24)
    shade.append(torch.stack([.80 * torch.exp(-tau * .9) + .20 * torch.exp(-tau * .16), torch.exp(-through(grid(k), torch.tensor([0., 0, 1], device=D), 5.0, 8) * .28)]))
WORLD = torch.cat([RHO, torch.cat(shade, 1)])[None]         # cloud, moonlight, sky light
rng = np.random.default_rng(11)
sy = (np.arange(SRC) + .5) * LEN / SRC + rng.uniform(-.7, .7, SRC)
sx = np.where(np.arange(SRC) % 2, 1, -1) * rng.uniform(1.5, 9.5, SRC) * np.where(np.arange(SRC) % 5 == 0, .3, 1)
sh = height(torch.tensor(sx, device=D, dtype=torch.float32), torch.tensor(sy, device=D, dtype=torch.float32)).cpu().numpy()
SOURCE = torch.tensor(np.stack([sx, sy, np.clip(sh * .62, 2.8, 8)], 1), dtype=torch.float32, device=D)
BOX, RES = 9.0, 48
_c = ((torch.arange(RES, device=D) + .5) / RES * 2 - 1) * BOX
_g = torch.stack(torch.meshgrid(_c, _c, _c, indexing="ij")[::-1], -1)
glow = []
for s in SOURCE:                                            # how much of a flash at s reaches each point around it
    v = _g
    r = v.norm(dim=-1, keepdim=True)
    glow.append((torch.exp(-through(s.expand_as(v), v / r.clamp_min(.01), r[..., 0], 14) * .20) / (r[..., 0] ** 2 + 1.1)) * smooth(-r[..., 0], -BOX, -BOX * .6))
GLOW = torch.stack(glow).reshape(1, 1, SRC * RES, RES, RES)


def render(p, t, slot_t, focal, tilt, steps=130):
    """p (n, 2), t (n,): linear color of the moonlit world, and light from each of the eight nearest sources."""
    d = unit(torch.stack([p[:, 0] * focal, torch.ones_like(t), (p[:, 1] - tilt) * focal], -1))
    bank = .035 * torch.sin(t * TAU / 32)
    d = torch.stack([d[:, 0] * torch.cos(bank) - d[:, 2] * torch.sin(bank), d[:, 1], d[:, 0] * torch.sin(bank) + d[:, 2] * torch.cos(bank)], -1)
    eye = torch.stack([.9 * torch.sin(t * TAU / 64), t * LEN / SECS, 12.0 + .35 * torch.sin(t * TAU / 32 + 1)], -1)
    yc = slot_t * LEN / SECS
    s = torch.arange(SLOTS, device=D)[None]
    j = s + SLOTS * torch.ceil((yc[:, None] + 1.2 - (s + .5) * 2) / 16)
    lap = torch.floor(j / SRC)
    src = SOURCE[(j - lap * SRC).long()] + torch.stack([0 * lap, lap * LEN, 0 * lap], -1)
    ident = (j - lap * SRC).long()
    seen, out, bolt = torch.ones_like(t), torch.zeros(len(t), 3, device=D), torch.zeros(len(t), SLOTS, device=D)
    mu = (d * MOON).sum(-1)
    phase = .30 + .55 * (1 - .55 ** 2) / (1 + .55 ** 2 - 2 * .55 * mu) ** 1.5 * .35
    moon, amb = torch.tensor([.36, .58, 1.0], device=D) * 1.55, torch.tensor([.010, .022, .085], device=D)
    jit, near, far = torch.rand_like(t), .7, 70.0
    grow = (far / near) ** (1 / steps)
    for k in range(steps):
        a = near * grow ** (k + jit)
        ds = a * (grow - 1)
        q = eye + d * a[:, None]
        rho, lit, open_ = read(WORLD, q)
        w = seen * (1 - torch.exp(-rho * SIGMA * ds))
        fog = torch.exp(-a / 55)
        out = out + (w * fog)[:, None] * ((lit * phase)[:, None] * moon + open_[:, None] * amb) + (w * (1 - fog))[:, None] * torch.tensor([.008, .018, .060], device=D)
        if k < steps * .86:
            v = (q[:, None] - src) / BOX
            inside = (v.abs() < .98).all(-1)
            zz = (ident + (v[..., 2] + 1) / 2) / SRC * 2 - 1
            l = F.grid_sample(GLOW, torch.stack([v[..., 0], v[..., 1], zz], -1).reshape(1, 1, 1, -1, 3), align_corners=False)[0, 0, 0, 0].reshape(len(t), SLOTS)
            bolt = bolt + w[:, None] * l * inside
        seen = seen * torch.exp(-rho * SIGMA * ds)
    # behind the clouds: stars, moon, and the lights of towns through the holes
    up = d[:, 2]
    ax, el = torch.atan2(d[:, 0], d[:, 1]), torch.asin(up.clamp(-1, 1))
    st, who = stars(ax * 9 / (focal / .3), el * 9 / (focal / .3), 3.4, .22, .45, t)
    band = bump(el - .16 + ax * .22, .13) * (.4 + n2(ax * .6, el * 1.4, .3))
    space = rgb("#0A1440") * (.35 + .8 * torch.exp(-el.clamp_min(0) / .10))[:, None] + (st * 2.2 * smooth(el, .0, .05))[:, None] * mix(rgb("#A8C4FF"), rgb("#FFE4C8"), who[:, None]) + band[:, None] * rgb("#5058C8") * .28 * smooth(el, 0, .1)[:, None]
    m = torch.acos(mu.clamp(-1, 1))
    space = space + (smooth(-m, -.050, -.040) * 6 + .9 * torch.exp(-m / .09))[:, None] * rgb("#FFF0D8")
    hit = eye[:, 2] / (-up).clamp_min(1e-3)
    gx_, gy_ = eye[:, 0] + d[:, 0] * hit, eye[:, 1] + d[:, 1] * hit
    town = smooth(n2(gx_ / LEN * 2 + .4, gy_ / LEN * 2, .77, 0), .46, .70) * (.15 + 2.6 * smooth(n2(gx_ / LEN * 12, gy_ / LEN * 12, .2, 3), .52, .80))
    land = (town * torch.exp(-hit / 45) * 2.1)[:, None] * rgb("#FF9A30") + rgb("#02040c")
    out = out + seen[:, None] * torch.where((up > 0)[:, None], space, torch.where((hit < 90)[:, None], land, rgb("#0A1440") * .9))
    return out, bolt


def film(pts, size, focal, tilt, spp, batch=30, rays=None):
    T = SECS * FPS
    base, slots = torch.zeros(T, len(pts), 3, device=D), torch.zeros(T // 2, SLOTS, len(pts), device=D)
    for a in range(0, T, batch):
        f = torch.arange(a, min(a + batch, T), device=D, dtype=torch.float32)
        n = len(f)
        p = rays(n, spp) if rays else pts[None, :, None] + (torch.rand(n, len(pts), spp, 2, device=D) * 2 - 1) * size[None, :, None, None]
        t = (f[:, None, None] + (torch.rand(n, len(pts), spp, device=D) - .5) * .9) / FPS
        c, b = render(p.reshape(-1, 2), t.reshape(-1), (f[:, None, None] / FPS).expand(n, len(pts), spp).reshape(-1), focal, tilt)
        base[a:a + n] = c.reshape(n, len(pts), spp, 3).mean(2)
        slots[a // 2:(a + n) // 2] = b.reshape(n, len(pts), spp, SLOTS).mean(2).transpose(1, 2)[::2]
    return base, slots


if __name__ == "__main__":
    t0 = time.perf_counter()
    if "still" in sys.argv:
        for n, t in enumerate((3, 20, 38, 55)):
            for nm, half, w, args in (("k", (3.3, 1.15), 560, (.42, .80)), ("l", (4.5, 1.0), 560, (.30, .25))):
                def look(q, tt):
                    c, b = render(q, tt, tt, *args)
                    return c * .45 + (1 - torch.exp(-b[:, [1, 2, 4]].sum(1) * 26))[:, None] * mix(rgb("#7048FF"), rgb("#F4EEFF"), smooth(b[:, [1, 2, 4]].sum(1), .0, .06)[:, None]) * 2.2 * (n % 2)
                still(f"{sys.argv[2]}/above_{nm}{n}.png", look, t, half, w)
        print("stills", round(time.perf_counter() - t0, 1))
    elif "level" in sys.argv:                               # the lid again, level with the laptop: moon and horizon at the high end, storm below
        L, LS = film(LEVEL, None, .30, .25, 32, rays=lambda n, spp: level_rays(n, spp, AT))
        top = float(LS[::7, :, SEEN].flatten()[:16_000_000].quantile(.9995))
        gray = (L * torch.tensor([.25, .55, .20], device=D)).sum(-1)
        finish_level("above", 1.05 * gray ** 1.4, look=dict(lid_power=1.25, lid_gain=.75), flashl=to_bytes(LS / top, 2.0))
        print("above level:", round(time.perf_counter() - t0, 1), "s, brightest flash", round(top, 3))
    else:
        K, KS = film(KEYS, KSIZE, .42, .80, 56)
        L, LS = film(LID, torch.full((g.LID_N,), LSIZE, device=D), .30, .25, 24)
        top = [float(s.flatten().quantile(.9995)) if s.numel() < 1.6e7 else float(s[::7].flatten()[:16_000_000].quantile(.9995)) for s in (KS, LS)]
        gray = (L * torch.tensor([.25, .55, .20], device=D)).sum(-1)
        finish("above", vivid(K, 1.35) ** 1.3 * .95, 1.05 * gray ** 1.4, fps=FPS, look=dict(sat=1.1, power=1.45, gain=.62, lid_power=1.25, lid_gain=.75), flashk=to_bytes(KS / top[0], 2.0), flashl=to_bytes(LS / top[1], 2.0))
        print("above:", round(time.perf_counter() - t0, 1), "s, brightest flash", [round(v, 3) for v in top])
