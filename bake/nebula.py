"""PILLARS. A flight through a star-forming cloud: 3D dust and gas, lit from inside by newborn stars. Teal where the
starlight is fierce, pink where it fades, gold on the edges of the dust, the same reasons the Hubble picture has them."""
from studio import *

SECS, LEN, SIG = 66, 26.0, 2.6
NX, NY, NZ, HX, HY = 208, 144, 416, 6.5, 4.5
gx, gy, gz = ((torch.arange(NX, device=D) + .5) / NX * 2 - 1) * HX, ((torch.arange(NY, device=D) + .5) / NY * 2 - 1) * HY, (torch.arange(NZ, device=D) + .5) / NZ * LEN
rng = np.random.default_rng(21)
PILLARS = [(-1.5, 3.5, .62, 1.3), (1.75, 6.8, .50, .7), (-.95, 10.2, .42, 1.1), (1.25, 14.0, .66, 1.5), (-1.9, 17.4, .55, 1.6), (.85, 20.6, .40, .5), (2.1, 23.6, .6, 1.2)]
SUNS = torch.tensor([(1.5, 1.6, 1.6), (-1.9, 1.9, 5.6), (1.6, 1.4, 9.8), (-1.3, 2.0, 13.4), (1.8, 1.7, 17.6), (-1.2, 1.5, 21.4), (.5, 2.3, 24.6)], device=D)
TINT = [rgb(h) for h in ("#40C8FF", "#60A0FF", "#30E0E8", "#80A0FF", "#40D0FF", "#60B8FF", "#38E8D8")]


def path(t):
    """Where the ship is, in cloud units."""
    a = t * TAU / SECS
    return torch.stack([.55 * torch.sin(a * 2), .25 * torch.sin(a * 3 + 1) - .1, t * LEN / SECS], -1)


def dust(p):
    x, y, z = p.unbind(-1)
    w = torch.stack([x, y, z], -1) / LEN
    a, b = tex(noises(), w * 2), tex(noises(), w * 6 + .37)
    f = a[..., 1] * .62 + b[..., 2] * .38
    lane = torch.hypot(x - .55 * torch.sin(z / LEN * TAU * 2), (y + .1) * 1.15)
    wall = smooth(f + .20 * smooth(lane, 1.4, 3.6) - .30 * smooth(-lane, -1.9, -.6), .56, .74)
    post = 0
    for px, pz, r, top in PILLARS:
        dz = (z - pz + LEN / 2) % LEN - LEN / 2
        lean = px + .22 * torch.sin(y * 1.7 + pz) + (b[..., 1] - .5) * .55
        rad = r * (1 + .55 * (-y - .2).clamp_min(0)) * (.62 + .85 * b[..., 2])
        post = torch.maximum(post if torch.is_tensor(post) else torch.zeros_like(x), smooth(-torch.hypot(x - lean, dz) / rad, -1.05, -.55) * smooth(top - y + (a[..., 2] - .5) * .9, -.08, .22))
    return torch.maximum(wall, post)


def read(vol, p):
    q = torch.stack([p[..., 0] / HX, p[..., 1] / HY, (p[..., 2] / LEN - torch.floor(p[..., 2] / LEN)) * 2 - 1], -1)
    return F.grid_sample(vol, q.reshape(1, 1, 1, -1, 3), align_corners=False, padding_mode="border").reshape(vol.shape[1], *p.shape[:-1])


grid = lambda k: torch.stack(torch.broadcast_tensors(gx[None, None], gy[None, :, None], gz[k][:, None, None]), -1)
RHO = torch.cat([dust(grid(k)) for k in torch.arange(NZ, device=D).split(26)])[None, None]
parts = []
for k in torch.arange(NZ, device=D).split(26):
    p, light = grid(k), torch.zeros(3, len(k), NY, NX, device=D)
    for s, c in zip(SUNS, TINT):
        v = s - p
        v[..., 2] = (v[..., 2] + LEN / 2) % LEN - LEN / 2
        r = v.norm(dim=-1)
        tau = 0
        for j in range(16):
            tau = tau + read(RHO, p + v * ((j + .5) / 16))[0]
        light += c[:, None, None, None] * (torch.exp(-tau * r / 16 * SIG * .8) / (r * r + .35))
    parts.append(light)
WORLD = torch.cat([RHO[0], torch.cat(parts, 1)])[None]
n_ = 90
FIELD = torch.tensor(np.stack([rng.uniform(-5, 5, n_), rng.uniform(-3.4, 3.8, n_), rng.uniform(0, LEN, n_)], 1), dtype=torch.float32, device=D)
FIELD = FIELD[(torch.hypot(FIELD[:, 0], FIELD[:, 1]) > 1.1)]
ALL = torch.cat([SUNS, FIELD])
MAG = torch.cat([torch.full((len(SUNS),), 1.0, device=D), torch.tensor(rng.uniform(.10, .42, len(FIELD)), dtype=torch.float32, device=D)])
WARMTH = torch.tensor(rng.random(len(ALL)), dtype=torch.float32, device=D)


def fly(p, t, focal, size, steps=96):
    eye = path(t)
    ahead = unit(path(t + 5.0) - eye + torch.stack([.55 * torch.sin(t * TAU / 33), .30 * torch.sin(t * TAU / 22 + 2), 0 * t], -1))
    right = unit(torch.linalg.cross(torch.tensor([0., 1, 0], device=D).expand_as(ahead), ahead))
    up = torch.linalg.cross(ahead, right)
    a = .16 * torch.sin(t * TAU / 33 + 1)
    x, y = p[:, 0] * torch.cos(a) - p[:, 1] * torch.sin(a), p[:, 0] * torch.sin(a) + p[:, 1] * torch.cos(a)
    d = unit(ahead + right * (x * focal)[:, None] + up * (y * focal)[:, None])
    seen, out, hist = torch.ones_like(t), torch.zeros(len(t), 3, device=D), []
    jit, reach = torch.rand_like(t), 11.0
    edges = [(.15 + reach * (k / steps) ** 1.35) for k in range(steps + 1)]
    for k in range(steps):
        ds = edges[k + 1] - edges[k]
        q = eye + d * (edges[k] + ds * jit)[:, None]
        w = read(WORLD, q)
        rho, L = w[0], w[1:].T
        i = L.sum(-1)
        ion = i / (i + .55)
        gas = .05 + .95 * smooth(tex(noises(), q / LEN * 4 + .2)[:, 1] * .6 + tex(noises(), q / LEN * 9 + .6)[:, 2] * .4, .40, .72)
        # clear gas glows by itself; dust shows its lit skin
        hot = smooth(i, .42, 1.2)
        glow = (gas * (1 - rho))[:, None] * (L * (.045 + .125 * hot)[:, None] + (bump(torch.log(i.clamp_min(.01) / .34), .46) * .040)[:, None] * rgb("#FF1468") + (.012 * smooth(-i, -.30, -.05))[:, None] * rgb("#4A20FF"))
        skin = (rho * (1 - .55 * rho))[:, None] * (i[:, None] * mix(rgb("#FF6A10"), rgb("#FFC868"), (ion ** 2)[:, None]) * .46 + L * .05)
        step = 1 - torch.exp(-rho * SIG * 1.5 * ds)
        out = out + (seen * ds)[:, None] * glow * 3.0 + (seen * step)[:, None] * skin * .82
        seen = seen * (1 - step)
        hist.append(seen)
    hist = torch.stack(hist)
    for s, m, w in zip(ALL, MAG, WARMTH):                   # the stars themselves, hidden when dust is in front
        v = s - eye
        v = torch.stack([v[:, 0], v[:, 1], v[:, 2] % LEN], -1)
        far = v.norm(dim=-1)
        k = (((far - .15) / reach).clamp(0, .999) ** (1 / 1.35) * steps).long().clamp(0, steps - 1)
        clear = hist.gather(0, k[None])[0] * smooth(-far, -reach * 1.6, -reach * .8) * smooth(far, .25, .9)
        ang = torch.linalg.cross(d, v / far[:, None]).norm(dim=-1) + ((d * v).sum(-1) < 0) * 9
        core = torch.exp(-(ang / (size * (.55 + .5 * m))) ** 2) * (2.2 + 7 * m) + m * .20 * torch.exp(-ang / (size * 3.6))
        out = out + (core * clear)[:, None] * mix(rgb("#A0C8FF"), rgb("#FFE6C8"), w)
    return out


def keys(p, t):
    return vivid(fly(p, t, .40, .055) * 1.55, 1.5)


def lid(p, t):
    return (fly(p, t, .30, .020) * torch.tensor([.42, .42, .16], device=D)).sum(-1) * 1.9


if __name__ == "__main__":
    t0 = time.perf_counter()
    if len(sys.argv) > 1 and sys.argv[1] == "still":
        for n, t in enumerate((2, 11, 20, 29, 38, 50)):
            still(f"{sys.argv[2]}/neb_k{n}.png", keys, t, (3.3, 1.15), 480)
            still(f"{sys.argv[2]}/neb_l{n}.png", lid, t, (4.5, 1.0), 480, gray=True)
        print("stills", round(time.perf_counter() - t0, 1))
    else:
        shoot("nebula", SECS, keys, lid, spp=56, lspp=20, batch=16, burn=10.0, look=dict(sat=1.35, power=1.40, gain=1.55, lid_power=2.0, lid_gain=2.0))
