"""LIQUID CHROME. Seven blobs of mercury merge and split in a dark studio with neon tubes on the walls. Real mirror
reflections, three bounces deep, so the blobs also reflect each other."""
from studio import *

SECS = 66
rng = np.random.default_rng(4)
NB = 7
AMP = torch.tensor(np.stack([rng.uniform(1.0, 2.6, NB), rng.uniform(.30, .75, NB), rng.uniform(.2, .8, NB)], 1), dtype=torch.float32, device=D)
FRQ = torch.tensor(np.stack([rng.integers(2, 6, NB), rng.integers(3, 8, NB), rng.integers(2, 6, NB)], 1), dtype=torch.float32, device=D)
PHS = torch.tensor(rng.random((NB, 3)) * TAU, dtype=torch.float32, device=D)
RAD = torch.tensor([.74, .60, .52, .46, .56, .40, .34], device=D)


def blobs(t):
    """Centers of the blobs, (n, 7, 3)."""
    return AMP * torch.sin(TAU * FRQ * (t / SECS)[:, None, None] + PHS)


def dist(p, c):
    d = (p[:, None] - c).norm(dim=-1) - RAD
    k = 7.0
    wob = .035 * torch.sin(p[:, 0] * 5 + 2 * p[:, 1]) * torch.sin(p[:, 1] * 6 + p[:, 2] * 4)
    return -torch.logsumexp(-k * d, dim=-1) / k + wob


def normal(p, c):
    e = .004
    n = torch.stack([dist(p + torch.tensor(v, device=D) * e, c) - dist(p - torch.tensor(v, device=D) * e, c) for v in ((1., 0, 0), (0, 1., 0), (0, 0, 1.))], -1)
    return unit(n)


def studio_(d, t):
    """What hangs in the room: neon tubes, two white soft boxes, a faint colored haze on the walls."""
    a, y = torch.atan2(d[:, 0], d[:, 2]), d[:, 1]
    s = TAU * t / SECS
    c = torch.zeros(len(d), 3, device=D)
    for at, w, lo, hi, col, amp in ((-.9, .10, -.75, .75, "#FF0A78", 6.5), (.85, .10, -.75, .75, "#00B4FF", 6.5), (2.5, .16, -.6, .9, "#7A1EFF", 5.0), (-2.4, .16, -.9, .6, "#FF6A00", 5.0)):
        da = torch.remainder(a - at - .5 * torch.sin(s + at) + math.pi, TAU) - math.pi
        c = c + (bump(da, w) * smooth(y, lo, lo + .15) * smooth(-y, -hi, -hi + .15) * amp)[:, None] * rgb(col) + (bump(da, .75) * .20)[:, None] * rgb(col)
    top = smooth(y, .72, .80) * smooth(-(d[:, 0] - .25 * torch.sin(s * 2)).abs(), -.52, -.46)
    c = c + (top * 3.4)[:, None] * torch.tensor([1.0, .98, .95], device=D)
    key = smooth(-(a - .15 - .9 * torch.sin(s)).abs(), -.20, -.16) * smooth(-(y - .42).abs(), -.16, -.12)
    c = c + (key * 4.0)[:, None] * torch.tensor([.95, .97, 1.0], device=D)
    low = smooth(-y, .45, .95)
    return c + (low * .22)[:, None] * rgb("#2030FF") + .004


def chrome(p, t, focal, back):
    n = len(p)
    o = torch.stack([p[:, 0] * .0, p[:, 1] * .0, torch.full((n,), 6.0, device=D)], -1)
    d = unit(torch.stack([p[:, 0] * focal, p[:, 1] * focal, -torch.ones(n, device=D)], -1))
    c = blobs(t)
    out, carry = torch.zeros(n, 3, device=D), torch.ones(n, 3, device=D)
    live = torch.arange(n, device=D)
    for bounce in range(3):
        x, s = o, torch.zeros(len(o), device=D)
        hit = torch.zeros(len(o), dtype=torch.bool, device=D)
        for _ in range(44 if bounce == 0 else 26):
            h = dist(x, c)
            hit = h < .004
            x = torch.where(hit[:, None], x, x + d * (h * .92).clamp_min(.003)[:, None])
        miss = (~hit).nonzero()[:, 0]
        if len(miss):
            sky = studio_(d[miss], t[live[miss]]) * (back if bounce == 0 else 1.0)
            out[live[miss]] += carry[miss] * sky
        go = hit.nonzero()[:, 0]
        if not len(go):
            return out
        x, d, c, carry, live = x[go], d[go], c[go], carry[go], live[go]
        nn = normal(x, c)
        cs = -(d * nn).sum(-1)
        f = .80 + .20 * (1 - cs.clamp(0, 1)) ** 5
        d = unit(d + nn * (2 * cs)[:, None])
        o = x + nn * .02
        carry = carry * f[:, None] * torch.tensor([.97, .98, 1.0], device=D)
    out[live] += carry * studio_(d, t[live]) * .8
    return out


def keys(p, t):
    return vivid(chrome(p, t, .185, .05), 1.5) * 1.15


def lid(p, t):
    return (chrome(p, t, .150, .0) * torch.tensor([.40, .34, .26], device=D)).sum(-1) * 1.5


if __name__ == "__main__":
    t0 = time.perf_counter()
    if len(sys.argv) > 1 and sys.argv[1] == "still":
        for n, t in enumerate((3, 14, 25, 38, 50, 60)):
            still(f"{sys.argv[2]}/chr_k{n}.png", keys, t, (3.4, 1.2), 480)
            still(f"{sys.argv[2]}/chr_l{n}.png", lid, t, (4.5, 1.0), 480, gray=True)
        print("stills", round(time.perf_counter() - t0, 1))
    else:
        shoot("chrome", SECS, keys, lid, spp=96, lspp=40, batch=16, burn=7.0)
