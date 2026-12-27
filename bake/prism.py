"""DARK SIDE. A beam of white light, a glass prism, six colors. Nothing is drawn: every frame, thousands of rays go
through real glass, bend by color, bounce off the inside and light up the haze, and you see where they went."""
from studio import *

SECS, RAYS = 64, 14_000
W, H, HX, HY = 720, 216, 4.6, 1.38
R0 = 1.02                                                   # size of the prism, center to corner
SIX = [rgb(h) for h in ("#FF0A08", "#FF5A00", "#FFD800", "#10E028", "#0A58FF", "#8A10FF")]


def spectrum(u):
    """0 red .. 1 violet, balanced so that all of them together make pure white."""
    return ramp(u, [(k / 5, tuple(float(v) for v in SIX[k])) for k in range(6)]) * WHITE


WHITE = torch.ones(3, device=D)
WHITE = .42 / spectrum(torch.linspace(0, 1, 4000, device=D)).mean(0)


def corners(a, size=R0):
    th = a + math.pi / 2 + torch.arange(3, device=D) * TAU / 3
    return torch.stack([torch.cos(th), torch.sin(th)], -1) * size + torch.tensor([-.25, -.10 * (size / R0)], device=D)


def lines(img, a, b, col, step=.0128, fade=None):
    """Light along segments a -> b (n, 2) into the picture."""
    L = (b - a).norm(dim=-1)
    n = 760
    k = (torch.arange(n, device=D) + torch.rand(len(a), 1, device=D)) * step
    on = k < L[:, None]
    p = a[:, None] + unit(b - a)[:, None] * k[..., None]
    fx, fy = (p[..., 0] + HX) / (2 * HX) * W, (HY - p[..., 1]) / (2 * HY) * H
    i, j = fx.long(), fy.long()
    ok = on & (fx >= 0) & (i < W) & (fy >= 0) & (j < H)
    w = ok.float() if fade is None else ok * fade(p)
    m = ok.nonzero(as_tuple=True)
    img.index_add_(0, j[m] * W + i[m], col[m[0]] * w[m][:, None])


def pose(t):
    """The prism rocks, then spins once, and comes back to the pose on the record."""
    s = t / SECS
    return .10 + .15 * math.sin(TAU * s * 2) + (-TAU / 3) * ease((t - 34) / 16), .42 + .05 * math.sin(TAU * s * 3)


def shot(t):
    a, tilt = pose(t)
    c = corners(torch.tensor(a, device=D))
    e0, e1 = c, torch.roll(c, -1, 0)
    nrm = unit(torch.stack([(e1 - e0)[:, 1], -(e1 - e0)[:, 0]], -1))                     # outward
    n = RAYS
    u = torch.rand(n, device=D)
    wide = (torch.randn(n, device=D) * .33).clamp(-1, 1) * .060
    d = torch.tensor([math.cos(tilt), math.sin(tilt)], device=D).expand(n, 2)
    aim = torch.tensor([-.62, .10], device=D)
    o = aim - d * 5.2 + torch.stack([-d[:, 1], d[:, 0]], -1) * wide[:, None]
    glass = 1.30 + .33 * u ** 1.1                          # far more spread than real glass, on purpose
    comb = .22 + 1.25 * bump((u * 6).frac() - .5, .17)      # on the lid, which has no color, the fan is six separate rays
    col = torch.cat([spectrum(u), comb[:, None]], -1)
    img = torch.zeros(W * H, 4, device=D)
    inside, e = torch.zeros(n, dtype=torch.bool, device=D), torch.ones(n, device=D)
    beat = t % 1.0
    for hop in range(6):
        ed = e1 - e0
        den = d[:, None, 0] * ed[None, :, 1] - d[:, None, 1] * ed[None, :, 0]
        den = torch.where(den.abs() < 1e-7, 1e-7, den)
        r = e0[None] - o[:, None]
        s = (r[..., 0] * ed[None, :, 1] - r[..., 1] * ed[None, :, 0]) / den
        q = (r[..., 0] * d[:, None, 1] - r[..., 1] * d[:, None, 0]) / den
        s = torch.where((s > 1e-4) & (q > 0) & (q < 1), s, 1e9)
        far, k = s.min(-1)
        miss = far > 1e8
        end = o + d * torch.where(miss, 9.0, far)[:, None]
        # a pulse of light travels down the beam once a second, like a heartbeat
        lines(img, o, end, col * (e * torch.where(inside, .55, 1.0))[:, None], fade=lambda p: 1 + 1.5 * bump((((p[..., 0] + 5) / 9.5 - beat * 1.9 + .5) % 1.9) - .5, .085))
        go = (~miss).nonzero()[:, 0]
        if not len(go):
            break
        o, d, col, glass, inside, e, k, end = o[go], d[go], col[go], glass[go], inside[go], e[go], k[go], end[go]
        nn = nrm[k] * torch.where(inside, -1.0, 1.0)[:, None]
        ratio = torch.where(inside, glass, 1 / glass)
        ci = -(d * nn).sum(-1)
        s2 = ratio ** 2 * (1 - ci ** 2)
        tir = s2 >= 1
        ct = torch.sqrt((1 - s2).clamp_min(0))
        n1, n2_ = torch.where(inside, glass, 1.0), torch.where(inside, 1.0, glass)
        rs, rp = (n1 * ci - n2_ * ct) / (n1 * ci + n2_ * ct), (n1 * ct - n2_ * ci) / (n1 * ct + n2_ * ci)
        rf = torch.where(tir, 1.0, .5 * (rs ** 2 + rp ** 2))
        bounce = torch.rand(len(go), device=D) < rf
        refl = d + nn * (2 * ci)[:, None]
        refr = d * ratio[:, None] + nn * (ratio * ci - ct)[:, None]
        d = unit(torch.where(bounce[:, None], refl, refr))
        inside = torch.where(bounce, inside, ~inside)
        o = end + d * 1e-3
    img = img.reshape(H, W, 4) / n * 90
    # the glass itself: a pale edge, a little lit from within
    yy, xx = torch.meshgrid(HY - (torch.arange(H, device=D) + .5) / H * 2 * HY, (torch.arange(W, device=D) + .5) / W * 2 * HX - HX, indexing="ij")
    P = torch.stack([xx, yy], -1)
    side = ((P[:, :, None] - e0) * nrm).sum(-1).amax(-1)
    rim = bump(side, .045) + .35 * smooth(-side, .0, .42) * (side < 0) * .25
    return img, rim


if __name__ == "__main__":
    t0 = time.perf_counter()
    from PIL import Image
    KM, LM = lens(KEYS, KSIZE, (HX, HY), (H, W), 8), lens(LID, LSIZE, (HX, HY), (H, W), 6)
    times = (2.4, 12.3, 24.6, 38.2, 42.0, 46.5) if len(sys.argv) > 1 else [f / FPS for f in range(SECS * FPS)]
    K, L = [], []
    for n, t in enumerate(times):
        img, rim = shot(t)
        img, six = img[..., :3], img[..., 3]
        big = F.avg_pool2d(img.permute(2, 0, 1)[None], 9, 1, 4)[0].permute(1, 2, 0)
        c = img * .60 + big * .75 + rim[..., None] * rgb("#8CB8FF") * .62
        if len(sys.argv) > 1:
            Image.fromarray((tone(c * 1.4, 7.) ** (1 / 2.2) * 255).byte().cpu().numpy()).save(f"{sys.argv[2]}/pri_{n}.png")
            continue
        K.append(KM @ c.reshape(-1, 3))
        L.append(LM @ (six * .95 + rim * .75).reshape(-1))
    if K:
        finish("prism", vivid(torch.stack(K), 1.15) * 2.0, torch.stack(L) * 1.35, burn=9.0, look=dict(sat=1.35, power=1.2, gain=1.15))
        print("prism:", f"{RAYS * SECS * FPS / 1e6:.0f} million rays,", round(time.perf_counter() - t0, 1), "s")
