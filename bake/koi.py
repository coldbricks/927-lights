"""KOI POND. Sunlight through moving water: a million rays a frame bend at the waves and pile up on the bottom, which is
exactly how a real pond gets its net of light. Five koi swim through it, each with its own markings."""
import subprocess
import tempfile
from studio import *

SECS, DEEP = 72, 1.35
W, H, HX, HY = 768, 224, 4.75, 1.385                        # the part of the pond we film
MX, MY, BX, BY = 1536, 512, 9.5, 3.1667                     # the water itself, bigger, repeating
rng = np.random.default_rng(8)
# ---- water: a spectrum of waves whose speeds are rounded so that the film loops perfectly
kx = torch.fft.rfftfreq(MX, d=2 * BX / MX, device=D)[None] * TAU
ky = torch.fft.fftfreq(MY, d=2 * BY / MY, device=D)[:, None] * TAU
k = torch.sqrt(kx ** 2 + ky ** 2)
gen = torch.Generator(device="cuda").manual_seed(3)
spec = torch.exp(-((k - 3.1) / 1.7) ** 2) + .22 * torch.exp(-((k - 8.0) / 3.0) ** 2)
H0 = torch.complex(torch.randn(k.shape, device=D, generator=gen), torch.randn(k.shape, device=D, generator=gen)) * spec
OMEGA = torch.round(torch.sqrt(2.6 * k + .02 * k ** 3) * SECS / TAU) * TAU / SECS * torch.sign(torch.randn(k.shape, device=D, generator=gen))
X0 = (torch.arange(MX, device=D) + .5) / MX * 2 * BX - BX
Y0 = (torch.arange(MY, device=D) + .5) / MY * 2 * BY - BY


def water(t):
    h = H0 * torch.exp(1j * OMEGA * t)
    return (torch.fft.irfft2(1j * q * h, s=(MY, MX)) for q in (kx, ky))


_gx, _gy = water(0.0)
AMP = .30 / torch.sqrt((_gx ** 2 + _gy ** 2).mean())        # steepness: this decides where the light focuses
OX, OY = torch.meshgrid(X0, Y0, indexing="xy")


def splat(x, y, w=None):
    """Light landing on the bottom. Bilinear, so the net stays smooth."""
    fx, fy = (x + HX) / (2 * HX) * W - .5, (y + HY) / (2 * HY) * H - .5
    i, j = fx.floor(), fy.floor()
    u, v = fx - i, fy - j
    out = torch.zeros(H * W, device=D)
    for a, b, ww in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
        ii, jj = (i + a).long(), (j + b).long()
        ok = (ii >= 0) & (ii < W) & (jj >= 0) & (jj < H)
        out.index_add_(0, (jj * W + ii)[ok], ww[ok])
    return out.reshape(H, W) * (W * H / (4 * HX * HY)) / (MX * MY / (4 * BX * BY))


px = (torch.arange(W, device=D) + .5) / W * 2 * HX - HX
py = (torch.arange(H, device=D) + .5) / H * 2 * HY - HY
PY, PX = torch.meshgrid(py, px, indexing="ij")
P = torch.stack([PX, PY], -1)
ROCK = n2(PX * .13 + .2, PY * .13, .4, 2) * .7 + n2(PX * .5, PY * .5, .1, 1) * .3
FLOOR = mix(rgb("#012C40"), rgb("#04788A"), smooth(ROCK, .30, .72)[..., None]) * mix(torch.tensor(1.0, device=D), rgb("#5078FF") * 1.7, smooth(n2(PX * .06, PY * .06, .9, 0), .45, .7)[..., None])


# ---- fish
class Koi:
    def __init__(self, seed, size, laps, wide, high, base, marks, spots=None, cover=.5, gold=0.0):
        r = np.random.default_rng(seed)
        a = np.linspace(0, TAU, 6001)
        x = wide * np.sin(a + r.random() * TAU) + .55 * np.sin(2 * a + r.random() * TAU) + .30 * np.sin(3 * a + r.random() * TAU)
        y = high * np.sin(a * 2 + r.random() * TAU) + .30 * np.sin(3 * a + r.random() * TAU) + .22 * np.sin(5 * a + r.random() * TAU)
        s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        self.long, self.laps, self.size = float(s[-1]), laps, size
        q = np.linspace(0, s[-1], 4097)
        self.track = torch.tensor(np.stack([np.interp(q, s, x), np.interp(q, s, y)], 1), dtype=torch.float32, device=D)
        self.flick, self.ph, self.seed = round(SECS * r.uniform(.75, 1.15)), r.random(), seed * .173
        self.base, self.marks, self.spots, self.cover, self.gold = rgb(base), rgb(marks), None if spots is None else rgb(spots), cover, gold

    def at(self, s):
        f = (s / self.long).frac()
        f = torch.where(f < 0, f + 1, f) * 4096
        i = f.long().clamp(0, 4095)
        return mix(self.track[i], self.track[i + 1], (f - i)[:, None])

    def draw(self, t, grow=1.0, off=(0.0, 0.0)):
        """Returns color, coverage and a rim darkening for every pixel."""
        n, L = 26, self.size
        s = torch.linspace(0, 1, n, device=D)
        go = (t / SECS * self.laps + self.ph) * self.long + .16 * math.sin(TAU * round(self.laps * 3) * t / SECS)
        spine = self.at(go - s * L)
        tan = torch.zeros_like(spine)
        tan[1:-1], tan[0], tan[-1] = spine[:-2] - spine[2:], spine[0] - spine[1], spine[-2] - spine[-1]
        tan = unit(tan)
        side = torch.stack([-tan[:, 1], tan[:, 0]], -1)
        spine = spine + side * (L * .085 * s ** 1.6 * torch.sin(TAU * (1.05 * s - self.flick * t / SECS)))[:, None] + torch.tensor(off, device=D)
        lo, hi = spine.min(0).values - .34 * L, spine.max(0).values + .34 * L
        i0, i1 = (int(((v + HX) / (2 * HX) * W).clamp(0, W)) for v in (lo[0], hi[0]))
        j0, j1 = (int(((v + HY) / (2 * HY) * H).clamp(0, H)) for v in (lo[1], hi[1]))
        if i1 - i0 < 2 or j1 - j0 < 2:
            return None
        q = P[j0:j1, i0:i1].reshape(-1, 2)
        a, b = spine[:-1], spine[1:]
        ab = b - a
        f = (((q[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)).clamp(0, 1)
        d = (q[:, None] - a - ab * f[..., None])
        dist, m = d.norm(dim=-1).min(1)
        f = f.gather(1, m[:, None])[:, 0]
        u = (m + f) / (n - 1)                               # 0 nose .. 1 tail tip
        lat = (d.gather(1, m[:, None, None].expand(-1, 1, 2))[:, 0] * side[m]).sum(-1)
        body = .118 * L * grow * (torch.sin(math.pi * (u.clamp(0, .80) / .80) ** .58).clamp_min(0) ** .72 + .16 * smooth(u, .55, .8))
        fan = smooth(u, .78, 1.0) * L * .125 * grow * (1 - .45 * bump(lat, .03 * L) * smooth(u, .9, 1))          # the tail opens like a fan
        wide = torch.maximum(body * (u < .82), fan)
        cover = smooth(wide - dist, -.012, .022)
        for sg in (-1, 1):                                  # side fins, rowing
            beat = .5 + .16 * math.sin(TAU * (self.flick * .5 // 1) * t / SECS * 1 + sg)
            root = spine[7] + side[7] * sg * .09 * L
            out = unit(side[7] * sg * 1.0 - tan[7] * (.6 + beat))
            e = q - root
            along, across = e @ out, e @ torch.stack([-out[1], out[0]])
            fin = smooth(-torch.hypot((along - .085 * L) / (.115 * L * grow), across / (.050 * L * grow)), -1.1, -.7)
            cover = torch.maximum(cover, fin * .62)
        w = torch.stack([u * 1.3 * L * .42 + self.seed, lat * .55 + self.seed * 2, torch.full_like(u, self.seed)], -1)
        patch = tex(noises(), w)[:, 0] * .6 + tex(noises(), w * 1.7 + .3)[:, 1] * .4
        c = mix(self.base, self.marks, smooth(patch, .62 - self.cover * .24, .66 - self.cover * .24)[:, None] * smooth(-u, -.90, -.72)[:, None])
        if self.spots is not None:
            k2 = tex(noises(), w * 2.6 + .7)[:, 1]
            c = mix(c, self.spots, smooth(k2, .60, .64)[:, None])
        round_ = torch.sqrt((1 - (dist / wide.clamp_min(1e-3)) ** 2).clamp(0, 1))
        shine = bump(lat - .02 * L, .030 * L) * (1 - smooth(u, .55, .8)) * (.28 + self.gold)
        c = c * (.42 + .75 * round_)[:, None] + shine[:, None]
        return (slice(j0, j1), slice(i0, i1)), c.reshape(j1 - j0, i1 - i0, 3), cover.reshape(j1 - j0, i1 - i0)


# bold ones only: at the size of a keyboard, small spots blur together
FISH = [Koi(1, 2.35, 2, 4.2, .62, "#FFF4EC", "#FF1E00", cover=.60), Koi(2, 2.0, 2, 4.4, .70, "#FFA000", "#FFB400", gold=.45),
        Koi(4, 1.75, 2, 4.6, .78, "#FF4600", "#FF5A00", cover=.5), Koi(6, 1.65, 3, 4.1, .74, "#FFFFFF", "#FFFFFF", gold=.35),
        Koi(7, 1.75, 3, 3.3, .70, "#FFF4EC", "#FF3000", cover=.80)]
_m = 6
PET = torch.tensor(np.stack([rng.uniform(-4.6, 4.6, _m), rng.uniform(-1.15, 1.15, _m), rng.random(_m), rng.uniform(.5, 1.4, _m)], 1), dtype=torch.float32, device=D)


def pond(t):
    gx, gy = water(t)
    gx, gy = gx * AMP, gy * AMP
    net = torch.stack([splat(OX - gx * DEEP * k_, OY - gy * DEEP * k_) for k_ in (.232, .250, .268)], -1)        # each color bends a little differently
    net = net.clamp_max(9)
    sea = FLOOR * (.10 + .62 * net ** 1.45)
    shade = torch.ones(H, W, device=D)
    drawn = []
    for f in FISH:
        s = f.draw(t, 1.10, (.16, -.20))
        if s:
            shade[s[0]] = torch.minimum(shade[s[0]], 1 - .70 * s[2])
    soft = F.avg_pool2d(F.pad(shade[None, None], (6, 6, 6, 6), value=1.0), 13, 1)[0, 0]
    img = sea * soft[..., None]
    light = .62 + .40 * net.mean(-1, keepdim=True).clamp_max(3.2)
    for f in FISH:
        s = f.draw(t)
        if s:
            img[s[0]] = mix(img[s[0]], s[1] * light[s[0]] * 1.25, s[2][..., None])
    # what floats on top: cherry petals, and a little sky shining off the waves
    i0, j0 = (MX - W) // 2, (MY - H) // 2                   # the film is the middle of the water, at the same scale
    sky = smooth((gx * .8 + gy * .6)[j0:j0 + H, i0:i0 + W], .42, .95)
    img = img + sky[..., None] * rgb("#BFE4FF") * .35
    for n in range(_m):
        x, y, ph, sp = PET[n]
        xx = (x + 9.4 * ((t / SECS * (1 + n % 2) + ph) % 1) + 4.7) % 9.4 - 4.7
        yy = y + .10 * math.sin(TAU * (3 * t / SECS + float(ph)))
        d = torch.hypot(PX - xx, (PY - yy) * 1.5)
        k_ = smooth(-d, -.150, -.105)[..., None]
        img = mix(img, rgb("#FF70B0") * (1.2 + .9 * smooth(-d, -.09, 0)[..., None]), k_)
    return torch.flip(img, [0])                             # top row first


def lights(times):
    """Boil the pond down to keys and lid at these moments."""
    KM, LM = lens(KEYS, KSIZE, (HX, HY), (H, W), 8), lens(LID, LSIZE, (HX, HY), (H, W), 6)
    K, L = [], []
    for t in times:
        c = pond(t).reshape(-1, 3)
        K.append(KM @ c)
        L.append(LM @ (c @ torch.tensor([.50, .34, .16], device=D)))
    return torch.stack(K), torch.stack(L)


def look(K, L):
    return vivid(K, 1.35) * 1.30, 1.7 * L ** 1.35


if __name__ == "__main__":
    t0 = time.perf_counter()
    from PIL import Image
    if len(sys.argv) > 1 and sys.argv[1] == "still":
        for n, t in enumerate((3, 14, 25, 38, 50, 63)):
            c = pond(float(t))
            Image.fromarray((tone(vivid(c, 1.25) * 1.15, 9.) ** (1 / 2.2) * 255).byte().cpu().numpy()).save(f"{sys.argv[2]}/koi_{n}.png")
        print("stills", round(time.perf_counter() - t0, 1))
    elif len(sys.argv) > 1 and sys.argv[1] == "part":
        torch.save(lights([f / FPS for f in range(int(sys.argv[2]), SECS * FPS, int(sys.argv[3]))]), sys.argv[4])
    else:
        # Four helpers share the frames. Each spends most of its time waiting for the GPU, so together they finish far sooner.
        n, T = 4, SECS * FPS
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [subprocess.Popen([sys.executable, __file__, "part", str(k), str(n), f"{tmp}/{k}.pt"], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) for k in range(n)]
            if any([j.wait() for j in jobs]):
                raise SystemExit("A helper failed.")
            parts = [torch.load(f"{tmp}/{k}.pt") for k in range(n)]
        K, L = torch.zeros(T, g.N, 3, device=D), torch.zeros(T, g.LID_N, device=D)
        for k, (a, b) in enumerate(parts):
            K[k::n], L[k::n] = a, b
        finish("koi", *look(K, L), burn=9.0)
        print("koi:", round(time.perf_counter() - t0, 1), "s,", f"{T * MX * MY * 3 / 1e9:.1f} billion light rays")
