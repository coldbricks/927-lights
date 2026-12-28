"""The film studio. Renders on the GPU, then boils every frame down to 117 lamps and 810 lid lights.

Each light is the average of many rays spread over its own area and over the time its frame is up, so nothing
stair-steps and motion blurs like a real camera. Runs on the system Python with torch (CUDA 12); the player needs neither.
"""
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lights import geometry as g

if not torch.cuda.is_available():
    raise SystemExit("The studio needs the GPU: torch with CUDA 12 on the system Python.")
D, TAU, FPS = torch.device("cuda"), 2 * math.pi, 50
torch.manual_seed(7)
torch.set_grad_enabled(False)

# Where every light looks. Keys: x -3.2..3.2, y -1 (space bar) .. 1. Lid: x -4.5..4.5, y -1..1. Up is up.
_kx, _ky = (g.X - 201.5) / 54.5, (114.5 - g.Y) / 54.5
_kx = np.where(g.IS_BAR, np.sign(_kx) * np.where(np.abs(_kx) > 3.6, 3.62, 3.40), _kx)
_ky = np.where(g.IS_BAR, np.where(g.IS_FRONT, -1.22, 1.22), np.clip(_ky, -1.2, 1.1))
KEYS = torch.tensor(np.stack([_kx, _ky], 1), dtype=torch.float32, device=D)
KSIZE = torch.tensor(np.where(g.IS_KEY, .16, .26), dtype=torch.float32, device=D)
LID = torch.tensor(np.stack([(g.LID_U - 33.5) / 7.5, (7 - g.LID_V) / 7.5], 1), dtype=torch.float32, device=D)
LSIZE = 1 / 15
# The lid once more, for a picture that is level with the laptop: x -4.5..4.5, y -3.1..3.1, seen through the slanted banner. The whole
# 68 x 15 grid, so FLIP LID works too. Every light looks at its own diamond of the grid.
LEVEL = torch.tensor(np.stack([(g.LU.ravel() - 33.5) / 7.5, (7 - g.LV.ravel()) / 7.5], 1), dtype=torch.float32, device=D)
DIAMOND = torch.tensor([[1, -g.RISE], [-1, -g.RISE]], dtype=torch.float32, device=D) / g.STEP / 7.5
SEEN = torch.tensor(g.LID_MASK.ravel(), device=D)


# ---- math ----------------------------------------------------------------------------------------
def rgb(h):
    """A color as linear light."""
    return (torch.tensor([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], device=D)) ** 2.2


def smooth(x, a, b):
    k = ((x - a) / (b - a)).clamp(0, 1)
    return k * k * (3 - 2 * k)


def bump(x, w):
    return torch.exp(-(x / w) ** 2)


def mix(a, b, k):
    return a + (b - a) * k


def ramp(x, stops):
    """Color by position: stops are (at, '#hex' or linear rgb)."""
    x = x[..., None]
    out = (rgb(stops[0][1]) if isinstance(stops[0][1], str) else torch.tensor(stops[0][1], device=D)).expand(*x.shape[:-1], 3)
    for (a, _), (b, h) in zip(stops, stops[1:]):
        out = mix(out, rgb(h) if isinstance(h, str) else torch.tensor(h, device=D), ((x - a) / (b - a)).clamp(0, 1))
    return out


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def hash1(*n):
    """Random 0..1 from integers, the same every time."""
    h = torch.zeros_like(n[0], dtype=torch.float64)
    for k, v in zip((12.9898, 78.233, 37.719, 9.151), n):
        h = h + v.double() * k
    return (torch.sin(h) * 43758.5453).frac().abs().float()


# ---- noise from textures -------------------------------------------------------------------------
def _perlin(size, cells, seed):
    """Gradient noise in a cube that tiles, about -1..1."""
    r = torch.Generator(device="cpu").manual_seed(seed)
    grad = unit(torch.randn(cells, cells, cells, 3, generator=r)).to(D)
    c = torch.arange(size, device=D) / size * cells
    i, f = c.long(), c.frac()
    w = f ** 3 * (f * (f * 6 - 15) + 10)
    out = 0
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                gr = grad[((i + dz) % cells)[:, None, None], ((i + dy) % cells)[None, :, None], ((i + dx) % cells)[None, None, :]]
                dot = gr[..., 0] * (f - dx)[None, None, :] + gr[..., 1] * (f - dy)[None, :, None] + gr[..., 2] * (f - dz)[:, None, None]
                out = out + dot * (w if dx else 1 - w)[None, None, :] * (w if dy else 1 - w)[None, :, None] * (w if dz else 1 - w)[:, None, None]
    return out * 1.5


def _worley(size, cells, seed):
    """Distance to the nearest of random points, tiling. 0 at a point, about 1 far away."""
    r = torch.Generator(device="cpu").manual_seed(seed)
    pts = torch.rand(cells, cells, cells, 3, generator=r).to(D)
    c = torch.arange(size, device=D) / size * cells
    i, f = c.long(), c.frac()
    best = torch.full((size, size, size), 9.0, device=D)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                p = pts[((i + dz) % cells)[:, None, None], ((i + dy) % cells)[None, :, None], ((i + dx) % cells)[None, None, :]]
                d = (p[..., 0] + dx - f[None, None, :]) ** 2 + (p[..., 1] + dy - f[None, :, None]) ** 2 + (p[..., 2] + dz - f[:, None, None]) ** 2
                best = torch.minimum(best, d)
    return best.sqrt()


def tile(vol):
    """Make a (C, D, H, W) block ready for tex(): one extra layer on each side, so it wraps without a seam."""
    return F.pad(vol[None], (1, 1, 1, 1, 1, 1), mode="circular")


def tex(vol, p):
    """Read a tile()d block at p (..., 3) = x, y, z in whole tiles. Returns (..., C)."""
    n = torch.tensor([vol.shape[4], vol.shape[3], vol.shape[2]], device=D, dtype=torch.float32)
    q = ((p - p.floor()) * (n - 2) + .5) / n * 2 - 1 + 1 / n                # texel centers sit at +.5
    s = p.shape[:-1]
    return F.grid_sample(vol, q.reshape(1, 1, 1, -1, 3), mode="bilinear", align_corners=False, padding_mode="border").reshape(vol.shape[1], -1).T.reshape(*s, -1)


_cache = {}


def noises():
    """Channels: 0 smooth noise, 1 rich noise (four octaves), 2 billows like cauliflower, 3 fine noise. All 0..1, tiling every 1.0."""
    if "n" not in _cache:
        a, b, c, d = (_perlin(128, n, s) for n, s in ((4, 1), (8, 2), (16, 3), (32, 4)))
        w = .625 * (1 - _worley(128, 4, 5)) + .25 * (1 - _worley(128, 8, 6)) + .125 * (1 - _worley(128, 16, 7))
        level = lambda v: ((v - v.mean()) / v.std() * .18 + .5).clamp(0, 1)
        _cache["n"] = tile(torch.stack([level(a), level(a + .5 * b + .25 * c + .125 * d), level(w), level(c + .5 * d)]))
    return _cache["n"]


def fbm(p, ch=1):
    return tex(noises(), p)[..., ch]


def n2(x, y, z=0.0, ch=1):
    """Noise on a plane; z is time or a different patch."""
    z = z if torch.is_tensor(z) else torch.full_like(x, z)
    return tex(noises(), torch.stack(torch.broadcast_tensors(x, y, z), -1))[..., ch]


def stars(x, y, per=1.0, size=.35, share=.3, t=None):
    """Round stars on a grid of cells `1/per` wide. size is in cells. Returns (light, a random number per star)."""
    gx, gy = (x * per).floor(), (y * per).floor()
    light, who = torch.zeros_like(x), torch.zeros_like(x)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx, cy = gx + dx, gy + dy
            on, a, b, m = hash1(cx, cy) < share, hash1(cx, cy + 71), hash1(cx + 33, cy), hash1(cx + 7, cy + 19)
            d = torch.hypot(x * per - cx - .15 - .7 * a, y * per - cy - .15 - .7 * b)
            s = torch.where(on, torch.exp(-(d / size) ** 2) * (.15 + .85 * m ** 3), 0.0)
            if t is not None:
                s = s * (.75 + .25 * torch.sin(t * (2 + 5 * a) + 40 * b))
            who = torch.where(s > light, m, who)
            light = torch.maximum(light, s)
    return light, who


# ---- camera to lights ----------------------------------------------------------------------------
def tone(c, burn=5.0):
    """Exposure to 0..1. Colors keep their hue; only real highlights burn out to white."""
    m = c.amax(-1, keepdim=True).clamp_min(1e-6)
    out = c * ((1 - torch.exp(-m)) / m)
    return out + (out.amax(-1, keepdim=True) - out) * ((m - 1.3) / burn).clamp(0, 1) * .85


def vivid(c, k):
    """k > 1 deepens the colors."""
    gray = (c * torch.tensor([.3, .59, .11], device=D)).sum(-1, keepdim=True)
    return (gray + (c - gray) * k).clamp_min(0)


def to_bytes(x, gamma):
    return (x.clamp(0, 1) ** (1 / gamma) * 255 + .5).to(torch.uint8).cpu().numpy()


def grade(k, sat=1.0, power=1.0, gain=1.0, pop=1.0, lid=None, lid_power=1.0, lid_gain=1.0):
    """Color correction on finished pictures, 0..1 linear: sat deepens the colors, power > 1 adds contrast, and pop
    exaggerates how far every light strays from its own average, so slow swirls can be seen moving."""
    k = (vivid(k, sat).clamp_min(0) ** power * gain).clamp(0, 1)
    k = (k.mean(0, keepdim=True) * (1 - pop) + k * pop).clamp(0, 1)
    return k if lid is None else (k, (lid.clamp_min(0) ** lid_power * lid_gain).clamp(0, 1))


def regrade(name, **how):
    """Grade a film that is already on disk. Put the same numbers in its finish(look=...) so the next render matches."""
    out = HERE.parent / "films" / f"{name}.npz"
    with np.load(out) as z:
        r = {k: z[k] for k in z.files}
    k, l = grade((torch.tensor(r["keys"], device=D) / 255) ** 1.8, lid=(torch.tensor(r["lid"], device=D) / 255) ** 1.6, **how)
    r["keys"], r["lid"] = to_bytes(k, 1.8), to_bytes(l, 1.6)
    np.savez_compressed(out, **r)
    print(f"{name}: graded, light {r['keys'][:, g.IS_KEY].mean() / 255:.2f} / {r['lid'].mean() / 255:.2f}")


def seal(x, n):
    """Closes the loop: the film was shot n frames too long, so its tail dissolves into its start."""
    if not n:
        return x
    w = torch.linspace(0, 1, n, device=D)
    w = (w * w * (3 - 2 * w)).reshape(-1, *[1] * (x.dim() - 1))
    x[:n] = x[-n:] * (1 - w) + x[:n] * w
    return x[:-n]


def finish(name, keys, lid, fps=FPS, blend=0.0, burn=5.0, look=None, **extra):
    """Linear light in, film out: closes the loop, then saves what the player reads. keys (T, 117, 3), lid (T, 810)."""
    keys, lid = (seal(x, round(blend * fps)) for x in (keys, lid))
    k, l = grade(tone(keys, burn), lid=1 - torch.exp(-lid.clamp_min(0)), **(look or {}))
    k, l = to_bytes(k, 1.8), to_bytes(l, 1.6)
    out = HERE.parent / "films" / f"{name}.npz"
    np.savez_compressed(out, keys=k, lid=l, fps=np.float32(fps), **extra)
    print(f"{name}: {len(k)} frames, {len(k) / fps:.0f} s, {out.stat().st_size / 2**20:.1f} MB, light {k[:, g.IS_KEY].mean() / 255:.2f} / {l.mean() / 255:.2f}")


def shoot(name, secs, keys, lid, spp=96, lspp=None, batch=10, shutter=.9, blend=0.0, fps=FPS, save=True, burn=5.0, look=None):
    """keys(p, t) -> (n, 3) and lid(p, t) -> (n,): linear light at points p (n, 2) and times t (n,)."""
    lspp, T, t0 = lspp or spp, round((secs + blend) * fps), time.perf_counter()
    K, L = torch.zeros(T, g.N, 3, device=D), torch.zeros(T, g.LID_N, device=D)
    for a in range(0, T, batch):
        f = torch.arange(a, min(a + batch, T), device=D, dtype=torch.float32)
        n = len(f)
        p = KEYS[None, :, None] + (torch.rand(n, g.N, spp, 2, device=D) * 2 - 1) * KSIZE[None, :, None, None]
        t = (f[:, None, None] + (torch.rand(n, g.N, spp, device=D) - .5) * shutter) / fps
        K[a:a + n] = keys(p.reshape(-1, 2), t.reshape(-1)).reshape(n, g.N, spp, 3).mean(2)
        p = LID[None, :, None] + (torch.rand(n, g.LID_N, lspp, 2, device=D) * 2 - 1) * LSIZE
        t = (f[:, None, None] + (torch.rand(n, g.LID_N, lspp, device=D) - .5) * shutter) / fps
        L[a:a + n] = lid(p.reshape(-1, 2), t.reshape(-1)).reshape(n, g.LID_N, lspp).mean(2)
    rays = T * (g.N * spp + g.LID_N * lspp)
    print(f"{name}: {rays / 1e6:,.0f} million rays in {time.perf_counter() - t0:.1f} s")
    if save:
        finish(name, K, L, fps, blend, burn, look)
    return K, L


def level_rays(n, spp, at):
    """Points all over every light for n frames, (n, 1020, spp, 2). `at` is the spot of the lid's picture that the middle of the banner looks at."""
    return LEVEL[None, :, None] + (torch.rand(n, len(LEVEL), spp, 2, device=D) - .5) @ DIAMOND + torch.tensor(at, device=D)


def finish_level(name, lid, fps=FPS, blend=0.0, look=None, **extra):
    """The level lid of a film that exists. lid (T, 1020); give it the look of the film's own finish(), so both are equally bright."""
    look = look or {}
    lid = 1 - torch.exp(-seal(lid, round(blend * fps)).clamp_min(0))
    l = to_bytes(lid ** look.get("lid_power", 1.0) * look.get("lid_gain", 1.0), 1.6)
    out = HERE.parent / "films" / f"{name}_level.npz"
    np.savez_compressed(out, lid=l, **extra)
    print(f"{name} level: {len(l)} frames, {out.stat().st_size / 2**20:.1f} MB, light {l[:, g.LID_MASK.ravel()].mean() / 255:.2f}")


def shoot_level(name, secs, lid, at, spp=64, batch=10, shutter=.9, blend=0.0, fps=FPS, look=None):
    """The same lid(p, t) as shoot(), level with the laptop."""
    T, t0 = round((secs + blend) * fps), time.perf_counter()
    L = torch.zeros(T, len(LEVEL), device=D)
    for a in range(0, T, batch):
        f = torch.arange(a, min(a + batch, T), device=D, dtype=torch.float32)
        n = len(f)
        t = (f[:, None, None] + (torch.rand(n, len(LEVEL), spp, device=D) - .5) * shutter) / fps
        L[a:a + n] = lid(level_rays(n, spp, at).reshape(-1, 2), t.reshape(-1)).reshape(n, len(LEVEL), spp).mean(2)
    print(f"{name} level: {L.numel() * spp / 1e6:,.0f} million rays in {time.perf_counter() - t0:.1f} s")
    finish_level(name, L, fps, blend, look)


def still(path, shader, t, half=(3.4, 1.2), width=1000, gamma=2.2, gray=False):
    """What the camera sees before it is boiled down, to check the shot."""
    from PIL import Image
    h = round(width * half[1] / half[0])
    y, x = torch.meshgrid(torch.linspace(half[1], -half[1], h, device=D), torch.linspace(-half[0], half[0], width, device=D), indexing="ij")
    p, out = torch.stack([x, y], -1).reshape(-1, 2), []
    for q in p.split(200_000):
        acc = 0
        for _ in range(4):
            acc = acc + shader(q + (torch.rand_like(q) - .5) * 2 * half[0] / width, torch.full((len(q),), float(t), device=D)) / 4
        out.append(acc)
    c = torch.cat(out)
    c = (1 - torch.exp(-c))[:, None].expand(-1, 3) if gray else tone(c)
    Image.fromarray((c.reshape(h, width, 3).clamp(0, 1) ** (1 / gamma) * 255).byte().cpu().numpy()).save(path)


def drift(f, at):
    """Read a padded field (1, C, H, W) where the wind brought each cell from. Sharp, and never brighter or darker than
    the cells around that spot: without this limit the ringing of a sharp filter grows into zebra stripes."""
    look = lambda q, mode: F.grid_sample(q, at, mode=mode, align_corners=False, padding_mode="border")[0]
    hi, lo = look(F.max_pool2d(f, 3, 1, 1), "nearest"), -look(F.max_pool2d(-f, 3, 1, 1), "nearest")
    return torch.minimum(torch.maximum(look(f, "bicubic"), lo), hi)


# ---- pictures (from a simulation) to lights ------------------------------------------------------
def lens(points, size, half, shape, taps=12):
    """A matrix that averages a picture (H, W) covering +-half over each light. Use: lights = picture.reshape(-1, H*W) @ lens.T"""
    H, W = shape
    o = (torch.arange(taps, device=D) + .5) / taps * 2 - 1
    oy, ox = torch.meshgrid(o, o, indexing="ij")
    size = size if torch.is_tensor(size) else torch.full((len(points),), size, device=D)
    x = (points[:, None, 0] + ox.reshape(-1) * size[:, None] + half[0]) / (2 * half[0]) * W - .5
    y = (half[1] - points[:, None, 1] - oy.reshape(-1) * size[:, None]) / (2 * half[1]) * H - .5
    x, y = x.clamp(0, W - 1.001), y.clamp(0, H - 1.001)
    i, j = x.long(), y.long()
    u, v = x - i, y - j
    M = torch.zeros(len(points), H * W, device=D)
    for a, b, w in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
        M.scatter_add_(1, (j + b) * W + i + a, w / taps ** 2)
    return M
