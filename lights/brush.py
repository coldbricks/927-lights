"""The basic tools every show paints with: colors, soft spots, smooth noise and lightning. Knows the lights' places, nothing else."""
import math
import numpy as np
from lights.geometry import X, Y

TAU = 2 * math.pi
CX, CY = 201.0, 122.0                       # middle of the key field, mm
DX, DY = X - CX, (Y - CY) * 1.55            # stretched so circles fill the wide board
R, ANG = np.hypot(DX, DY), np.arctan2(DY, DX) % TAU
SIDE = np.where(X > 200, 1.0, 0.0)          # light bar: which end


def rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


GOLD, AMBER, CYAN, RED, GREEN = map(rgb, ("#FFB52E", "#FF8A00", "#38D6FF", "#FF1026", "#10FF50"))
ICE, WHITE, WARM, VIOLET, PINK = map(rgb, ("#BFEFFF", "#FFFFFF", "#FFD9A0", "#7A1CFF", "#FF1C8C"))


def paint(a, color):
    return np.asarray(a, np.float32)[..., None] * color


def ramp(v, stops):
    """Color ramp: stops are (position, color)."""
    p = [s[0] for s in stops]
    return np.stack([np.interp(v, p, [s[1][k] for s in stops]) for k in range(3)], -1).astype(np.float32)


def gauss(d, w):
    return np.exp(-(d / w) ** 2)


_LAT = np.random.default_rng(18).random((32, 32, 32)).ravel()


def noise(x, y, z):
    """Smooth 3-D value noise, 0..1. z is one number, which keeps it cheap."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    i, j, k = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = x - i, y - j, z - k
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    i, j, k = i.astype(np.int64), j.astype(np.int64), k.astype(np.int64)
    a0, a1, b0, b1, c0, c1 = (i & 31) << 10, (i + 1 & 31) << 10, (j & 31) << 5, (j + 1 & 31) << 5, k & 31, k + 1 & 31

    def face(c):
        p, q = _LAT.take(a0 + b0 + c), _LAT.take(a0 + b1 + c)
        p += (_LAT.take(a1 + b0 + c) - p) * fx
        q += (_LAT.take(a1 + b1 + c) - q) * fx
        return p + (q - p) * fy
    lo = face(c0)
    return lo + (face(c1) - lo) * fz


def fbm(x, y, z):
    return .55 * noise(x, y, z) + .3 * noise(x * 2.1 + 7, y * 2.1 + 3, z * 1.7) + .15 * noise(x * 4.3, y * 4.3 + 11, z * 2.6)


def fork(r, start, end, rough, levels):
    """A jagged path: keep splitting each piece and pushing its middle sideways."""
    p = np.array([start, end], float)
    for _ in range(levels):
        d = p[1:] - p[:-1]
        side = np.stack([-d[:, 1], d[:, 0]], 1)
        mid = (p[1:] + p[:-1]) / 2 + side * r.normal(0, rough, (len(d), 1))
        q = np.empty((len(p) + len(mid), 2))
        q[::2], q[1::2] = p, mid
        p = q
    return p


def trace(px, py, path):
    """For every light: distance to the path, and how far along it (0..1) the nearest point is."""
    a, d = path[:-1], path[1:] - path[:-1]
    rx, ry = px[..., None] - a[:, 0], py[..., None] - a[:, 1]
    k = np.clip((rx * d[:, 0] + ry * d[:, 1]) / ((d ** 2).sum(1) + 1e-9), 0, 1)
    dist = np.hypot(rx - k * d[:, 0], ry - k * d[:, 1])
    j = dist.argmin(-1)[..., None]
    return np.take_along_axis(dist, j, -1)[..., 0], (j[..., 0] + np.take_along_axis(k, j, -1)[..., 0]) / len(a)


def lightning(r, px, py, start, end, width, arms, reach):
    """One bolt with random branches: brightness of every light, and when the growing tip gets there."""
    main = fork(r, start, end, .17, 4)
    dist, along = trace(px, py, main)
    lum, way = gauss(dist, width), math.atan2(end[1] - start[1], end[0] - start[0])
    for _ in range(arms):
        n = int(r.integers(1, len(main) - 2))
        turn, size = way + r.choice([-1, 1]) * r.uniform(.35, 1.15), reach * r.uniform(.35, 1.1)
        tip = main[n] + size * np.array([math.cos(turn), math.sin(turn)])
        dist, late = trace(px, py, fork(r, main[n], tip, .2, 3))
        arm = r.uniform(.3, .75) * gauss(dist, width * .85)
        along = np.where(arm > lum, n / len(main) + .4 * late, along)
        lum = np.maximum(lum, arm)
    return lum, np.clip(along, 0, 1)
