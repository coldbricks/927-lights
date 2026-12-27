"""BEYOND THE INFINITE. The slit-scan corridor from 2001: two endless walls of light rushing past. Each wall is a painted
strip of color smeared toward you by speed, the same trick Trumbull did with a moving camera and an open shutter."""
from studio import *

SECS = 72
A = [(0, "#FF1A00"), (.2, "#FF9A00"), (.4, "#FFE860"), (.6, "#FF2A60"), (.8, "#7A10FF"), (1, "#FF1A00")]
B = [(0, "#00FFB0"), (.25, "#0070FF"), (.5, "#5A00FF"), (.75, "#00D8FF"), (1, "#00FFB0")]
C = [(0, "#FF00A0"), (.25, "#FFB000"), (.5, "#20FF30"), (.75, "#00A0FF"), (1, "#FF00A0")]


def wall(u, z, t, look, seed):
    """Color on a wall: u across it (0 at the vanishing line's height), z down the corridor (kilometers of it)."""
    # strips: colors live in thin lines along the direction of travel; bright cells ride on them
    lane = n2(u * 1.10 + seed, torch.zeros_like(u) + seed, .3, 1)
    fine = n2(u * 4.3 + seed, torch.zeros_like(u) + seed + .4, z * .010, 3)
    hue = (lane * 2.1 + z * .021 + t / SECS * 3).frac()
    cells = n2(u * 1.9 + seed, z * .062, .5 + seed, 1)
    grid = n2(u * 6.0, z * .23, .2 + seed, 3)
    on = smooth(cells, .42, .62) * (.35 + 1.0 * smooth(fine, .38, .66)) + 1.5 * smooth(grid, .66, .80)
    pick = [ramp(hue, q) for q in (A, B, C)]
    c = pick[0] * look[0][:, None] + pick[1] * look[1][:, None] + pick[2] * look[2][:, None]
    return c * on[:, None]


def fade(t, a, b, w=2.4):
    """1 between a and b on the loop, crossfading over w seconds."""
    m, h = (a + b) / 2, (b - a) / 2
    d = (torch.remainder(t - m + SECS / 2, SECS) - SECS / 2).abs()
    return smooth(h - d, -w / 2, w / 2)


def corridor(p, t, speed=26.0):
    """The whole view. Phases: side walls, then floor and ceiling, then a tunnel of both."""
    roll = .10 * torch.sin(TAU * t / SECS * 2) + (math.pi / 2) * (fade(t, 25, 47, 5.0))
    x, y = p[:, 0] * torch.cos(roll) + p[:, 1] * torch.sin(roll), -p[:, 0] * torch.sin(roll) + p[:, 1] * torch.cos(roll)
    k = fade(t, 25, 47, 5.0)
    x = x * (1 + 1.1 * k)                                   # floor and ceiling: use the height we have
    look = (fade(t, 0, 24), fade(t, 24, 48), fade(t, 48, 72))
    d = x.abs() + .035
    z = 1.0 / d                                             # how far down the corridor this point is
    go = t * speed * (72 / SECS)
    # an open shutter: every point collects light over a stretch of travel, longer near you
    s = torch.rand_like(t)
    zz = z * 9 + go + s * 2.2 / d.clamp_min(.12) * .5
    zz = zz + 0
    span = round(SECS * speed)
    u = y * z * .55
    side = torch.where(x > 0, .37, .11)
    c = wall(u, zz % span, t, look, side)
    near = smooth(d, .03, .30)
    bright = .55 + 1.9 * smooth(d, .10, 1.9)
    line = torch.exp(-d / .055) * 2.6 + .30 * torch.exp(-d / .30)
    glow = (ramp((t / SECS * 3).frac(), C) * .4 + .6)
    return c * (near * bright)[:, None] + line[:, None] * glow


def keys(p, t):
    return vivid(corridor(p, t), 1.35) * .95


def lid(p, t):
    return (corridor(p * torch.tensor([.72, .95], device=D), t) * torch.tensor([.36, .36, .28], device=D)).sum(-1) ** 1.25 * 1.25


if __name__ == "__main__":
    t0 = time.perf_counter()
    if len(sys.argv) > 1 and sys.argv[1] == "still":
        for n, t in enumerate((4, 16, 25, 36, 52, 66)):
            still(f"{sys.argv[2]}/slt_k{n}.png", keys, t, (3.4, 1.2), 480)
            still(f"{sys.argv[2]}/slt_l{n}.png", lid, t, (4.5, 1.0), 480, gray=True)
        print("stills", round(time.perf_counter() - t0, 1))
    else:
        shoot("slit", SECS, keys, lid, spp=160, lspp=80, batch=16, burn=7.0, look=dict(sat=1.4, power=1.6, gain=1.55, lid_power=1.7, lid_gain=1.1))
