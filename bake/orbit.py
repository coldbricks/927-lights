"""ORBIT. Out the window of the space station at night: up from the Gulf, over New Orleans, Pittsburgh and Albany, past
Newfoundland, into sunrise. The lights are real: NASA's Black Marble satellite map, seen from 420 km over a round Earth."""
from PIL import Image
from studio import *

SECS, R, ALT = 64, 6371.0, 420.0
W, E, S_, N_ = -112.0, -12.0, 8.0, 64.0                     # the part of the map we carry
im = np.asarray(Image.open(HERE / "data" / "nasa_black_marble_2016.jpg").convert("RGB"), np.float32) / 255
im = torch.tensor(im, device=D).permute(2, 0, 1)
lum = (im * torch.tensor([.4, .45, .15], device=D)[:, None, None]).sum(0)
city = ((lum - .16) / .84).clamp_min(0) ** 1.25                                                    # the lights alone, without NASA's blue moonlight
land = smooth((im[2] - .055), 0, .10) * (city < .02)
MIPS = [torch.stack([city, land])]
for _ in range(6):
    MIPS.append(F.avg_pool2d(MIPS[-1][None], 2)[0])


def ball(lat, lon):
    a, b = math.radians(lat), math.radians(lon)
    return torch.tensor([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)], device=D, dtype=torch.float32)


HOME = ball(42.75, -73.80)
_e = unit(torch.linalg.cross(torch.tensor([0., 0, 1], device=D), HOME))
_n = torch.linalg.cross(HOME, _e)
_h = math.asin(math.cos(math.radians(51.6)) / math.cos(math.radians(42.75)))                         # the station's real heading over Albany
AHEAD = _n * math.cos(_h) + _e * math.sin(_h)


def place(s):
    """Up and forward for the station, s km past Albany."""
    a = (s / R)[:, None]
    return HOME * torch.cos(a) + AHEAD * torch.sin(a), AHEAD * torch.cos(a) - HOME * torch.sin(a)


KM = [(0, -3250), (25, 0), (44, 2500), (68, 5020)]
SUN = [(0, -70), (34, -40), (40, -26), (44, -20.6), (47, -13), (50.5, 14), (54, 70), (58, 140), (60.5, 186), (62.5, 215), (68, 270)]


def track(t, table):
    out = torch.full_like(t, float(table[0][1]))
    for (a, u), (b, v) in zip(table, table[1:]):
        out = torch.where(t >= a, u + (v - u) * ((t - a) / (b - a)).clamp(0, 1), out)
    return out


FLASH = [(1.2, -2900, -500), (2.0, -2700, 300), (2.5, -2820, 420), (4.6, -2300, 700), (5.5, -2420, -640), (6.1, -2150, 620), (8.3, -1650, 900), (9.4, -1500, 1000), (27.0, 700, 900), (31.5, 1400, 800),
         (32.1, 1500, 950), (35.4, 2000, -300), (36.6, 2150, 500), (37.0, 2250, 560), (38.8, 2500, -500), (40.1, 2650, 420)]


def ground(lat, lon, wide):
    """Lights and land at a place, blurred to the size of what we look at (km)."""
    u, v = (lon - W) / (E - W) * 2 - 1, (N_ - lat) / (N_ - S_) * 2 - 1
    level = torch.log2((wide / 2.6).clamp(1, 63.9))
    out = 0
    for k, m in enumerate(MIPS):
        w = (1 - (level - k).abs()).clamp_min(0)
        out = out + F.grid_sample(m[None], torch.stack([u, v], -1)[None, None], align_corners=False, padding_mode="zeros")[0, :, 0] * w
    return out


TILT = [(0, 0), (33, 0), (42, 1), (48.5, 1), (55, 0), (64, 0)]


def window(p, t, focal, horizon, thick, rise):
    """thick: how much taller than life to draw the air, which is thinner than a row of keys. rise: how far the camera tips up at dawn."""
    s = track(t, KM)
    horizon = horizon - rise * smooth(track(t, TILT), 0, 1)
    up, fwd = place(s)
    right = torch.linalg.cross(fwd, up)
    dip = (math.acos(R / (R + ALT)) + torch.atan(horizon * focal))[:, None]
    look, over = fwd * torch.cos(dip) - up * torch.sin(dip), up * torch.cos(dip) + fwd * torch.sin(dip)
    sway = .05 * torch.sin(t * TAU / 32)
    x = p[:, 0] * torch.cos(sway) - (p[:, 1] - horizon) * torch.sin(sway)
    y = (p[:, 1] - horizon) * torch.cos(sway) + p[:, 0] * torch.sin(sway) * .35 + horizon
    d = unit(look + right * (x * focal)[:, None] + over * (y * focal)[:, None])
    eye = up * (R + ALT)
    b = (eye * d).sum(-1)
    low = torch.sqrt(((R + ALT) ** 2 - b * b).clamp_min(0))     # how close the line of sight comes to the center
    hits = (low < R) & (b < 0)
    far = -b - torch.sqrt((R * R - low * low).clamp_min(0))
    q = unit(eye + d * far[:, None])
    lat, lon = torch.rad2deg(torch.asin(q[:, 2].clamp(-1, 1))), torch.rad2deg(torch.atan2(q[:, 1], q[:, 0]))
    slant = (-(q * d).sum(-1)).clamp_min(.06)
    A = torch.deg2rad(track(t, SUN))
    sun = unit((fwd * math.cos(.30) + right * math.sin(.30)) * torch.cos(A)[:, None] + up * torch.sin(A)[:, None])
    # ---- the ground
    g_ = ground(lat, lon, far * focal * .10 / slant ** .5)
    soft = ground(lat, lon, (far * focal * .10 / slant ** .5) * 5 + 30)[0]
    tw = .85 + .3 * n2(lon * .9, lat * .9, t * .35, 3)
    cl = smooth(tex(noises(), q * 2.3 + .11)[:, 1] * .62 + tex(noises(), q * 9.1)[:, 2] * .38, .52, .66)
    day = smooth((q * sun).sum(-1), -.10, .22)
    c = (g_[0] * tw * 9.5)[:, None] * mix(rgb("#FF8A1E"), rgb("#FFE2B0"), smooth(g_[0], .12, .6)[:, None]) + (soft * .55)[:, None] * rgb("#FF7A18") + (g_[1] * .030)[:, None] * rgb("#6A86FF") + rgb("#02040C")
    c = c * (1 - .80 * cl)[:, None] + (cl * .060)[:, None] * rgb("#7088D8")
    for t0, along, side in FLASH:                           # storms far below
        k = t - t0
        on = (k > 0) & (k < .7)
        if not on.any():
            continue
        spot = HOME * math.cos(along / R) + AHEAD * math.sin(along / R)
        spot = unit(spot + torch.linalg.cross(AHEAD * math.cos(along / R) - HOME * math.sin(along / R), spot) * (side / R))
        dist = torch.acos((q @ spot).clamp(-1, 1)) * R
        c = c + (bump(dist, 150) * (torch.exp(-k / .10) + .6 * torch.exp(-(k - .16).abs() / .07) * (k > .1)) * on * 3.2)[:, None] * rgb("#C8B0FF")
    sea = rgb("#0A3C9C") * .75 + rgb("#0C6AA0") * .25
    h = unit(sun - d)
    glint = torch.exp(-(1 - (h * q).sum(-1)) / .0045) * 5 + torch.exp(-(1 - (h * q).sum(-1)) / .03) * .5
    warm = mix(rgb("#FF6A28"), torch.ones(3, device=D), smooth((q * sun).sum(-1), .0, .35)[:, None])
    lit = (mix(sea.expand(len(t), 3), torch.tensor([1.25, 1.25, 1.3], device=D), (cl * .92)[:, None]) * (day * 1.05)[:, None] + (glint * day * (1 - cl))[:, None]) * warm
    c = c * (1 - day)[:, None] ** 2 + lit
    haze = (1 - torch.exp(-far / 2600)) * day
    c = c * (1 - haze * .8)[:, None] + haze[:, None] * rgb("#6CB0FF") * .9
    # ---- the thin shell of air on the horizon, and what is beyond it
    h_ = torch.where(b > 0, 1e5, (low - R).clamp_min(0)) / thick         # looking up: nothing but space
    st, who = stars(torch.atan2((d * right).sum(-1), (d * fwd).sum(-1)) * 9, (d * up).sum(-1) * 9, 2.2, .22, .5, t)
    dayfade = 1 - smooth(torch.deg2rad(track(t, SUN)), -.40, -.15) * smooth(-torch.deg2rad(track(t, SUN)), -math.radians(190), -math.radians(170))
    sky = (st * 1.8 * smooth(h_, 60 / thick, 160 / thick) * dayfade)[:, None] * mix(rgb("#A8C4FF"), rgb("#FFE0C0"), who[:, None])
    sky = sky + ((bump(h_ - 95, 26) * .42)[:, None] * rgb("#40FF50") + (bump(h_ - 30, 30) * .10)[:, None] * rgb("#FF7A30")) * dayfade[:, None]
    near = unit(eye + d * (-b)[:, None])
    nlat = torch.rad2deg(torch.asin(near[:, 2].clamp(-1, 1)))
    nlon = torch.rad2deg(torch.atan2(near[:, 1], near[:, 0]))
    veil = smooth(nlat, 54, 60) * smooth(n2(nlon * .055 + t * .012, nlat * .10, t * .03, 1), .42, .68) * smooth(t, 14, 20) * smooth(-t, -44, -38)
    sky = sky + (veil * bump(h_ - 130, 95) * 1.9)[:, None] * rgb("#28FF78") + (veil * bump(h_ - 300, 110) * .9)[:, None] * rgb("#E01860")
    ds = (d * sun).sum(-1)
    dawn = smooth(A, -.66, -.36) * smooth(-A, -math.radians(196), -math.radians(150)) * (1 - .55 * smooth(A, -.1, .5))
    aim = torch.exp((ds - 1) / .22) + .30 * smooth(A, -.36, .1)
    for hgt, wid, col, amt in ((4, 15, "#FF2A00", 3.6), (24, 14, "#FF9A20", 2.6), (46, 16, "#70C8FF", 2.0), (82, 34, "#0A3CFF", 2.6)):
        sky = sky + (bump(h_ - hgt, wid) * dawn * aim * amt)[:, None] * rgb(col)
    edge = smooth(h_, 0, 6)
    c = torch.where(hits[:, None], c + (torch.exp(-(R - low) / 14) * dawn * aim * 1.4)[:, None] * rgb("#FF7A30"), sky)
    ang = torch.acos(ds.clamp(-1, 1))
    out = smooth(torch.deg2rad(track(t, SUN)) , -math.radians(21.2), -math.radians(19.6)) * smooth(-A, -math.radians(196), -math.radians(188))
    burst = 40 * torch.exp(-(ang / .034) ** 2) + 3.2 * torch.exp(-ang / .075) + .16 * torch.exp(-ang / .30)
    return c + (burst * out)[:, None] * mix(rgb("#FF9A38"), torch.ones(3, device=D), smooth(A, -.36, -.1)[:, None])


def keys(p, t):
    return window(p, t, .52, .52, 4.6, .55)


def lid(p, t):
    return (window(p, t, .34, .50, 2.0, .25) * torch.tensor([.42, .42, .16], device=D)).sum(-1) * 1.5


AT = (.65, -.25)                                            # where the level lid looks

if __name__ == "__main__":
    t0 = time.perf_counter()
    if "level" in sys.argv:
        shoot_level("orbit", SECS, lid, AT, spp=48, batch=16, blend=2.5)
    elif len(sys.argv) > 1 and sys.argv[1] == "still":
        for n, t in enumerate((7, 14, 21, 25, 30, 43.5, 46.5, 55)):
            still(f"{sys.argv[2]}/orb_k{n}.png", keys, t, (3.3, 1.15), 480)
            still(f"{sys.argv[2]}/orb_l{n}.png", lid, t, (4.5, 1.0), 480, gray=True)
        print("stills", round(time.perf_counter() - t0, 1))
    else:
        shoot("orbit", SECS, keys, lid, spp=128, lspp=48, batch=16, burn=9.0, blend=2.5)
