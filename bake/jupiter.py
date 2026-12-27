"""JUPITER. Jet streams that blow against each other, one per row of keys, with the Great Red Spot rolling between them
like a ball bearing. Every cloud rides the wind. The lid starts at the telescope and dives in."""
from studio import *

SECS, TAIL, WARM = 64, 3.0, 12.0
NX, NY, LX, LY = 1152, 324, 12.8, 3.6                       # the weather repeats around the planet
x = (torch.arange(NX, device=D) + .5) / NX * LX - LX / 2
y = LY / 2 - (torch.arange(NY, device=D) + .5) / NY * LY
Y, X = torch.meshgrid(y, x, indexing="ij")
HX_, HY_ = LX / NX, LY / NY
ROW = .335                                                  # one row of keys
SPOT = (-.15, .80, .36)                                     # latitude, half width, half height
WAVE = math.pi * (Y + 1.0) / ROW                            # 0 at the space bar row, pi one row up, and so on
JET = .46
PSI_JET = -JET * ROW / math.pi * torch.sin(WAVE) - .10 * Y  # wind along x is -d/dy of this


def spot_at(t):
    return (3.2 - t * LX / SECS + LX / 2) % LX - LX / 2


def ell(t):
    dx = (X - spot_at(t) + LX / 2) % LX - LX / 2
    return dx, torch.sqrt((dx / SPOT[1]) ** 2 + ((Y - SPOT[0]) / SPOT[2]) ** 2)


#        latitudes from the space bar up: color of each belt and zone
BANDS_ = [(-1.7, "#30508C"), (-1.34, "#7A2C10"), (-1.0, "#FFD9A0"), (-.665, "#C03A08"), (-.33, "#FFE8C4"), (.005, "#A82404"), (.34, "#FFF2DC"), (.675, "#E8640C"), (1.01, "#FFC880"), (1.36, "#6A2A18"), (1.7, "#284890")]
BASE = ramp((Y + 1.7) / 3.4, [((a + 1.7) / 3.4, h) for a, h in BANDS_])
FEST = smooth(torch.cos(math.pi * (Y - .20) / .34), .55, 1.0) * ((Y - .20).abs() < .17)           # blue-gray festoons hang off the equator


def base(t):
    """What color the clouds want to be at each place: bands with ragged edges."""
    j = (n2(X / LX * 5 + .1, Y / LX * 11, t * .010, 1) - .5) * .30
    yy = (Y + j).clamp(-1.7, 1.7)
    c = ramp((yy + 1.7) / 3.4, [((a + 1.7) / 3.4, h) for a, h in BANDS_])
    puff = n2(X / LX * 9, Y / LX * 16, .3 + t * .012, 1)
    c = c * (.42 + 1.15 * smooth(puff, .30, .70))[..., None]
    f = FEST * smooth(torch.sin(X * TAU / LX * 9 + 1.5 * torch.sin(X * TAU / LX * 4)), .25, .85)
    return mix(c, rgb("#28409C"), (f * .85)[..., None]).permute(2, 0, 1)


def wind(t):
    dx, e = ell(t)
    inside = 1 - smooth(e, .82, 1.45)
    curl_ = .0
    for k, (scale, amp, sp) in enumerate(((7, .060, .030), (15, .022, .055))):
        curl_ = curl_ + amp * (n2(X / LX * scale + .3 * k, Y / LX * scale, t * sp + .2, 0) - .5)
    # curls ride the lines where two jets rub
    chain = .012 * torch.cos(X * TAU / LX * 16 - t * .5 + 2 * torch.sin(Y * 3)) * torch.sin(WAVE).abs() ** 2
    level = PSI_JET[(Y[:, 0] - SPOT[0]).abs().argmin(), 0]
    roll = level + .60 * SPOT[2] * .5 * (e.clamp_max(1.45) ** 2 - 1.1)
    psi = (PSI_JET + curl_ + chain) * (1 - inside) + roll * inside
    u = (torch.roll(psi, -1, 0) - torch.roll(psi, 1, 0)) / (2 * HY_)            # rows go down, so this is -d/dy
    v = (torch.roll(psi, -1, 1) - torch.roll(psi, 1, 1)) / (2 * HX_)
    u[0], u[-1], v[0], v[-1] = u[1], u[-2], 0, 0
    return u, v, e


def pull(field, u, v, dt):
    gx = ((X - u * dt + LX / 2) / LX % 1) * 2 - 1
    gy = (LY / 2 - (Y - v * dt)) / LY * 2 - 1
    f = F.pad(field[None], (2, 2, 0, 0), mode="circular")
    return drift(f, torch.stack([gx * NX / (NX + 4), gy], -1)[None])


def run(see):
    """Hands every frame to see(t, colors) at once: all of them together would not fit on the card."""
    dye = torch.cat([base(-WARM), torch.zeros(1, NY, NX, device=D)])
    red, collar = rgb("#FF1800")[:, None, None], rgb("#FFF0DC")[:, None, None]
    for f in range(round((SECS + TAIL + WARM) * FPS)):
        t = f / FPS - WARM
        u, v, e = wind(t)
        dye = pull(dye, u, v, 1 / FPS)
        out = smooth(e, .95, 1.35)
        dye[:3] = dye[:3] + (base(t) - dye[:3]) * (.012 * out)
        core, ring = 1 - smooth(e, .62, .88), bump(e - 1.02, .13)
        streak = .55 + .9 * smooth(n2(e * .9, torch.atan2(Y - SPOT[0], ((X - spot_at(t) + LX / 2) % LX - LX / 2) * .45) / TAU + t * .16, .3, 1), .32, .66)
        dye[:3] = mix(dye[:3], red * streak * 1.15, core * .06)
        dye[:3] = mix(dye[:3], collar * 1.1, ring * .05)
        if t >= 0:
            see(t, dye[:3])


MOONS = [(10.6, 8, .8, .95), (15.2, 16, 2.1, .85), (22.0, 32, 4.0, 1.0), (30.5, 64, 5.3, .7)]       # Io, Europa, Ganymede, Callisto: 1 : 2 : 4 : 8


def lid_view(t, f, spp=48):
    """Through the telescope, then closer and closer, then back out. f is one gray picture of the weather."""
    zoom = ease((t - 13) / 9) * (1 - ease((t - 52) / 8))
    R = 7.2 * (44 / 7.2) ** zoom                            # planet radius in lid dots
    p = (LID[:, None] + (torch.rand(g.LID_N, spp, 2, device=D) * 2 - 1) * LSIZE).reshape(-1, 2) * 7.5
    px, py = p[:, 0], p[:, 1]
    nx, ny = px / R, py / R
    rr = nx * nx + ny * ny
    nz = torch.sqrt((1 - rr).clamp_min(0))
    lon, la = torch.atan2(nx, nz), torch.asin(ny.clamp(-1, 1))
    s = 1.22 + (3.7 - 1.22) * zoom
    mx, my = lon * s * 1.25 + spot_at(t) + 1.9 * math.sin(t * TAU / 16) * (1 - zoom), la * s + SPOT[0] * zoom
    l = F.grid_sample(f[None, None], torch.stack([(mx / LX * 2 + 1) % 2 - 1, -my / LY * 2], -1)[None, None], align_corners=False, mode="bilinear", padding_mode="border")[0, 0, 0]
    l = l * (.18 + .82 * nz ** .6)
    ball = smooth(-rr.sqrt(), -1 - .5 / R, -1 + .5 / R)
    st, _ = stars(px * .16, py * .16, 1.6, .13, .45)
    back, shade = st * 1.4 * (1 - zoom), torch.ones_like(l)
    for a, per, ph, m in MOONS:
        th = t * TAU / per + ph
        far = 1 + (44 / 7.2 - 1) * zoom
        mx_, my_, r_ = a * math.sin(th) * far, -.02 * a, 1.0 * (1 + .6 * zoom)
        dot = smooth(-torch.hypot(px - mx_, py - my_), -r_ - .5, -r_ + .3) * m * 2.4
        if math.cos(th) > 0:                                # in front: a bright dot, and its shadow on the clouds
            if a * abs(math.sin(th)) < 10:
                shade = shade * (1 - .92 * smooth(-torch.hypot(px - mx_ + 1.9 * far ** .5, py - my_), -1.35, -.5))
            back, l = torch.maximum(back, dot), torch.maximum(l, dot * .9)
        else:
            back = torch.maximum(back, dot)
    return (back * (1 - ball) + l * shade * ball).reshape(g.LID_N, spp).mean(1)


if __name__ == "__main__":
    t0 = time.perf_counter()
    KM = lens(KEYS, KSIZE, (LX / 2, LY / 2), (NY, NX), 8)
    gray, K, L, shots = torch.tensor([.30, .55, .15], device=D), [], [], []

    def see(t, c):
        K.append(KM @ c.reshape(3, -1).T)
        L.append(lid_view(t, (c.permute(1, 2, 0) @ gray) ** 1.35 * 1.9))
        if len(sys.argv) > 1 and any(abs(t - s) < .009 for s in (2, 8, 28, 40)):
            shots.append(c[:, NY // 2 - 108:NY // 2 + 108, NX // 2 - 300:NX // 2 + 300].permute(1, 2, 0).clone())
    run(see)
    K, L = torch.stack(K), torch.stack(L)
    finish("jupiter", vivid(K, 1.40) ** 1.12 * 1.25, L, blend=TAIL, burn=12.0, look=dict(sat=1.10, power=1.6, gain=1.5, pop=2.6, lid_power=1.5, lid_gain=1.15))
    print("jupiter:", round(time.perf_counter() - t0, 1), "s")
    from PIL import Image
    for i, c in enumerate(shots):
        Image.fromarray((tone(vivid(c, 1.4) * 1.25, 12.) ** (1 / 2.2) * 255).byte().cpu().numpy()).resize((720, 260)).save(f"{sys.argv[1]}/jup_{i}.png")
