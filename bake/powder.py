"""COLOR BOMB. Clouds of colored powder burst, collide and billow in slow motion. A real 3D air simulation: swirl,
pressure, heat and all. Then it is lit from above and photographed."""
from studio import *

NX, NY, NZ = 256, 104, 64
HX, HY, HZ = 3.96, 1.609, .99                               # half the box, in keyboard units: cubic cells
CELL, STEP, SECS, TAIL = 2 * HX / NX, .02, 60, 2.0
ax = lambda n, h: ((torch.arange(n, device=D) + .5) / n * 2 - 1) * h
PZ, PY, PX = torch.meshgrid(ax(NZ, HZ), ax(NY, HY), ax(NX, HX), indexing="ij")
POS = torch.stack([PX, PY, PZ], -1)
HALF = torch.tensor([HX, HY, HZ], device=D)
kx, ky, kz = (torch.fft.fftfreq(n, d=1 / n, device=D) * math.pi / h for n, h in ((NX, HX), (NY, HY), (NZ, HZ)))
kx = torch.fft.rfftfreq(NX, d=1 / NX, device=D) * math.pi / HX
K3 = torch.stack(torch.broadcast_tensors(kx[None, None], ky[None, :, None], kz[:, None, None]), 0)
K2 = (K3 ** 2).sum(0).clamp_min(1e-6)


def pull(field, vel, dt):
    """Carry a field (C, z, y, x) along the wind."""
    at = (POS - vel.permute(1, 2, 3, 0) * dt) / HALF
    return F.grid_sample(field[None], at[None], align_corners=False, padding_mode="zeros", mode="bilinear")[0]


def carry(field, vel, dt):
    """The same, twice, to cancel most of the blur (MacCormack), without inventing new highs or lows."""
    a = pull(field, vel, dt)
    b = field + .5 * (field - pull(a, vel, -dt))
    c = pull(b, vel, dt)
    lo, hi = -F.max_pool3d(-a[None], 3, 1, 1)[0], F.max_pool3d(a[None], 3, 1, 1)[0]
    return torch.minimum(torch.maximum(c, lo), hi)


def settle(v, swell):
    """Pressure: remove all squeezing except where a charge is going off."""
    h = torch.fft.rfftn(v, dim=(1, 2, 3))
    div = (1j * K3 * h).sum(0) - torch.fft.rfftn(swell)
    h = h + 1j * K3 * (div / K2)
    return torch.fft.irfftn(h, s=(NZ, NY, NX), dim=(1, 2, 3))


def curl(v):
    dx, dy, dz = ((torch.roll(v, -1, k) - torch.roll(v, 1, k)) / (2 * CELL) for k in (3, 2, 1))
    return torch.stack([dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]])


#        time, x, y, aim x, aim y, power, color
P, C_, Y_, O, G_, V_, B_, W_ = "#FF0078", "#00C8FF", "#FFD000", "#FF5000", "#20FF40", "#8A20FF", "#1840FF", "#FFFFFF"
SHOW = [(.6, -3.0, -.3, 1, .25, 1.0, P), (.6, 3.0, -.3, -1, .25, 1.0, C_), (3.6, 0, -1.2, 0, 1, 1.15, Y_),
        (9.0, -1.9, -1.2, .15, 1, 1.0, O), (9.5, 0, -1.2, 0, 1, 1.1, V_), (10.0, 1.9, -1.2, -.15, 1, 1.0, G_),
        (16.5, -.1, .1, 0, 0, 1.75, P), (16.5, .1, -.1, 0, 0, 1.75, O), (16.9, 0, 0, 0, 0, 1.2, Y_),
        (24.0, -3.2, .9, 1, -.35, 1.1, B_), (24.6, 3.2, .9, -1, -.35, 1.1, P), (27.0, -3.2, -.9, 1, .35, 1.1, G_), (27.6, 3.2, -.9, -1, .35, 1.1, V_)]
SHOW += [(34.5 + .22 * n, -2.85 + .95 * n, -1.25, 0, 1, .95, c) for n, c in enumerate((P, O, Y_, G_, C_, B_, V_))]
SHOW += [(42.5, -2.4, 0, 0, 0, 1.3, C_), (43.3, 2.4, 0, 0, 0, 1.3, O), (44.1, 0, .2, 0, 0, 1.5, P), (50.0, -1.0, -1.2, .4, 1, 1.2, B_), (50.0, 1.0, -1.2, -.4, 1, 1.2, P), (51.2, 0, -1.2, 0, 1, 1.35, C_)]
LONG = .30                                                  # how long one charge keeps pushing


def run(still_at=()):
    n = round((SECS + TAIL) * FPS)
    KM, LM = lens(KEYS, KSIZE, (HX, HY), (NY, NX), 8), lens(LID * torch.tensor([.86, .98], device=D), LSIZE * .9, (HX, HY), (NY, NX), 8)
    vel, dye = torch.zeros(3, NZ, NY, NX, device=D), torch.zeros(4, NZ, NY, NX, device=D)      # dye: rgb of the powder, and how much of it
    keys, lid, shots = [], [], []
    tex_ = noises()
    for f in range(n):
        t, dt = f / FPS, 1 / FPS
        swell = torch.zeros(NZ, NY, NX, device=D)
        for k, (t0, x, y, ux, uy, power, col) in enumerate(SHOW):
            a = (t - t0) / LONG
            if not 0 <= a < 1:
                continue
            q = POS - torch.tensor([x + ux * .35 * a, y + uy * .35 * a, .1 * math.sin(9 * k)], device=D)
            r = q.norm(dim=-1)
            rough = tex(tex_, q * .55 / r[..., None].clamp_min(.05) * .5 + k * .137)[..., 1]                       # powder never leaves evenly: it leaves in fingers
            ball = torch.exp(-(r / (.30 * (.7 + .6 * rough))) ** 2) * (1 - a)
            aim = torch.tensor([ux, uy, 0.0], device=D)
            free = 1.0 if ux == uy == 0 else .45
            swell += ball * 34 * power * free
            push = aim * 7.5 * power + q / r[..., None].clamp_min(.05) * ((rough - .42) * 26 * power)[..., None]
            vel += (ball * dt * 9)[None] * push.permute(3, 0, 1, 2)
            c = rgb(col)
            dye[:3] += (ball * dt * 11)[None] * c[:, None, None, None]
            dye[3] += ball * dt * 11
        w = curl(vel)
        m = w.norm(dim=0)
        grad = torch.stack([(torch.roll(m, -1, k) - torch.roll(m, 1, k)) / (2 * CELL) for k in (2, 1, 0)])
        grad = grad / grad.norm(dim=0).clamp_min(1e-4)
        vel += torch.linalg.cross(grad, w, dim=0) * (CELL * 2.2 * dt)
        vel[1] += (-.42 * dye[3] + .10) * dt * (dye[3] > .01)                                                       # it is dust: it hangs, then sinks
        vel = settle(carry(vel, vel, dt), swell) * (1 - .42 * dt)
        dye = carry(dye, vel, dt) * (1 - .15 * dt)
        dye = dye * (1 - smooth(PX.abs(), HX * .93, HX))
        # photograph it: light from above and a little from the front, front layers hide the back ones
        rho = dye[3].clamp_min(0)
        above = torch.flip(torch.cumsum(torch.flip(rho, [1]), 1), [1]) - rho
        lit = .34 + .90 * torch.exp(-above * CELL * 3.4)
        a = 1 - torch.exp(-rho * CELL * 9.0)
        front = torch.flip(rho, [0])
        seen = torch.exp(-(torch.cumsum(front, 0) - front) * CELL * 9.0)
        color = dye[:3] / dye[3:].clamp_min(1e-3)
        pic = (torch.flip(color * lit * a, [1]) * seen).sum(1)                                                      # (3, y, x), y up
        pic = torch.flip(pic, [1])
        depth = (torch.flip(a, [0]) * seen).sum(0)
        gray = torch.flip((torch.flip(lit ** 2.2 * a, [0]) * seen).sum(0), [0])
        keys.append((pic.reshape(3, -1) @ KM.T).T)
        lid.append(gray.reshape(-1) @ LM.T)
        if any(abs(t - s) < .5 / FPS for s in still_at):
            shots.append((t, pic.clone(), gray.clone()))
    return torch.stack(keys), torch.stack(lid), shots


if __name__ == "__main__":
    t0 = time.perf_counter()
    K, L, shots = run((1.2, 2.6, 5.0, 11.2, 17.1, 19.5, 28.2, 37.0, 45.0, 52.2))
    print("simulated", len(K), "frames of", f"{NX * NY * NZ / 1e6:.1f} million cells in", round(time.perf_counter() - t0, 1), "s")
    finish("powder", K * 2.1, 1.7 * L ** 1.9, FPS, blend=TAIL, burn=14.0)
    if len(sys.argv) > 1:
        from PIL import Image
        for i, (t, p, q) in enumerate(shots):
            Image.fromarray((tone(p.permute(1, 2, 0) * 2.1, 14.0) ** (1 / 2.2) * 255).byte().cpu().numpy()).resize((512, 208)).save(f"{sys.argv[1]}/pow_k{i}.png")
            Image.fromarray(((1 - torch.exp(-q * 1.15)) ** (1 / 2.2) * 255).byte().cpu().numpy()).resize((512, 208)).save(f"{sys.argv[1]}/pow_l{i}.png")
