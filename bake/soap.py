"""OIL SLICK. The colors of oil on wet asphalt and of soap bubbles, computed the way nature does it: light bouncing off the
front and the back of a film a few hundred nanometers thick, wave against wave, at 40 wavelengths. On the keys it drifts in
ribbons on black water, stirred by simulated turbulence. The lid is a soap bubble with a window mirrored in it."""
from studio import *

SECS, TAIL, WARM, SUB = 66, 2.5, 9.0, 3
NX, NY, LX, LY = 768, 288, 12.8, 4.8
kx = torch.fft.rfftfreq(NX, d=LX / NX, device=D)[None] * TAU
ky = -torch.fft.fftfreq(NY, d=LY / NY, device=D)[:, None] * TAU
K2 = kx ** 2 + ky ** 2
K2i = torch.where(K2 > 0, 1 / K2.clamp_min(1e-9), 0.0)
KEEP = ((kx.abs() < kx.max() * .66) & (ky.abs() < ky.abs().max() * .66)).float()
y = LY / 2 - (torch.arange(NY, device=D) + .5) / NY * LY
x = (torch.arange(NX, device=D) + .5) / NX * LX - LX / 2
Y, X = torch.meshgrid(y, x, indexing="ij")
fft, ifft = torch.fft.rfft2, lambda q: torch.fft.irfft2(q, s=(NY, NX))


def table(n=2048, thick=1500.0):
    """Reflected color for every film thickness, in linear rgb."""
    d = torch.linspace(0, thick, n, device=D)[:, None]
    lam = torch.linspace(400, 690, 40, device=D)[None]
    phase = TAU * 1.33 * d / lam
    r = torch.sin(phase) ** 2
    m = torch.stack([bump(lam - 612, 40) + .22 * bump(lam - 440, 20), bump(lam - 545, 36), bump(lam - 455, 26)], -1)[0]
    m = m / m.sum(0)
    c = r @ m
    return vivid(c, 1.75) ** 1.15


LUT = table()


def color(d):
    f = d.clamp(0, 1499) / 1500 * 2047
    i = f.long().clamp(0, 2046)
    return mix(LUT[i], LUT[i + 1], (f - i)[..., None])


def pull(field, u, v, dt):
    gx = ((X - u * dt + LX / 2) / LX % 1) * 2 - 1
    gy = ((LY / 2 - (Y - v * dt)) / LY % 1) * 2 - 1
    f = F.pad(field[None], (2, 2, 2, 2), mode="circular")
    return drift(f, torch.stack([gx * NX / (NX + 4), gy * NY / (NY + 4)], -1)[None])


CALM = torch.exp(-K2 * .00055)


def run(see):
    gen = torch.Generator(device="cuda").manual_seed(12)
    noise = lambda mid, w: ifft(fft(torch.randn(NY, NX, device=D, generator=gen)) * torch.exp(-((K2.sqrt() - mid) / w) ** 2))
    unitn = lambda q: q / q.std()
    wh = fft(unitn(noise(2.2, 1.2)) * 1.5)
    base = lambda t: 335 + 80 * torch.sin(Y * TAU / LY + .4) + 90 * torch.sin(X * TAU / LX * 2 + t * TAU / SECS)
    d = base(0.0) + 40 * unitn(noise(1.6, 1.0))            # thin film: one pass through the spectrum, not five
    push = [fft(unitn(noise(2.6, 1.0))) for _ in range(4)]
    want = lambda t: smooth(n2(X / LX * 3 + .1, Y / LX * 3 + .3, .2 + .10 * math.sin(TAU * t / SECS), 1), .53, .65)       # where there is oil at all
    m = want(-WARM)
    for f in range(round((SECS + TAIL + WARM) * FPS)):
        t = f / FPS - WARM
        dt = 1 / FPS / SUB
        for _ in range(SUB):
            def rate(q):
                psi = q * K2i
                return -fft(ifft(1j * ky * psi) * ifft(1j * kx * q) + ifft(-1j * kx * psi) * ifft(1j * ky * q)) * KEEP
            a = rate(wh)
            b = rate(wh + dt * a)
            wh = (wh + dt / 6 * (a + b + 4 * rate(wh + dt / 4 * (a + b)))) * torch.exp(-(K2 / 130 ** 2) ** 2 * 2) * (1 - .16 * dt)
        for k, q in enumerate(push):                        # fingers stirring it, slowly, never the same place twice
            wh = wh + q * (.50 * math.sin(TAU * (k + 2) * t / SECS + k * 1.7) / FPS)
        psi = wh * K2i
        u, v = ifft(1j * ky * psi), ifft(-1j * kx * psi)
        d, m = pull(torch.stack([d, m]), u, v, 1 / FPS)
        m = m + (want(t) - m) * .010
        d = ifft(fft(d + (base(t) - d) * .011) * CALM)      # a real film pulls itself smooth, so only the big swirls live long
        if t >= 0:
            see(t, d, m)


if __name__ == "__main__":
    t0 = time.perf_counter()
    from PIL import Image
    KM = lens(KEYS, KSIZE, (LX / 2, LY / 2), (NY, NX), 8)
    # the lid is a whole bubble, floating: the film wraps around a ball, with a window mirrored in it
    LP = (LID[:, None] + (torch.rand(g.LID_N, 48, 2, device=D) * 2 - 1) * LSIZE).reshape(-1, 2)
    K, L, shots = [], [], []

    def see(t, d, m):
        c = color(d) * (.012 + smooth(m, .22, .72))[..., None]
        K.append(KM @ c.reshape(-1, 3))
        w = TAU * t / SECS
        cx, cy, R = 1.15 * math.sin(w), .05 * math.sin(3 * w), 1.32 + .05 * math.sin(4 * w)
        wob = 1 + .025 * torch.sin(3 * torch.atan2(LP[:, 1] - cy, LP[:, 0] - cx) + 9 * w)
        nx, ny = (LP[:, 0] - cx) / (R * wob), (LP[:, 1] - cy) / (R * wob)
        rr = (nx * nx + ny * ny)
        nz = torch.sqrt((1 - rr).clamp_min(0))
        lon, lat = torch.atan2(nx, nz.clamp_min(.05)), torch.asin(ny.clamp(-1, 1))
        q = F.grid_sample(d[None, None], torch.stack([(lon * 1.5) / LX * 2, -(lat * 1.35) / LY * 2], -1)[None, None], align_corners=False, padding_mode="reflection")[0, 0, 0]
        band = torch.sin(TAU * 1.33 * q / 545 * torch.sqrt((1 - (rr.clamp(0, 1)) / 1.77))) ** 2
        rim = (1 - nz) ** 2.2
        inside = smooth(-rr, -1.03, -.97)
        l = inside * (.02 + 1.15 * band ** 2.5 * (.35 + .65 * rim) + .50 * rim)
        for ox, oy, s in ((-.46, .48, 1.0), (.50, -.52, .45)):                      # the window, twice: front of the bubble, and upside down from the back
            wx, wy = (nx - ox) / .20, (ny - oy) / .24
            pane = smooth(-torch.maximum(wx.abs(), wy.abs()), -1.05, -.85) * smooth(torch.minimum(wx.abs(), wy.abs()), .05, .20)
            l = l + inside * pane * 1.9 * s
        L.append(l.reshape(g.LID_N, -1).mean(1))
        if len(sys.argv) > 1 and any(abs(t - s) < .009 for s in (4, 20, 35, 50)):
            shots.append(c)
    run(see)
    K, L = torch.stack(K), torch.stack(L)
    if not K.isfinite().all():
        raise SystemExit("blew up")
    finish("soap", K * 1.45, L, blend=TAIL, burn=12.0, look=dict(sat=1.15, power=1.15, gain=1.25))
    print("soap:", round(time.perf_counter() - t0, 1), "s")
    for i, c in enumerate(shots):
        Image.fromarray((tone(c * 1.45, 9.) ** (1 / 2.2) * 255).byte().cpu().numpy()).save(f"{sys.argv[1]}/soap_{i}.png")
