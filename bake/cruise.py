"""CRUISE NIGHT. Eight cars of the 1950s roll down the strip after dark. Each one pulls in, cruises along under the street
lamps while neon slides over its paint, and pulls away. With captions on, the year and the name follow it. One street, seen from both sides:
from the keyboard the cars drive to the right, from behind the lid to the left, like a car that passes between you.

python bake/cruise.py          all of it. The seconds with lettering are filmed twice, the second time without: captions are off unless somebody wants them
python bake/cruise.py bare     only that second take, added to the film that is there"""
from PIL import Image, ImageDraw, ImageFont
from studio import *
import garage as G

SEG, SECS, SUB = 9.0, 9.0 * len(G.CARS), 6                  # seconds per car, all of it, moments per frame (motion blur)
# Everything is measured in lights of the lid: x to the right from the middle of the show, y up. The road is at -5.9.
PXL, WIDE, LOW, HIGH = 8, 40.0, -8.0, 11.0
GROUND, KEYS_PER = -5.9, .14
H, W = round((HIGH - LOW) * PXL), round(2 * WIDE * PXL)
Yv, Xv = torch.meshgrid(HIGH - (torch.arange(H, device=D) + .5) / PXL, (torch.arange(W, device=D) + .5) / PXL - WIDE, indexing="ij")
MID = torch.tensor([0, (HIGH + LOW) / 2], device=D)
HALF = (WIDE, (HIGH - LOW) / 2)
_u, _v = torch.tensor(g.LID_U, device=D, dtype=torch.float32), torch.tensor(g.LID_V, device=D, dtype=torch.float32) - 7
_lean = (1 - g.RISE ** 2) / (1 + g.RISE ** 2)                # the lid's grid leans: this is where each light really is, so wheels are round
TO_LID = lens(torch.stack([_u - _lean * _v - 33.2, -2 * g.RISE / (1 + g.RISE ** 2) * _v], 1) - MID, .42, HALF, (H, W), 8)
TO_KEYS = lens(KEYS * torch.tensor([-1, 1], device=D) / KEYS_PER + torch.tensor([0, 1.5], device=D) - MID, KSIZE / KEYS_PER, HALF, (H, W), 12)

DRIVE, ROLL = 30.0, 9.0                                     # how fast the street goes by: the curb, and the signs behind it
LAMP_GAP = 48.0
NEON = ["#FF1478", "#00C8FF", "#FFA000", "#8A20FF", "#00FF9A"]
rng = np.random.default_rng(57)
#        x, y, size, color: signs out of focus behind the cars
SIGN = [(float(x), float(y), float(r), NEON[n % 5]) for n, (x, y, r) in enumerate(zip(np.arange(15) * 7.2 + rng.uniform(-1.5, 1.5, 15), rng.uniform(2.5, 9.0, 15), rng.uniform(2.6, 4.2, 15)))]


def stack(p, per):
    """A car as a texture: r g b, cover, shine, head, tail, gray, at the picture's own resolution."""
    d = p.done()
    d["gray"] = d["gray"] ** 1.75                           # for lights, not for eyes: dark paint has to be really dark next to chrome
    a = torch.tensor(np.stack([*np.moveaxis(d["rgb"] * d["cover"][..., None], 2, 0), d["cover"], d["shine"], d["head"], d["tail"], d["gray"] * d["cover"]]), dtype=torch.float32, device=D)[None]
    k = PXL / (G.PX * per)
    return F.interpolate(a, size=(round(a.shape[2] * k), round(a.shape[3] * k)), mode="area")


class Car:
    def __init__(self, name):
        make, self.badge, self.full, self.per = G.CARS[name]
        p = make()
        self.name, self.length, self.wheels, self.tex = name, p.l, p.wheels, stack(p, self.per)
        d = p.done()
        spot = lambda m: (float((m * p.x).sum() / m.sum()), float((m * p.y).sum() / m.sum()))
        self.head, self.tail = spot(d["head"]), spot(d["tail"])
        self.half = p.l / self.per / 2

    def place(self, x, y):
        """Inches on the car -> spot in the picture, for a car whose middle is at 0."""
        return x / self.per - self.half, y / self.per + GROUND

    def draw(self, tex, x, y, pitch):
        """The texture where the car is: x, y, pitch (B,), nose up is +. Returns (B, 8, H, W) and where on the car every pixel is."""
        ix = (Xv[None] - x[:, None, None] + self.half) * self.per
        iy = (Yv[None] - GROUND - y[:, None, None]) * self.per - pitch[:, None, None] * (self.wheels[1][0] - ix)
        at = torch.stack([(ix + G.PAD) / (self.length + 2 * G.PAD) * 2 - 1, (G.SKY - iy) / (G.SKY + G.ROAD) * 2 - 1], -1)
        return F.grid_sample(tex.expand(len(x), -1, -1, -1), at, mode="bilinear", align_corners=False, padding_mode="zeros"), ix, iy


def words(text, cap):
    """Highway lettering up to `cap` lights tall, as a picture of the whole stage. The lid gets narrower toward its lower edge,
    so a long word sits higher and smaller: as big as it can be with every letter still on its feet."""
    f = lambda px: (lambda t: (t.set_variation_by_name("Bold"), t)[1])(ImageFont.truetype("C:/Windows/Fonts/bahnschrift.ttf", px))
    b, n = f(200).getbbox("H"), f(200).getbbox(text)
    tall = 2 * g.RISE / (1 + g.RISE ** 2)                    # one row of the grid, in lights
    cap = min(cap, (67 - 1.6) / ((n[2] - n[0]) / (b[3] - b[1]) + 2 / tall))
    foot = (7 - .6) - cap / tall                             # rows above the middle of the lid, where the letters stand
    x = (67 - 2 * _lean * (7 - foot)) / 2 + _lean * 7 - 33.2
    font = f(cap * PXL * 200 / (b[3] - b[1]))
    x0, _, x1, _ = font.getbbox(text)
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text(((x + WIDE) * PXL - (x0 + x1) / 2, (HIGH - foot * tall) * PXL - font.getbbox("H")[3]), text, font=font, fill=255)
    return torch.tensor(np.asarray(im, np.float32) / 255, device=D)


def years(text):
    """The year for the keys: digits three keys wide and five rows tall, drawn so every row of keys lands on a row of the digit."""
    dots = {"1": "010 110 010 010 111", "9": "111 101 111 001 111", "5": "111 100 111 001 111", "3": "111 001 111 001 111", "6": "111 100 111 101 111", "7": "111 001 010 010 010", "8": "111 101 111 101 111"}
    rows, out = [7.4, 5.25, 2.95, .5, -2.0, -4.45], torch.zeros(H, W, device=D)
    for n, ch in enumerate(text):
        for r, line in enumerate(dots[ch].split()):
            for c, on in enumerate(line):
                if on == "1":
                    x = 20.2 - (n * 4 + c) * 2.56               # the keys see the street from the other side, so they read right to left here
                    out = torch.maximum(out, ((Xv <= x) & (Xv > x - 2.56) & (Yv <= rows[r]) & (Yv > rows[r + 1])).float())
    return out


LOOK = dict(sat=1.25, power=1.15, gain=1.25, lid_power=1.15, lid_gain=1.6)
CAR = [Car(n) for n in G.CARS]
YEAR, NAME = [words(c.full[:4], 10.8) for c in CAR], [words(c.badge.split(" ", 1)[1].upper(), 10.8) for c in CAR]
KYEAR = [smooth(TO_KEYS @ years(c.full[:4]).reshape(-1), .38, .62) for c in CAR]
DOG = [stack(G.dog(w), CAR[4].per) for w in (-1, -.5, 0, .5, 1)]
PAINT = dict(belair="#00E0D0", vette="#FFF0DC", beetle="#3C9CFF", tbird="#FF2010", truck="#FFB000", merc="#FF6A00", fury="#FF0008", caddy="#FF4C8C")


def path(s):
    """Where a car is, s seconds into its turn: in from the right, an easy cruise, and away."""
    q = s / .36
    return 78 * (1 + q) * torch.exp(-q) + .9 - .55 * s - 100 * ((s - 5.35).clamp_min(0) / 1.15) ** 2.4


def slide(s, a, b):
    """Lettering comes in from the right, stops, and leaves to the left."""
    q = (s - a).clamp_min(0) / .085
    return 75 * (1 + q) * torch.exp(-q) - 75 * ((s - b).clamp_min(0) / .26) ** 2.2


def shifted(pic, x):
    """A stage picture moved sideways by x (B,)."""
    at = torch.stack([(Xv[None] - x[:, None, None]) / WIDE, ((HIGH - Yv) / (HIGH - LOW) * 2 - 1).expand(len(x), -1, -1)], -1)
    return F.grid_sample(pic[None, None].expand(len(x), -1, -1, -1), at, mode="bilinear", align_corners=False)[:, 0]


BARE = 6.0                                                  # from this second of a car's turn on there is lettering, on the lid and on the keys


def scene(t, words=True):
    """The street at times t (B,), all of the same car: color for the keys (B, 3, H, W) and gray for the lid (B, H, W)."""
    n = int(float(t[len(t) // 2]) // SEG) % len(CAR)
    car, s = CAR[n], torch.remainder(t, SECS) - n * SEG
    B = len(t)
    col, gray = torch.zeros(B, 3, H, W, device=D), torch.zeros(B, H, W, device=D)
    b = lambda q: q[:, None, None]
    # ---- the strip at night: neon out of focus, wet road
    for x, y, r, h in SIGN:
        px = torch.remainder(x + ROLL * t + 54, 108) - 54
        d = torch.hypot(Xv[None] - b(px), (Yv[None] - y) * 1.1)
        disc = smooth(r + .8 - d, 0, 1.6) * .34 + .10 * torch.exp(-(d / (r * 1.9)) ** 2)
        wet = torch.exp(-((Xv[None] - b(px)) / (r * .8)) ** 2) * smooth(-5.2 - Yv, 0, 1.2) * .16
        col += (disc + wet)[:, None] * rgb(h)[None, :, None, None]
    col += (.010 * smooth(-5.4 - Yv, 0, 1))[None, None] * rgb("#8090FF")[None, :, None, None]
    away = b(smooth(s, 5.7, 6.3) + 1 - smooth(s, .3, 1.0))   # the signs step back while a car is here
    col *= (.18 + .82 * away)[:, None]
    # ---- street lamps go by, and their light runs along the car
    lamp = torch.zeros(B, 3, H, W, device=D)
    white = torch.zeros(B, H, W, device=D)
    for k in range(3):
        px = torch.remainder(DRIVE * t + k * LAMP_GAP + 72, 3 * LAMP_GAP) - 72
        who = ((t[0] * DRIVE + k * LAMP_GAP + 72) // (3 * LAMP_GAP) * 3 + 2 - k) % 5
        near = torch.exp(-(((Xv[None] - b(px)) + .30 * Yv) / 2.6) ** 2)
        lamp += near[:, None] * mix(rgb(NEON[int(who)]), rgb("#FFE2B0"), .45)[None, :, None, None]
        white += near
        col += (torch.exp(-(torch.hypot(Xv[None] - b(px), Yv[None] - 9.6) / 2.2) ** 2) * .7)[:, None] * rgb("#FFD890")[None, :, None, None]
    dash = smooth((torch.remainder(Xv[None] - b(DRIVE * t), 16) - 8).abs(), 4.6, 5.0) * smooth(-6.05 - Yv, -.1, .1)
    gray += dash * (.30 - .20 * b(smooth(s, 5.9, 6.3) * smooth(8.95 - s, 0, .3)) * words)
    # ---- the car
    x = path(s)
    y = .10 * torch.sin(t * TAU * 1.5) * torch.exp(-s / 3) + (.20 * torch.sin(t * TAU * 8) * torch.sin(t * TAU * 1.0) if car.name == "beetle" else 0)
    pitch = .030 * smooth(s, 5.1, 5.5) - .020 * smooth(s, .5, .9) * smooth(2.0 - s, 0, .7)     # it lifts when he steps on it, and dives on the brakes
    hx, hy = car.place(*car.head)
    ahead = (b(x) + hx - Xv[None]).clamp_min(0)
    wink = 1 + 1.6 * (bump(s - 3.15, .07) + bump(s - 3.45, .07)) if car.name == "beetle" else torch.ones_like(s)
    beam = smooth(ahead, .2, 1.4) * torch.exp(-ahead / 9) * smooth(1.2 + .16 * ahead - (Yv[None] - hy + .12 * ahead).abs(), 0, 1.6 + .10 * ahead) * b(wink)
    col += (beam * 1.1)[:, None] * rgb("#FFE6B4")[None, :, None, None]
    gray += beam * .26
    if car.name == "truck":
        w = torch.sin(float(t[0]) * TAU * torch.tensor(2.6)).item()
        a, _, _ = car.draw(DOG[int(round(w * 2 + 2))], x, y + .35 * torch.sin(t * TAU * 1.7).abs(), pitch)
        col = col * (1 - a[:, 3:4]) + a[:, :3] * 1.1
        gray = gray * (1 - a[:, 3]) + a[:, 7]
    a, ix, iy = car.draw(car.tex, x, y, pitch)
    c, k, shine, head, tail, w = a[:, :3], a[:, 3], a[:, 4], a[:, 5], a[:, 6], a[:, 7]
    for wx, wy, hub in car.wheels:                          # the hubcaps turn
        if hub:
            r, th = torch.hypot(ix - wx, iy - wy), torch.atan2(iy - wy, ix - wx)
            ray = (r < hub) * smooth(r, 3.4, 4.6) * smooth(torch.cos(2 * (th - b(t) * TAU * 1.5)), .1, .8)
            c, w = c + (ray * .55)[:, None], w + ray * .75
    top = smooth(iy, 14, 40) * .7 + .3
    c = c * (.92 + .5 * white)[:, None] + (shine * top)[:, None] * lamp * .85
    w = w * (.86 + .6 * white) + shine * top * white * .30
    brake = 1 + 1.8 * smooth(s, .5, .8) * smooth(2.1 - s, 0, .5)
    c = c + head[:, None] * rgb("#FFF0CC")[None, :, None, None] * b(wink)[:, None] * 1.5 + (tail * b(brake))[:, None] * rgb("#FF0A04")[None, :, None, None] * 1.4
    w = w + head * b(wink) * .8 + tail * b(brake) * .35
    col, gray = col * (1 - k[:, None]) + c, gray * (1 - k) + w
    if car.name == "merc":                                  # and the pipe spits fire when he steps on it
        d, up = Xv[None] - b(x) - car.half - .3, Yv[None] - GROUND - 2.3
        blow = smooth(s, 5.35, 5.5) * smooth(6.45 - s, 0, .35)
        lick = .75 + .25 * torch.sin(d * 1.7 - b(t) * 95) * torch.sin(b(t) * 61 + up)
        long = smooth(17 * b(blow) * lick - d, 0, 6) * smooth(d, -.6, .3)
        wide = torch.exp(-(up - .10 * d) ** 2 / (.8 + .20 * d.clamp_min(0)) ** 2)
        fire = long * wide * b(blow)
        col += fire[:, None] * ramp(d, ((0, "#FFF0A0"), (3, "#FFA000"), (9, "#FF2000"))).movedim(-1, 1) * 2.2
        gray += fire * 1.1
    # its colors in the wet road, and the red it leaves behind
    tx, ty = car.place(*car.tail)
    halo = torch.exp(-(torch.hypot(Xv[None] - b(x) - tx - .6, (Yv[None] - ty)) / 3.2) ** 2) * b(brake)
    col += (halo * .55)[:, None] * rgb("#FF0A04")[None, :, None, None]
    gray += halo * .035 * (1 - k)
    under = smooth(-5.7 - Yv, 0, .8) * smooth(car.half - (Xv[None] - b(x)).abs(), 0, 3)
    col += (under * .28)[:, None] * rgb(PAINT[car.name])[None, :, None, None]
    # ---- what was it?
    for pic, t0, t1 in ((YEAR[n], 6.05, 7.05), (NAME[n], 7.22, 8.62)) if words else ():
        if s.max() > t0 and s.min() < t1 + .4:
            q = shifted(pic, slide(s, t0, t1))
            sweep = torch.exp(-((Xv[None] - .35 * Yv - b(-34 + 75 * (s - t0 - .42) / .55)) / 4) ** 2)
            gray = gray * (1 - q) + q * (.72 + .5 * sweep)
    return col, gray


def film(times, words=True):
    """Frames at the given times, linear light: keys (T, 117, 3), lid (T, 810)."""
    K, L = torch.zeros(len(times), g.N, 3, device=D), torch.zeros(len(times), g.LID_N, device=D)
    o = ((torch.arange(SUB, device=D) + .5) / SUB - .5) * .9 / FPS
    for i, t in enumerate(times):
        if i % 300 == 299: print(f"{i + 1} of {len(times)}", flush=True)
        col, gray = scene(float(t) + o, words)
        K[i] = TO_KEYS @ col.mean(0).reshape(3, -1).T
        # the year, key by key: a key belongs to a digit or it does not
        s, n = float(t) % SEG, int(float(t) // SEG) % len(CAR)
        on = ease((s - 6.15) / .3) * ease((8.75 - s) / .35)
        if on and words:
            sweep = torch.exp(-((KEYS[:, 0] / KEYS_PER + 34 - 75 * (s - 6.75) / .9) / 5) ** 2)
            want = rgb(PAINT[CAR[n].name])[None] * .95 + sweep[:, None] * .8
            K[i] = K[i] * (1 - on * (.62 + .38 * KYEAR[n]))[:, None] + want * (on * KYEAR[n])[:, None]
        L[i] = TO_LID @ gray.mean(0).reshape(-1)
    return K, L


def bare():
    """The film again from the second a car is gone until the next one comes, without a word."""
    out = HERE.parent / "films" / "cruise.npz"
    with np.load(out) as z:
        reel = {k: z[k] for k in z.files}
    times = torch.arange(round(SECS * FPS)) / FPS
    K, L = film(times[torch.arange(len(times)) % round(SEG * FPS) >= round(BARE * FPS)], words=False)
    k, l = grade(tone(K, 8.0), lid=1 - torch.exp(-L.clamp_min(0)), **LOOK)
    np.savez_compressed(out, **reel | dict(bare_keys=to_bytes(k, 1.8), bare_lid=to_bytes(l, 1.6)))
    print(f"without words: {len(k)} frames, {out.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    t0 = time.perf_counter()
    part = [a for a in sys.argv[1:] if "/" in a]            # "2/3" renders the second third, to run three at once; "join" puts them together
    times = torch.arange(round(SECS * FPS)) / FPS
    tmp = lambda n: HERE / f"cruise_{n}.tmp.pt"
    if "bare" in sys.argv:
        bare()
        print("bare:", round(time.perf_counter() - t0, 1), "s")
    elif part:
        n, of = map(int, part[0].split("/"))
        torch.save([x.cpu() for x in film(times[len(times) * (n - 1) // of: len(times) * n // of])], tmp(n))
        print("part", n, round(time.perf_counter() - t0, 1), "s")
    else:
        if "join" in sys.argv:
            files = sorted(HERE.glob("cruise_*.tmp.pt"))
            got = [torch.load(f) for f in files]
            K, L = (torch.cat([p[k] for p in got]).to(D) for k in (0, 1))
            for f in files: f.unlink()
        else:
            K, L = film(times)
        finish("cruise", K, L, burn=8.0, look=LOOK, cars=np.array([c.full for c in CAR]))
        bare()
        print("cruise:", round(time.perf_counter() - t0, 1), "s")
