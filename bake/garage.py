"""The cars of CRUISE NIGHT, drawn from their real dimensions. Inches: x from the front bumper back, y up from the road.

car(name) paints one, nose to the left, as a stack of pictures: color, cover, shine (where a street lamp mirrors), head, tail (light it
gives off) and gray (the same car for the lid, which has only white: chrome and white paint bright, glass and tires dark)."""
import math
import numpy as np
from PIL import Image, ImageDraw

PX, OVER = 6, 3                                             # finished pixels per inch, drawn this many times finer
PAD, SKY, ROAD = 14, 84, 6                                  # inches of room around it: ahead and behind, above the road, below


def lin(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]) ** 2.2


def curve(pts, close=True):
    """A smooth line through the points. A point with a third number is a sharp corner."""
    n, out = len(pts), []
    P = [np.array(p[:2], float) for p in pts]
    hard = [len(p) > 2 for p in pts]
    for i in range(n if close else n - 1):
        a, b = P[i], P[(i + 1) % n]
        before = a if hard[i] or (not close and i == 0) else P[i - 1]
        after = b if hard[(i + 1) % n] or (not close and i == n - 2) else P[(i + 2) % n]
        d = np.linalg.norm(b - a) + 1e-9
        ta = (b - before) / (np.linalg.norm(b - a) + np.linalg.norm(a - before) + 1e-9) * d
        tb = (after - a) / (np.linalg.norm(after - b) + np.linalg.norm(b - a) + 1e-9) * d
        for k in np.linspace(0, 1, 14, endpoint=False):
            k2, k3 = k * k, k * k * k
            out.append((2 * k3 - 3 * k2 + 1) * a + (k3 - 2 * k2 + k) * ta + (3 * k2 - 2 * k3) * b + (k3 - k2) * tb)
    if not close:
        out.append(P[-1])
    return out


class Painter:
    def __init__(self, length):
        self.s, self.l = PX * OVER, length
        self.w, self.h = round((length + 2 * PAD) * self.s), (SKY + ROAD) * self.s
        self.w -= self.w % OVER
        h, w = self.h // OVER, self.w // OVER
        self.y = (SKY - (np.arange(h) + .5) / PX)[:, None]
        self.x = ((np.arange(w) + .5) / PX - PAD)[None]
        self.rgb, self.cover, self.shine, self.head, self.tail, self.gray = np.zeros((h, w, 3)), *(np.zeros((h, w)) for _ in range(5))

    def mask(self, draw):
        im = Image.new("L", (self.w, self.h), 0)
        draw(ImageDraw.Draw(im))
        return np.asarray(im.reduce(OVER), float) / 255

    def at(self, p):
        return (p[0] + PAD) * self.s, (SKY - p[1]) * self.s

    def area(self, *pts):
        return self.mask(lambda d: d.polygon([self.at(p) for p in curve(pts)], fill=255))

    def line(self, width, *pts, close=False):
        def go(d):
            q = [self.at(p) for p in curve(pts, close)]
            d.line(q, fill=255, width=max(1, round(width * self.s)), joint="curve")
            r = width * self.s / 2
            for x, y in (q[0], q[-1]):
                d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        return self.mask(go)

    def disc(self, x, y, r, ry=None):
        ry = ry or r
        return self.mask(lambda d: d.ellipse([*self.at((x - r, y + ry)), *self.at((x + r, y - ry))], fill=255))

    def put(self, m, color, gray, shine=0.0, solid=True):
        """Lay a color over what is there. color and gray may be pictures themselves."""
        c = lin(color) if isinstance(color, str) else color
        self.rgb = self.rgb * (1 - m[..., None]) + m[..., None] * c
        self.gray = self.gray * (1 - m) + m * gray
        self.shine = self.shine * (1 - m) + m * shine
        if solid:
            self.cover = np.maximum(self.cover, m)
        for lamp in (self.head, self.tail):
            lamp *= 1 - m

    def paint(self, m, color, gray, top=37.0, low=10.0, shine=1.0):
        """Car paint: bright where the body turns toward the sky, darker below, a second gleam off the wet road at the sill."""
        k = np.clip((self.y - low) / (top - low), 0, 1)
        light = .60 + .34 * k ** 1.4 + .42 * np.exp(-((self.y - top + 2.2) / 2.6) ** 2) + .16 * np.exp(-((self.y - low - 3) / 2.5) ** 2)
        self.put(m, lin(color) * light[..., None], gray * light, shine * (.35 + .65 * k))

    def chrome(self, m, gray=1.0):
        band = .72 + .28 * np.cos(self.y * 1.9)
        self.put(m, lin("#E8F0FF") * band[..., None] * 1.05, gray, 1.0)

    def glass(self, m, tint="#0C1A28", gray=.07):
        streak = .5 + .5 * np.cos((self.x + self.y * .8) * .30)
        self.put(m, lin(tint) * (1 + 1.5 * streak ** 6)[..., None], gray, .30)

    def lamp(self, m, color, gray, which):
        self.put(m, color, gray, .4)
        lamp = self.head if which == "head" else self.tail
        lamp += m

    def wheel(self, x, r=13.6, white=(10.8, 7.7), hub=4.3, y=None, arch=2.2, skirt=99):
        """Tire, whitewall, hubcap. Whitewalls are drawn a bit wide: that is what the eye remembers, and what a light can show.
        A fender skirt hides everything above `skirt`."""
        y, open_ = r if y is None else y, self.y < skirt
        if skirt == 99:
            self.put(self.disc(x, y, r + arch) * self.cover, "#000000", 0.0)
        self.put(self.disc(x, y, r) * open_, "#08080A", .035)
        self.put((self.disc(x, y, white[0]) - self.disc(x, y, white[1])) * open_, "#F4F0E4", .95)
        self.put(self.disc(x, y, white[1]) * open_, "#30343C", .16)
        self.chrome(self.disc(x, y, hub) * open_, 1.0)
        self.wheels.append((x, y, white[1] * (skirt == 99)))

    wheels = ()

    def done(self):
        return dict(rgb=self.rgb, cover=self.cover, shine=self.shine * self.cover, head=self.head, tail=self.tail, gray=self.gray)


def start(length):
    p = Painter(length)
    p.wheels = []
    return p


# ---- the eight -----------------------------------------------------------------------------------
def belair():
    """1957 Chevrolet Bel Air Sport Coupe, Tropical Turquoise with an India Ivory roof."""
    p, blue, ivory = start(200), "#00B8B0", "#FFF4DC"
    body = p.area((2, 16, 1), (1.5, 24), (.6, 31), (1, 37.6, 1), (16, 39), (45, 39.8), (64, 39), (90, 37.6), (118, 37.2), (136, 38.6), (160, 39.4), (184, 40.0), (201, 40.6, 1), (197.5, 31), (194, 22),
                  (196, 15, 1), (176, 12.5), (165, 11, 1), (60, 10.5, 1), (45, 12), (14, 13, 1))
    roof = p.area((62, 38, 1), (74, 54, 1), (88, 57.6), (106, 58.4), (122, 56.4), (133, 51), (141, 43), (146, 38, 1))
    p.put(roof, "#101820", .05)
    p.paint(p.area((73.5, 53, 1), (76, 56), (90, 59), (107, 59.6), (124, 57.4), (135, 51.6), (143, 43.6), (148, 38, 1), (137, 38, 1), (131, 45), (124, 51), (112, 53.4), (92, 53.6), (76, 53, 1)), ivory, .92, 59, 38)
    p.glass(p.area((79, 38.5, 1), (77.5, 46), (79, 52, 1), (103, 52.2, 1), (103, 38.5, 1)), gray=.05)
    p.glass(p.area((105, 38.5, 1), (105, 52.2, 1), (118, 50.8), (126, 46), (131, 39, 1)), gray=.05)
    p.chrome(p.line(1.3, (64, 39), (70, 47), (76, 53.4)), .9)
    p.paint(body, blue, .40, 39)
    wedge = p.area((122, 27, 1), (131, 31.4), (150, 33.2), (199, 36, 1), (194.5, 22.5, 1), (165, 24), (140, 25.6))
    p.put(wedge, lin("#F2F4F8") * (.75 + .25 * np.cos(p.y * 5))[..., None], .92, .8)
    p.chrome(p.line(1.5, (12, 29.5), (60, 28.4), (122, 27), (131, 31.6), (150, 33.6), (199, 36.6)), .95)
    p.chrome(p.line(1.4, (122, 27), (140, 25.4), (165, 23.6), (195, 22)), .9)
    p.chrome(p.line(1.5, (103, 39), (136, 39.8), (160, 40.4), (200, 41.2)), .95)                  # the fin's bright edge
    p.wheel(33), p.wheel(148)
    p.chrome(p.area((-1.5, 13), (-2.5, 18), (-.5, 23), (9, 23.6), (13, 19), (12, 13)))
    p.chrome(p.area((190, 13), (188, 18), (192, 22), (201.5, 21.6), (203.5, 17), (201, 12.6)))
    p.chrome(p.line(1.6, (1, 37.4), (8, 38.6), (15, 38.6)))                                       # headlight brow
    p.lamp(p.disc(2.6, 31.6, 3.5), "#FFF2CE", 1.0, "head")
    p.lamp(p.area((195.5, 24), (197.5, 31), (201, 31), (200, 24)), "#FF1408", .85, "tail")
    p.chrome(p.line(1.4, (26, 40), (38, 42), (44, 40.6)))                                         # the rockets on the hood
    return p


def vette():
    """1953 Corvette: Polo White, and every one of the 300 had a red interior."""
    p, white = start(167), "#FFFAEE"
    p.put(p.area((80, 34, 1), (84, 38.5), (92, 39.5), (99, 41.5), (107, 41), (112, 35, 1)), "#C80A14", .22)
    p.put(p.area((95.5, 40), (95, 46), (98.5, 49.6), (102.5, 48.6), (103.6, 44), (101.5, 40)), "#D89A70", .62)          # someone at the wheel
    p.put(p.area((94.6, 47.2), (98, 51.2), (103, 50.4), (104.4, 46.6), (101, 48)), "#3A1C08", .10)
    p.glass(p.area((64, 36, 1), (79, 48.4, 1), (82.5, 36, 1)), "#28485C", .16)
    p.chrome(p.line(1.5, (63.5, 36), (79, 48.8), (83, 36)))
    p.paint(p.area((3, 13, 1), (1.4, 20), (3, 27.5), (9, 33.4), (22, 37), (38, 37.6), (56, 36.6), (74, 35.4), (92, 34.4), (108, 35.8), (120, 37.4), (138, 36.6), (152, 34.4), (160, 32.6), (167.4, 32, 1), (164, 28), (164.6, 20),
                   (160, 13, 1), (146, 11, 1), (46, 8.6, 1), (30, 11, 1)), white, .74, 36.5)
    p.chrome(p.line(1.2, (6, 20.5), (42, 20), (104, 18.8), (162, 18.6)), .30)
    p.wheel(26, 13.4), p.wheel(128, 13.4)
    p.chrome(p.area((-1.5, 12), (-1.8, 17), (1, 20.4), (6, 19.6), (8, 14.5), (5, 11.4)))
    p.chrome(p.area((158, 12), (157.6, 17), (163, 19), (168.2, 17.4), (167, 12.4)))
    p.lamp(p.disc(5.6, 27.4, 3.3), "#FFF2CE", 1.0, "head")
    p.lamp(p.area((160.5, 31.4), (161, 34.2), (169.4, 34), (169, 31)), "#FF1408", .95, "tail")
    return p


def caddy():
    """1959 Cadillac, top down: the tallest fins ever put on a car, with two bullet lights in each."""
    p, pink = start(225), "#FF7EA6"
    p.put(p.area((92, 34, 1), (96, 40), (106, 41.6), (112, 40), (128, 40), (136, 41.4), (144, 41), (150, 36, 1)), "#FFF0EC", .60)
    for x, skin, hair, gray in ((104, "#E0A880", "#201008", .10), (133, "#E8B490", "#FFC840", .75)):
        p.put(p.disc(x, 45.6, 3.7, 4.4), skin, .60)
        p.put(p.area((x - 3.6, 47), (x - 1, 51.4), (x + 4, 50.6), (x + 5.4, 45), (x + 3.4, 42.4), (x + 2, 47)), hair, gray)
    p.glass(p.area((69, 37, 1), (90, 50.6, 1), (94, 37, 1)), "#28485C", .14)
    p.chrome(p.line(1.6, (68, 37), (90.5, 51.2), (95, 37)))
    p.paint(p.area((2, 14, 1), (1, 24), (2, 33), (10, 36.6), (36, 38.2), (66, 38.4), (92, 37.6), (124, 37), (146, 37.4), (164, 39.6), (186, 45), (206, 51), (224, 56, 1), (216, 42.6), (213, 36.4), (223, 33.6), (226, 29),
                   (222, 24), (224, 14, 1), (200, 11.4, 1), (188, 10.6, 1), (62, 10.4, 1), (48, 11.6), (16, 12.4, 1)), pink, .50, 37.8)
    p.put(p.area((150, 36.4), (172, 37.4), (196, 39.8), (214, 43.4, 1), (213, 37.4, 1), (180, 34.6)), "#A83A62", .24)         # the shadow that makes the fin a fin
    p.chrome(p.line(1.9, (148, 38), (166, 40.2), (188, 46), (206, 51.4), (223.4, 56.2)), 1.0)
    p.chrome(p.line(1.4, (58, 22.6), (120, 22), (206, 21.6)), .95)
    p.wheel(35, 14.2), p.wheel(165, 14.2, skirt=17.6)
    p.chrome(p.area((-2, 13), (-2.4, 20), (1, 25.6), (14, 25), (18, 20), (15, 13.4)))
    p.chrome(p.area((207, 12.4), (205, 19), (212, 25), (225, 24.6), (228, 19), (225, 12.8)))
    p.lamp(p.disc(3, 31, 3.2), "#FFF2CE", 1.0, "head")
    p.lamp(p.disc(9.6, 31, 2.6), "#FFF2CE", .9, "head")
    for y in (39.4, 34.6):
        p.lamp(p.area((212.5, y - 1.7), (212.5, y + 1.7), (217.5, y + 1.6), (222.5, y, 1), (217.5, y - 1.6)), "#FF1408", 1.0, "tail")
    return p


def beetle():
    """1957 Volkswagen, Horizon Blue. 36 horsepower, in no hurry."""
    p, blue = start(160), "#5AA8E8"
    p.paint(p.area((9, 14, 1), (8.4, 28), (13, 35), (26, 41.4), (47, 44.4, 1), (54, 50), (62, 56), (76, 59.4), (92, 59.8), (108, 56.8), (122, 49.6), (135, 38.6), (145, 26), (149, 14, 1)), blue, .46, 59, 14)
    p.glass(p.area((58, 44, 1), (63, 52.6), (68, 55, 1), (85, 55.8, 1), (85, 43.4, 1)), gray=.05)
    p.glass(p.area((90, 43.4, 1), (90, 55.6, 1), (102, 53.6), (111, 48.6), (115, 43.8), (112, 42.6, 1)), gray=.05)
    p.chrome(p.line(1.1, (12, 34.4), (30, 41.6), (50, 41.6), (116, 40.4), (134, 36)), .85)
    for x, r in ((29, 15.6), (126, 15.8)):
        p.paint(p.area((x - r - 5, 13, 1), (x - r - 1, 25), (x - 7, 33.6), (x + 4, 34), (x + r - 1, 26), (x + r + 5, 12, 1)), blue, .74, 33)
    p.put(p.area((42, 12, 1), (42, 9.4, 1), (112, 9.4, 1), (112, 12, 1)), "#101010", .12)
    p.wheel(29, 13, (10.2, 7.2)), p.wheel(126, 13, (10.2, 7.2))
    p.chrome(p.line(2.8, (.6, 14), (.6, 21)), 1.0), p.chrome(p.line(2.2, (1, 17), (12, 16.6)), .9)
    p.chrome(p.line(2.8, (158, 13), (158, 20)), 1.0), p.chrome(p.line(2.2, (146, 16), (158, 16)), .9)
    p.lamp(p.disc(14.4, 29.4, 4), "#FFF2CE", 1.0, "head")
    p.lamp(p.disc(141, 27, 2.6), "#FF1408", .9, "tail")
    return p


def tbird():
    """1956 Ford Thunderbird, Fiesta Red, with the porthole roof and the spare on the back."""
    p, red, white = start(185), "#FF1A10", "#FFF6E6"
    p.put(p.disc(173, 34, 8.4, 12.4), "#0A0A0C", .06), p.paint(p.disc(174, 34, 7.6, 11.4), white, .85, 45, 24)               # the continental kit
    p.paint(p.area((70, 38, 1), (86, 54.4, 1), (98, 56.6), (112, 56.6), (123, 54), (130, 46), (134, 38, 1)), white, .94, 56, 38)
    p.glass(p.area((74, 38.6, 1), (86, 52, 1), (87.6, 38.6, 1)), "#28485C", .14)
    p.glass(p.area((89.6, 38.6, 1), (89.6, 52.6, 1), (103, 53, 1), (107.6, 38.6, 1)), gray=.05)
    p.chrome(p.line(1.4, (71, 38.6), (86.6, 54.6)))
    p.chrome(p.disc(119, 46.4, 6.4), 1.0), p.glass(p.disc(119, 46.4, 4.7), "#0C1A28", .02)
    p.paint(p.area((3, 14, 1), (4, 26), (-1, 35.6, 1), (8, 38), (26, 39), (36, 41.6), (52, 41.8), (62, 39.4), (84, 38.6), (120, 38.2), (150, 38.4), (168, 38.8), (182, 39.4, 1), (180, 30), (181, 14, 1), (160, 11.4, 1), (50, 10.4, 1),
                   (18, 12.4, 1)), red, .42, 38.8)
    p.chrome(p.line(1.2, (134, 32), (178, 31)), .8)
    p.chrome(p.line(1.1, (48, 31), (60, 31)), .8), p.chrome(p.line(1.1, (48, 28.4), (60, 28.4)), .8)
    p.wheel(32, 13.6), p.wheel(134, 13.6)
    p.chrome(p.area((-1.4, 13), (-2, 18), (1, 23), (9, 22.4), (12, 18), (10, 13)))
    p.chrome(p.area((174, 12.4), (172, 17.6), (177, 22), (187, 21), (188, 16), (185, 12.6)))
    p.lamp(p.disc(2.6, 32.6, 3.4), "#FFF2CE", 1.0, "head")
    p.lamp(p.disc(180.4, 32.4, 3.3), "#FF1408", 1.0, "tail")
    return p


def merc():
    """1951 Mercury the way the kids built them: roof chopped, dropped to the ground, flames."""
    p, black = start(207), "#2A0E58"
    p.paint(p.area((3, 9, 1), (1, 22), (3, 32), (10, 38.4), (30, 42), (56, 42.6, 1), (64, 47.6), (74, 51.6), (90, 53.4), (108, 53), (124, 50), (140, 44.8), (156, 40.2), (178, 36.4), (196, 31.6), (204, 24), (205.6, 9, 1), (170, 6.6, 1),
                   (52, 6.4, 1), (20, 8, 1)), black, .20, 42, 8)
    p.glass(p.area((66.4, 42.6, 1), (75, 49.4), (84, 50.8, 1), (104, 50.8, 1), (106, 42, 1)), "#101820", .015)
    p.glass(p.area((110, 42, 1), (109, 50.4, 1), (120, 48), (131, 42, 1)), "#101820", .015)
    p.chrome(p.line(1.1, (64.6, 42.4), (74, 50.4), (88, 52.2), (108, 51.8), (122, 48.8), (134, 41.4), (64.6, 41.6)), .9)
    p.chrome(p.line(1.1, (58, 42.8), (70, 51), (88, 53.8), (108, 53.6), (126, 50.2), (144, 44)), .55)                       # light along the roof
    fire = 0
    for tip, y, wide in ((118, 34.4, 3.6), (98, 29.2, 3.6), (128, 24.0, 3.8), (106, 18.6, 3.8), (90, 13.4, 3.4)):                 # licks of flame off the nose
        fire = np.maximum(fire, p.area((4, y + wide), (30, y + wide + .8), (56, y + wide * .55), (78, y + wide * .7), (tip, y + 2.4, 1), (80, y - wide * .55), (54, y - wide * .7), (4, y - wide)))
    fire = np.maximum(fire, p.area((3, 12, 1), (2, 24), (4, 33), (10, 37.6), (26, 39.6), (40, 36), (46, 26), (40, 14), (30, 10, 1)))
    k = np.clip((p.x - 4) / 100, 0, 1)[..., None]
    k = np.broadcast_to(k, p.rgb.shape)
    hot = lin("#FFE420") * (1 - np.clip(k * 2.4, 0, 1)) + lin("#FF7A00") * np.clip(k * 2.4, 0, 1)
    hot = hot * (1 - np.clip(k * 2 - .7, 0, 1)) + lin("#FF1E00") * np.clip(k * 2 - .7, 0, 1)
    p.put(fire * p.cover, hot, (.95 - .30 * k[..., 0]), .5)
    p.wheel(31, 13.2, y=12.2), p.wheel(149, 13.2, y=12.2, skirt=9.4)
    p.chrome(p.line(2.0, (56, 7.2), (120, 7.2)), .9)                                             # lakes pipe
    p.chrome(p.area((-1.4, 10), (-2, 15), (1, 20.4), (10, 20), (13, 15), (11, 10)))
    p.chrome(p.area((196, 9.4), (194, 14), (199, 18.6), (208, 18), (209.6, 13.6), (207, 9.4)))
    p.lamp(p.disc(5.6, 31.6, 3.7), "#FFF2CE", 1.0, "head")
    p.lamp(p.area((199, 24), (199, 29.4), (203.4, 27.6), (205, 22.6)), "#FF1408", .95, "tail")
    return p


def truck():
    """1956 Ford F-100, Goldenrod Yellow. The dog rides in the back."""
    p, gold = start(189), "#FFB400"
    p.paint(p.area((58, 46, 1), (60, 52), (66, 69.4, 1), (74, 72.4), (92, 72.6), (101, 70), (104.6, 62), (105, 13, 1), (58, 13, 1)), gold, .56, 71, 14)
    p.paint(p.area((104, 13, 1), (104, 45.4, 1), (187, 45.4, 1), (187, 15, 1)), gold, .44, 45)
    p.put(p.line(1.2, (106, 40.4), (186, 40.4)), "#7A4A00", .18), p.chrome(p.line(1.8, (105, 45.8), (188, 45.8)), .8)
    p.glass(p.area((64, 48.6, 1), (69.4, 66.6, 1), (72.4, 66.8, 1), (72.4, 48.6, 1)), "#28485C", .14)
    p.glass(p.area((75.4, 48.6, 1), (75.4, 66.8, 1), (94, 67, 1), (97, 62), (97, 48.6, 1)), gray=.04)
    p.paint(p.area((4, 15, 1), (3, 30), (6, 39), (14, 44), (34, 47.6), (60, 48.4, 1), (60, 13, 1), (48, 12, 1)), gold, .56, 47)
    p.paint(p.area((0, 13, 1), (.4, 26), (6, 33), (20, 36.4), (38, 36), (48, 30), (53, 13, 1)), gold, .78, 36)
    p.paint(p.area((120, 13, 1), (125, 28), (134, 35), (150, 36.6), (164, 34), (172, 25), (174, 13, 1)), gold, .78, 36)
    p.put(p.area((50, 13, 1), (50, 9.6, 1), (124, 9.6, 1), (124, 13, 1)), "#141414", .14)
    p.wheel(31, 14.2), p.wheel(146, 14.2)
    p.chrome(p.area((-3, 12), (-3.6, 17), (0, 20), (8, 19), (8, 13)))
    p.chrome(p.area((182, 12), (181, 17), (186, 19), (191.6, 17), (190.6, 12)))
    p.lamp(p.disc(3.6, 29.4, 3.9), "#FFF2CE", 1.0, "head")
    p.lamp(p.disc(187, 31, 2.8), "#FF1408", .95, "tail")
    return p


def dog(wag):
    """Rides in the back of the truck, nose in the wind, ears back. wag -1..1. Same inches as the truck, and drawn big: it is the star."""
    p, tan = start(189), "#FFE2B0"
    p.put(p.line(4.2, (160, 47), (167, 53), (169 + 5 * wag, 61)), tan, .85)                       # tail
    p.put(p.area((128, 34, 1), (125, 46), (124, 54), (119, 57), (109, 56.6), (107, 60), (112, 63.6), (121, 67), (131, 67.4), (138, 62), (141, 54), (152, 51.6), (163, 50.6), (166, 34, 1)), tan, .85)
    p.put(p.area((131, 66), (137, 65), (148, 62 + 1.5 * wag), (147, 57 + 1.5 * wag), (136, 57), (131, 60)), "#7A3C10", .22)             # an ear
    p.put(p.disc(107.6, 60.6, 2.4), "#080808", 0.0), p.put(p.disc(121.4, 62.6, 1.5), "#080808", 0.0)
    return p


def fury():
    """1958 Plymouth Fury in the red of a certain movie car."""
    p, red, white = start(206), "#E60008", "#FFF6E8"
    p.put(p.area((58, 37, 1), (77, 52, 1), (112, 53.4), (134, 48.6), (152, 38, 1)), "#080C12", .03)
    p.paint(p.area((76, 51.6, 1), (80, 54.4), (96, 55.8), (114, 55.6), (134, 51), (150, 43), (160, 38.4, 1), (149, 38.4, 1), (136, 45), (122, 50.2), (106, 51.8), (78, 51.6, 1)), white, .94, 55, 40)
    p.glass(p.area((80, 38, 1), (81, 50.4, 1), (104, 50.8, 1), (104, 38, 1)), gray=.04)
    p.glass(p.area((107, 38, 1), (107, 50.6, 1), (120, 48.6), (134, 43), (143, 38, 1)), gray=.04)
    p.chrome(p.line(1.4, (59, 37.4), (78, 52.4)))
    p.paint(p.area((4, 14, 1), (5, 24), (1, 33.4, 1), (10, 36.6), (34, 37.6), (60, 38), (100, 37.4), (140, 37.4), (156, 39), (172, 43.4), (188, 48.4), (204, 51.4, 1), (203, 38), (200, 26), (202, 14, 1), (176, 11.6, 1), (52, 10.6, 1), (16, 12, 1)),
            red, .36, 38)
    p.put(p.area((6, 28.6, 1), (60, 28.4), (130, 28.8), (201.6, 33.6, 1), (200.6, 24.6, 1), (130, 24.4), (60, 25.6), (8, 26.4, 1)), lin("#F4F4F4") * (.8 + .2 * np.cos(p.y * 4))[..., None], .95, .8)
    p.chrome(p.line(1.4, (142, 38), (157, 39.8), (172, 44.2), (188, 49.2), (204, 52.2)), 1.0)
    p.wheel(34, 13.8), p.wheel(152, 13.8)
    p.chrome(p.area((-1.6, 13), (-2.4, 18.4), (1, 23), (11, 22.4), (14, 18), (11, 13)))
    p.chrome(p.area((192, 13), (190, 18), (195, 22.6), (205.6, 22), (208, 17.4), (205, 13)))
    p.lamp(p.disc(3.4, 32, 2.9), "#FFF6DC", 1.0, "head"), p.lamp(p.disc(9.4, 32.2, 2.5), "#FFF6DC", 1.0, "head")
    p.lamp(p.area((200.4, 35), (202, 44), (205, 44), (203.6, 35)), "#FF1408", .95, "tail")
    return p


#          what the lid says, for the panel, inches to one light of the lid
CARS = dict(belair=(belair, "'57 Chevy", "1957 Chevrolet Bel Air", 4.75), vette=(vette, "'53 Corvette", "1953 Chevrolet Corvette", 4.15), beetle=(beetle, "'57 Beetle", "1957 Volkswagen Beetle", 4.95),
            tbird=(tbird, "'56 T-Bird", "1956 Ford Thunderbird", 4.6), truck=(truck, "'56 Ford", "1956 Ford F-100", 5.9), merc=(merc, "'51 Mercury", "1951 Mercury, chopped", 4.6),
            fury=(fury, "'58 Fury", "1958 Plymouth Fury", 4.65), caddy=(caddy, "'59 Cadillac", "1959 Cadillac", 4.95))
