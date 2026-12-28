"""How one scene becomes the next: ten ways across the board, each led by a hot edge in the new scene's color."""
import numpy as np
from lights.geometry import LID_MASK, N, U, V, X, Y
from lights.brush import noise, paint

TIME, WIDE = .85, .18                       # seconds for the whole cut; how wide the moving edge is
KEYS, LID = ((X - 201) / 175, (Y - 122) / 62), ((U - 33.5) / 34, (V - 7) / 7.5)     # both boards run from -1 to 1
KINDS = dict(                               # when the edge reaches each light: low numbers first
    ring=lambda x, y, s: np.hypot(x, y * .7),
    iris=lambda x, y, s: -np.hypot(x, y * .7),
    right=lambda x, y, s: x + .18 * y,
    left=lambda x, y, s: .18 * y - x,
    doors=lambda x, y, s: np.abs(x),
    gates=lambda x, y, s: -np.abs(x),
    melt=lambda x, y, s: y + 1.6 * noise(x * 7, s, 0),
    burn=lambda x, y, s: 2.4 * noise(x * 2.6 + s, y * 1.7, s) + .5 * x,
    blinds=lambda x, y, s: (x * 3.5 + .15 * y) % 1 + .35 * x,
    blocks=lambda x, y, s: np.sin(np.floor(x * 7) * 127.1 + np.floor(y * 2.5) * 311.7 + s) * 43758.5 % 1)


class Cut:
    def __init__(self, old, color, last=None, seed=None):
        rng = np.random.default_rng(seed)
        self.kind = str(rng.choice([k for k in KINDS if k != last]))
        self.old, self.color, self.k, s = old, color, 0.0, rng.uniform(0, 30)
        self.when = []
        for (x, y), seen in ((KEYS, np.ones(N, bool)), (LID, LID_MASK)):
            f = KINDS[self.kind](x, y, s)
            low, high = f[seen].min(), f[seen].max()
            self.when.append(np.clip((f - low) / (high - low), 0, 1))

    def __call__(self, real, out, lid):
        """The picture partway through. At k = 1 only the new scene is left."""
        self.k = min(self.k + real / TIME, 1.0)
        a, b = (np.clip((self.k * (1 + WIDE) - w) / WIDE, 0, 1) for w in self.when)
        hot = 1 - self.k ** 3
        out = self.old[0] * (1 - a)[:, None] + out * a[:, None] + paint(4 * a * (1 - a) * hot * .85, self.color * .75 + .25)
        lid = self.old[1] * (1 - b) + lid * b + 4 * b * (1 - b) * hot * .8
        return np.clip(out, 0, 1), np.clip(lid, 0, 1)
