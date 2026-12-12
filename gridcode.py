"""Grid code: the second counter. A vector for place, a matrix for movement.

Four modules of different scale and orientation. Each module has three plane waves at
60 degrees, the hexagonal grid-cell layout. A place x is the vector

    v(x) = [cos(g . x), sin(g . x)]  for all 12 wave vectors g        (24 numbers)

and a movement dx is a block-diagonal rotation with angle g . dx in each 2x2 block:

    v(x + dx) = M(dx) v(x),   M(dx) = exp(A(dx)),  A linear in dx.

This is the vector/matrix pair of Gao, Xie, Zhu and Wu (ICLR 2019). Counting movements is
adding phases. The creature keeps only v and recovers where it is by decoding v.
"""

import numpy as np

SCALES = (2.3, 3.3, 4.7, 6.8)


class GridCode:
    def __init__(self, scales=SCALES, seed=7):
        rng = np.random.default_rng(seed)
        waves = []
        for lam in scales:
            tilt = rng.uniform(0, np.pi / 3)
            for j in range(3):
                a = tilt + j * np.pi / 3
                waves.append(4 * np.pi / (np.sqrt(3) * lam) * np.array([np.cos(a), np.sin(a)]))
        self.G = np.array(waves)  # (12, 2)
        self.dim = 2 * len(self.G)
        self.v = self.encode((0.0, 0.0))

    def encode(self, x):
        ph = self.G @ np.asarray(x, float).reshape(2)
        return np.stack([np.cos(ph), np.sin(ph)], 1).ravel()

    def encode_many(self, xs):
        ph = np.asarray(xs, float) @ self.G.T  # (N, 12)
        return np.stack([np.cos(ph), np.sin(ph)], 2).reshape(len(xs), -1)

    def matrix(self, dx):
        """M(dx) written out, for anyone who wants to see the movement as a matrix."""
        ang = self.G @ np.asarray(dx, float)
        M = np.zeros((self.dim, self.dim))
        for i, a in enumerate(ang):
            c, s = np.cos(a), np.sin(a)
            M[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = [[c, -s], [s, c]]
        return M

    def transport(self, dx):
        """Efference copy of a step: v <- M(dx) v, block by block."""
        ang = self.G @ np.asarray(dx, float)
        c, s = np.cos(ang), np.sin(ang)
        v = self.v.reshape(-1, 2)
        self.v = np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1).ravel()

    def set(self, x):
        """Landmark reset: re-anchor the phases to a place."""
        self.v = self.encode(x)

    def decode(self, near, radius=2.0, step=0.125):
        """Best place within a window around a guess. Returns (place, match in [-1, 1])."""
        near = np.asarray(near, float)
        r = np.arange(-radius, radius + 1e-9, step)
        xs = np.stack(np.meshgrid(r, r, indexing="ij"), -1).reshape(-1, 2) + near
        scores = self.encode_many(xs) @ self.v / len(self.G)
        i = int(np.argmax(scores))
        return xs[i], float(scores[i])

    def phases(self):
        """Phase of each wave, for drawing the modules."""
        v = self.v.reshape(-1, 2)
        return np.arctan2(v[:, 1], v[:, 0])
