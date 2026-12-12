"""The slow field and the word memory.

SlowField is the creature's own map, in its own frame: the place it was born is (0, 0) and
the way it first faced is angle 0. It is written only from the three rays, at the pose the
two counters believe in. Nothing here ever reads the true room.

Each cell holds the kind last seen there and a confidence that fades a little every tick
(the slow part). A fresh look overwrites the cell (the fast part).

WordMemory binds what to where: M += w (x) p, with w a word vector and p the grid code of
the place. Asking "where is the apple?" is q = M^T w, then the place whose code matches q.
Here w is a fixed random unit vector per word, a stand-in for a Qwen J-vector.
"""

import heapq
import zlib
import numpy as np
from ring import unit

SOLID = {"tree", "glass", "gate", "locked gate"}


def is_floor(kind):
    """Anything seen that is not solid can be walked on: path, or a thing lying there."""
    return kind != "" and kind not in SOLID


def is_item(kind):
    return is_floor(kind) and kind not in ("path", "firefly")


def shape(kind):
    """What a cell looks like for pose matching. Things can move, so they count as floor."""
    if is_floor(kind):
        return "floor"
    if kind in ("gate", "locked gate"):
        return "gate"
    return kind


class SlowField:
    def __init__(self, size=41, fade=0.995):
        self.size, self.off, self.fade = size, size // 2, fade
        self.kind = np.full((size, size), "", dtype=object)  # '' = never seen
        self.conf = np.zeros((size, size))
        self.seen_at = np.full((size, size), -1)

    # ---------- geometry ----------
    def cell(self, xy):
        x, y = np.rint(np.asarray(xy, float)).astype(int)
        return int(x) + self.off, int(y) + self.off

    def place(self, c):
        return np.array([c[0] - self.off, c[1] - self.off], float)

    def inside(self, c):
        return 0 <= c[0] < self.size and 0 <= c[1] < self.size

    def get(self, c):
        return self.kind[c] if self.inside(c) else "tree"

    def project(self, pose, seen):
        """Cells the three rays covered, as (cell, kind), for a given pose (place, angle)."""
        x, th = pose
        out = []
        for turn, cells in seen.items():
            u = unit(th + turn * np.pi / 2)
            for k, name in enumerate(cells, 1):
                out.append((self.cell(x + k * u), name))
            ended_on_gate = cells and cells[-1] in ("gate", "locked gate")
            if len(cells) < 7 and not ended_on_gate:
                out.append((self.cell(x + (len(cells) + 1) * u), "tree"))
        return out

    # ---------- the fast field meets the slow field ----------
    def mismatch(self, pose, seen):
        """Prediction error of a pose: how many looked-at cells disagree with memory."""
        bad = n = 0
        for c, name in self.project(pose, seen):
            old = self.get(c)
            if old == "":
                continue
            n += 1
            bad += shape(old) != shape(name)
        return bad, n

    def write(self, pose, seen, t):
        """Overwrite looked-at cells. Returns (cell, old kind, new kind) for each change."""
        self.conf *= self.fade
        changes = []
        for c, name in self.project(pose, seen):
            if not self.inside(c):
                continue
            if name == "firefly":
                name = "path"  # the firefly is tracked, not mapped
            old = self.kind[c]
            if old != name:
                changes.append((c, old, name))
            self.kind[c], self.conf[c], self.seen_at[c] = name, 1.0, t
        here = self.cell(pose[0])
        if self.inside(here) and self.kind[here] in ("", "tree", "glass"):
            self.kind[here] = "path"  # it is standing there, so it is floor
            self.conf[here] = 1.0
        return changes

    def frontier(self):
        """Never-seen cells next to known floor: the edge of what it knows."""
        known = self.floor_mask()
        unseen = self.kind == ""
        edge = np.zeros_like(known)
        edge[1:, :] |= known[:-1, :]
        edge[:-1, :] |= known[1:, :]
        edge[:, 1:] |= known[:, :-1]
        edge[:, :-1] |= known[:, 1:]
        return [tuple(c) for c in np.argwhere(unseen & edge)]

    def floor_mask(self):
        return (self.kind != "") & ~np.isin(self.kind, list(SOLID))

    def floor_cells(self):
        return [tuple(c) for c in np.argwhere(self.floor_mask())]

    def item_cells(self):
        return [tuple(c) for c in np.argwhere(self.floor_mask() & ~np.isin(self.kind, ["path", "firefly"]))]


def wave(field, targets, blocked, unknown_cost=1.5):
    """Goal wave: cost to reach the nearest target from every cell (reverse Dijkstra).

    blocked(kind) says which remembered kinds cannot be entered. Never-seen cells can be
    entered at a higher price, so the wave flows optimistically into the unknown.
    """
    D = np.full((field.size, field.size), np.inf)
    heap = []
    for c in targets:
        if field.inside(c):
            D[c] = 0.0
            heapq.heappush(heap, (0.0, c))
    while heap:
        d, n = heapq.heappop(heap)
        if d > D[n]:
            continue
        k = field.kind[n]
        step = unknown_cost if k == "" else 1.0
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            c = (n[0] + dx, n[1] + dy)
            if not field.inside(c):
                continue
            kc = field.kind[c]
            if kc != "" and blocked(kc):
                continue
            nd = d + step
            if nd < D[c]:
                D[c] = nd
                heapq.heappush(heap, (nd, c))
    return D


class WordMemory:
    """vectors: optional {word: vector}. Words it lacks get a fixed random unit vector."""

    def __init__(self, grid, dim=64, seed=11, vectors=None):
        self.vectors = dict(vectors or {})
        if self.vectors:
            dim = len(next(iter(self.vectors.values())))
        self.grid, self.dim, self.seed = grid, dim, seed
        self.M = np.zeros((dim, grid.dim))

    def content(self, place):
        """What the memory holds at a place: M p(x), a vector in word space."""
        return self.M @ self.code(place)

    def vec(self, word):
        if word not in self.vectors:
            rng = np.random.default_rng(zlib.crc32(f"{self.seed}/{word}".encode()))
            w = rng.standard_normal(self.dim)
            self.vectors[word] = w / np.linalg.norm(w)
        return self.vectors[word]

    def code(self, place):
        return self.grid.encode(place) / np.sqrt(len(self.grid.G))

    def bind(self, word, place):
        self.M += np.outer(self.vec(word), self.code(place))

    def unbind(self, word, place):
        self.M -= np.outer(self.vec(word), self.code(place))

    def where(self, word, places):
        """Best matching place for a word among candidate places, and how well it matches."""
        if not places:
            return None, 0.0
        q = self.M.T @ self.vec(word)
        codes = self.grid.encode_many(places) / np.sqrt(len(self.grid.G))
        s = codes @ q
        i = int(np.argmax(s))
        return places[i], float(s[i])
