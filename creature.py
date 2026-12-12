"""The creature: two counters, a slow field, a goal wave and theta sweeps, in one loop.

Each tick:

1. Efference copy. The last motor command, through the gains the creature learned by
   babbling, rotates the heading ring and transports the grid code. Touch (a bump) says a
   step did not happen.
2. Prediction error. With the moved pose, the creature predicts what its three rays should
   hit from its own map and compares with what they do hit. This is the mismatch, the
   vector from slow to fast that its own movement did not explain.
3. Correction. If a nearby pose explains the rays much better, the counters are reset to it
   (vision corrects path integration), and if the last command was a turn, its gain is
   nudged (recalibration). If nothing nearby fits, it searches its whole map (it was moved:
   kidnapped, or respawned).
4. Writing. The rays are written into the slow field at the corrected pose; seen things are
   bound to places in word memory, vanished things unbound.
5. Goal wave and sweeps. The goal comes from the same rule LilBud School gave every rival.
   Its place comes from word memory; if unknown, the goal is the edge of the known map.
   The wave gives the cost from every remembered cell. Sweeps read the wave and choose the
   turn; the step checks the cell ahead.

The creature never reads the true room. It gets rays, the goal rule, and its own feedback
line (turned, stepped, bumped, picked up, ate), which is what LilBud's rivals got.
"""

import numpy as np
from forest import rays, wanted, bad
from ring import HeadingRing, unit, wrap
from gridcode import GridCode
from field import SlowField, WordMemory, wave, ITEMS
from sweep import ThetaSweep, DEG
from babble import view_cells, TURNS

DEFAULT_GAINS = {"forward": (0.0, 1.0), "left": (-np.pi / 2, 0.0), "right": (np.pi / 2, 0.0), "wait": (0.0, 0.0)}
HEADINGS = (0.0, np.pi / 2, np.pi, -np.pi / 2)


def wave_forgetting(field, targets, passable, fresh):
    """Goal wave where remembered walls only block if they were seen recently."""
    old = field.kind.copy()
    stale = ~fresh & (old != "") & np.isin(old, ["tree", "glass"])
    field.kind[stale] = ""
    try:
        return wave(field, targets, lambda k: not passable(k))
    finally:
        field.kind[:] = old


def bearing_to(x, p):
    d = np.asarray(p, float) - np.asarray(x, float)
    return float(np.arctan2(d[0], -d[1]))


def rotate(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class Creature:
    def __init__(self, gains=None, efference=True, correct=True, sweeps=True, turn_error=1.0,
                 recalibrate=True, label="next"):
        self.label = label
        self.gains = {a: tuple(g) for a, g in (gains or DEFAULT_GAINS).items()}
        for a in ("left", "right"):
            turn, step = self.gains[a]
            self.gains[a] = (turn * turn_error, step)  # a miscalibrated sense of turning
        self.start_gains = dict(self.gains)
        self.efference, self.correct, self.use_sweeps, self.recalibrate = efference, correct, sweeps, recalibrate

    # ------------------------------------------------------------------ life
    def start(self, room):
        self.ring, self.grid = HeadingRing(), GridCode()
        self.field = SlowField()
        self.memory = WordMemory(self.grid)
        self.sweep = ThetaSweep()
        self.x, self.th = np.zeros(2), 0.0
        self.t, self.last_action, self.choice = 0, None, "wait"
        self.dizzy = self.surprise = 0.0
        self.fly = None  # tracked firefly: place, velocity, tick last seen
        self.split = []  # (|change I caused|, |change the world caused|) per firefly sighting pair
        self.log = []
        self.corrections = self.relocations = 0
        self.conflict = 0.0  # last disagreement between commanded and seen turn (radians)
        self.prev_seen = None
        self.mode, self.conf, self.bearing, self.goal_place = "EXPLORE", 0.0, None, None
        self.D = None
        self.sense(room)

    def act(self):
        self.last_action = self.choice
        return self.choice

    # ------------------------------------------------------------------ 1-4: sense
    def sense(self, room):
        fb, seen, a = room.feedback, rays(room), self.last_action
        th0, x0 = self.th, self.x.copy()
        if a and self.efference:
            turn, step = self.gains[a]
            if turn:
                self.ring.rotate(turn)
            if step and not fb.startswith("bumped"):
                self.grid.transport(step * unit(self.ring.angle))
        self.conflict = 0.0
        if a in ("left", "right") and self.correct and self.prev_seen is not None:
            seen_turn = self.seen_turn(self.prev_seen, seen)
            if seen_turn is not None:
                believed = self.gains[a][0] if self.efference else 0.0
                self.conflict = wrap(seen_turn - believed)
                if abs(self.conflict) > 1e-6:
                    self.ring.rotate(self.conflict)  # trust the eyes for this turn
                    if self.recalibrate and self.efference:
                        turn, step = self.gains[a]
                        self.gains[a] = (turn + 0.5 * self.conflict, step)  # and fix the sense of turning
        self.prev_seen = seen
        th = self.ring.angle
        x, _ = self.grid.decode(self.x)
        if fb.startswith("picked up"):
            c = self.field.cell(x)
            if self.field.kind[c] in ITEMS:
                self.memory.unbind(self.field.kind[c], self.field.place(c))
            self.field.kind[c] = "path"

        wrong, n = self.field.mismatch((x, th), seen)
        e = wrong / n if n else 0.0
        self.surprise = e
        self.dizzy = 0.85 * self.dizzy + 0.15 * min(1.0, e + abs(self.conflict) / (np.pi / 2))
        moved = None
        if self.correct and n >= 3 and e > 0:
            moved = self.nearby(x, th, seen, e, n)
            if e > 0.4 and n >= 4:
                far = self.relocate(x, seen)  # big surprise: maybe it was moved; compare
                if far is not None and (moved is None or far[4] > moved[4] + 1):
                    moved = far
                    self.relocations += 1
            if moved is not None:
                x, th = moved[0], moved[1]
                self.ring.set(th)
                self.grid.set(x)
                self.corrections += 1
        self.x, self.th = np.asarray(x, float), th

        for c, old, new in self.field.write((self.x, self.th), seen, self.t):
            p = self.field.place(c)
            if old in ITEMS:
                self.memory.unbind(old, p)
            if new in ITEMS:
                self.memory.bind(new, p)
        self.track_firefly(seen, x0, th0)
        self.choice = self.decide(room)
        self.log.append(dict(t=self.t, x=self.x.tolist(), th=self.th, center=self.sweep.center,
                             alpha=self.sweep.alpha, rate=self.sweep.rate, conf=self.conf, mode=self.mode,
                             surprise=e, conflict=self.conflict, corrected=moved is not None, action=self.choice,
                             fly_age=None if self.fly is None else self.t - self.fly["t"],
                             goal_bearing=None if self.goal_place is None else bearing_to(self.x, self.goal_place)))
        self.t += 1

    def nearby(self, x, th, seen, e, n0):
        """Small pose corrections: within 60 degrees and one cell. None if nothing helps.

        A correction must explain about as many remembered cells as the original pose
        looked at; otherwise looking into the unknown would count as a fit. A coarse pass
        in 10 degree steps is refined in 2.5 degree steps around the best."""
        def search(center, angles, places):
            best = None
            for dth in angles:
                for p, moved in places:
                    w, n = self.field.mismatch((p, center + dth), seen)
                    if n < max(3, 0.75 * n0):
                        continue
                    cost = w / n + 0.02 * abs(wrap(center + dth - th)) + 0.05 * moved
                    if best is None or cost < best[0]:
                        best = (cost, w / n, p, wrap(center + dth), n - 2 * w)
            return best

        places = [(x, False)] + [(np.rint(x) + d, True) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        best = search(th, np.arange(-60, 61, 10) * DEG, places)
        if best is not None:
            fine = search(best[3], np.arange(-10, 10.1, 2.5) * DEG, [(best[2], bool(np.any(best[2] != x)))])
            if fine is not None and fine[0] <= best[0]:
                best = fine
        if best and best[1] <= 0.2 and best[1] + 0.1 < e:
            return best[2], best[3], "near", best[1], best[4]
        return None

    def seen_turn(self, before, after):
        """Reafference: the turn that best maps the last view onto this one, if it is clear.

        This compares two looks only, with no map, the way the eyes report a turn. The
        difference from the commanded turn is the conflict a body feels as dizziness."""
        old = view_cells(before)
        scores = []
        for turn in TURNS:
            new = view_cells(after, heading=turn)
            shared = [c for c in new if c in old]
            agree = sum(new[c] == old[c] for c in shared)
            scores.append(agree - 5 * (len(shared) - agree))
        order = np.argsort(scores)[::-1]
        if scores[order[0]] >= 3 and scores[order[0]] - scores[order[1]] >= 3:
            return float(TURNS[order[0]])
        return None

    def relocate(self, x, seen):
        """It has been moved: find where in its own map the rays fit best."""
        best = None
        for c in self.field.floor_cells():
            p = self.field.place(c)
            for h in HEADINGS:
                w, n = self.field.mismatch((p, h), seen)
                if n < 4:
                    continue
                if w / n > 0.15:
                    continue
                # most cells explained, then home, then nearest to where it thought it was
                key = (-(n - 2 * w), float(np.abs(p).sum() > 0), float(np.linalg.norm(p - x)))
                if best is None or key < best[0]:
                    best = (key, p, h, w / n, n - 2 * w)
        if best:
            return best[1], best[2], "far", best[3], best[4]
        return None

    def track_firefly(self, seen, x0, th0):
        spots = [c for c, name in self.field.project((self.x, self.th), seen) if name == "firefly"]
        if not spots:
            return
        p = self.field.place(spots[0])
        if self.fly is not None:
            dt = self.t - self.fly["t"]
            if dt == 1:
                # efference-copy split: what the firefly's change in my view would be if it
                # had stayed put (my doing), and the rest (its doing)
                was = rotate(self.fly["p"] - x0, -th0)
                if_still = rotate(self.fly["p"] - self.x, -self.th)
                now = rotate(p - self.x, -self.th)
                self.split.append((float(np.linalg.norm(if_still - was)), float(np.linalg.norm(now - if_still))))
            v = (p - self.fly["p"]) / max(dt, 1)
            self.fly = dict(p=p, v=0.6 * self.fly["v"] + 0.4 * v, t=self.t)
        else:
            self.fly = dict(p=p, v=np.zeros(2), t=self.t)

    # ------------------------------------------------------------------ 5: decide
    def decide(self, room):
        goal = wanted(room)
        f = self.field

        def passable(kind):
            if kind in ("", "path", "firefly"):
                return True
            if kind in ("gate", "locked gate"):
                return goal == "gate"
            if kind in ("tree", "glass"):
                return False
            return not bad(room, kind)

        targets, self.conf, self.goal_place = [], 0.0, None
        if goal == "firefly" and self.fly is not None:
            age = self.t - self.fly["t"]
            guess = self.fly["p"] + np.clip(self.fly["v"] * (age + 1), -3, 3)
            self.goal_place = guess
            targets, self.conf = [f.cell(guess)], float(np.exp(-age / 6))
        elif goal == "gate":
            targets = [tuple(c) for c in np.argwhere(np.isin(f.kind, ["gate", "locked gate"]))]
            self.conf = 1.0 if targets else 0.0
        elif goal in ITEMS:
            place, strength = self.memory.where(goal, [f.place(c) for c in f.floor_cells()])
            if place is not None and strength > 0.6 and f.get(f.cell(place)) == goal:
                targets, self.conf, self.goal_place = [f.cell(place)], 1.0, place
        if targets and self.goal_place is None:
            self.goal_place = f.place(targets[0])
        if not targets:
            targets = f.frontier()
            self.mode = "EXPLORE"
        else:
            self.mode = "PURSUIT" if goal == "firefly" else "HOMING"
        if not targets:  # everything seen and goal unknown: go look again where it is stalest
            floor = f.floor_cells()
            if floor:
                oldest = min(f.seen_at[c] for c in floor)
                targets = [c for c in floor if f.seen_at[c] == oldest]

        self.D = D = wave(f, targets, lambda k: not passable(k))
        here, ahead = f.cell(self.x), f.cell(self.x + unit(self.th))
        if not np.isfinite(D[here]):
            # walled in by its own memory: plan again doubting walls it has not seen lately
            fresh = f.seen_at >= self.t - 10
            self.D = D = wave(f, targets, lambda k: False, unknown_cost=1.5) if not fresh.any() else \
                wave_forgetting(f, targets, passable, fresh)
            self.mode = "DOUBT"
        self.bearing = self.route_bearing(D, here)
        if self.mode == "PURSUIT" and self.goal_place is not None:
            self.bearing = bearing_to(self.x, self.goal_place)  # sweeps aim at the prey itself
        if passable(f.get(ahead)) and D[ahead] < D[here]:
            self.sweep.run(self.x, self.th, D, f, passable, self.bearing, self.conf)  # still sweeping while walking
            return "forward"
        if not np.isfinite(D[here]):
            return "left"
        if self.use_sweeps:
            best = self.sweep.run(self.x, self.th, D, f, passable, self.bearing, self.conf)
            if self.sweep.alpha > self.sweep.width(self.conf) + 1e-9:
                self.mode = "SCAN"
            if best is not None and np.isfinite(best[0]):
                delta = wrap(best[1] - self.th)
                side = best[2] if abs(delta) < 1e-3 else np.sign(delta)
                return "left" if side < 0 else "right"
            return "left"
        lv = D[f.cell(self.x + unit(self.th - np.pi / 2))]
        rv = D[f.cell(self.x + unit(self.th + np.pi / 2))]
        return "left" if lv <= rv else "right"

    def route_bearing(self, D, here):
        """Direction to the point three steps down the goal wave: where the sweeps lean."""
        if not np.isfinite(D[here]):
            return None
        c = here
        for _ in range(3):
            nxt = min(((c[0] + dx, c[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))),
                      key=lambda n: D[n] if self.field.inside(n) else np.inf)
            if not self.field.inside(nxt) or D[nxt] >= D[c]:
                break
            c = nxt
        if c == here:
            return None if self.goal_place is None else bearing_to(self.x, self.goal_place)
        return bearing_to(self.x, self.field.place(c))
