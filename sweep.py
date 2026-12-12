"""Theta sweeps: the creature reads its own map by sweeping a beam out from where it stands.

After Vollan et al. (Nature 2025): in each theta cycle the decoded position sweeps outward
from the animal, alternating left and right of heading (about 24-30 degrees to each side in
rats), and the sweeps follow an internal direction signal that can lead the head.

What changes with a goal (Moser lab, Science, the fishing-rod task): when the rat pursues
food, the sweeps narrow toward it, and when it loses track, the sweeps turn toward the food
before the body does. Here a pursuit confidence c in [0, 1] drives three knobs together:

    width   alpha(c) = alpha_wide + (alpha_narrow - alpha_wide) c     narrower when sure
    rate    sweeps per tick = base + (max - base) c                   faster when sure
    center  heading + 0.85 c wrap(goal bearing - heading)             leads the body

The faster rate is this model's choice. In rats theta frequency rises with running speed;
I found no report of a pursuit-specific rise.

Each sweep samples the goal wave along its beam until it hits something solid. When no
sweep finds a better value than where the creature stands, the next sweeps open wider, up
to all the way round, like a rat stopping to look both ways.

Sweeps choose where to turn. The step itself still checks the single cell ahead.
"""

import numpy as np
from ring import unit, wrap

DEG = np.pi / 180


class ThetaSweep:
    def __init__(self, wide=55 * DEG, narrow=8 * DEG, length=3.0, base_rate=2, max_rate=6, widen=40 * DEG):
        self.wide, self.narrow, self.length = wide, narrow, length
        self.base_rate, self.max_rate, self.widen = base_rate, max_rate, widen
        self.side = 1
        self.last, self.center, self.alpha, self.rate = [], 0.0, wide, base_rate

    def width(self, conf):
        return self.wide + (self.narrow - self.wide) * conf

    def cycles(self, conf):
        return int(round(self.base_rate + (self.max_rate - self.base_rate) * conf))

    def trace(self, x, angle, D, field, passable):
        """Walk one beam: best (lowest) goal-wave value before it hits something solid."""
        best, end = np.inf, x
        u = unit(angle)
        prev = field.cell(x)
        for r in np.arange(0.25, self.length + 1e-9, 0.25):
            p = x + r * u
            c = field.cell(p)
            if c == prev:
                continue
            if not field.inside(c) or not passable(field.get(c)):
                break
            if c[0] != prev[0] and c[1] != prev[1]:  # diagonal: no squeezing between two corners
                if not (passable(field.get((c[0], prev[1]))) or passable(field.get((prev[0], c[1])))):
                    break
            best = min(best, D[c] + 0.1 * r)
            end, prev = p, c
        return best, end

    def run(self, x, heading, D, field, passable, bearing=None, conf=0.0):
        """One tick of sweeps. Returns the best sweep as (value, angle, side), or None."""
        self.center = heading if bearing is None else heading + 0.85 * conf * wrap(bearing - heading)
        self.alpha = self.width(conf)
        self.rate = n = self.cycles(conf)
        here = D[field.cell(x)]
        sweeps, best, i = [], None, 0
        while i < n and i < 14:
            self.side = -self.side
            angle = self.center + self.side * self.alpha
            value, end = self.trace(x, angle, D, field, passable)
            sweeps.append(dict(angle=angle, end=end, value=value, side=self.side, alpha=self.alpha))
            if best is None or value < best[0]:
                best = (value, angle, self.side)
            i += 1
            if i == n and best[0] >= here and self.alpha < np.pi:
                self.alpha = min(np.pi, self.alpha + self.widen)  # look wider
                n += 2
        self.last = sweeps
        return best
