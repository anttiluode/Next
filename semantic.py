"""The riddle creature: the same body and slow field, with a goal that is only a vector.

Every thing it sees is bound into the word memory as w (x) p(x): its meaning vector from a
readout (Qwen's unembedding row, or a J-lens vector) times the grid code of its place. The
riddle is a query vector q. The meaning landscape over its remembered map is

    V(x) = q . M p(x) = sum_i (q . w_i) k(x_i, x),     k(x, x') = p(x) . p(x')

Qwen's preference for each thing, smeared over space by the grid-code kernel. The creature
walks to the remembered place where V is highest, if that is close to the best any of the
18 things could score; otherwise it keeps exploring. Touching a wrong thing ("that is not
it") unbinds it.

through_field=False is the control: it reads each thing's score straight off its name, with
no superposition. Field minus direct is what the fusion costs.
"""

import numpy as np
from creature import Creature
from field import is_item
from riddle import LIMIT


class RiddleCreature(Creature):
    def __init__(self, readout, riddle, through_field=True, accept=0.8, limit=LIMIT, **kw):
        super().__init__(**kw)
        self.limit = limit
        self.word_vectors = readout.words
        self.q = readout.queries[riddle]
        self.by_name = readout.scores(riddle)  # what each of the 18 things scores, by name
        self.best_possible = max(self.by_name.values())
        self.through_field, self.accept = through_field, accept
        self.label = f"{readout.name}_{'field' if through_field else 'direct'}"

    def start(self, room):
        self.rejected = set()
        self.landscape = {}
        self.target_kind = None
        super().start(room)

    def on_feedback(self, fb, x):
        if "that is not it" in fb:
            c = self.field.cell(x)
            kind = self.field.kind[c]
            if is_item(kind) and c not in self.rejected:
                self.rejected.add(c)
                self.memory.unbind(kind, self.field.place(c))

    def value(self, c):
        if self.through_field:
            return float(self.q @ self.memory.content(self.field.place(c)))
        return self.by_name.get(self.field.kind[c], -np.inf)

    def goal(self, room):
        f = self.field
        cands = [c for c in f.item_cells() if c not in self.rejected]
        self.landscape = {c: self.value(c) for c in cands}
        self.conf, self.goal_place, self.target_kind = 0.0, None, None
        target = None
        if cands:
            c = max(cands, key=self.landscape.get)
            # patience: early on, hold out for something near the best of all 18 things; as the
            # move budget runs out, settle for the best thing already found
            left = max(0.0, 1.0 - self.t / self.limit)
            good = self.landscape[c] >= self.accept * left * self.best_possible
            if good or not f.frontier():
                target = c
        if target is not None:
            self.target_kind = f.kind[target]
            self.goal_place, self.conf, self.mode = f.place(target), 1.0, "HOMING"
        else:
            self.mode = "EXPLORE"
        want = target

        def passable(kind, _want=want):
            if kind in ("", "path", "firefly"):
                return True
            if kind in ("tree", "glass", "gate", "locked gate"):
                return False
            return _want is not None and kind == f.kind[_want]  # never step on things it does not want

        return ([want] if want is not None else []), passable
