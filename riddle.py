"""Riddle Garden: the goal is only a riddle. The creature must find the thing it describes.

A 9 x 9 meadow with a few trees and four things lying in the grass, drawn from 18. The
creature sees the names of things in its rays, as in the forest. The goal is a riddle that
names none of the 18 things. Walking onto the right thing wins; walking onto a wrong thing
costs 20 points and the creature is told "that is not it".

Nothing here knows what a riddle means. Meaning comes only from the vectors a mind supplies.
"""

import random
from forest import Room

VOCAB = [
    "apple", "key", "bread", "knife", "cup", "shoe", "rope", "fish", "bone",
    "coin", "flower", "book", "lamp", "hammer", "ball", "hat", "clock", "spoon",
]

# Two riddles per thing. None mentions any word of VOCAB, so echoing a word cannot help.
RIDDLES = {
    "apple": ["Find something sweet and crunchy that grows on a tree.", "Go to the round red fruit."],
    "key": ["Find the thing that opens a lock.", "Go to what you turn in a door to unlock it."],
    "bread": ["Find something a baker makes from flour.", "Go to the food you slice to make a sandwich."],
    "knife": ["Find the tool with a sharp blade for cutting.", "Go to what a cook uses to chop vegetables."],
    "cup": ["Find something you drink tea from.", "Go to the small container with a handle for hot drinks."],
    "shoe": ["Find something you wear on your foot.", "Go to what you tie with laces before a walk."],
    "rope": ["Find something long you can tie knots in.", "Go to what sailors use to tie a boat to the dock."],
    "fish": ["Find the animal that swims with fins and gills.", "Go to what an angler hopes to catch."],
    "bone": ["Find what a dog loves to chew.", "Go to the hard white part of a skeleton."],
    "coin": ["Find a small round piece of metal money.", "Go to what you drop into a piggy bank."],
    "flower": ["Find something with petals that smells nice.", "Go to what a bee visits for nectar."],
    "book": ["Find something with pages you can read.", "Go to what you borrow from a library."],
    "lamp": ["Find what you switch on to light a dark room.", "Go to the thing with a bulb and a shade."],
    "hammer": ["Find the tool for hitting nails.", "Go to what a carpenter swings to drive in a nail."],
    "ball": ["Find a round toy you can throw and kick.", "Go to what players chase across a soccer field."],
    "hat": ["Find something you wear on your head.", "Go to what a magician pulls a rabbit out of."],
    "clock": ["Find what tells you the time.", "Go to the thing with hands that ticks on the wall."],
    "spoon": ["Find what you eat soup with.", "Go to what you stir sugar into tea with."],
}

LIMIT = 45


def riddle_list():
    """All (thing, riddle) pairs in a fixed order."""
    return [(w, r) for w in VOCAB for r in RIDDLES[w]]


def limit_for(size):
    return LIMIT if size == 9 else 5 * size


class RiddleRoom(Room):
    def __init__(self, target, riddle, seed, match=0, n_things=4, n_trees=4, size=9, n_ponds=0, vocab=VOCAB):
        rng = random.Random(f"riddle/{target}/{riddle}/{seed}/{match}")
        self.rng = rng
        self.index, self.name, self.limit = 6, "Riddle Garden", limit_for(size)
        self.goal = riddle
        self.target = target
        self.size = size
        self.walls = {(x, y) for x in range(size) for y in range(size) if x in (0, size - 1) or y in (0, size - 1)}
        self.glass = set()
        self.start = sx, sy = (size // 2, size - 2)
        inner = [(x, y) for x in range(1, size - 1) for y in range(1, size - 1)
                 if (x, y) != self.start and abs(x - sx) + abs(y - sy) > 1]
        rng.shuffle(inner)
        for p in inner[:n_trees]:
            self.walls.add(p)
        for p in inner[n_trees:n_trees + n_ponds]:
            self.glass.add(p)  # ponds: you can see across them but not walk through
        free = [p for p in inner[n_trees + n_ponds:]]
        others = [w for w in vocab if w != target]
        rng.shuffle(others)
        things = [target] + others[: n_things - 1]
        self.items = {p: w for p, w in zip(free, things)}
        self.things = things
        self.reward = "red"
        self.flip_in = 99
        self.pos, self.heading = self.start, 0
        self.steps = self.score = self.picks = self.good = 0
        self.key = self.done = self.win = False
        self.feedback = "just arrived"
        self.outcomes, self.trail, self.events = [], [self.pos], []
        self.wrong = 0

    def arrive(self):
        thing = self.items.get(self.pos)
        if thing is None:
            return
        if thing == self.target:
            self.feedback = f"found the {thing}"
            self.emit("win", "YES!", 100 + 2 * (self.limit - self.steps))
            self.done = self.win = True
        else:
            self.wrong += 1
            self.feedback = f"touched the {thing}, that is not it"
            self.emit("lose", "NOPE", -20)

    def solvable(self):
        """The target can be reached from the start without stepping on anything else."""
        from collections import deque
        seen, q = {self.start}, deque([self.start])
        while q:
            x, y = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p = (x + dx, y + dy)
                if p in seen or p in self.walls or p in self.glass:
                    continue
                if self.items.get(p) == self.target:
                    return True
                if p in self.items:
                    continue
                seen.add(p)
                q.append(p)
        return False


def make(target, riddle, seed, match=0, **kw):
    """A solvable garden for this riddle (tries further layouts if trees wall the target in)."""
    for k in range(50):
        room = RiddleRoom(target, riddle, seed * 100 + k, match, **kw)
        if room.solvable():
            return room
    raise RuntimeError("no solvable layout")
