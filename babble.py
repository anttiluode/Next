"""Babbling: the creature learns what its own motor commands do, from what it sees.

It is put in an empty practice meadow and presses random buttons. For each command it keeps
(rays before, rays after) and asks which movement, a turn angle and a step length, best turns
the first view into the second. That movement is the command's generator: the angle the
heading ring will rotate by, and the step the grid code will be transported by.

Nothing about left, right or forward is given. The names are just button labels.

Run:  python babble.py           prints the learned table and writes calibration.json
"""

import json
import random
from pathlib import Path
import numpy as np
from forest import Room, ACTIONS, rays
from field import shape
from ring import unit

DEG = np.pi / 180
TURNS = np.arange(-180, 180, 15) * DEG
STEPS = np.arange(0.0, 2.01, 0.5)
HERE = Path(__file__).parent / "calibration.json"


def view_cells(seen, pos=np.zeros(2), heading=0.0):
    """Cells the rays covered, in the creature's own frame at that moment."""
    out = {}
    for turn, cells in seen.items():
        u = unit(heading + turn * np.pi / 2)
        for k, name in enumerate(cells, 1):
            out[tuple(np.rint(pos + k * u).astype(int))] = shape(name)
        ended_on_gate = cells and cells[-1] in ("gate", "locked gate")
        if len(cells) < 7 and not ended_on_gate:
            out[tuple(np.rint(pos + (len(cells) + 1) * u).astype(int))] = "tree"
    return out


def practice_meadow(seed):
    """Firefly Chase's room with the firefly taken out: trees to see, nothing to win."""
    room = Room(5, seed, 0)
    room.items.clear()
    room.index, room.limit = -1, 10**9
    return room


def collect(n=400, seed=0):
    rng = random.Random(seed)
    room = practice_meadow(seed)
    samples = []
    for _ in range(n):
        before = rays(room)
        a = rng.choice(ACTIONS)
        room.act(a)
        if room.feedback.startswith("bumped"):
            continue  # touch says nothing moved; nothing to learn about the command here
        samples.append((a, before, rays(room)))
    return samples


def fit(samples):
    """For each command, the (turn, step) that best predicts the after-view from the before-view."""
    table = {}
    for a in ACTIONS:
        mine = [(b, c) for act, b, c in samples if act == a]
        scores = np.zeros((len(TURNS), len(STEPS)))
        for before, after in mine:
            old = view_cells(before)
            for i, turn in enumerate(TURNS):
                for j, step in enumerate(STEPS):
                    new = view_cells(after, pos=step * unit(0.0), heading=turn)
                    shared = [c for c in new if c in old]
                    if shared:
                        # one contradiction outweighs many agreements: a wrong movement
                        # explains overlapping cells by luck but contradicts some of them
                        agree = sum(new[c] == old[c] for c in shared)
                        scores[i, j] += agree - 5 * (len(shared) - agree)
        i, j = np.unravel_index(np.argmax(scores), scores.shape)
        flat = np.sort(scores.ravel())[::-1]
        table[a] = dict(turn_deg=round(float(TURNS[i] / DEG), 1), step=float(STEPS[j]), samples=len(mine),
                        margin=round(float(flat[0] - flat[1]), 1))
    return table


def gains(table):
    return {a: (row["turn_deg"] * DEG, row["step"]) for a, row in table.items()}


def load():
    """Learned gains if babbling has been run, else None."""
    if HERE.exists():
        return gains(json.loads(HERE.read_text())["table"])
    return None


def main():
    samples = collect()
    table = fit(samples)
    print(f"{'command':8s} {'turn':>8s} {'step':>5s} {'samples':>8s} {'margin':>7s}")
    for a, row in table.items():
        print(f"{a:8s} {row['turn_deg']:7.1f}° {row['step']:5.1f} {row['samples']:8d} {row['margin']:7.1f}")
    HERE.write_text(json.dumps(dict(table=table, note="learned by babbling in the practice meadow"), indent=1))
    print("wrote", HERE.name)


if __name__ == "__main__":
    main()
