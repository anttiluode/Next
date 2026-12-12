"""Riddle exam: does Qwen's J-space fuse with the slow field well enough to move the creature?

python meaning.py         once, on the GPU: Qwen's vectors for the 18 things and 36 riddles
python riddle_exam.py     then this (CPU, seconds): writes runs/riddle-<time>/riddle_report.json

Three questions, kept apart:

1. language  Does Qwen know the answer at all? Top-1 among all 18 things and among the 4 that
             are in the garden, for each readout and for Qwen's exact text probability.
2. fusion    With the 4 things bound at their places in the grid-code memory, does the peak of
             the meaning landscape V(x) = q . M p(x) land on the same thing Qwen picks by name?
             Field accuracy versus direct accuracy is the price of superposing meaning in space.
3. moving    The creature in the garden: wins, wrong touches, moves, for each readout through
             the field and directly, plus oracle (knows the answer) and random vectors.

The headline readouts, fixed before any run: "word" and "J14" through the field.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import numpy as np
import babble
import meaning
from riddle import VOCAB, riddle_list, make
from semantic import RiddleCreature
from gridcode import GridCode
from field import WordMemory

LAYOUTS = range(2)  # gardens per riddle


def gardens():
    return [(t, r, s, make(t, r, s)) for t, r in riddle_list() for s in LAYOUTS]


def language(readouts, data):
    out = {}
    pairs = riddle_list()
    for name, ro in readouts.items():
        top18 = np.mean([max(ro.scores(r), key=ro.scores(r).get) == t for t, r in pairs])
        out[name] = dict(top1_of_18=round(float(top18), 3))
    if data is not None:
        text = data["text"]
        out["text"] = dict(top1_of_18=round(float(np.mean([VOCAB[int(np.argmax(text[i]))] == t for i, (t, _) in enumerate(pairs)])), 3))
    return out


def present_accuracy(readouts, data, rooms):
    """Top-1 among the 4 things in each garden: by name, and through the superposed field."""
    grid = GridCode()
    out = {}
    index = {r: i for i, (_, r) in enumerate(riddle_list())}
    for name, ro in list(readouts.items()) + ([("text", None)] if data is not None else []):
        by_name = by_field = 0
        for t, r, s, room in rooms:
            things = {w: p for p, w in room.items.items()}
            if ro is None:
                sc = {w: float(data["text"][index[r], VOCAB.index(w)]) for w in things}
                by_name += max(sc, key=sc.get) == t
                continue
            sc = ro.scores(r)
            by_name += max(things, key=lambda w: sc[w]) == t
            mem = WordMemory(grid, vectors=ro.words)
            for w, p in things.items():
                mem.bind(w, np.array(p, float))
            q = ro.queries[r]
            v = {w: float(q @ mem.content(np.array(p, float))) for w, p in things.items()}
            by_field += max(v, key=v.get) == t
        row = dict(top1_of_4_by_name=round(by_name / len(rooms), 3))
        if ro is not None:
            row["top1_of_4_through_field"] = round(by_field / len(rooms), 3)
        out[name] = row
    return out


def kernel_profile():
    """How much a bound meaning leaks to places d cells away: k(0, d) along a row."""
    g = GridCode()
    p0 = g.encode((0, 0)) / np.sqrt(12)
    return {d: round(float(p0 @ (g.encode((d, 0)) / np.sqrt(12))), 3) for d in range(0, 7)}


def run(readout, through_field, gains, rooms):
    t0 = time.time()
    wins = wrong = moves = score = 0
    for t, r, s, _ in rooms:
        room = make(t, r, s)
        me = RiddleCreature(readout, r, through_field=through_field, gains=gains)
        me.start(room)
        while not room.done:
            room.act(me.act())
            if not room.done:
                me.sense(room)
        wins += room.win
        wrong += room.wrong
        moves += room.steps
        score += room.score
    n = len(rooms)
    res = dict(wins=wins, episodes=n, win_rate=round(wins / n, 3), wrong_touches_per_episode=round(wrong / n, 2),
               mean_moves=round(moves / n, 1), mean_score=round(score / n, 1), seconds=round(time.time() - t0, 1))
    label = f"{readout.name}_{'field' if through_field else 'direct'}"
    print(f"{label:16s} wins {wins:3d}/{n}  wrong/ep {res['wrong_touches_per_episode']:4.2f}  moves {res['mean_moves']:5.1f}")
    return label, res


def main():
    p = argparse.ArgumentParser(description="Riddle exam")
    p.add_argument("--meaning", default=str(meaning.CACHE), help="vectors from meaning.py")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    data = meaning.load(args.meaning)
    if data is None:
        print("No Qwen vectors found; running oracle and random only. Run python meaning.py first for Qwen.")
        readouts = {"oracle": meaning.oracle_readout(), "random": meaning.random_readout()}
    else:
        readouts = meaning.readouts(data)
    gains = babble.load() or babble.gains(babble.fit(babble.collect()))
    rooms = gardens()

    report = dict(config=dict(created=datetime.now().isoformat(timespec="seconds"), riddles=len(riddle_list()),
                              gardens_per_riddle=len(LAYOUTS), things_per_garden=4,
                              headline=["word_field", f"J{meaning.FIELD_LAYER}_field"]),
                  kernel_k0d=kernel_profile())
    if data is not None:
        report["multi_token_things"] = [w for w, s in zip(VOCAB, data["single_token"]) if not s]
    report["language"] = language(readouts, data)
    report["fusion"] = present_accuracy(readouts, data, rooms)
    print("\nlanguage (top-1 of 18) and fusion (top-1 of the 4 present: by name / through field)")
    for name, row in report["language"].items():
        fu = report["fusion"].get(name, {})
        print(f"  {name:8s} of18 {row['top1_of_18']:.2f}   of4 name {fu.get('top1_of_4_by_name', float('nan')):.2f}"
              f"   field {fu.get('top1_of_4_through_field', float('nan')):.2f}")
    print("\nmoving")
    report["moving"] = {}
    for name, ro in readouts.items():
        for through in (True, False):
            if name == "oracle" and not through:
                continue
            label, res = run(ro, through, gains, rooms)
            report["moving"][label] = res
    out = Path(args.out or f"runs/riddle-{datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "riddle_report.json").write_text(json.dumps(report, indent=1))
    print("\nwrote", out / "riddle_report.json")


if __name__ == "__main__":
    main()
