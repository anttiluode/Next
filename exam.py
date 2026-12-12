"""Next exam: the creature with memory that moves with its body, on LilBud School's rooms.

python exam.py              all classes, writes runs/next-<time>/next_report.json
python exam.py --episodes 4 more matches per seed (default 2, the School setting)

Rooms 0-4 use School's exam seeds (500-505) and episode count, so each room has the same
12 layouts School graded. Room 5, Firefly Chase, is new.

Classes
  map_reflex              shortest route with the whole map (upper bound, from School)
  eyes_reflex             rules on the three rays, no memory (School's fair rival)
  random                  floor
  next                    learned efference copy + slow field + goal wave + sweeps
  next_nosweep            same, turns chosen by looking at the two side cells instead of sweeping
  next_no_efference       memory that never turns or moves with the body (Experiment 6's slow field)
  next_vision_only        no efference copy, but vision may re-find its pose in the map each tick
  next_dizzy              believes each turn is 60 degrees (it is 90); vision corrects and recalibrates
  next_dizzy_uncorrected  same false belief, no correction: the frame drifts
"""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import random
import time
import numpy as np
from forest import ROOMS, Room, ACTIONS, LILBUD_ROOMS, eyes_reflex, reflex_target
from creature import Creature
from ring import wrap
import babble

EVAL_SEEDS = range(500, 506)

# LilBud School's own report (Dec 12 2026, Qwen3-1.7B on an RTX 3060), wins out of 12 per room
SCHOOL = {
    "map_reflex": [12, 12, 12, 12, 12],
    "eyes_reflex": [12, 8, 12, 8, 12],
    "text_probe": [12, 0, 12, 0, 4],
    "qwen_probe_L10": [12, 0, 12, 0, 12],
    "qwen_say": [0, 0, 0, 0, 0],
    "qwen_imagine": [0, 0, 0, 0, 0],
}

VARIANTS = {
    "next": dict(),
    "next_nosweep": dict(sweeps=False),
    "next_no_efference": dict(efference=False, correct=False),
    "next_vision_only": dict(efference=False),
    "next_dizzy": dict(turn_error=2 / 3),
    "next_dizzy_uncorrected": dict(turn_error=2 / 3, correct=False),
}


def policy(name, gains):
    if name == "map_reflex":
        return lambda room, rng, me: room.reflex(reflex_target(room))
    if name == "eyes_reflex":
        return lambda room, rng, me: eyes_reflex(room, rng)
    if name == "random":
        return lambda room, rng, me: rng.choice(ACTIONS)
    return lambda room, rng, me: me.act()


def firefly_lead(me, room_trace):
    """In the first 1-3 ticks after losing sight of the firefly: how far off its true bearing
    are the sweep center, the body heading, and the remembered place? (degrees, lists)"""
    out = dict(sweep=[], body=[], memory=[])
    for log, (fly, pos, heading, visible) in zip(me.log, room_trace):
        age = log["fly_age"]
        if visible or fly is None or age is None or not 1 <= age <= 3 or log["goal_bearing"] is None:
            continue
        d = np.array(fly, float) - np.array(pos, float)
        true = math.atan2(d[0], -d[1])
        out["sweep"].append(abs(wrap(log["center"] - true)))
        out["body"].append(abs(wrap(heading * math.pi / 2 - true)))
        out["memory"].append(abs(wrap(log["goal_bearing"] - true)))
    return out


def exam(name, episodes, gains):
    t0 = time.time()
    rooms = [Room(k, s, m) for k in range(len(ROOMS)) for s in EVAL_SEEDS for m in range(episodes)]
    minds = [None] * len(rooms)
    traces = [[] for _ in rooms]
    if name in VARIANTS:
        for i, r in enumerate(rooms):
            minds[i] = Creature(gains=gains, label=name, **VARIANTS[name])
            minds[i].start(r)
    act = policy(name, gains)

    def note_fly(i):
        r = rooms[i]
        fly = next((p for p, t in r.items.items() if t == "firefly"), None)
        visible = any("firefly" in r.ray(turn) for turn in (0, -1, 1))
        traces[i].append((fly, r.pos, r.heading, visible))

    for i, r in enumerate(rooms):
        if r.index == 5:
            note_fly(i)
    bumps = [0] * len(rooms)
    # LilBud's rooms run as one batch exactly like School's loop (same order, one shared rng),
    # so eyes_reflex and random reproduce School's numbers; the firefly room runs on its own.
    for group, rng in ((lambda r: r.index < LILBUD_ROOMS, random.Random(name)),
                       (lambda r: r.index >= LILBUD_ROOMS, random.Random(name + "/firefly"))):
        while True:
            live = [i for i, r in enumerate(rooms) if group(r) and not r.done]
            if not live:
                break
            for i in live:
                a = act(rooms[i], rng, minds[i])
                rooms[i].act(a)
                bumps[i] += rooms[i].feedback.startswith("bumped")
                if not rooms[i].done and minds[i] is not None:
                    minds[i].sense(rooms[i])
                    if rooms[i].index == 5:
                        note_fly(i)

    per_room = {}
    for k, spec in enumerate(ROOMS):
        idx = [i for i, r in enumerate(rooms) if r.index == k]
        rs = [rooms[i] for i in idx]
        row = dict(
            episodes=len(rs),
            wins=sum(r.win for r in rs),
            mean_score=round(sum(r.score for r in rs) / len(rs), 1),
            mean_moves=round(sum(r.steps for r in rs) / len(rs), 1),
            bumps_per_episode=round(sum(bumps[i] for i in idx) / len(rs), 2),
        )
        if k == 4:
            row["good_mushrooms"] = sum(r.good for r in rs)
        if minds[idx[0]] is not None:
            ms = [minds[i] for i in idx]
            row["corrections_per_episode"] = round(sum(m.corrections for m in ms) / len(ms), 2)
            row["relocations_per_episode"] = round(sum(m.relocations for m in ms) / len(ms), 2)
            row["mean_surprise"] = round(float(np.mean([l["surprise"] for m in ms for l in m.log])), 3)
            row["learned_turn_deg"] = round(float(np.mean([abs(m.gains["right"][0]) for m in ms]) * 180 / math.pi), 1)
            if k == 5:
                errs = dict(sweep=[], body=[], memory=[])
                for i in idx:
                    for key, v in firefly_lead(minds[i], traces[i]).items():
                        errs[key] += v
                if errs["sweep"]:
                    row["hidden_1to3_ticks"] = len(errs["sweep"])
                    for key, v in errs.items():
                        row[f"{key}_error_deg"] = round(float(np.mean(v)) * 180 / math.pi, 1)
                parts = [p for i in idx for p in minds[i].split]
                if parts:
                    row["firefly_view_change_mine"] = round(float(np.mean([p[0] for p in parts])), 2)
                    row["firefly_view_change_its"] = round(float(np.mean([p[1] for p in parts])), 2)
        per_room[spec["name"]] = row
    lil = [r for r in rooms if r.index < LILBUD_ROOMS]
    result = dict(
        rooms=per_room,
        lilbud_rooms=dict(wins=sum(r.win for r in lil), episodes=len(lil),
                          mean_score=round(sum(r.score for r in lil) / len(lil), 1)),
        seconds=round(time.time() - t0, 1),
    )
    wins = [per_room[s["name"]]["wins"] for s in ROOMS]
    print(f"{name:24s} " + " ".join(f"{w:3d}" for w in wins) + f"   lilbud {result['lilbud_rooms']['wins']:2d}/{len(lil)}   ({result['seconds']}s)")
    return result


def main():
    p = argparse.ArgumentParser(description="Next exam")
    p.add_argument("--episodes", type=int, default=2, help="matches per seed (School used 2)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    samples = babble.collect()
    table = babble.fit(samples)
    gains = babble.gains(table)
    print("Babbling learned:", {a: (r["turn_deg"], r["step"]) for a, r in table.items()})
    print(f"\n{'class':24s} " + " ".join(f"{s['name'][:3]:>3s}" for s in ROOMS) + "   (wins out of", len(EVAL_SEEDS) * args.episodes, "per room)")
    report = dict(
        config=dict(created=datetime.now().isoformat(timespec="seconds"), exam_seeds=list(EVAL_SEEDS),
                    episodes_per_seed=args.episodes, rooms=[s["name"] for s in ROOMS]),
        babbling=table,
        school_reference_wins=SCHOOL,
        classes={},
    )
    for name in ["map_reflex", "eyes_reflex", "random", *VARIANTS]:
        report["classes"][name] = exam(name, args.episodes, gains)
    out = Path(args.out or f"runs/next-{datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "next_report.json").write_text(json.dumps(report, indent=1))
    print("\nwrote", out / "next_report.json")


if __name__ == "__main__":
    main()
