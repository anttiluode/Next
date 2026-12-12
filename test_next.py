"""Offline tests. python -m pytest -q   (or python test_next.py)"""

import os
import random
import re
from pathlib import Path
import numpy as np
import forest
import babble
from ring import HeadingRing, wrap
from gridcode import GridCode
from field import WordMemory
from creature import Creature

SEEDS = [(s, m) for s in range(500, 506) for m in range(2)]  # LilBud School's exam layouts


def play(room_index, **kw):
    gains = babble.gains(babble.fit(babble.collect()))
    wins, minds = 0, []
    for s, m in SEEDS:
        r = forest.Room(room_index, s, m)
        me = Creature(gains=gains, **kw)
        me.start(r)
        while not r.done:
            r.act(me.act())
            if not r.done:
                me.sense(r)
        wins += r.win
        minds.append(me)
    return wins, minds


def test_ring_rotation_is_exact():
    ring = HeadingRing()
    for d in (0.3, -1.1, np.pi / 2, 2.9):
        ring.set(0.4)
        ring.rotate(d)
        assert abs(wrap(ring.angle - (0.4 + d))) < 1e-9
    assert ring.sharpness > 0.9


def test_grid_movement_is_a_matrix():
    g = GridCode()
    g.set((0.0, 0.0))
    for dx in ((1, 0), (0, -1), (0.5, 2.25), (-3, 1)):
        before = g.v.copy()
        g.transport(dx)
        assert np.allclose(g.v, g.matrix(dx) @ before)
    assert np.allclose(g.v, g.encode((-1.5, 2.25)))


def test_grid_decode_is_unique_nearby():
    g = GridCode()
    for x in ((0, 0), (3, -4), (-7, 5), (2.5, 1.0)):
        g.set(x)
        found, match = g.decode(np.array(x) + (0.75, -0.5))
        assert np.allclose(found, x, atol=0.13) and match > 0.99


def test_word_memory_finds_places():
    g = GridCode()
    mem = WordMemory(g)
    places = [np.array([x, y], float) for x in range(-4, 5) for y in range(-4, 5)]
    put = {"apple": (2, -3), "key": (-4, 1), "red mushroom": (0, 4), "blue mushroom": (3, 3)}
    for w, p in put.items():
        mem.bind(w, p)
    for w, p in put.items():
        got, strength = mem.where(w, places)
        assert tuple(got) == p and strength > 0.6
    mem.unbind("key", put["key"])
    assert mem.where("key", places)[1] < 0.6


def test_babbling_learns_the_motor_table():
    for seed in range(3):
        table = babble.fit(babble.collect(seed=seed))
        got = {a: (row["turn_deg"], row["step"]) for a, row in table.items()}
        assert got == {"forward": (0.0, 1.0), "left": (-90.0, 0.0), "right": (90.0, 0.0), "wait": (0.0, 0.0)}


def test_creature_solves_the_rooms_school_failed():
    for k in (1, 3):  # Glass Gap, U-Turn: every trained School class scored 0 here
        wins, _ = play(k)
        assert wins >= 11, (forest.ROOMS[k]["name"], wins)


def test_memory_that_does_not_move_with_the_body_fails():
    wins, _ = play(1, efference=False, correct=False)
    assert wins <= 2


def test_dizzy_creature_recalibrates():
    wins, minds = play(1, turn_error=2 / 3)
    assert wins >= 10
    learned = np.mean([abs(m.gains["right"][0]) for m in minds]) * 180 / np.pi
    assert learned > 70  # started at 60, truth is 90


def test_creature_never_reads_the_room():
    src = Path(__file__).with_name("creature.py").read_text()
    for peek in ("room.walls", "room.items", "room.glass", "room.pos", "room.heading", "room.start", ".reflex("):
        assert peek not in src, peek
    touched = set(re.findall(r"room\.(\w+)", src))
    assert touched <= {"feedback"}, touched


def test_eyes_reflex_matches_school():
    """Same seeds and rng loop as LilBud School, so its published numbers reproduce."""
    from exam import exam, SCHOOL
    got = exam("eyes_reflex", 2, None)
    wins = [got["rooms"][s["name"]]["wins"] for s in forest.ROOMS[: forest.LILBUD_ROOMS]]
    assert wins == SCHOOL["eyes_reflex"]


def test_viewer_renders_headless(tmp_path):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import argparse
    from watch import Show
    for name, extra in (("forest.png", dict(room=3, riddle=False)), ("riddle.png", dict(room=None, riddle=True))):
        out = tmp_path / name
        Show(argparse.Namespace(seed=500, dizzy=True, fps=3, shot=str(out), steps=8, readout="oracle", direct=False, **extra)).run()
        assert out.exists() and out.stat().st_size > 10_000


# ---------------------------------------------------------------- Riddle Garden


def test_riddles_never_name_a_thing():
    import riddle
    for rs in riddle.RIDDLES.values():
        for r in rs:
            words = re.findall(r"[a-z]+", r.lower())
            for v in riddle.VOCAB:
                assert not any(w.startswith(v) or w.endswith(v) and v != "hat" for w in words), (v, r)


def test_gardens_are_solvable_and_fixed():
    import riddle
    for t, r in riddle.riddle_list():
        a, b = riddle.make(t, r, 0), riddle.make(t, r, 0)
        assert a.solvable() and a.items == b.items and t in a.items.values()


def test_oracle_vectors_walk_to_the_answer():
    import meaning, riddle
    from semantic import RiddleCreature
    gains = babble.gains(babble.fit(babble.collect()))
    ro = meaning.oracle_readout()
    wins = 0
    for t, r in riddle.riddle_list()[:12]:
        room = riddle.make(t, r, 0)
        me = RiddleCreature(ro, r, gains=gains)
        me.start(room)
        while not room.done:
            room.act(me.act())
            if not room.done:
                me.sense(room)
        wins += room.win
    assert wins >= 11


def test_riddle_creature_never_reads_the_room():
    src = Path(__file__).with_name("semantic.py").read_text()
    assert not re.findall(r"room\.(\w+)", src)


def test_qwen_vectors_on_a_tiny_random_qwen():
    """The whole Qwen path (states, J-lens gradients, exact answer probabilities) on a tiny model."""
    try:
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except ImportError:
        return
    import zlib
    import meaning

    class Tok:
        eos_token_id = 0

        def encode(self, text, add_special_tokens=False):
            out = []
            for i, piece in enumerate(text.replace("\n", " \n ").split(" ")):
                if piece:
                    word = (" " if i else "") + piece
                    out.append(1 + zlib.crc32(word.encode()) % 299)
            return out

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=24,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
    q = meaning.Qwen(Qwen3ForCausalLM(cfg), Tok())
    a, _ = q.states([meaning.prompt("Find what tells you the time."), meaning.prompt("Go to the round red fruit.")])
    b, _ = q.states([meaning.prompt("Find what tells you the time.")])
    assert np.abs(a[14][0] - b[14][0]).max() < 1e-4  # left padding changes nothing
    data = meaning.compute(q)
    assert data["J14_w"].shape == (18, 32) and data["J14_q"].shape == (36, 32) and data["text"].shape == (36, 18)
    assert np.abs(data["J14_w"]).sum() > 0
    ros = meaning.readouts(data)
    assert set(ros) >= {"word", "J7", "J14", "J21", "oracle", "random"}


def test_bud_game_plays_and_renders(tmp_path):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import argparse
    import bud
    out = tmp_path / "bud.png"
    g = bud.Game(argparse.Namespace(qwen=False, voice=False, readout="J21", speed=0.1, seed=5, shot=str(out), frames=0))
    rounds = 0
    for _ in range(3000):
        g.update(1 / 30)
        rounds = g.found + g.missed
        if rounds >= 3:
            break
    assert rounds >= 3 and len(g.narrator.feed) > 3
    g.level = 6
    g.new_round()
    for _ in range(60):
        g.update(1 / 30)
    g.draw()
    g.pg.image.save(g.screen, str(out))
    assert out.stat().st_size > 10_000


if __name__ == "__main__":
    import tempfile
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames:
                fn(Path(tempfile.mkdtemp()))
            else:
                fn()
            n += 1
            print("ok", name)
    print(n, "tests passed")
