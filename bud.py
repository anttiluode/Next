"""Bud's Riddle Quest: watch Bud hunt for the thing a riddle describes, and hear what it thinks.

python bud.py               riddles from Qwen vectors saved by meaning.py (runs/meaning_qwen.npz)
python bud.py --qwen        loads Qwen3-1.7B live: type your own riddles to stump Bud, more things
python bud.py --qwen --voice    Bud's comments are spoken by Qwen itself
python bud.py --shot f.png --frames 400    save one frame and exit (no window needed)

What you see
  The garden is the real world. The darkness is Bud's memory: ground it has never seen is
  black, and what it saw long ago fades back into shadow as its slow field fades.
  Halos on things are the meaning landscape V(x) = q . M p(x): green "that could be it",
  red "no". The fan of lines is its theta sweeps. Its thought bubble and the feed on the
  right are its comments, written from what actually happens inside it: things seen and
  how well they fit, choosing a target, getting turned around, finding itself again.

Keys
  SPACE pause    + / - speed    N next riddle    M show the whole garden / Bud's memory
  T type your own riddle (with --qwen): click the answer, type, Enter    V voice on/off    ESC quit
"""

import argparse
from collections import deque
import math
import os
import random
import threading
import zlib
import numpy as np
import babble
import meaning
from riddle import VOCAB, RIDDLES, make
from semantic import RiddleCreature
from ring import unit

W, H = 1280, 800
WORLD = (20, 112, 700, 670)  # x, y, w, h
SIDE_X = 750
INK = (236, 238, 228)
DIM = (140, 150, 140)
EXTRA = ["umbrella", "candle", "ladder", "pillow", "guitar", "bucket", "teapot", "pencil", "carrot",
         "cheese", "feather", "egg", "boot", "bell", "shell", "leaf", "mirror", "glove"]


def tint(word):
    h = zlib.crc32(word.encode())
    return (150 + h % 90, 140 + (h >> 8) % 90, 120 + (h >> 16) % 100)


# ------------------------------------------------------------------ minds
class SavedMind:
    """Riddles and vectors precomputed by meaning.py. No GPU needed."""
    live = False

    def __init__(self, readout_name="J21"):
        data = meaning.load()
        pool = meaning.readouts(data) if data is not None else {"oracle": meaning.oracle_readout()}
        name = readout_name if readout_name in pool else ("word" if "word" in pool else "oracle")
        self.readout = pool[name]
        self.vocab = list(VOCAB)
        self.note = f"{name} vectors from meaning.py" if data is not None else "oracle stand-in (run meaning.py for Qwen)"

    def query(self, riddle):
        return riddle in self.readout.queries


class LiveMind:
    """Qwen3-1.7B loaded now: any riddle, more things, and an optional voice."""
    live = True

    def __init__(self, qwen=None):
        self.qwen = qwen or meaning.Qwen()
        self.lock = threading.Lock()
        words = {}
        for w in VOCAB + EXTRA:
            ids = self.qwen.ids(" " + w)
            if len(ids) == 1:  # one token, so its unembedding row is the word
                words[w] = self.qwen.unembed(ids[0])
        self.vocab = list(words)
        self.readout = meaning.Readout("word", meaning.centred(words), {})
        self.note = f"Qwen3-1.7B live, {len(self.vocab)} things"
        for t in VOCAB:
            for r in RIDDLES[t]:
                self.query(r)

    def query(self, riddle):
        if riddle not in self.readout.queries:
            with self.lock:
                _, final = self.qwen.states([meaning.prompt(riddle)])
            self.readout.queries[riddle] = final[0]
        return True

    def say(self, fact):
        """One short line in Bud's voice, from Qwen, about a true fact of the moment."""
        torch = self.qwen.t
        text = ("Bud is a tiny, curious forest creature who answers in one short, funny sentence.\n"
                f"What just happened: {fact}\nBud says: \"")
        with self.lock:
            ids = torch.tensor([self.qwen.ids(text)], device=self.qwen.dev)
            out = self.qwen.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=28,
                                           do_sample=True, temperature=0.8, top_p=0.9, pad_token_id=self.qwen.pad)
        line = self.qwen.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        line = line.split('"')[0].split("\n")[0].strip()
        return line[:110] or None


# ------------------------------------------------------------------ comments
class Narrator:
    """Turns real internal events into comments. Every line is about something that happened."""

    def __init__(self, voice=None):
        self.voice = voice
        self.feed = deque(maxlen=9)
        self.bubble, self.bubble_until = "", 0.0
        self.pending = None

    def reset(self, me, riddle):
        self.known, self.last_mode, self.relocs, self.wrong = set(), None, 0, 0
        self.quiet, self.last_target = 0, None
        self.rng = random.Random(riddle)
        if self.feed:
            self.feed.appendleft("· · · new riddle · · ·")
        self.say(self.pick("Let me look around.", "Hmm. Where would that be?", "A riddle! Let's go."),
                 f"Bud was asked: {riddle}")

    def pick(self, *opts):
        return self.rng.choice(opts)

    def say(self, line, fact=None, now=None):
        import time
        now = now if now is not None else time.time()
        self.bubble, self.bubble_until = line, now + 3.0
        self.feed.appendleft(line)
        self.quiet = 0
        if self.voice is not None and fact and self.pending is None:
            self.pending = fact
            threading.Thread(target=self._speak, args=(fact,), daemon=True).start()

    def _speak(self, fact):
        try:
            line = self.voice.say(fact)
        except Exception as err:  # the game goes on without the voice
            line = None
            print("voice:", err)
        if line:
            import time
            self.bubble, self.bubble_until = line, time.time() + 4.0
            self.feed.appendleft("» " + line)
        self.pending = None

    def tick(self, me, room):
        """Look at what changed inside Bud this tick and maybe say something."""
        fb, best = room.feedback, max(me.best_possible, 1e-9)
        if room.win:
            return self.say(self.pick(f"Found the {room.target}!", f"The {room.target}! I knew it.", f"Yes! The {room.target}."),
                            f"Bud found the {room.target}, the answer to the riddle")
        if "that is not it" in fb:
            thing = fb.split("touched the ")[1].split(",")[0]
            return self.say(self.pick(f"Not the {thing}? Huh.", f"The {thing} was wrong. Next!", f"Oops. Not the {thing}."),
                            f"Bud touched the {thing} but it was the wrong answer")
        if room.done:
            return self.say("Out of time. I never found it.", "Bud ran out of time and never found the answer")
        new = [c for c in me.landscape if c not in self.known]
        for c in me.landscape:
            self.known.add(c)
        if new:
            c = max(new, key=me.landscape.get)
            thing, v = me.field.kind[c], me.landscape[c] / best
            if v >= 0.8:
                line = self.pick(f"A {thing}! That's it, I'm sure.", f"Ooh, a {thing}! That fits.", f"The {thing}! Got to be.")
                fit = "fits the riddle very well"
            elif v >= 0.3:
                line = self.pick(f"A {thing}... maybe?", f"Hmm, a {thing}. Could be.", f"A {thing}. Not sure.")
                fit = "might fit the riddle"
            else:
                line = self.pick(f"A {thing}. Nope.", f"Just a {thing}.", f"A {thing}? Not what I want.")
                fit = "does not fit the riddle"
            return self.say(f"{line}  ({v:+.2f})", f"Bud just spotted a {thing}, which {fit}")
        if me.relocations > self.relocs:
            self.relocs = me.relocations
            return self.say(self.pick("Wait... oh! I know where I am.", "Found myself again.", "Ah, this spot. I remember it."),
                            "Bud was lost for a moment, then recognised where it was")
        if me.mode != self.last_mode:
            mode, self.last_mode = me.mode, me.mode
            if mode == "HOMING" and me.target_kind and me.target_kind != self.last_target:
                self.last_target = me.target_kind
                c = me.field.cell(me.goal_place)
                v = me.landscape.get(c, 0.0) / best
                if v < 0.8:
                    return self.say(f"Time's short. The {me.target_kind} will have to do.",
                                    f"Bud is running out of time and settles for the {me.target_kind}")
                return self.say(self.pick(f"Going for the {me.target_kind}!", f"To the {me.target_kind}!"),
                                f"Bud is heading for the {me.target_kind}")
            if mode == "LOST":
                return self.say("I'm turned around. Looking all around.", "Bud got turned around")
            if mode == "SCAN":
                return self.say(self.pick("Hmm, which way...", "Let me look both ways."))
        self.quiet += 1
        if self.quiet >= 7 and me.mode == "EXPLORE":
            return self.say(self.pick("Nothing yet. Keep looking.", "Where could it be?", "Hm hm hm...", "Not here."))


# ------------------------------------------------------------------ the game
class Game:
    def __init__(self, args):
        import pygame as pg
        self.pg, self.args = pg, args
        pg.init()
        self.screen = pg.Surface((W, H)) if args.shot else pg.display.set_mode((W, H))
        pg.display.set_caption("Bud's Riddle Quest")
        F = lambda size, bold=False: pg.font.SysFont("dejavusans,arial", size, bold=bold)
        self.f_title, self.f_big, self.f, self.f_small, self.f_tiny = F(30, True), F(24, True), F(17), F(14), F(12)
        self.mind = LiveMind() if args.qwen else SavedMind(args.readout)
        self.voice = self.mind if (args.voice and self.mind.live) else None
        self.narrator = Narrator(self.voice)
        self.gains = babble.load() or babble.gains(babble.fit(babble.collect()))
        self.rng = random.Random(args.seed)
        self.level, self.points, self.streak, self.best_streak = 1, 0, 0, 0
        self.found = self.missed = self.stumped = self.bud_beat_you = 0
        self.wins_this_level = 0
        self.speed, self.paused, self.reveal = args.speed, False, False
        self.state, self.typed, self.custom, self.message = "play", "", None, ""
        self.particles = []
        self.clock_t = 0.0
        self.new_round()

    # ---------------- rounds
    def layout(self):
        lv = self.level
        size = 9 if lv < 3 else 11 if lv < 6 else 13
        return dict(size=size, n_things=min(4 + lv - 1, 9), n_trees=size - 3 + lv, n_ponds=0 if lv < 2 else min(lv, 6),
                    vocab=self.mind.vocab)

    def new_round(self, target=None, riddle=None, room=None):
        if room is None:
            target = target or self.rng.choice(VOCAB)
            riddle = riddle or self.rng.choice(RIDDLES[target])
            room = make(target, riddle, self.rng.randrange(10**6), **self.layout())
        self.mind.query(riddle)
        self.room, self.riddle = room, riddle
        self.me = RiddleCreature(self.mind.readout, riddle, gains=self.gains, limit=room.limit)
        self.me.start(room)
        self.narrator.reset(self.me, riddle)
        self.size = room.size
        x, y, w, h = WORLD
        self.cell = min(w, h) // self.size
        self.ox, self.oy = x + (w - self.cell * self.size) // 2, y + (h - self.cell * self.size) // 2
        self.prev = self.cur = (room.pos, room.heading)
        self.since, self.over_at = 0.0, None

    def finish(self):
        r = self.room
        if self.custom:
            if r.win:
                self.bud_beat_you += 1
            else:
                self.stumped += 1
            self.custom = None
        elif r.win:
            self.found += 1
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            self.points += max(0, r.score) * (1 + self.streak // 3)
            self.wins_this_level += 1
            if self.wins_this_level >= 3:
                self.level, self.wins_this_level = self.level + 1, 0
                self.message = f"LEVEL {self.level}! The garden grows."
        else:
            self.missed += 1
            self.streak = 0
        self.burst(r.win)

    def step(self):
        r = self.room
        if r.done:
            return
        self.prev = (r.pos, r.heading)
        r.act(self.me.act())
        if not r.done:
            self.me.sense(r)
        self.cur = (r.pos, r.heading)
        self.narrator.tick(self.me, r)
        if "that is not it" in r.feedback:
            self.puff(r.pos)
        if r.done:
            self.finish()
            self.over_at = self.clock_t

    def update(self, dt):
        self.clock_t += dt
        for p in self.particles:
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            p["vy"] += 300 * dt
            p["life"] -= dt
        self.particles = [p for p in self.particles if p["life"] > 0]
        if self.paused or self.state != "play":
            return
        if self.room.done:
            if self.clock_t - self.over_at > 2.8:
                self.message = ""
                self.new_round()
            return
        self.since += dt
        if self.since >= self.speed:
            self.since = 0.0
            self.step()

    # ---------------- effects
    def screen_of(self, cell):
        return self.ox + cell[0] * self.cell + self.cell / 2, self.oy + cell[1] * self.cell + self.cell / 2

    def burst(self, win):
        x, y = self.screen_of(self.room.pos)
        for _ in range(70 if win else 20):
            a = random.uniform(0, 2 * math.pi)
            sp = random.uniform(80, 320)
            col = random.choice([(255, 220, 90), (120, 230, 160), (250, 120, 150), (120, 180, 255)]) if win else (220, 90, 90)
            self.particles.append(dict(x=x, y=y, vx=math.cos(a) * sp, vy=math.sin(a) * sp - 150, life=random.uniform(0.8, 1.6), col=col))

    def puff(self, pos):
        x, y = self.screen_of(pos)
        for _ in range(14):
            a = random.uniform(0, 2 * math.pi)
            self.particles.append(dict(x=x, y=y, vx=math.cos(a) * 90, vy=math.sin(a) * 90 - 60, life=0.7, col=(230, 80, 80)))

    # ---------------- drawing
    def text(self, s, x, y, font=None, color=INK, center=False):
        img = (font or self.f).render(s, True, color)
        if center:
            x -= img.get_width() // 2
        self.screen.blit(img, (x, y))
        return img.get_width()

    def wrap(self, s, font, width):
        words, lines, line = s.split(), [], ""
        for w in words:
            test = (line + " " + w).strip()
            if font.size(test)[0] > width and line:
                lines.append(line)
                line = w
            else:
                line = test
        return lines + ([line] if line else [])

    def draw_world(self):
        pg, r, c = self.pg, self.room, self.cell
        me, f = self.me, self.me.field
        sx, sy = r.start
        for y in range(self.size):
            for x in range(self.size):
                rect = (self.ox + x * c, self.oy + y * c, c, c)
                p = (x, y)
                shade = 6 if (x * 7 + y * 13) % 3 == 0 else 0
                if p in r.walls:
                    pg.draw.rect(self.screen, (28, 58, 34), rect)
                    pg.draw.circle(self.screen, (46 + shade, 112, 58), (rect[0] + c // 2, rect[1] + c // 2), int(c * 0.46))
                    pg.draw.circle(self.screen, (66, 140, 76), (rect[0] + c // 2 - c // 8, rect[1] + c // 2 - c // 8), int(c * 0.22))
                elif p in r.glass:
                    pg.draw.rect(self.screen, (54, 120, 170), rect)
                    ph = self.clock_t * 2 + x + y
                    for k in range(2):
                        yy = rect[1] + c * (0.35 + 0.3 * k) + 2 * math.sin(ph + k)
                        pg.draw.line(self.screen, (120, 180, 220), (rect[0] + c * 0.2, yy), (rect[0] + c * 0.8, yy), 2)
                else:
                    pg.draw.rect(self.screen, (64 + shade, 104 + shade, 52), rect)
        playing = self.state == "play"
        # meaning halos under the things it remembers
        best = max(me.best_possible, 1e-9)
        left = max(0.0, 1.0 - me.t / me.limit)
        for ic, v in (me.landscape.items() if playing else ()):
            p = (ic[0] - f.off + sx, ic[1] - f.off + sy)
            ratio = v / best
            good = ratio >= me.accept * left
            pulse = 0.5 + 0.5 * math.sin(self.clock_t * 4)
            rad = int(c * (0.5 + 0.08 * pulse))
            s = pg.Surface((rad * 2, rad * 2), pg.SRCALPHA)
            col = (120, 255, 150) if good else (255, 110, 110)
            pg.draw.circle(s, col + (int(60 + 80 * min(1, abs(ratio))),), (rad, rad), rad)
            x, y = self.screen_of(p)
            self.screen.blit(s, (x - rad, y - rad))
        for p, w in r.items.items():
            x, y = self.screen_of(p)
            pg.draw.circle(self.screen, (40, 40, 30), (x + 2, y + 3), int(c * 0.34))
            pg.draw.circle(self.screen, tint(w), (x, y), int(c * 0.34))
            font = self.f_tiny if c < 56 else self.f_small
            img = font.render(w, True, (30, 28, 22))
            self.screen.blit(img, (x - img.get_width() // 2, y - img.get_height() // 2))
            if self.reveal and w == r.target:
                pg.draw.circle(self.screen, (255, 235, 110), (x, y), int(c * 0.42), 3)
        # fog: Bud's memory. Never seen = dark; seen long ago fades back
        if not self.reveal and playing:
            fog = pg.Surface((self.size * c, self.size * c), pg.SRCALPHA)
            for y in range(self.size):
                for x in range(self.size):
                    ic = f.cell((x - sx, y - sy))
                    seen = f.inside(ic) and f.kind[ic] != ""
                    a = 215 if not seen else int(150 * (1 - f.conf[ic]))
                    if a > 0:
                        fog.fill((8, 10, 16, a), (x * c, y * c, c, c))
            self.screen.blit(fog, (self.ox, self.oy))
        for p in self.particles:
            pg.draw.circle(self.screen, p["col"], (int(p["x"]), int(p["y"])), 4)
        if not playing:
            return
        # sweeps
        bx, by, bang = self.bud_pose()
        for sw in me.sweep.last:
            ex, ey = self.ox + (sw["end"][0] + sx) * c + c / 2, self.oy + (sw["end"][1] + sy) * c + c / 2
            col = (120, 170, 255) if sw["side"] < 0 else (255, 180, 90)
            pg.draw.line(self.screen, col, (bx, by), (ex, ey), 2)
            pg.draw.circle(self.screen, col, (int(ex), int(ey)), 4)
        self.draw_bud(bx, by, bang)

    def bud_pose(self):
        (p0, h0), (p1, h1) = self.prev, self.cur
        k = 1.0 if self.room.done or self.paused else min(1.0, self.since / max(self.speed, 1e-3))
        k = k * k * (3 - 2 * k)
        x0, y0 = self.screen_of(p0)
        x1, y1 = self.screen_of(p1)
        a0, a1 = h0 * math.pi / 2, h1 * math.pi / 2
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k, a0 + da * k

    def draw_bud(self, x, y, ang):
        pg, c = self.pg, self.cell
        hop = abs(math.sin(self.clock_t * 9)) * c * 0.05 if not self.room.done else abs(math.sin(self.clock_t * 14)) * c * 0.15
        y -= hop
        r = c * 0.36
        pg.draw.ellipse(self.screen, (30, 40, 24), (x - r, y + r * 0.6, 2 * r, r * 0.6))
        pg.draw.circle(self.screen, (250, 210, 110), (int(x), int(y)), int(r))
        pg.draw.circle(self.screen, (255, 236, 170), (int(x - r * 0.3), int(y - r * 0.3)), int(r * 0.35))
        u, side = unit(ang), unit(ang + math.pi / 2)
        for s in (-1, 1):
            ex, ey = x + u[0] * r * 0.45 + side[0] * r * 0.38 * s, y + u[1] * r * 0.45 + side[1] * r * 0.38 * s
            pg.draw.circle(self.screen, (255, 255, 255), (int(ex), int(ey)), max(3, int(r * 0.26)))
            pg.draw.circle(self.screen, (20, 20, 30), (int(ex + u[0] * r * 0.1), int(ey + u[1] * r * 0.1)), max(2, int(r * 0.13)))
        self.draw_bubble(x, y - r - 6)

    def draw_bubble(self, x, y):
        import time
        nar = self.narrator
        if not nar.bubble or (time.time() > nar.bubble_until and not self.args.shot):
            return
        pg = self.pg
        lines = self.wrap(nar.bubble, self.f_small, 250)
        w = max(self.f_small.size(l)[0] for l in lines) + 20
        h = len(lines) * 18 + 14
        bx = min(max(x - w / 2, WORLD[0]), WORLD[0] + WORLD[2] - w)
        by = max(y - h - 12, WORLD[1] + 4)
        pg.draw.polygon(self.screen, (252, 250, 240), [(x - 8, by + h - 2), (x + 8, by + h - 2), (x, min(y, by + h + 10))])
        pg.draw.rect(self.screen, (252, 250, 240), (bx, by, w, h), border_radius=10)
        for i, l in enumerate(lines):
            self.text(l, bx + 10, by + 7 + i * 18, self.f_small, (30, 30, 30))

    def draw_top(self):
        self.text("BUD'S RIDDLE QUEST", 20, 12, self.f_title, (255, 222, 120))
        r = self.room
        if self.state == "pick":
            msg = "Click the thing that is your answer."
        elif self.state == "type":
            msg = f'Your riddle: {self.typed}_'
        else:
            msg = f"“{self.riddle}”"
        for i, l in enumerate(self.wrap(msg, self.f_big, 1200)[:2]):
            self.text(l, 20, 52 + i * 28, self.f_big, INK)
        if self.message:
            self.text(self.message, WORLD[0] + WORLD[2] // 2, WORLD[1] + 8, self.f_big, (255, 230, 120), center=True)
        if r.done and self.state == "play":
            msg = f"FOUND THE {r.target.upper()}!" if r.win else f"MISSED. It was the {r.target}."
            col = (130, 240, 160) if r.win else (250, 130, 130)
            self.text(msg, WORLD[0] + WORLD[2] // 2, WORLD[1] + WORLD[3] - 46, self.f_title, col, center=True)

    def draw_side(self):
        pg, x = self.pg, SIDE_X
        me, r = self.me, self.room
        y = 112
        self.text(f"Level {self.level}", x, y, self.f_big, (255, 222, 120))
        self.text(f"{self.points} pts", x + 150, y + 2, self.f_big)
        flames = "★" * min(self.streak, 10)
        self.text(f"streak {self.streak}  {flames}", x + 300, y + 6, self.f_small, (255, 200, 120))
        y += 34
        self.text(f"found {self.found}   missed {self.missed}   best streak {self.best_streak}", x, y, self.f_small, DIM)
        y += 18
        if self.mind.live:
            self.text(f"you stumped Bud {self.stumped}   Bud solved yours {self.bud_beat_you}", x, y, self.f_small, DIM)
        y += 22
        moves_left = r.limit - r.steps
        pg.draw.rect(self.screen, (50, 56, 54), (x, y, 500, 10), border_radius=5)
        pg.draw.rect(self.screen, (120, 200, 255), (x, y, int(500 * moves_left / r.limit), 10), border_radius=5)
        self.text(f"moves left {moves_left}", x, y + 14, self.f_tiny, DIM)
        y += 42
        # what Bud thinks each remembered thing is worth
        self.text("What Bud thinks", x, y, self.f, INK)
        y += 24
        best = max(me.best_possible, 1e-9)
        rows = sorted(((me.field.kind[c], v / best) for c, v in me.landscape.items()), key=lambda t: -t[1])[:6]
        if not rows:
            self.text("nothing seen yet", x, y, self.f_small, DIM)
            y += 20
        for thing, v in rows:
            self.text(thing, x, y, self.f_small)
            mid = x + 210
            pg.draw.line(self.screen, (80, 90, 86), (mid, y + 2), (mid, y + 16))
            w = int(140 * max(-1, min(1, v)))
            col = (120, 240, 150) if v >= me.accept * max(0.0, 1 - me.t / me.limit) else (240, 120, 120)
            pg.draw.rect(self.screen, col, (mid if w >= 0 else mid + w, y + 4, abs(w), 10))
            self.text(f"{v:+.2f}", x + 360, y, self.f_small, DIM)
            y += 21
        y = max(y, 400) + 8
        self.text("Bud's thoughts", x, y, self.f, INK)
        y += 26
        for i, line in enumerate(self.narrator.feed):
            col = tuple(int(v * (1 - i * 0.09)) for v in INK)
            for l in self.wrap(line, self.f_small, 500)[:2]:
                self.text(l, x, y, self.f_small, col)
                y += 18
            y += 3
            if y > H - 70:
                break
        mode = me.mode
        self.text(f"{mode.lower()}  ·  {self.mind.note}", x, H - 52, self.f_tiny, DIM)
        keys = "SPACE pause  +/- speed  N next  M reveal  " + ("T your riddle  V voice  " if self.mind.live else "") + "ESC quit"
        self.text(keys, x, H - 32, self.f_tiny, DIM)

    def draw(self):
        self.screen.fill((14, 18, 20))
        self.draw_world()
        self.draw_top()
        self.draw_side()

    # ---------------- your own riddle
    def start_custom(self):
        if not self.mind.live:
            self.message = "Type-your-own needs Qwen: run  python bud.py --qwen"
            return
        lay = self.layout()
        t = self.rng.choice(self.mind.vocab)
        self.pick_room = make(t, "", self.rng.randrange(10**6), **lay)
        self.room, self.state, self.typed, self.message = self.pick_room, "pick", "", ""
        self.reveal = True

    def click(self, pos):
        if self.state != "pick":
            return
        x, y = (pos[0] - self.ox) // self.cell, (pos[1] - self.oy) // self.cell
        thing = self.pick_room.items.get((int(x), int(y)))
        if thing:
            self.pick_room.target = thing
            if not self.pick_room.solvable():
                self.message = f"Bud can't reach the {thing} from the start. Pick another."
                return
            self.state, self.message = "type", f"Answer: {thing}. Now type a riddle that never says it."

    def submit(self):
        riddle = self.typed.strip()
        if not riddle:
            return
        room = self.pick_room
        room.goal = riddle
        self.custom = room.target
        self.state, self.reveal, self.message = "play", False, ""
        self.new_round(room=room, riddle=riddle)

    # ---------------- loop
    def handle(self, ev):
        pg = self.pg
        if ev.type == pg.QUIT:
            return False
        if ev.type == pg.MOUSEBUTTONDOWN:
            self.click(ev.pos)
        if ev.type != pg.KEYDOWN:
            return True
        if self.state == "type":
            if ev.key == pg.K_RETURN:
                self.submit()
            elif ev.key == pg.K_ESCAPE:
                self.state, self.reveal = "play", False
                self.new_round()
            elif ev.key == pg.K_BACKSPACE:
                self.typed = self.typed[:-1]
            elif ev.unicode and ev.unicode.isprintable() and len(self.typed) < 120:
                self.typed += ev.unicode
            return True
        if ev.key == pg.K_ESCAPE:
            if self.state == "pick":
                self.state, self.reveal = "play", False
                self.new_round()
                return True
            return False
        if ev.key == pg.K_SPACE:
            self.paused = not self.paused
        elif ev.key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
            self.speed = max(0.06, self.speed * 0.7)
        elif ev.key in (pg.K_MINUS, pg.K_KP_MINUS):
            self.speed = min(1.5, self.speed / 0.7)
        elif ev.key == pg.K_n:
            self.message = ""
            self.new_round()
        elif ev.key == pg.K_m:
            self.reveal = not self.reveal
        elif ev.key == pg.K_t:
            self.start_custom()
        elif ev.key == pg.K_v and self.mind.live:
            self.narrator.voice = None if self.narrator.voice else self.mind
            self.message = "voice on" if self.narrator.voice else "voice off"
        return True

    def run(self):
        pg = self.pg
        if self.args.shot:
            for _ in range(self.args.frames):
                self.update(1 / 30)
            self.draw()
            pg.image.save(self.screen, self.args.shot)
            print("saved", self.args.shot)
            return
        clock = pg.time.Clock()
        running = True
        while running:
            dt = clock.tick(60) / 1000
            for ev in pg.event.get():
                running = self.handle(ev) and running
            self.update(dt)
            self.draw()
            pg.display.flip()


def main():
    p = argparse.ArgumentParser(description="Bud's Riddle Quest")
    p.add_argument("--qwen", action="store_true", help="load Qwen3-1.7B live (type your own riddles)")
    p.add_argument("--voice", action="store_true", help="with --qwen: Bud's comments in Qwen's words")
    p.add_argument("--readout", default="J21", help="saved vectors to use without --qwen: J21, word, J14, J7")
    p.add_argument("--speed", type=float, default=0.42, help="seconds per step")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--shot", default=None)
    p.add_argument("--frames", type=int, default=300)
    args = p.parse_args()
    if args.shot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        args.seed = 7 if args.seed is None else args.seed
    Game(args).run()


if __name__ == "__main__":
    main()
