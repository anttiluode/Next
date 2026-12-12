"""Watch the creature: the true forest on the left, what it remembers on the right.

python watch.py                 all six rooms in a loop
python watch.py --room 1        Glass Gap only
python watch.py --dizzy         start with a wrong sense of turning (60 degrees, really 90)
python watch.py --shot out.png --steps 12 --room 3   save one frame and exit (no window needed)
python watch.py --riddle                 Riddle Garden with Qwen's J14 vectors (run meaning.py first)
python watch.py --riddle --readout word  ... or the final-layer word vectors, oracle, random

Keys: SPACE pause   RIGHT one tick while paused   N next room   D dizzy on/off
      C eyes check turns on/off   S sweeps on/off   F faster/slower   ESC quit

What you see
  left    THE FOREST. The real room. The creature never reads this panel.
  middle  WHAT IT REMEMBERS. Its slow field, drawn so that if it is right the two panels
          match. Brightness fades with time since a cell was last seen. Blue/orange beams
          are this tick's left/right theta sweeps; the thin line is where they are centred.
          The star is where it thinks the goal is. Shading is the goal wave.
  right   the heading ring (white tick = where it truly faces), the four grid modules (the
          dot is the phase; it slides as the creature walks and wraps around), the dizziness
          meter (prediction error plus eye/turn conflict), and the learned turn gains.
"""

import argparse
import os
import sys
import numpy as np
from forest import ROOMS, Room
from creature import Creature
from ring import unit
import babble
import meaning
from riddle import riddle_list, make
from semantic import RiddleCreature

W, H = 1280, 720
PANEL = 500
BG = (14, 20, 18)
INK = (226, 232, 222)
DIM = (120, 132, 122)
THING = (205, 180, 120)
COLORS = {
    "tree": (36, 92, 52), "glass": (120, 190, 220), "path": (58, 52, 40), "apple": (220, 60, 60),
    "purple mushroom": (160, 80, 200), "red mushroom": (230, 70, 70), "blue mushroom": (70, 120, 240),
    "key": (240, 200, 60), "gate": (200, 160, 90), "locked gate": (140, 100, 60), "firefly": (250, 240, 120),
}
MODE_COLORS = {"EXPLORE": (120, 200, 160), "HOMING": (240, 200, 90), "PURSUIT": (250, 120, 90),
               "SCAN": (150, 160, 250), "DOUBT": (240, 110, 200), "LOST": (255, 90, 90)}


class Show:
    def __init__(self, args):
        import pygame as pg
        self.pg = pg
        pg.init()
        self.screen = pg.display.set_mode((W, H)) if not args.shot else pg.Surface((W, H))
        pg.display.set_caption("Next | memory that moves with the body")
        self.font = pg.font.SysFont("dejavusans,arial", 16)
        self.big = pg.font.SysFont("dejavusans,arial", 22, bold=True)
        self.small = pg.font.SysFont("dejavusans,arial", 13)
        self.args = args
        self.gains = babble.load() or babble.gains(babble.fit(babble.collect()))
        self.riddles = riddle_list() if args.riddle else None
        if args.riddle:
            data = meaning.load()
            pool = meaning.readouts(data) if data is not None else {"oracle": meaning.oracle_readout(), "random": meaning.random_readout()}
            name = args.readout if args.readout in pool else ("J14" if "J14" in pool else "oracle")
            if args.readout != name:
                print(f"readout {args.readout} not available (run python meaning.py); using {name}")
            self.readout = pool[name]
        self.rooms = list(range(len(self.riddles))) if args.riddle else [args.room] if args.room is not None else list(range(len(ROOMS)))
        self.k, self.match = 0, 0
        self.dizzy, self.check, self.sweeps = args.dizzy, True, True
        self.trace = []
        self.new_room()

    def new_room(self):
        idx = self.rooms[self.k % len(self.rooms)]
        body = dict(gains=self.gains, turn_error=2 / 3 if self.dizzy else 1.0, correct=self.check, sweeps=self.sweeps)
        if self.riddles:
            target, text = self.riddles[idx]
            self.room = make(target, text, self.args.seed + self.match)
            self.me = RiddleCreature(self.readout, text, through_field=not self.args.direct, **body)
            self.rows = 9
        else:
            self.room = Room(idx, self.args.seed, self.match)
            self.me = Creature(**body)
            self.rows = len(ROOMS[idx]["rows"])
        self.me.start(self.room)
        self.trace, self.pause_left = [], 0
        self.c = min(52, PANEL // self.rows)

    def tick(self):
        r = self.room
        if r.done:
            self.pause_left += 1
            if self.pause_left > 12:
                self.k += 1
                if self.k % len(self.rooms) == 0:
                    self.match += 1
                self.new_room()
            return
        r.act(self.me.act())
        if not r.done:
            self.me.sense(r)
            self.trace.append(self.me.dizzy)

    # ------------------------------------------------------------------ drawing
    def text(self, s, x, y, color=INK, font=None):
        self.screen.blit((font or self.font).render(s, True, color), (x, y))

    def room_origin(self, panel_x):
        size = self.rows * self.c
        return panel_x + (PANEL - size) // 2, 80 + (PANEL - size) // 2

    def draw_forest(self):
        pg, r = self.pg, self.room
        ox, oy = self.room_origin(20)
        rows = self.rows
        for y in range(rows):
            for x in range(rows):
                p = (x, y)
                kind = "tree" if p in r.walls else "glass" if p in r.glass else "path"
                if p == getattr(r, "gate", None):
                    kind = "gate" if r.key else "locked gate"
                pg.draw.rect(self.screen, COLORS[kind], (ox + x * self.c, oy + y * self.c, self.c - 2, self.c - 2))
                if p in r.items:
                    cx, cy = ox + x * self.c + self.c // 2, oy + y * self.c + self.c // 2
                    pg.draw.circle(self.screen, COLORS.get(r.items[p], THING), (cx, cy), self.c // 3)
                    if r.items[p] == getattr(r, "target", None):
                        pg.draw.circle(self.screen, (255, 235, 110), (cx, cy), self.c // 3 + 4, 2)
                    if r.items[p] not in COLORS:
                        self.label(r.items[p], cx, cy)
        for a, b in zip(r.trail, r.trail[1:]):
            pg.draw.line(self.screen, (90, 110, 100), (ox + a[0] * self.c + self.c // 2, oy + a[1] * self.c + self.c // 2),
                         (ox + b[0] * self.c + self.c // 2, oy + b[1] * self.c + self.c // 2), 2)
        self.creature(ox + r.pos[0] * self.c + self.c // 2, oy + r.pos[1] * self.c + self.c // 2, r.heading * np.pi / 2, (250, 250, 240))
        self.title("THE FOREST", "hidden from the creature", 20)

    def draw_memory(self):
        pg, r, me = self.pg, self.room, self.me
        f = me.field
        ox, oy = self.room_origin(540)
        sx, sy = r.start
        clip = pg.Rect(540, 80, PANEL, PANEL)
        self.screen.set_clip(clip)

        def at(p):  # its own frame -> screen, anchored at its birthplace
            return ox + (p[0] + sx) * self.c + self.c // 2, oy + (p[1] + sy) * self.c + self.c // 2

        D = me.D
        finite = D[np.isfinite(D)] if D is not None else np.array([0])
        top = max(float(finite.max()) if finite.size else 1.0, 1.0)
        for c in zip(*np.nonzero(f.kind != "")):
            kind, conf = f.kind[c], f.conf[c]
            p = f.place(c)
            cx, cy = at(p)
            thing = kind not in ("tree", "glass", "path", "gate", "locked gate")
            base = np.array(COLORS["path"] if thing else COLORS.get(kind, (80, 80, 80)), float)
            col = tuple(int(v) for v in base * (0.35 + 0.65 * conf))
            pg.draw.rect(self.screen, col, (cx - self.c // 2, cy - self.c // 2, self.c - 2, self.c - 2))
            if thing:
                pg.draw.circle(self.screen, COLORS.get(kind, THING), (cx, cy), self.c // 3)
                if kind not in COLORS:
                    self.label(kind, cx, cy)
            land = getattr(me, "landscape", {})
            if c in land:  # the meaning landscape V(x) = q . M p(x) at this thing
                v = land[c] / max(abs(getattr(me, "best_possible", 1.0)), 1e-9)
                good = v >= getattr(me, "accept", 0.8)
                self.label(f"{v:+.2f}", cx, cy - self.c // 2 + 7, (120, 255, 160) if good else (255, 150, 150))
            if D is not None and np.isfinite(D[c]) and kind == "path":
                glow = int(45 * (1 - D[c] / top))
                if glow > 0:
                    s = pg.Surface((self.c - 2, self.c - 2), pg.SRCALPHA)
                    s.fill((240, 200, 90, glow))
                    self.screen.blit(s, (cx - self.c // 2, cy - self.c // 2))
        cx, cy = at(me.x)
        for sw in me.sweep.last:
            ex, ey = at(sw["end"])
            col = (90, 150, 255) if sw["side"] < 0 else (255, 160, 70)
            reach = unit(sw["angle"]) * me.sweep.length * self.c
            pg.draw.line(self.screen, tuple(v // 3 for v in col), (cx, cy), (cx + reach[0], cy + reach[1]), 1)
            pg.draw.line(self.screen, col, (cx, cy), (ex, ey), 3)
            pg.draw.circle(self.screen, col, (int(ex), int(ey)), 5)
        u = unit(me.sweep.center)
        pg.draw.line(self.screen, (230, 230, 230), (cx, cy), (cx + u[0] * self.c * 2.6, cy + u[1] * self.c * 2.6), 1)
        if me.goal_place is not None:
            gx, gy = at(me.goal_place)
            self.star(gx, gy)
        self.creature(cx, cy, me.th, (250, 220, 120))
        self.screen.set_clip(None)
        self.title("WHAT IT REMEMBERS", "its own map, from three rays", 540)
        mode = me.mode
        self.text(mode, 540, 600, MODE_COLORS.get(mode, INK), self.big)
        self.text(f"sweeps {len(me.sweep.last)}/tick   width ±{np.degrees(me.sweep.alpha):.0f}°   pursuit {me.conf:.2f}",
                  680, 606, DIM)
        if hasattr(me, "landscape"):
            how = "through the field" if me.through_field else "by name"
            self.text(f"meaning: {self.readout.name} vectors, read {how}.  Numbers = V(x) / best possible; go at {me.accept:.1f}",
                      540, 632, DIM, self.small)

    def label(self, word, x, y, color=(20, 20, 20)):
        img = self.small.render(word, True, color)
        self.screen.blit(img, (x - img.get_width() // 2, y - img.get_height() // 2))

    def title(self, big, small, x):
        self.text(big, x, 46, INK, self.big)
        self.text(small, x + self.big.size(big)[0] + 12, 53, DIM, self.small)

    def star(self, x, y):
        pts = []
        for i in range(10):
            rad = 13 if i % 2 == 0 else 5
            a = i * np.pi / 5 - np.pi / 2
            pts.append((x + rad * np.cos(a), y + rad * np.sin(a)))
        self.pg.draw.polygon(self.screen, (255, 235, 110), pts)

    def creature(self, x, y, angle, color):
        u = unit(angle)
        side = unit(angle + np.pi / 2)
        tip = (x + u[0] * self.c * 0.42, y + u[1] * self.c * 0.42)
        l = (x - u[0] * self.c * 0.28 + side[0] * self.c * 0.26, y - u[1] * self.c * 0.28 + side[1] * self.c * 0.26)
        rr = (x - u[0] * self.c * 0.28 - side[0] * self.c * 0.26, y - u[1] * self.c * 0.28 - side[1] * self.c * 0.26)
        self.pg.draw.polygon(self.screen, color, [tip, l, rr])

    def draw_side(self):
        pg, me, r = self.pg, self.me, self.room
        x0 = 1075
        # heading ring
        cx, cy, rad = x0 + 50, 130, 40
        self.text("heading", x0, 70, DIM, self.small)
        top = me.ring.r.max()
        for a, v in zip(me.ring.pref, me.ring.r):
            u = unit(a)
            b = int(40 + 215 * v / top)
            pg.draw.circle(self.screen, (b, b, int(b * 0.8)), (cx + u[0] * rad, cy + u[1] * rad), 3)
        u = unit(me.th)
        pg.draw.line(self.screen, (250, 220, 120), (cx, cy), (cx + u[0] * (rad - 8), cy + u[1] * (rad - 8)), 3)
        t = unit(r.heading * np.pi / 2)
        pg.draw.line(self.screen, (255, 255, 255), (cx + t[0] * (rad + 6), cy + t[1] * (rad + 6)),
                     (cx + t[0] * (rad + 14), cy + t[1] * (rad + 14)), 3)
        # grid modules
        self.text("grid", x0, 190, DIM, self.small)
        ph = me.grid.phases().reshape(-1, 3)
        a1, a2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])
        for m in range(len(ph)):
            gx, gy, s = x0 + 10 + (m % 2) * 48, 215 + (m // 2) * 48, 30
            corners = [(gx, gy + s), (gx + s, gy + s), (gx + s * 1.5, gy + s - s * 0.87), (gx + s * 0.5, gy + s - s * 0.87)]
            pg.draw.polygon(self.screen, (50, 62, 56), corners, 1)
            fr = ((ph[m, 0] / (2 * np.pi)) % 1, (ph[m, 1] / (2 * np.pi)) % 1)
            p = fr[0] * a1 + fr[1] * a2
            pg.draw.circle(self.screen, (120, 230, 170), (gx + p[0] * s, gy + s - p[1] * s), 4)
        # dizziness
        self.text("dizzy", x0, 320, DIM, self.small)
        h = 120
        pg.draw.rect(self.screen, (40, 46, 44), (x0 + 6, 345, 18, h))
        lvl = min(1.0, me.dizzy * 2)
        pg.draw.rect(self.screen, (240, 110, 110), (x0 + 6, 345 + h * (1 - lvl), 18, h * lvl))
        tr = self.trace[-60:]
        for i, v in enumerate(tr):
            pg.draw.line(self.screen, (240, 110, 110), (x0 + 34 + i * 1.0, 345 + h), (x0 + 34 + i * 1.0, 345 + h - min(1, v * 2) * h))
        # learned turn gains
        self.text("turn gains", x0, 480, DIM, self.small)
        self.text(f"L {np.degrees(me.gains['left'][0]):6.1f}°", x0, 500, INK, self.small)
        self.text(f"R {np.degrees(me.gains['right'][0]):6.1f}°", x0, 518, INK, self.small)
        flags = [("dizzy", self.dizzy), ("eyes check", self.check), ("sweeps", self.sweeps)]
        for i, (name, on) in enumerate(flags):
            self.text(("● " if on else "○ ") + name, x0, 560 + i * 18, (240, 200, 90) if on else DIM, self.small)

    def draw(self):
        r = self.room
        self.screen.fill(BG)
        self.draw_forest()
        self.draw_memory()
        self.draw_side()
        self.text(f"{r.name}   step {r.steps}/{r.limit}   score {r.score}", 20, 8, INK, self.big)
        self.text(r.goal, 20, 604, DIM, self.small)
        if r.done:
            self.text("WIN" if r.win else "OUT OF MOVES", 20, 630, (240, 220, 90) if r.win else (240, 110, 110), self.big)
        self.text("SPACE pause   N next room   D dizzy   C eyes check   S sweeps   F speed", 540, 690, DIM, self.small)

    def run(self):
        pg = self.pg
        if self.args.shot:
            for _ in range(self.args.steps):
                self.tick()
            self.draw()
            pg.image.save(self.screen, self.args.shot)
            print("saved", self.args.shot)
            return
        clock, paused, fps = pg.time.Clock(), False, self.args.fps
        while True:
            step = False
            for ev in pg.event.get():
                if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE):
                    return
                if ev.type == pg.KEYDOWN:
                    if ev.key == pg.K_SPACE:
                        paused = not paused
                    elif ev.key == pg.K_RIGHT:
                        step = True
                    elif ev.key == pg.K_n:
                        self.k += 1
                        self.new_room()
                    elif ev.key == pg.K_d:
                        self.dizzy = not self.dizzy
                        for a in ("left", "right"):  # flip the sense of turning live
                            t, s = self.gains[a]
                            self.me.gains[a] = (t * (2 / 3 if self.dizzy else 1.0), s)
                    elif ev.key == pg.K_c:
                        self.check = not self.check
                        self.me.correct = self.check
                    elif ev.key == pg.K_s:
                        self.sweeps = not self.sweeps
                        self.me.use_sweeps = self.sweeps
                    elif ev.key == pg.K_f:
                        fps = 12 if fps < 12 else 3
            if not paused or step:
                self.tick()
            self.draw()
            pg.display.flip()
            clock.tick(fps)


def main():
    p = argparse.ArgumentParser(description="Watch the Next creature")
    p.add_argument("--room", type=int, default=None, help="0 Fruit Fork, 1 Glass Gap, 2 Key Hunt, 3 U-Turn, 4 Reversal Meadow, 5 Firefly Chase")
    p.add_argument("--seed", type=int, default=500)
    p.add_argument("--dizzy", action="store_true")
    p.add_argument("--fps", type=int, default=3)
    p.add_argument("--riddle", action="store_true", help="Riddle Garden: goals are riddles, meaning from Qwen vectors")
    p.add_argument("--readout", default="J14", help="word, J7, J14, J21, oracle or random (with --riddle)")
    p.add_argument("--direct", action="store_true", help="read each thing's score by name instead of through the field")
    p.add_argument("--shot", default=None, help="save one frame to this PNG and exit")
    p.add_argument("--steps", type=int, default=10, help="ticks before --shot")
    args = p.parse_args()
    if args.shot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    Show(args).run()


if __name__ == "__main__":
    main()
