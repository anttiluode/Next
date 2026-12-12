# Next — memory that moves with the body

![Glass Gap: the true forest on the left, what the creature remembers on the right](screenshot.png)

The LilBud creatures showed that a frozen Qwen3-1.7B knows *what* things are, but has no
organ for *where am I and how did I move*. On LilBud School's two detour rooms, Glass Gap
and U-Turn, every trained class scored 0, because both rooms make you walk away from the
goal and still know where it is.

Next builds that organ. There's no language model in it yet. It has:

- **two counters**: a heading ring and a grid code, moved by an **efference copy** of each motor command;
- a **slow field**: its own map, written from what its three rays see, at the pose the counters believe in;
- a check of the **vector from slow to fast**: what the eyes report against what the body predicted;
- **theta sweeps** that read the map and choose the turn, narrowing and speeding up when it
  chases something.

It learns what its own buttons do by babbling. It never sees the map.

```powershell
git clone https://github.com/anttiluode/Next
cd Next
python3.13 -m pip install -r requirements.txt
python3.13 watch.py            # the creature live, all six rooms
python3.13 watch.py --dizzy    # start with a broken sense of turning
python3.13 exam.py             # the full exam, about one minute on CPU
python3.13 babble.py           # just the babbling
```

In the viewer: SPACE pauses, N goes to the next room, **D makes it dizzy live**, C turns the
eyes' turn check off, S turns sweeps off.

## The loop, one tick

Let the slow state be s (where it believes it is and faces, plus its map) and the fast state f
(what the three rays see now).

1. **Efference copy.** The last command a moves the counters by its learned generator.
   - The heading ring rotates: in the Fourier basis, harmonic k is multiplied by e^(−ikδ_a).
   - The grid code is transported: v ← M(dx)v, a block-diagonal rotation by angle g·dx in each
     of 12 hexagonal waves over 4 modules (the vector/matrix pair of Gao, Xie, Zhu & Wu).
   - A bump (touch) says the step didn't happen.
2. **Reafference.** After a turn, the eyes compare the last view with this one and say how far
   it actually turned. The difference between commanded and seen is the conflict. The heading
   follows the eyes, and the turn gain moves halfway toward what they saw. This conflict is
   what the dizziness meter shows; in people, vestibular–visual conflict is what makes you feel
   dizzy.
3. **Prediction error.** At the moved pose, it predicts what the rays should hit from its own
   map. If a nearby pose explains them much better, vision corrects the counters. If the
   surprise is large, it searches its whole map: it may have been moved (Reversal Meadow
   respawns it at the start after each mushroom).
4. **Writing.** The rays overwrite the cells they cross (fast). Everything else fades slowly
   (slow). Seen things are bound to places as w ⊗ p(x) in a word memory, and vanished things
   are unbound. Here w is a fixed random vector per word, a stand-in for a Qwen J-vector.
5. **Goal wave and sweeps.**
   - The goal's place comes from asking the word memory, Mᵀw. If it's unknown, the goal is the
     edge of the map.
   - A wave gives the cost to the goal from every remembered cell. Unseen cells cost a bit more,
     and remembered walls block.
   - If the cell ahead is downhill, it steps. Otherwise sweeps alternate left/right of heading,
     read the wave along each beam, and the best beam picks the turn. If no beam is better than
     standing still, the sweeps open wider, up to all the way round.
   - Pursuit confidence c narrows the sweeps (±55° to ±8°), makes them faster (2 to 6 per tick)
     and centres them on the goal.

## Babbling

In an empty practice meadow it presses random buttons for 400 ticks. For each button it finds
the turn angle and step length that best map the view before onto the view after. A single
contradicted cell outweighs five agreeing ones, because a wrong movement can agree with an
overlapping view by luck but will contradict some of it.

| button  | learned turn | learned step |
|---------|-------------:|-------------:|
| forward | 0°           | 1.0          |
| left    | −90°         | 0            |
| right   | +90°         | 0            |
| wait    | 0°           | 0            |

The table is the same on every seed tried. Nothing about left, right or forward is given;
they're just button labels.

## Results

Same rooms, seeds (500–505) and two matches per seed as LilBud School: 12 layouts per room.
eyes_reflex reproduces School's published numbers exactly. Wins out of 12:

| class | Fruit Fork | Glass Gap | Key Hunt | U-Turn | Reversal | LilBud total | Firefly |
|---|---:|---:|---:|---:|---:|---:|---:|
| map_reflex (sees the whole map) | 12 | 12 | 12 | 12 | 12 | 60/60 | 12 |
| eyes_reflex (rules on rays, no memory) | 12 | 8 | 12 | 8 | 12 | 52/60 | 12 |
| School: qwen_probe_L10 | 12 | 0 | 12 | 0 | 12 | 36/60 | – |
| School: text_probe | 12 | 0 | 12 | 0 | 4 | 28/60 | – |
| School: qwen_say, qwen_imagine | 0 | 0 | 0 | 0 | 0 | 0/60 | – |
| **next** | 12 | **12** | 12 | **12** | 12 | **60/60** | 12 |
| next_nosweep | 12 | 12 | 12 | 12 | 12 | 60/60 | 12 |
| next_no_efference (memory never turns or moves) | 0 | 0 | 0 | 0 | 0 | 0/60 | 11 |
| next_vision_only (no efference copy; eyes and map re-find the pose) | 5 | 12 | 12 | 4 | 12 | 45/60 | 8 |
| next_dizzy (believes turns are 60°; eyes correct it) | 12 | 12 | 12 | 12 | 12 | 60/60 | 12 |
| next_dizzy_uncorrected | 12 | 0 | 0 | 0 | 0 | 12/60 | 11 |

On a wider run (`--episodes 6`, 36 layouts per room) next wins 180/180 on LilBud's rooms.
Full numbers are in `runs/next-*/next_report.json`.

## Honest ledger

**Holds**
- With memory that moves with the body, Glass Gap and U-Turn go from 0/12 (every trained School
  class) and 8/12 (the hand rules) to 12/12 each, from the same three rays.
- The same memory without the efference copy scores 0/60. A map is useless if it doesn't turn
  when you turn. That's Experiment 6's slow field, which blended but never moved.
- The motor table is learned from vision alone, the same on every seed.
- A wrong sense of turning (60° believed, 90° real) drops it to 12/60. Letting the eyes check
  each turn brings it back to 60/60. The eyes overrule the body only when their turn fits the
  two views clearly better than the commanded one; in an open meadow every turn looks alike,
  and then the body's command stands.
- After a respawn or any eight ticks without a step, it searches its whole map for where it
  is, instead of trusting a pose that has gone wrong.

**Null or weaker**
- **Sweeps change nothing measurable here.** next and next_nosweep make identical choices in
  every room. On a 4-direction grid, looking at the two side cells picks the same turn the
  sweeps pick. Sweeps would matter in a continuous world with many headings; this grid isn't one.
- **Pursuit sweeps don't lead the body.** In the first three ticks after losing the firefly,
  the sweep centre and the body are equally far off its true bearing, because the body
  already turns toward the remembered firefly on the next tick. The narrowing and speed-up
  run and are visible in the viewer, but they aren't earning anything yet.
- **Reversal Meadow scores a little lower than the memoryless rules** (98.8 vs 109.6), because
  after each respawn it spends ticks re-finding home.
- **Firefly Chase is easy.** Everyone but random catches it. It works as a pursuit demo, not a test.

**Not new**
- Every part is known: vector-for-place and matrix-for-movement (Gao et al.; TEM), a
  Kalman-style correction of path integration by vision, map building and relocalization
  (classic robotics), left–right sweeps (Vollan et al.), and efference copy itself.
- What's ours is putting them together as one brain-shaped loop, scored against LilBud's
  language-model creatures on the same rooms, with dizziness as a working failure mode.

**Given, not learned**
- The goal rule (key then gate; win-stay lose-shift on mushroom colour) is the same hand rule
  School gave every rival.
- The 90° spacing of the three rays is anatomy.

## Riddle Garden: does Qwen's J-space fuse with the field?

```powershell
python3.13 -m pip install torch transformers==4.57.6
python3.13 meaning.py          # once, GPU: Qwen3-1.7B vectors for 18 things and 36 riddles (a few minutes)
python3.13 riddle_exam.py      # CPU, a few minutes: writes runs/riddle-<time>/riddle_report.json
python3.13 watch.py --riddle   # watch it, with J14 vectors (--readout word / oracle / random, --direct)
```

The garden is an open meadow with four trees and four things drawn from 18 (apple, key, bread,
knife, cup, shoe, rope, fish, bone, coin, flower, book, lamp, hammer, ball, hat, clock, spoon).
The goal is only a riddle ("Find what tells you the time."), and no riddle contains any
thing's name, even inside another word. The body and slow field are unchanged; the creature
still sees the *names* of things in its rays. Wrong things cost 20 points.

**How meaning enters the field.** Each seen thing is bound as w ⊗ p(x): its vector from Qwen
times the grid code of its place. The riddle becomes a query q. The field gives a meaning
landscape over the creature's own map:

  V(x) = q · M p(x) = Σᵢ (q · wᵢ) k(xᵢ, x),  where k(x, x′) = p(x) · p(x′)

That is Qwen's preference for each thing, smeared over space by the grid kernel. The kernel
leaks +0.26 to the next cell, about 0 at two cells, and about −0.2 at three or four. The
creature walks to the remembered thing where V is highest if it reaches 0.8 of what the best
of the 18 could score, and keeps exploring otherwise.

**Readouts.**
- **word:** q is the final normed state where Qwen is about to name the answer, and w is the
  unembedding row, so q · w is the logit.
- **J7 / J14 / J21:** the J-lens at that block. w is the average gradient of the thing's logit
  with respect to the block's state, fit on 12 neutral riddles about *other* things, so the
  lens never sees a test riddle.
- **text:** Qwen's exact probability of the full answer word, with no vectors. This is the
  language-only ceiling.
- **oracle** (the query *is* the answer's vector) and **random** vectors bracket everything.

The headline readouts, fixed before any Qwen run, were word and J14 through the field.

**What the report answers, kept apart:**
1. **language:** does Qwen know the answer? Top-1 of all 18, and of the 4 actually present.
2. **fusion:** with the 4 things bound at their places, does the peak of V land on the thing
   Qwen picks by name? `top1_of_4_through_field` against `top1_of_4_by_name` is exactly what
   superposing meaning in space costs (or gains).
3. **moving:** wins, wrong touches and moves, for every readout through the field and
   directly by name (`_direct`). Field minus direct is the fusion's effect on behaviour.

### Results, Qwen3-1.7B (Dec 12, RTX 3060)

72 gardens (36 riddles × 2 layouts). All 18 things are single Qwen tokens.

**Language and fusion.** Top-1 accuracy, of all 18 things and of the 4 present. Fusion is
the 4 bound in space and read off the landscape's peak, against the same choice made by name:

| readout | of 18 | of 4, by name | of 4, through the field |
|---|---:|---:|---:|
| text (exact answer probability) | 0.94 | 1.00 | – |
| word (final layer) | 0.94 | 1.00 | 1.00 |
| J21 | 0.92 | 1.00 | 1.00 |
| J14 | 0.36 | 0.69 | 0.65 |
| J7 | 0.22 | 0.47 | 0.44 |
| random | 0.06 | 0.17 | 0.18 |

**Moving.** Wins out of 72. The first rule held out for something scoring at least 0.8 of
Qwen's favourite among all 18; the patience rule lowers that bar as moves run out.

| class | first rule | patience rule | wrong touches / ep (patience) | moves (patience) |
|---|---:|---:|---:|---:|
| oracle_field | 72 | 71 | 0.01 | 12.7 |
| word_field / word_direct | 69 / 69 | 71 / 71 | 0.01 | 12.7 |
| J21_field / J21_direct | 69 / 69 | **72 / 72** | 0.00 | 12.7 |
| J14_field / J14_direct | 37 / 40 | 58 / 58 | 0.54 | 23.8 |
| J7_field / J7_direct | 25 / 26 | 47 / 49 | 0.78 | 28.4 |
| random_field / random_direct | 15 / 16 | 23 / 26 | 1.06 | 38.7 |

**What it says**
- **They line up.** Where Qwen's readout knows the answer (word, J21), binding meanings into
  the grid-coded field and reading the landscape's peak picks the same thing as reading by
  name, in every garden, and the creature walks there about as fast as the oracle.
- **The field costs a little only where meaning is still blurry.** At J14 and J7 the grid
  kernel's crosstalk flips a few close calls (0.69 → 0.65 of 4) and 0–3 wins. It never helps.
- **Meaning becomes answer-shaped late.** J7 reads 22% of 18 and J14 36%, then J21 92%. This
  matches the logit-lens rounds (left/right unreadable before block ~20) and the filler-token
  paper (composition crystallises in late layers). **The pre-declared headline layer, J14,
  was the wrong one;** J21 was not chosen in advance, so treat its 72/72 as found, not predicted.
- **The first rule's losses weren't fusion.** All six word/J21 losses were riddles where Qwen's
  favourite of 18 was absent from the garden ("slice … sandwich" → knife over bread; "stir
  sugar into tea" → cup over spoon), and the creature searched until its moves ran out.
  The patience rule, added after seeing this, fixes them but lets the oracle commit to a
  wrong thing once.
- **Not shown yet:** anything the field does that reading by name can't. Here every thing has
  a name in view. That needs things without names: pictures (DeiT → J), or meanings remembered
  only as vectors.

Reports: `runs/riddle-20261212-192719` (first rule, your run) and `runs/riddle-patience`
(patience rule, run on your saved vectors).

## Bud's Riddle Quest

![Bud hunting for the clock at level 6](bud.png)

```powershell
python3.13 bud.py                  # uses the Qwen vectors saved by meaning.py
python3.13 bud.py --qwen           # Qwen live: press T, click the answer, type your own riddle
python3.13 bud.py --qwen --voice   # Bud's comments in Qwen's own words
```

The same creature, as a game. Bud hunts for whatever the riddle describes.

- **The darkness is Bud's memory:** ground it never saw is black, and what it saw long ago
  fades back into shadow as its slow field fades.
- **Halos are the meaning landscape:** green means "that could be it", red means "no". The bars
  on the right show what Bud thinks each thing it has seen is worth.
- **Its thought bubble and feed are written from real events inside it:** each thing it spots,
  with its score; choosing a target; settling when time runs short; getting turned around;
  finding itself again; touching the wrong thing.
- **Three wins in a row level you up:** the garden grows from 9 to 13 cells, with more things
  and ponds it can see across but not walk through. Streaks multiply points.
- **With `--qwen` you can try to stump it.** Click the answer, type a riddle that doesn't name
  it, and see whether Bud finds it. Qwen loads live, so riddles can be anything and the garden
  draws from 36 things.
- **With `--voice`, each comment becomes a fact Qwen turns into Bud's own line.** These arrive
  a moment later, marked ».

Keys: SPACE pause, +/- speed, N next riddle, M reveal the whole garden, T your riddle, V voice, ESC quit.

## Where this leads

1. **Qwen as the *what*:** built, see Riddle Garden. Next is reading its report.
2. **Pictures instead of words.** DeiT views rotated into J-space (Experiment 6's bridge),
   bound to grid places. The Procrustes version of babbling then learns d×d generators instead
   of two numbers per button.
3. **A continuous world.** Smooth turning, many headings, prey that moves smoothly. That's
   where sweeps can actually lead, and the place to test whether they do.

## Papers

- Vollan et al. (2025), Left–right-alternating theta sweeps in entorhinal–hippocampal maps of space, *Nature*
- Moser lab, sweeps narrowing toward food in a fishing-rod pursuit task, *Science* (reported in [The Transmitter](https://www.thetransmitter.org/memory/new-findings-begin-to-resolve-theta-sweep-debate/))
- Gao, Xie, Zhu & Wu (ICLR 2019), Learning grid cells as vector representation of self-position coupled with matrix representation of self-motion
- Whittington et al. (2020), The Tolman-Eichenbaum Machine
- Rambaud, Mascarenhas & Lakretz, MapFormer: self-supervised learning of cognitive maps with input-dependent positional encoding
- Philipona, O'Regan & Nadal (2003), Is there something out there? Inferring space from sensorimotor dependencies
- Laflaquière & Garcia Ortiz (NeurIPS 2019), Unsupervised emergence of egocentric spatial structure from sensorimotor prediction
- Zhang, Du, Zhang & Wang (2026), DWM: Separating world effects from actions in latent world models
- Sommer & Wurtz (2008), Brain circuits for the internal monitoring of movements
