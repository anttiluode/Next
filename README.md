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
| **next** | 12 | **12** | 12 | **12** | 11 | **59/60** | 12 |
| next_nosweep | 12 | 12 | 12 | 12 | 11 | 59/60 | 12 |
| next_no_efference (memory never turns or moves) | 0 | 0 | 0 | 0 | 0 | 0/60 | 11 |
| next_vision_only (no efference copy; eyes and map re-find the pose) | 12 | 7 | 12 | 12 | 8 | 51/60 | 10 |
| next_dizzy (believes turns are 60°; eyes correct it) | 12 | 12 | 12 | 12 | 7 | 55/60 | 12 |
| next_dizzy_uncorrected | 12 | 0 | 0 | 0 | 0 | 12/60 | 12 |

Full numbers are in `runs/next-*/next_report.json`.

## Honest ledger

**Holds**
- With memory that moves with the body, Glass Gap and U-Turn go from 0/12 (every trained School
  class) and 8/12 (the hand rules) to 12/12 each, from the same three rays.
- The same memory without the efference copy scores 0/60. A map is useless if it doesn't turn
  when you turn. That's Experiment 6's slow field, which blended but never moved.
- The motor table is learned from vision alone, the same on every seed.
- A wrong sense of turning (60° believed, 90° real) drops it to 12/60. Letting the eyes check
  each turn brings it back to 55/60, and the gains climb back toward 90° during each room
  (70–88° by the end).

**Null or weaker**
- **Sweeps change nothing measurable here.** next and next_nosweep make identical choices in
  every room. On a 4-direction grid, looking at the two side cells picks the same turn the
  sweeps pick. Sweeps would matter in a continuous world with many headings; this grid isn't one.
- **Pursuit sweeps don't lead the body.** In the first three ticks after losing the firefly,
  the sweep centre is 38.6° off its true bearing and the body is 38.4° off. The body already
  turns toward the remembered firefly on the next tick, so there's nothing to lead into. The
  narrowing and speed-up run and are visible in the viewer, but they aren't earning anything yet.
- **Reversal Meadow is slower than the memoryless rules.** It wins 11/12 but scores 60.8 against
  eyes_reflex's 109.6, because after each respawn it spends ticks re-finding home.
- **Vision is very strong in this world.** Without any efference copy, eyes plus map still win
  51/60, because 90° turns and distinctive views make a pose easy to recognise. The efference
  copy matters most where vision is ambiguous, and this world has little of that.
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

## Where this leads

1. **Qwen as the *what*.** Swap the stand-in word vectors for Qwen J-vectors and give goals
   only in language that needs meaning ("go to what opens the gate"). The field does the
   walking. Qwen's part is tested on its own, so a win isn't credited to the map.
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
