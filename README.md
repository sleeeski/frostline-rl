# FROSTLINE: does a racing agent learn when its memory is lying?

A personal reinforcement learning project. I built a small kart racer with patches of ice, gave the
agent a memory of where it found ice on the last lap, and trained it with PPO, which I wrote by hand in
PyTorch to learn how it works.

| Ice visible | What the agent sees |
|---|---|
| ![Ice visible](docs/ice_visible.png) | ![What the agent sees](docs/ice_hidden.png) |

The agent can't see the ice. It has to feel it through its tyres and remember where it was.

**What I found:**

1. **With a reliable memory, PPO learns to use it.** When the ice never moves, agents with memory
   never slide off on ice, while agents without memory slide off at a quarter of icy bends.
2. **But the memory crowds out feel.** When the ice sometimes moves, PPO agents with memory slide
   off at 44-64% of the icy bends their memory wrongly calls dry: about twice as often as agents that
   have no memory at all (24%). A hand-tuned driver that brakes when it feels ice never slides off.
3. **So for PPO, the memory only clearly pays off when it is always right.** In race time, PPO with
   memory beats PPO without only when the ice never moves.

![PPO trusts a stale memory and slides off; the hand-tuned driver feels the ice and brakes](docs/results/clip.gif)

*One test race, chosen by a fixed rule: the PPO agent is the median one (by race time) of those
trained where the ice moves a quarter of the time, and the race is the first where it slides off at a
bend the memory wrongly calls dry and the hand-tuned driver doesn't. Over all 128 test races, this
agent slides off at 85% of such bends.*

## The question

If the ice was at the crane bend last lap, should the agent slow down there this lap? That depends on
how often the ice moves. If it never moves, the memory is a free map. If it moves every lap, the memory
is useless. In between, a good driver should use the memory, and still notice when it is wrong.

I wanted to know whether an RL agent learns that, and how close it gets to the best driver I could
build by hand. In RL terms this is a small partially observable problem where the agent is handed an
explicit, hand-built memory; the usual alternatives are a recurrent policy that learns its own memory,
or explicit change detection.

## Setup

- **The game.** A deterministic pixel-art kart racer at 60 Hz, written from scratch. A driver can only
  notice ice through the gap between the grip it asks for and the grip it gets.
- **The task.** 5 laps. Two of the seven bends are icy. At every lap line, with chance *p*, the icy
  pair is redrawn at random (it can land on the same bends again). I ran p = 0, 0.25, 0.5, 0.75 and 1.
- **The memory.** For each bend, how much grip was missing there last lap, built only from the kart's
  own sensors. It is available from lap 2.
- **The agent.** PPO controls the throttle (brake, coast or accelerate, 15 times a second); a fixed
  controller steers. The policy is a small feed-forward network that sees 23 numbers about its own
  kart and the memory, never any pictures, and keeps no state of its own. Each run is 5M decisions,
  about 20 minutes on a CPU.
- **Agents.** For each p, 5 agents (training seeds) learn with the memory, 10 at p = 0.25. One set of
  10 agents learns without it (memory inputs blanked). Without the memory a policy cannot tell the
  settings apart, so this one set is the no-memory comparison at every p.
- **The hand-tuned drivers** (labelled SCRIPTED in the code). They plan their speed from two settings:
  the grip to expect where the memory says "dry" and where it says "icy". Half of them also brake when
  they feel ice, using a hand-written slip detector. For each p I tried 144 of them on training races
  and kept the fastest.
- **A driver that knows where the ice is.** It reads the hidden grip, so it is the speed limit, not
  a competitor.
- **Testing.** Every driver races the same 128 test races per p, with ice placements never used in
  training or tuning. Tested agents always take their most likely action.

## Results

### 1. With a reliable memory, PPO uses it

When the ice never moves (p = 0):

| | Slides off at icy bends (laps 2-5) | Laps 2-5 time |
|---|---|---|
| PPO with memory (5 agents) | 0% | 172.0 s |
| PPO without memory (10 agents) | 24% (0-62% per agent) | 182.0 s |
| Best hand-tuned driver | 0% | |

The memory agents are 9.9 s faster on laps 2-5 (95% interval 5.2 to 14.7 s). On lap 1, before there is
any memory, they are 3.1 s *slower*, so this is not just better general driving. Part of the gap is
still training luck, though: memory agents trained at p = 1, where the memory carries no information,
are also 4.3 s faster than the no-memory agents on laps 2-5. Measured against them, the gain from the
memory is 5.7 s (-1.8 to 13.2 s).

### 2. The memory crowds out feel

![Share of icy bends where each driver slides off](docs/results/slide_offs.png)

*Each small dot is one training seed. The no-memory agents are the same 10 at every p.*

When the ice sometimes moves, the memory is sometimes wrong. On icy bends where the memory correctly
says "icy", PPO with memory rarely slides off at p = 0.25 (8%). Where it wrongly says "dry", it slides
off at 64% of them, 50% at p = 0.5 and 44% at p = 0.75. Agents without any memory slide off at about 24%
of icy bends. The hand-tuned driver, whose slip detector is written by hand, slides off at none.

So the agents with memory are worse at handling unexpected ice than agents that never know where the
ice is. They learned to drive by the map instead of by feel. Some agents do learn to handle ice
without a map (2 of the 10 no-memory agents almost never slide off), so feel is learnable here; it is
just not what PPO learns when a mostly-correct map is available.

### 3. In race time, the memory only pays off when it is always right

![5-lap race time for each driver at each chance of the ice moving](docs/results/race_times.png)

| Chance the ice moves each lap | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| Knows where the ice is | 218.4 | 218.3 | 218.3 | 218.3 | 218.3 |
| Best hand-tuned driver | 220.2 | 222.1 | 224.1 | 224.0 | 224.1 |
| PPO with memory | 222.8 | 231.7 | 232.5 | 236.1 | 224.4 |
| PPO without memory | 229.6 | 229.6 | 229.7 | 229.7 | 229.7 |

*Mean seconds per 5-lap race over 128 test races. In the figure, each small dot is one training seed
and the bands are 95% intervals over seeds.*

At p = 0, PPO with memory is 6.8 s faster than without (1.4 to 12.2 s). From p = 0.25 on it is no
faster, and the averages are slower, though every interval includes zero. Training outcomes vary a lot:
in every group a few seeds end up as slow, crash-prone drivers, and with 5 seeds per group, how many
land there moves the averages by several seconds. At p = 0.75 the memory agents barely use the memory
at all and are still slower, which can only be training luck.

### 4. For a driver that can't react, ignoring a good memory is the bigger mistake

I raced each hand-tuned driver, tuned for one p, at the other extreme
([full table](docs/results/miscalibration.md)). Seconds lost per race against the best driver for
that p:

| Driver | Tuned for p = 0, raced at p = 1 (trusts a useless memory) | Tuned for p = 1, raced at p = 0 (ignores a perfect memory) |
|---|---|---|
| Plans its speed from the memory only | 11.6 | 18.7 |
| Also brakes when it feels ice | 5.5 | 3.7 |

A driver that can only plan loses more by ignoring a perfect memory. Once it can feel the ice, both
mistakes shrink, and trusting a useless memory becomes the slightly costlier one.

## How solid is this

- **It is a small study:** one track, 5 PPO agents with memory per p (10 at p = 0.25), one shared set
  of 10 without, 128 test races. The slide-off pattern in result 2 holds in all 10 memory agents at
  p = 0.25 (each slides off more where the memory says "dry" than where it says "icy"). The race-time
  differences in result 3 are within training noise except at p = 0.
- **PPO and the hand-tuned drivers are not equally equipped.**
  - The hand-tuned driver has a slip detector written by hand. It also reads the exact speed and
    which bend it is in.
  - PPO has to learn any reaction from one snapshot of its own sensors, with no state between
    decisions.
  - So result 2 may be about this architecture rather than about PPO in general.
  - The comparison also takes the best of 144 hand-tuned drivers but averages all PPO seeds. The best
    PPO seeds are as fast as the best hand-tuned driver (219.4 vs 220.2 s at p = 0), so most of the
    gap is training reliability.
- **My first evaluation had a bug.** Every agent was tested on races where the ice moved at most once,
  not at the p it was trained for, which made the memory look more useful than it is. All numbers
  here come from re-running every test at the right p.
- **Some analyses were chosen after seeing earlier data.** These are the slide-off split, the p = 1
  comparison, and splitting result 4 into tuning and timing races. A fresh repeat would be the proper
  test.
- **The per-setting statistics in `docs/results/study/` include a "trust" measure** (minimum speed in
  a bend when the memory says "dry" minus when it says "icy"). It points the "wrong" way for PPO,
  because crashes on icy bends the memory calls dry pull the minimum speed to zero. Result 2 is the
  cleaner version of the same question.
- **The model is simplified.** The handling model is simplified (karts slide wide but never spin), and
  the agent controls only the throttle.

## What I'd do next

- Test whether a recurrent policy (LSTM-PPO), or a slip signal in the observation, lets PPO keep its
  feel while using the memory.
- More training seeds, to pin down the race-time differences at each p.
- A second track, to see whether any of this generalises.

## Try it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

    uv sync --locked
    uv run frostline play --scenario shift                  # drive it yourself
    uv run frostline play --scenario shift --driver ppo     # watch a trained agent
    uv run frostline play --scenario random --seed 7 --hidden-ice

The first launch takes 10-20 s while the art is painted. `--hidden-ice` hides the ice, as the agent
experiences it. The trained agent in `models/` learned where the ice never moves (p = 0). The `shift`
demo is 3 laps, with the ice moving from the crane bend to the lighthouse on lap 3, so you can watch
the agent trust a stale memory. `--character kip` swaps Kajo the seal for Kip the puffin.

| Key | Action | Key | Action |
|---|---|---|---|
| Arrows / WASD | drive | I | show / hide the ice |
| Space | brake | Tab | spectator overlay (grip readout) |
| R | restart | B | autopilot |
| G | ghost on/off | P | pause |

Scenarios: `dry`; `shift`; `random`, two icy bends placed by `--seed`.

## Reproduce the results

Run these in order; each step uses the previous one's output. `FROSTLINE_WORKERS` sets the number of
processes (default 2).

    export FROSTLINE_WORKERS=6
    uv run python scripts/normative_sweep.py      # hand-tuned drivers, about 5 h on 6 cores
    uv run python scripts/miscalibration.py       # result 4, from the sweep
    uv run python scripts/study.py train p0 base p0.5 p0.75 p1 --variants on --seeds 0-4
    uv run python scripts/study.py train base --variants on --seeds 5-9
    uv run python scripts/study.py train base --variants masked --seeds 0-9
    uv run python scripts/study.py evaluate p0 base p0.5 p0.75 p1
    uv run python scripts/study.py analyse p0 base p0.5 p0.75 p1    # per-setting statistics
    uv run python scripts/results.py              # results 1-3: docs/results/
    uv run python scripts/make_clip.py            # the clip
    uv run pytest -q

`base` is the p = 0.25 setting. The 40 training runs take several hours. The environment's
observation, reward and rules are in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).
`scripts/clean_clone_check.sh` runs a quick version of the whole pipeline from a fresh clone.

## How the code is organised

- `src/frostline/`: the simulator (physics, track, scenarios), with no graphics.
- `src/frostline/render/`: the pixel-art renderer. It only reads the simulator's state, so the
  picture cannot drift from the physics.
- `src/frostline/rl/`: the RL layer: throttle environment, grip memory, PPO, the hand-tuned drivers
  and evaluation.
- `scripts/`: training, sweeps and analysis. `tests/`: 189 tests, including checks that the hidden
  grip never reaches the agent or the memory.

Everything is deterministic: the same seed gives exactly the same race on the same machine. All art and
sound are original and generated in code.

## AI assistance

I wrote the PPO implementation ([rl/ppo.py](src/frostline/rl/ppo.py),
[scripts/train_ppo.py](scripts/train_ppo.py)) myself, to learn PyTorch and PPO. The simulator, art,
tests, evaluation tooling and documentation were written by Claude (Anthropic) from my design. I
planned the experiments and interpreted the results together with Claude.
