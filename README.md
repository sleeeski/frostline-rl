# FROSTLINE: does a racing agent learn when its memory is lying?

FROSTLINE is a personal project I built to learn PyTorch and PPO. It is a small kart racer with
patches of ice. I gave the agent a memory of where it found ice on the last lap, trained it with PPO,
then made the memory unreliable and asked what the agent learns.

**Short answer:** it learns how far to trust the memory. But after 5M training steps, the length of
the main study, it hasn't learned to react to ice the memory doesn't warn it about, and the more
reliable the memory was in training, the worse it is at it. Trained for 20M steps, every agent learns
to react on lap 1, when the memory is empty. But when the memory says a bend is dry and it isn't, the
agents that rely on the memory still believe it and slide off.

![The memory says this bend is dry, but the ice has moved here. PPO after 5M steps trusts the memory and slides off; the hand-tuned driver feels the ice and brakes.](docs/results/clip_memory_wrong.gif)

## What I found

1. PPO learns how much to rely on its memory, less and less as the memory gets less reliable.
2. Agents raised on a reliable memory are bad at surprises: where the memory is wrong or empty, they
   slide off far more often than agents that never had one.
3. I thought the memory was crowding out the agent's feel for the road. A pre-registered follow-up
   showed that practice matters: agents that meet surprise ice more often learn to react sooner. It
   could not rule out that the memory slows that learning too.
4. On lap 1 this is a delay, not a blind spot: trained for 20M steps, every group learns to react, and
   over a whole race PPO becomes faster than my best hand-tuned driver. Where the memory is wrong,
   it is still a blind spot: agents that rely on the memory believe it over what they feel.

## The question

If there was ice at the crane bend last lap, should you slow down there this lap? That depends on how
often the ice moves. If it never moves, the memory is a free map. If it moves every lap, the memory is
useless. In between, a good driver should use the memory and still notice when it is wrong.

I wanted to know whether a PPO agent learns that balance, and how close it gets to the best driver I
could build by hand. In RL terms this is a small partially observable problem in which the agent is
handed an explicit memory whose reliability I control.

## Setup

A race is 5 laps of a track with 7 bends, two of which are icy. At every lap line, with chance *p*,
the icy pair is redrawn at random (it can land in the same place again), so p is how often the
memory goes out of date. At p = 0 the memory is always right; at p = 1 it is useless, because the ice
it remembers has usually moved before it can help. I ran p = 0, 0.25, 0.5, 0.75 and 1, and each agent
is trained and tested at the same p.

The agent controls the throttle and a fixed controller steers. It never sees the screen (the ice in
the clips is drawn for us), so the only sign of ice is that the kart grips less than it should. Taking
a bend too fast on ice makes the kart slide off the road, which costs about 3 seconds while it is put
back; that is what I count as a *slide-off*.

| | |
|---|---|
| Actions | brake, coast or accelerate, 15 times a second |
| Observation | 23 numbers: the kart's speed, yaw rate, measured accelerations, heading and position on the road, the curvature ahead, the lap and progress through it, the recovery timer, and the memory for the next two bends |
| Reward | progress along the track minus time taken |
| Policy | a feed-forward network (two hidden layers of 64), with no memory of its own between decisions |
| Training | 5M steps per agent in the main study (about 20 minutes on a CPU); later runs train some agents for 20M |
| PPO settings | 8 parallel races × 1024 steps per update, 4 epochs of 256-step minibatches, learning rate 3e-4, γ = 0.99, λ = 0.95, clip 0.2, entropy 0.01; tested greedily |

The memory is a table with one entry per bend, filled in from the kart's own sensors. Whenever the
agent pushes the tyres hard in a bend, it compares the acceleration it asked for with the acceleration
it got; the entry is how much grip was missing there. A bend taken gently tells it nothing, so its
entry keeps the last value measured there, or stays empty if there is none. The table is frozen at
each lap line and shown to the agent during the next lap, so when the ice moves, the memory is wrong
for at least a lap. It starts empty, so every icy bend on lap 1 is a
surprise.

I compare four kinds of driver, all racing the same 128 test races per p. Their ice comes from 6 pairs
of bends that never appear in training or tuning, so lap 1, which always starts on one of those pairs,
has only 6 distinct situations.

| Driver | What it uses | How it was made |
|---|---|---|
| PPO with memory | telemetry and the memory | trained; 5 agents per p, 10 at p = 0.25 |
| PPO without memory | telemetry only | trained at p = 0.25; 10 agents (without a memory, every p looks the same) |
| Hand-tuned driver | telemetry and the memory, plus a hand-written slip detector that brakes when it feels ice | one bend speed for "memory says dry" and one for "icy", the fastest of 72 candidate pairs per p on training races, with the slip detector's sensitivity tuned separately |
| Scripted driver that sees the ice | the true grip | written by hand, as a speed reference |

## Results

### 1. PPO learns how much to rely on the memory

![How much each driver relies on its memory, against p](docs/results/fig_reliance.png)

To measure how much a driver relies on its memory, I scramble the memory between bends and see how
much slower it gets. For PPO this falls from 36 seconds a race at p = 0 (partly races it never
finishes) to nothing at p = 1, as it should: a memory that is often wrong deserves less weight. When the memory is reliable it really
helps: at p = 0, agents with memory are 9.9 seconds faster than agents without on laps 2-5 (95%
interval 5.2 to 14.7), while on lap 1, before there is any memory, they are 3.1 seconds *slower*.

PPO relies on the memory 2 to 6 times as much as the hand-tuned driver. The gap comes from PPO's weak
reactions rather than from weighting the memory wrongly: the hand-tuned driver has a slip detector to
fall back on, and PPO at 5M steps can barely react. With its slip detector switched off, the
hand-tuned driver (tuned again for each p) relies on the memory about as much as PPO at p = 0 (34
seconds against 36) and much more at higher p (25, 16 and 3 seconds against PPO's 12.5, 5 and 0.6). So
at p = 0 PPO behaves like a driver that can't react at all, and at higher p it sits between the two,
which fits an agent that has partly learned to react. Trained for 20M steps, PPO relies on the memory
somewhat less, but still loses 26 seconds at p = 0.

### 2. Agents raised on a reliable memory slide off on ice it doesn't warn them about

![Slide-off rates against p, where the memory is wrong and on lap 1](docs/results/fig_slide_offs.png)

On bends where the memory wrongly says "dry", agents trained at p = 0.25 slide off at 64% of icy bends,
against 24% for agents that never had a memory, and all 10 of them slide off more on ice the memory
doesn't know about than on ice it does. At p = 0.5 and 0.75 the rates are 50% and 44%, but with only 5
agents each the intervals are too wide to call. (At p = 0 the memory is never wrong.)

Lap 1 shows the pattern more cleanly, because every driver starts with an empty memory on the same ice.
The more reliable the memory was in training, the more often the agent slides off: 69% for agents
trained where the ice never moves, down to 6% for those trained where it moves every lap, against 18%
without a memory. Feel is learnable here: the hand-tuned driver never slides off, and 2 of the 10
no-memory agents never do either. So at 5M steps the agents raised on a reliable memory drove by the
map rather than by feel. The next question was why.

### 3. Why: a pre-registered follow-up

I found result 2 by exploring the data, and patterns found that way often don't hold up. I also had two
explanations for it. Either a usually-right memory stops PPO from learning to react (*crowding out*),
or reacting simply pays off too rarely, because with a reliable memory surprise ice only appears on
lap 1 (*too little practice*; I called it "too little reward" in the
pre-registration). Before training anything new I wrote down both, what each predicts and
the tests, and committed them ([pre-registration](docs/results/preregistration.md)). Then I trained 70
new agents for 5M steps each, plus ten for 20M steps that the plan also included (result 4). All four planned tests found significant differences (exact permutation
tests, Holm-corrected, P ≤ 0.003; [details](docs/results/followup.md)), though not all in the
direction I predicted.

![Lap-1 slide-offs in the pre-registered follow-up](docs/results/fig2_tests.png)

First, the effect replicated. Agents trained with an always-right memory (p = 0) slid off at 71% of
lap-1 icy bends, against 25% with a useless memory (p = 1) and 24% with none. Here are two of them on lap 1 of the same
race:

![The same race, lap 1: the agent trained with an always-right memory slides off, the one trained with a useless memory stays on the road](docs/results/clip_memory_feel.gif)

The gap was smaller than in the first sweep, mostly because the useless-memory agents did worse this
time (25% against 6%); on bends where the memory is wrong they slid off at 29%, as often as agents
without memory.

Second, the failure doesn't need a memory at all. Agents with no memory, trained in races where ice
only ever appeared on lap 1, slid off even more often (97%). Crowding out predicted they would do
better, since there is no memory to crowd anything out; too little practice predicted about the same,
not worse. I had noted in advance that they also never practise on ice after lap 1, which is the
likely reason.

Third, more practice helps. Agents with an always-right memory but 2-lap races, so that half of their
training happens on a lap 1, slid off at only 24%. Randomly hiding or falsifying half of the memory in
training also roughly halved the slide-offs (34% and 33%, secondary comparisons). Both changes also make the
agents lean on the memory less, which crowding out would predict too, so they point to practice
without proving it.

### 4. It is a delay, not a blind spot

I trained 5 more agents for 20M steps at every p with memory, and 5 without memory, and tested them on
lap 1 at every saved checkpoint. The groups with an always-right memory, a useless one and none all
learn to react:

![Lap-1 slide-offs during 20M steps of training](docs/results/fig1_learning.png)

The agents with an always-right memory get there about 5 to 10M steps after the agents without memory,
depending on where you draw the line (7M at 50%). All five final agents slide off at none of the lap-1
test bends; the curve ends near 7% because it is smoothed over neighbouring checkpoints. They still rely
heavily on the memory, and they aren't just driving lap 1 slowly: their lap-1 time (45.8 seconds) lies
between those of the useless-memory and no-memory agents (45.3 and 46.0).

Lap 1 is the easy case, though: the memory is empty, so nothing contradicts what the agent feels. The
harder test is a bend where the ice has just moved and the memory wrongly says dry. Without a memory,
20M-step agents slide off at 8% of those. With a memory, agents trained at p = 0.5 and above do as well
(0 to 8%), mostly because they have nearly stopped using it: scrambling it costs them on average 2
seconds a race or less. At p = 0.25 the five agents split. Three barely use the memory (2 to 3
seconds) and almost never slide off (about 1%). The other two rely on it heavily (17 seconds each) and
slide off at 17% and 75%. Across all 20 agents trained for 20M steps at p above 0, the more an agent
loses when its memory is scrambled, the more often it slides off where the memory is wrong. Part of
that link is built into the measure, since a scrambled memory costs time mostly through those
slide-offs, and the hand-tuned driver shows that a driver can use the memory and still never slide
off. So, as a last check, I raced the agents trained at p = 0 for 20M steps, the heaviest users of the
memory, on the p = 0.25 test races. The same agents that never slide off on lap 1 slid off at 76% of
the bends where the memory wrongly said dry (44% to 100% per agent). They learned to react when the
memory is silent, but not when it contradicts what the tyres feel
([script](scripts/transfer_check.py)).

Longer training also turns PPO from the slowest driver into the fastest:

![Race times against p](docs/results/fig_race_times.png)

After 5M steps, PPO is slower than the best hand-tuned driver at every p (at p = 1 by only 0.3
seconds), and the memory pays off in race time only when the ice never moves (6.8 seconds faster than
no memory, 95% interval 1.4 to 12.2). After 20M steps, 24 of the 25 agents with memory beat the
hand-tuned driver at their p, with group means of 215.7 to 218.2 seconds against its 220.2 to 224.1.
They are also as fast as the scripted driver that sees the ice (218.4) or faster, clearly so at p = 0
and 0.75, which says my scripted drivers are beatable rather than that PPO is near optimal. Nearly all of the gain comes from
training longer, not from the memory: agents with a useless memory are only 0.7 seconds behind those
with an always-right one. The no-memory agents average 220.6, but two of their five are slow and the
interval (213.9 to 227.3) is wide.

## How solid is this

- It is a small study: one track and 5 to 10 agents per group. Lap 1 only ever uses 6 held-out ice
  placements, so each agent's lap-1 rate comes from about a dozen icy bends, and single agents' rates
  can swing by more than 50 percentage points between checkpoints.
- Only the four tests in result 3 were pre-registered as tests. The plan also listed, as descriptive
  comparisons, the hidden and falsified memories, the learning curves and the 20M-step runs at p = 0
  and without memory. Everything else is exploratory, and the 20M-step runs at the other p, five
  agents each, and the last check on the p = 0 agents were added after I had seen the pre-registered
  results. For that check I wrote down beforehand what each outcome would mean. The delay in result 4 rests on
  5 agents per group and the same 6 lap-1 situations.
- The explanation fits every experiment but isn't proven. The one test that could have separated the
  two explanations cleanly came out against both predictions, so crowding out may still play a part
  at 5M steps.
- PPO and the hand-tuned driver are not equally equipped. The hand-tuned driver has a slip detector
  written by hand; PPO has to learn any reaction from a single snapshot of its sensors, with no
  short-term memory of its own.

Next I'd give the policy that short-term memory (a recurrent network) to see whether it learns to react
faster, and repeat everything on a second track.

## Try it

You need [uv](https://docs.astral.sh/uv/) and Python 3.12.

    uv sync --locked
    uv run frostline play --scenario shift                  # drive it yourself
    uv run frostline play --scenario shift --driver ppo     # watch a trained agent
    uv run frostline play --scenario random --seed 7 --hidden-ice

The trained agent is the median p = 0 agent from the main study (5M steps). The `shift` demo is 3 laps, with the ice moving from the crane bend to the lighthouse on lap 3, so you
can watch the agent trust a stale memory. `--hidden-ice` draws icy road like dry road, as the agent
experiences it. `--character kip` swaps Kajo the seal for Kip the puffin.

| Key | Action | Key | Action |
|---|---|---|---|
| Arrows / WASD | drive | I | show / hide the ice |
| Space | brake | Tab | spectator overlay (grip readout) |
| R | restart | B | autopilot |
| G | ghost on/off | P | pause |

Scenarios: `dry`; `shift`; `random`, two icy bends placed by `--seed`.

## Reproducing the results

Each step uses the previous one's output. `FROSTLINE_WORKERS` sets the number of processes; `base` is
the p = 0.25 setting. The main study takes several hours and the follow-up about 10 hours on 6 cores. The
main-study numbers are in [docs/results/results.md](docs/results/results.md).

    export FROSTLINE_WORKERS=6
    uv run python scripts/normative_sweep.py p0 base p0.5 p0.75 p1   # hand-tuned drivers
    uv run python scripts/plan_only_reliance.py                      # the same drivers without slip detector
    uv run python scripts/study.py train p0 base p0.5 p0.75 p1 --variants on --seeds 0-4
    uv run python scripts/study.py train base --variants on --seeds 5-9
    uv run python scripts/study.py train base --variants masked --seeds 0-9
    uv run python scripts/study.py evaluate p0 base p0.5 p0.75 p1
    uv run python scripts/results.py              # main-study tables
    uv run python scripts/followup.py all         # the follow-up and the 20M-step runs
    uv run python scripts/transfer_check.py       # p = 0 agents on races where the ice moves
    uv run python scripts/readme_figures.py       # the figures above
    uv run python scripts/make_clip.py wrong      # the clips
    uv run python scripts/make_clip.py feel
    uv run pytest -q

The agents, the memory and the hand-tuned drivers read only telemetry; the hidden grip is used only to
label results and by the scripted driver that sees the ice. The full simulator specification is in
[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

## How it was built

I came up with the question, chose the experiments and questioned the results
as they came in, discussing them with Claude along the way. I implemented PPO by hand
([rl/ppo.py](src/frostline/rl/ppo.py)). Most of the other code, including the simulator, the pixel
art, the tests and the analysis scripts, was generated by Claude agents to my specifications.

## License

MIT, see [LICENSE](LICENSE).
