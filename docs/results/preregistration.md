# Follow-up experiment: pre-registration

Written on 20 Dec 2026 at 03:05 EET, before any of the runs below were trained. This file is committed
unchanged; anything decided later is marked as such in the results.

## Question

On lap 1, when every memory is still empty, PPO agents trained with a more reliable memory slide off
more (exploratory result, `docs/results/results.md`). Two explanations:

- **Crowding out.** A usually-right map stops PPO from learning to react to ice it was not told about.
- **Too little reward.** With a good map, reacting to ice pays off only on lap 1, so PPO under-learns
  it within the training budget.

## Primary measure

Per agent, the **lap-1 slide-off rate**: the share of icy bends on lap 1 where the kart needs a
recovery, counted only at bends whose previous bend on the same lap is dry (`metrics.slide_off_lap1`).

- It is measured on the held-out test races (`settings.TEST_SEEDS`).
- Lap 1 has the same 6 held-out ice placements under every training setting.
- The agent is the unit of analysis.

All tests are exact two-sided permutation tests on per-agent rates (difference in means), at a 0.05
level, with Holm correction across the four primary tests.

## Arms

All arms use new training seeds 10-19 (10 agents each), 5-lap races and 610 iterations (5M decisions)
unless stated otherwise. All other settings are unchanged.

| Arm | Memory | Training ice | Purpose |
|---|---|---|---|
| A | on | p = 0 | replication |
| B | on | p = 1 | replication |
| C | none (masked) | p = 0, ice on lap 1 only, laps 2-5 dry | reacting pays off as rarely as in A, but no map |
| D | none (masked) | p = 0.25 | replication of the no-memory agents |
| E | on | p = 0, 2-lap races | the map stays reliable, but lap 1 is half of all laps |
| F | on, each bend shown as empty with chance 0.5 per lap (training only) | p = 0 | absent map |
| G | on, each bend shown as "dry" with chance 0.5 per lap (training only) | p = 0 | lying map |

Secondary, with no primary test: long training (2440 iterations, 4×) of arms A and D, 5 seeds each
(seeds 20-24). Learning curves of the primary measure use the saved checkpoints of every run, old and
new.

## Primary tests and predictions

1. **Replication: A > B.** The original difference was 69% against 6%.
2. **Replication: A > D.** At p = 0.25 the original difference was memory 48% against none 18%; this
   test uses the p = 0 arm against fresh no-memory agents.
3. **Crowding out vs too little reward: C against A.**
   - Crowding out predicts C < A, with C near D.
   - Too little reward predicts C ≈ A.
   - Either outcome is reported.
4. **Exposure with the map kept: E < A?** "Too little reward" predicts that E (lap 1 = 50% of laps)
   slides off less than A (20%).

## Secondary, descriptive

- **F and G against A, both at matched exposure.**
  - If a lying map (G) suppresses reacting more than an absent one (F), that points to competition
    between cues.
  - If either F or G reacts like B while the memory still helps (shuffle cost > 0), it is a practical
    fix.
- **Long training.** Does A's lap-1 rate fall with 4× training (too little reward, slowly overcome) or
  not?
- **Learning curves.** Is reacting learned and then lost (A), or never learned?
- **Check for general caution.** Lap-1 minimum speed on dry bends, per arm.

## Known asymmetries

- A still drives known ice on laps 2-5, while C drives no ice after lap 1, so A gets more practice on
  ice.
- E's races are shorter, and its lap input covers 2 laps instead of 5. E is tested on 2-lap races
  (whose lap 1 is identical to the 5-lap one).
