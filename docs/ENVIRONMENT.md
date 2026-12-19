# Environment reference

This page describes the simulator and the full-control `FrostlineEnv`. The throttle-only environment
used for training and its memory are in `src/frostline/rl/` (`throttle.py`, `memory.py`).

The simulator is a reduced planar handling model. It shares one friction budget between
braking, driving and cornering, and has no true sideslip. It is not validated tyre physics.

## Time and integration order

Physics runs at 60 Hz in integer ticks. `World.step` advances one tick; `FrostlineEnv.step`
holds one action for 4 ticks (15 decisions/s). There is no wall clock or global RNG.

Within a tick, all forces use the start-of-tick speed `v` and the grip of the road under the
start-of-tick position:

1. Steering moves towards its command by at most `steer_rate * dt`.
2. `rx = 5 * demand` or `9 * demand` when braking (never more than stops the kart this tick);
   `ry = v² tan(0.38 * steer) / 1.6`. Both are scaled by `min(1, mu g / hypot(rx, ry))`.
3. `v_new = clamp(v + (ax - 0.012 v² - grass) dt, 0, 26)`, with `grass = 0.6 v` when off the road.
4. `yaw_rate = ay / max(v, 0.5)`, then heading advances by `yaw_rate * dt`.
5. Position moves along the new heading at the new speed.
6. The kart is projected onto nearby road segments, then the rules below are judged.

Parameters live in `dynamics.KartParams`. Grass adds rolling drag; it does not change grip.
Drag limits top speed to about 20.4 m/s, so the 26 m/s cap is never reached under power.

## Signs

Positive steer, yaw rate, lateral offset, lateral acceleration and curvature all mean **left**.

## Action

`[steer, demand]`, each in [-1, 1]. Positive demand drives, negative brakes; there is no reverse.
Out-of-range values are clipped, non-finite values raise `ValueError`.

## Observation

15 `float32` values, `env.OBS_NAMES` in this order. Each is `clip(value / scale, -1, 1)`.

| # | Name | Unit | Scale | Notes |
|---|---|---|---|---|
| 0 | `speed` | m/s | 26 | noisy sensor |
| 1 | `yaw_rate` | rad/s | 2 | noisy sensor |
| 2 | `lateral` | m | 6 | 6 m is the recovery limit; the road edge is 0.75 |
| 3 | `heading_error_sin` | - | 1 | kart heading minus road heading |
| 4 | `heading_error_cos` | - | 1 | |
| 5 | `applied_steer` | - | 1 | after the slew limit, latest tick |
| 6 | `applied_demand` | - | 1 | latest tick; 0 during a recovery lock |
| 7 | `accel_long` | m/s² | 15 | measured, drag included; noisy sensor |
| 8 | `accel_lat` | m/s² | 10 | measured; noisy sensor |
| 9-12 | `curvature_5m`, `_12m`, `_24m`, `_40m` | 1/m | 0.1 | centreline geometry ahead |
| 13 | `lap_progress_sin` | - | 1 | sine of `2 pi s / length` |
| 14 | `lap_progress_cos` | - | 1 | |

`Scenario.obs_noise` is the standard deviation, in scaled units, of Gaussian noise added to the
four sensors before clipping. Position and geometry features are always exact. Both shipped
scenarios use zero noise.

Grip appears nowhere. It can only be inferred once the tyres saturate, from measured acceleration.
Lap number and remaining time are also absent, so an agent cannot tell which lap it is on from
the observation alone.

`info` holds `tick`, `lap_ticks`, `gates_passed`, `progress`, `high_water`, `excursions` and
`recovering`. It is for logging and must not be appended to the policy input. Private truth
(friction, saturation, schedule, seed) is available only from `evaluator_state()`.

## Reward

`0.1 * (new metres beyond the high-water mark) - 0.1 * (simulated seconds)`

A clean metre pays once. Ground lost to reversing or a recovery pays nothing when it is regained.
There is no separate off-road penalty; leaving the road costs time. Both weights are constructor
arguments. Finishing sets `terminated`, the time limit sets `truncated`. Stepping an ended
episode raises `RuntimeError` until `reset`.

## Rules

- **Spawn.** At rest, 4 m behind the line. The race clock and lap 1 start at tick 0.
- **Gates.** Seven ordered gates at `track.GATES_S`; gate 0 is the line. Progress is unwrapped
  and signed, and a gate passes only when progress first reaches that gate in order. The line
  crossing just after the spawn counts as the first gate pass but completes no lap. A three-lap
  race has 1 + 3 x 11 = 34 passes. `gate_ticks[k]` is the tick of pass `k`, counted from 0.
- **No free gates.** Reversing lowers progress. Projection searches only nearby road, so cutting
  across the infield leads to a recovery, not a later gate.
- **Excursion.** Starts when the centre passes the road edge (4.5 m). It counts once; the kart must
  return to within 4.0 m before another can count.
- **Recovery.** Beyond 6 m the kart returns to the last place it was on the road, squared up with
  it and pulled in to at most 3.5 m from the centreline, standing
  still. Controls are ignored for 180 ticks (3 s; with 1 s, crashing through a bend paid off). The
  clock keeps running. It is never placed ahead of where it left.
- **End.** The final line crossing freezes state and clock. The time limit is 75 s per lap (375 s for 5 laps).

## Randomness

`SeedSequence(seed).spawn(3)` gives separate streams for the grip schedule, sensor noise and
cosmetics. `reset(seed=None)` lets the streams run on; `reset(seed=n)` restarts them.

## Baseline driver

`PursuitDriver` follows the centreline by pure pursuit and plans speed from curvature and braking
distance. It assumes a fixed grip of 0.70, the geometric mean of dry (1.0) and icy (0.5). It never
reads real grip, so on ice it enters about 1.2 times too fast, runs wide and loses time.

## Recordings

A run directory holds `run.json` and `ticks.npz` (no pickle). `snapshots[n]` is the state after `n`
ticks and `snapshots[0]` is the spawn; `actions[n]` leads from snapshot `n` to `n + 1`.
`frostline replay RUN --verify-only` re-simulates the actions and fails above an error of 1e-6.

## Random grip schedules

`FrostlineEnv("random")` draws a new schedule at every reset. Two of the seven `ICE_ZONES` in
`track.py` are icy (mu 0.5) on laps 1-2. On lap 3 a *stable* schedule keeps them and a *shift* schedule
moves the ice to two other zones.

- `random_scenario(seed, split, kind, reverse)` builds one directly. With the same seed, `stable` and
  `shift` share laps 1-2 exactly: use them as matched pairs. `reverse=True` runs the change backwards.
- `split="eval"` (or scenario names `eval`, `eval-stable`, `eval-shift`) uses six pairs of icy bends that
  training schedules never contain, on any lap. Each single bend still occurs in training.
- Pass evaluation scenarios through `reset(options={"scenario": ...})`. The schedule never appears in
  the observation or `info`.
