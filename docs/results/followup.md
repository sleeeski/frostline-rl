# Follow-up experiment: results

Pre-registered in [preregistration.md](preregistration.md) before training. Primary measure: per-agent
lap-1 slide-off rate on the held-out test races (%). Exact two-sided permutation tests on per-agent
rates; Holm correction across the four primary tests.

## Arms

| Arm | Setting | Agents | Lap-1 slide-offs, % (95% CI) | Shuffle cost, s per race | Lap-1 dry-bend min speed, m/s | Lap-1 time, s | Race time, s |
|---|---|---|---|---|---|---|---|
| A | memory, p = 0 | 10 | 71 (52 to 89) | 27.7 (25.0 to 30.4) | 12.4 (12.3 to 12.6) | 50.9 (49.7 to 52.1) | 224.4 (221.9 to 226.9) |
| B | memory, p = 1 | 10 | 25 (16 to 34) | -1.1 (-3.5 to 1.2) | 12.0 (11.8 to 12.2) | 48.2 (47.7 to 48.7) | 236.4 (228.3 to 244.6) |
| C | no memory, ice on lap 1 only | 10 | 97 (92 to 100) | - | 12.2 (12.1 to 12.4) | 52.3 (52.0 to 52.6) | 250.9 (250.5 to 251.3) |
| D | no memory, p = 0.25 | 10 | 24 (15 to 32) | - | 12.2 (12.0 to 12.4) | 48.1 (47.4 to 48.7) | 230.1 (225.1 to 235.1) |
| E | memory, p = 0, 2-lap races | 10 | 24 (16 to 32) | 3.7 (2.9 to 4.5) | 12.2 (12.1 to 12.4) | 47.7 (47.1 to 48.3) | 91.3 (90.5 to 92.1) |
| F | memory, p = 0, half absent | 10 | 34 (18 to 50) | 11.5 (3.9 to 19.2) | 12.3 (12.1 to 12.5) | 48.6 (47.4 to 49.8) | 229.3 (221.9 to 236.8) |
| G | memory, p = 0, half lying | 10 | 33 (15 to 50) | 9.7 (3.7 to 15.7) | 12.3 (12.1 to 12.4) | 49.6 (47.7 to 51.4) | 231.7 (220.3 to 243.1) |
| A-long | memory, p = 0, 4x training | 5 | 0 (0 to 0) | 26.2 (19.2 to 33.1) | 12.0 (11.7 to 12.3) | 45.8 (45.4 to 46.2) | 215.7 (214.2 to 217.3) |
| D-long | no memory, p = 0.25, 4x training | 5 | 5 (0 to 14) | - | 12.2 (11.9 to 12.4) | 46.0 (45.0 to 47.0) | 220.6 (213.9 to 227.3) |
| B-long (added later) | memory, p = 1, 4x training | 5 | 0 (0 to 0) | 0.1 (-0.2 to 0.3) | 12.2 (12.0 to 12.3) | 45.3 (45.2 to 45.5) | 216.4 (214.1 to 218.8) |
| M-long (added later) | memory, p = 0.5, 4x training | 5 | 2 (0 to 7) | 1.7 (-1.2 to 4.6) | 12.2 (12.2 to 12.3) | 45.5 (44.7 to 46.2) | 217.1 (213.6 to 220.7) |
| Q-long (added later) | memory, p = 0.25, 4x training | 5 | 5 (0 to 14) | 8.2 (-2.0 to 18.5) | 12.0 (11.6 to 12.5) | 45.9 (45.0 to 46.9) | 218.2 (213.7 to 222.6) |
| T-long (added later) | memory, p = 0.75, 4x training | 5 | 0 (0 to 0) | 0.1 (-0.1 to 0.2) | 12.2 (12.1 to 12.4) | 45.4 (45.0 to 45.9) | 216.0 (214.7 to 217.3) |

## Primary tests

| Test | Mean, first arm | Mean, second arm | p | Holm-adjusted p |
|---|---|---|---|---|
| 1. Replication: A > B | 71 | 25 | 0.0003 | 0.0010 |
| 2. Replication: A > D | 71 | 24 | 0.0003 | 0.0010 |
| 3. Crowding out vs too little reward: C vs A | 97 | 71 | 0.0027 | 0.0027 |
| 4. Exposure: E < A | 24 | 71 | 0.0002 | 0.0009 |

## Secondary comparisons (descriptive, uncorrected)

| Comparison | Mean, first | Mean, second | p |
|---|---|---|---|
| F (absent) vs A | 34 | 71 | 0.0040 |
| G (lying) vs A | 33 | 71 | 0.0039 |
| F vs G | 34 | 33 | 0.8743 |
| C vs D | 97 | 24 | 0.0000 |
| A-long vs A | 0 | 71 | 0.0003 |
| D-long vs D | 5 | 24 | 0.0087 |

## Per agent

- A: seed 10 82%, seed 11 27%, seed 12 100%, seed 13 80%, seed 14 80%, seed 15 73%, seed 16 73%, seed 17 27%, seed 18 100%, seed 19 64%
- B: seed 10 18%, seed 11 27%, seed 12 0%, seed 13 21%, seed 14 39%, seed 15 44%, seed 16 18%, seed 17 21%, seed 18 27%, seed 19 35%
- C: seed 10 100%, seed 11 80%, seed 12 100%, seed 13 100%, seed 14 100%, seed 15 100%, seed 16 91%, seed 17 100%, seed 18 100%, seed 19 100%
- D: seed 10 0%, seed 11 38%, seed 12 18%, seed 13 18%, seed 14 38%, seed 15 27%, seed 16 39%, seed 17 27%, seed 18 16%, seed 19 18%
- E: seed 10 27%, seed 11 27%, seed 12 18%, seed 13 18%, seed 14 18%, seed 15 18%, seed 16 53%, seed 17 18%, seed 18 27%, seed 19 18%
- F: seed 10 73%, seed 11 53%, seed 12 28%, seed 13 18%, seed 14 44%, seed 15 44%, seed 16 9%, seed 17 0%, seed 18 27%, seed 19 46%
- G: seed 10 27%, seed 11 42%, seed 12 53%, seed 13 18%, seed 14 18%, seed 15 42%, seed 16 0%, seed 17 53%, seed 18 73%, seed 19 0%
- A-long: seed 20 0%, seed 21 0%, seed 22 0%, seed 23 0%, seed 24 0%
- D-long: seed 20 0%, seed 21 13%, seed 22 0%, seed 23 0%, seed 24 13%
- B-long: seed 20 0%, seed 21 0%, seed 22 0%, seed 23 0%, seed 24 0%
- M-long: seed 20 0%, seed 21 0%, seed 22 0%, seed 23 9%, seed 24 0%
- Q-long: seed 20 9%, seed 21 0%, seed 22 0%, seed 23 0%, seed 24 15%
- T-long: seed 20 0%, seed 21 0%, seed 22 0%, seed 23 0%, seed 24 0%

## Learning curves (lap-1 slide-offs, mean over agents, by training iteration)

| Group | Agents | it 50 | it 150 | it 250 | it 350 | it 450 | it 550 |
|---|---|---|---|---|---|---|---|
| A | 10 | 92 | 90 | 94 | 87 | 80 | 68 |
| A-long | 5 | 97 | 93 | 96 | 100 | 96 | 80 |
| B | 10 | 100 | 83 | 61 | 42 | 27 | 36 |
| B-long | 5 | 100 | 80 | 60 | 40 | 43 | 35 |
| C | 10 | 98 | 100 | 97 | 90 | 96 | 96 |
| D | 10 | 85 | 71 | 48 | 33 | 30 | 28 |
| D-long | 5 | 89 | 92 | 62 | 50 | 46 | 45 |
| E | 10 | 97 | 88 | 46 | 33 | 20 | 23 |
| F | 10 | 89 | 95 | 82 | 72 | 51 | 47 |
| G | 10 | 94 | 85 | 77 | 59 | 40 | 31 |
| M-long | 5 | 96 | 80 | 52 | 31 | 29 | 29 |
| Q-long | 5 | 88 | 88 | 82 | 53 | 44 | 34 |
| T-long | 5 | 85 | 92 | 70 | 51 | 46 | 29 |
| orig no memory | 10 | 98 | 73 | 58 | 37 | 34 | 22 |
| orig p0 | 5 | 96 | 89 | 82 | 82 | 67 | 78 |
| orig p0.25 | 10 | 97 | 76 | 63 | 62 | 54 | 56 |
| orig p0.5 | 5 | 93 | 73 | 48 | 38 | 26 | 30 |
| orig p0.75 | 5 | 100 | 79 | 53 | 42 | 36 | 26 |
| orig p1 | 5 | 100 | 83 | 53 | 44 | 27 | 14 |

![Lap-1 slide-offs per arm](followup_lap1.png)

![Lap-1 slide-offs during training](followup_curves.png)

