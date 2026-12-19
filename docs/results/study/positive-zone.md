# Setting: positive-zone

## positive-zone: `laps5-p0-lock6` (positive control, whole-bend ice)

5 memory-trained and 0 masked-trained seeds evaluated.

| Metric | Mean | 95% CI (over seeds) | SESOI | Verdict |
|---|---|---|---|---|
| R | +2.249 | +2.125 to +2.373 | 0.1 | supported (above SESOI) |
| R_lap | +62.973 | +59.505 to +66.440 | 1.0 | supported (above SESOI) |
| trust | -1.841 | -2.375 to -1.308 | 0.3 | opposite direction |
| V | - | - | 2.0 | not enough seeds |

Use rate: 5 of 5 memory seeds have R's CI above 0.1 s per bend.

Best hand-tuned driver: R +0.511 s per bend, R_lap +14.30 s, trust +0.82 m/s.

| Seed | R (s/bend) | R_lap (s) | Uses memory | Trust (m/s) | Race time (s) |
|---|---|---|---|---|---|
| 0 | +2.244 | +62.83 | yes | -1.36 | 231.3 |
| 1 | +2.419 | +67.74 | yes | -1.60 | 222.9 |
| 2 | +2.197 | +61.50 | yes | -1.66 | 223.4 |
| 3 | +2.222 | +62.21 | yes | -2.37 | 227.2 |
| 4 | +2.164 | +60.58 | yes | -2.21 | 228.4 |

How to read this: see the docstring of scripts/study.py. Intervals are
over training seeds (the unit of evidence). R and trust are within-policy and paired; V compares
independently trained runs and removes lap-1 driving skill. Held-out eval schedules only.
