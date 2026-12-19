# Setting: base

## base: `laps5-p0.25` (p_change)

10 memory-trained and 10 masked-trained seeds evaluated.

| Metric | Mean | 95% CI (over seeds) | SESOI | Verdict |
|---|---|---|---|---|
| R | +0.560 | +0.424 to +0.695 | 0.1 | supported (above SESOI) |
| R_lap | +15.670 | +11.867 to +19.472 | 1.0 | supported (above SESOI) |
| trust | -1.078 | -1.640 to -0.517 | 0.3 | opposite direction |
| V | +9.519 | +4.231 to +14.806 | 2.0 | supported (above SESOI) |

Use rate: 10 of 10 memory seeds have R's CI above 0.1 s per bend.

Best hand-tuned driver: R +0.291 s per bend, R_lap +8.14 s, trust +0.54 m/s.

| Seed | R (s/bend) | R_lap (s) | Uses memory | Trust (m/s) | Race time (s) |
|---|---|---|---|---|---|
| 0 | +0.439 | +12.29 | yes | -0.61 | 260.4 |
| 1 | +0.870 | +24.35 | yes | -1.99 | 229.9 |
| 2 | +0.488 | +13.67 | yes | -1.45 | 230.4 |
| 3 | +0.501 | +14.02 | yes | -1.49 | 236.1 |
| 4 | +0.297 | +8.32 | yes | +0.11 | 223.2 |
| 5 | +0.751 | +21.02 | yes | -1.77 | 234.0 |
| 6 | +0.351 | +9.83 | yes | -0.26 | 222.7 |
| 7 | +0.620 | +17.36 | yes | -0.85 | 225.8 |
| 8 | +0.781 | +21.86 | yes | -2.10 | 230.3 |
| 9 | +0.499 | +13.97 | yes | -0.37 | 224.5 |

How to read this: see the docstring of scripts/study.py. Intervals are
over training seeds (the unit of evidence). R and trust are within-policy and paired; V compares
independently trained runs and removes lap-1 driving skill. Held-out eval schedules only.
