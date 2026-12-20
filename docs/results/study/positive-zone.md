# Setting: positive-zone

## positive-zone: `laps5-p0-lock6` (positive control, whole-bend ice)

5 memory-trained and 0 masked-trained seeds evaluated.

| Metric | Mean | 95% CI (over seeds) | SESOI | Verdict |
|---|---|---|---|---|
| shuffle_cost_per_bend | +2.249 | +2.125 to +2.373 | 0.1 | supported (above SESOI) |
| shuffle_cost_per_race | +62.973 | +59.505 to +66.440 | 1.0 | supported (above SESOI) |
| trust | -1.841 | -2.375 to -1.308 | 0.3 | opposite direction |

Uses memory: 5 of 5 memory seeds have a shuffle cost per bend whose CI is above 0.1 s.

Best hand-tuned driver: shuffle cost +0.511 s per bend, +14.30 s per race, trust +0.82 m/s.

| Seed | Shuffle cost (s/bend) | Shuffle cost (s/race) | Uses memory | Trust (m/s) | Race time (s) |
|---|---|---|---|---|---|
| 0 | +2.244 | +62.83 | yes | -1.36 | 231.3 |
| 1 | +2.419 | +67.74 | yes | -1.60 | 222.9 |
| 2 | +2.197 | +61.50 | yes | -1.66 | 223.4 |
| 3 | +2.222 | +62.21 | yes | -2.37 | 227.2 |
| 4 | +2.164 | +60.58 | yes | -2.21 | 228.4 |

How to read this: see the docstring of scripts/study.py. Intervals are over training seeds (the unit
of evidence). All metrics here are within-policy and paired. "trust" is the measure planned first:
a crash on an icy bend the memory calls "dry" sets the minimum speed to 0, so it reads negative for a
driver that trusts the memory too much. The README's slide-off comparison is the cleaner version. Comparisons between agents trained
with and without memory are in docs/results/results.md. Held-out test races only.
