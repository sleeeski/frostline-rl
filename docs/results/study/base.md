# Setting: base

## base: `laps5-p0.25` (p_change)

10 memory-trained and 10 masked-trained seeds evaluated.

| Metric | Mean | 95% CI (over seeds) | SESOI | Verdict |
|---|---|---|---|---|
| shuffle_cost_per_bend | +0.560 | +0.424 to +0.695 | 0.1 | supported (above SESOI) |
| shuffle_cost_per_race | +15.670 | +11.867 to +19.472 | 1.0 | supported (above SESOI) |
| trust | -1.078 | -1.640 to -0.517 | 0.3 | opposite direction |

Uses memory: 10 of 10 memory seeds have a shuffle cost per bend whose CI is above 0.1 s.

Best hand-tuned driver: shuffle cost +0.291 s per bend, +8.14 s per race, trust +0.54 m/s.

| Seed | Shuffle cost (s/bend) | Shuffle cost (s/race) | Uses memory | Trust (m/s) | Race time (s) |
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

How to read this: see the docstring of scripts/study.py. Intervals are over training seeds (the unit
of evidence). All metrics here are within-policy and paired. "trust" is the measure planned first:
a crash on an icy bend the memory calls "dry" sets the minimum speed to 0, so it reads negative for a
driver that trusts the memory too much. The README's slide-off comparison is the cleaner version. Comparisons between agents trained
with and without memory are in docs/results/results.md. Held-out test races only.
