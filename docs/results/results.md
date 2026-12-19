# Results at each chance of the ice moving

128 held-out test races per driver and setting; PPO: 5-10 training seeds with memory, 10 without (one set, trained at p = 0.25: without memory a policy cannot tell p apart). Seconds per 5-lap race unless stated; intervals are Welch or t 95% intervals over training seeds. Slide-offs: share of icy bends on laps 2-5 that needed a recovery, with the real memory.

| | p = 0 | p = 0.25 | p = 0.5 | p = 0.75 | p = 1 |
|---|---|---|---|---|---|
| Knows where the ice is | 218.4 | 218.3 | 218.3 | 218.3 | 218.3 |
| Best hand-tuned driver | 220.2 | 222.1 | 224.1 | 224.0 | 224.1 |
| PPO with memory | 222.8 | 231.7 | 232.5 | 236.1 | 224.4 |
| PPO without memory | 229.6 | 229.6 | 229.7 | 229.7 | 229.7 |
| Memory gain, PPO (95% interval) | 6.8 (1.4 to 12.2) | -2.2 (-11.2 to 6.9) | -2.8 (-9.8 to 4.3) | -6.4 (-15.5 to 2.7) | 5.3 (-3.7 to 14.3) |
| Laps 2-5, PPO with memory | 172.0 | 181.7 | 183.3 | 187.6 | 177.7 |
| Laps 2-5, PPO without memory | 182.0 | 181.9 | 182.0 | 182.0 | 182.0 |
| Laps 2-5 gain over PPO without memory | 9.9 (5.2 to 14.7) | 0.2 (-7.4 to 7.7) | -1.3 (-8.2 to 5.6) | -5.6 (-13.5 to 2.3) | 4.3 (-3.3 to 11.9) |
| Laps 2-5 gain over memory agents trained at p = 1 | 5.7 (-1.8 to 13.2) | -4.0 (-12.7 to 4.7) | -5.6 (-13.8 to 2.7) | -9.9 (-19.0 to -0.8) | 0.0 (-8.5 to 8.5) |
| Reliance: slower with shuffled memory, PPO | 36.4 (18.7 to 54.1) | 12.5 (8.8 to 16.1) | 5.3 (0.6 to 10.1) | 0.6 (-0.3 to 1.5) | 0.1 (-0.4 to 0.5) |
| Reliance, best hand-tuned driver | 10.4 | 5.8 | 0.9 | 0.2 | 0.0 |
| Slide-offs, PPO, memory says "icy": mean (seed range) | 0% (0-0) | 8% (0-41) | 17% (0-40) | 39% (0-59) | 8% (0-40) |
| Slide-offs, PPO, memory wrongly says "dry" | - | 64% (19-92) | 50% (19-81) | 44% (0-63) | 11% (0-38) |
| Slide-offs, PPO without memory, any icy bend | 24% (0-62) | 24% (0-64) | 25% (0-62) | 25% (0-62) | 25% (0-62) |
| Slide-offs, best hand-tuned driver, any icy bend | 0% | 0% | 0% | 0% | 0% |
| Timed-out races (PPO memory / shuffled / no memory / hand-tuned) | 0 / 33 / 0 / 0 | 0 / 0 / 0 / 0 | 3 / 10 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
