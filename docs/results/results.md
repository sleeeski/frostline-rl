# Results at each chance of the ice moving

128 held-out test races per driver and setting; PPO: 5-10 training seeds with memory, 10 without (one set, trained at p = 0.25: without memory a policy cannot tell p apart). Seconds per 5-lap race unless stated; intervals are Welch or t 95% intervals over training seeds. Slide-offs: share of icy bends that needed a recovery, counted at bends whose previous bend on the same lap is dry; newly iced = dry last lap. Lap 1 has the same ice at every p and an empty memory for every driver. Across the 30 memory agents, Spearman correlation of training p with lap-1 slide-offs: -0.68 (permutation p = 0.0001).

| | p = 0 | p = 0.25 | p = 0.5 | p = 0.75 | p = 1 |
|---|---|---|---|---|---|
| ORACLE (reads the hidden grip) | 218.4 | 218.3 | 218.3 | 218.3 | 218.3 |
| SCRIPTED: best hand-tuned driver | 220.2 | 222.1 | 224.1 | 224.0 | 224.1 |
| PPO with memory | 222.8 | 231.7 | 232.5 | 236.1 | 224.4 |
| PPO without memory | 229.6 | 229.6 | 229.7 | 229.7 | 229.7 |
| Memory gain, PPO (95% interval) | 6.8 (1.4 to 12.2) | -2.2 (-11.2 to 6.9) | -2.8 (-9.8 to 4.3) | -6.4 (-15.5 to 2.7) | 5.3 (-3.7 to 14.3) |
| Race-time gain over memory agents trained at p = 1 | 1.6 (-7.5 to 10.7) | -7.3 (-17.6 to 3.0) | -8.0 (-17.2 to 1.1) | -11.6 (-22.3 to -1.0) | 0.0 (-10.3 to 10.3) |
| Laps 2-5, PPO with memory | 172.0 | 181.7 | 183.3 | 187.6 | 177.7 |
| Laps 2-5, PPO without memory | 182.0 | 181.9 | 182.0 | 182.0 | 182.0 |
| Laps 2-5 gain over PPO without memory | 9.9 (5.2 to 14.7) | 0.2 (-7.5 to 7.9) | -1.3 (-8.2 to 5.6) | -5.6 (-13.5 to 2.3) | 4.3 (-3.3 to 11.9) |
| Laps 2-5 gain over memory agents trained at p = 1 | 5.7 (-1.8 to 13.2) | -4.0 (-12.7 to 4.7) | -5.6 (-13.8 to 2.7) | -9.9 (-19.0 to -0.8) | 0.0 (-8.5 to 8.5) |
| Reliance: slower with shuffled memory, PPO | 36.4 (18.7 to 54.1) | 12.5 (8.8 to 16.1) | 5.3 (0.6 to 10.1) | 0.6 (-0.3 to 1.5) | 0.1 (-0.4 to 0.5) |
| Reliance, best hand-tuned driver | 10.4 | 5.8 | 0.9 | 0.2 | 0.0 |
| Lap 1 (memory empty): slide-offs, PPO with memory: mean (seed range) | 69% (27-100) | 48% (18-82) | 34% (21-55) | 23% (0-38) | 6% (0-31) |
| Lap 1: slide-offs, PPO without memory | 18% (0-38) | 18% (0-38) | 18% (0-38) | 18% (0-38) | 18% (0-38) |
| Lap 1: slide-offs, best hand-tuned driver | 0% (0-0) | 0% (0-0) | 0% (0-0) | 0% (0-0) | 0% (0-0) |
| Slide-offs, PPO with memory, newly iced bends: mean (seed range) | - | 64% (19-92) | 50% (19-81) | 44% (0-63) | 11% (0-38) |
| Slide-offs, PPO with memory, bends icy last lap too | 0% (0-0) | 8% (0-41) | 17% (0-40) | 39% (0-59) | 8% (0-40) |
| Memory agents sliding off more on new ice than old | - | 10 of 10 | 5 of 5 | 3 of 5 | 2 of 5 |
| Slide-offs, PPO without memory, newly iced bends | - | 24% (0-61) | 24% (0-59) | 24% (0-59) | 25% (0-61) |
| Slide-offs, PPO without memory, bends icy last lap too | 24% (0-62) | 24% (0-64) | 25% (0-64) | 25% (0-65) | 24% (0-64) |
| Slide-offs, PPO without memory, any icy bend | 24% (0-62) | 24% (0-64) | 25% (0-62) | 25% (0-62) | 25% (0-62) |
| Slide-offs, best hand-tuned driver, any icy bend | 0% | 0% | 0% | 0% | 0% |
| Timed-out races (PPO memory / shuffled / no memory / hand-tuned) | 0 / 33 / 0 / 0 | 0 / 0 / 0 / 0 | 3 / 10 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
