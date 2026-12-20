# Miscalibrated trust: what a driver tuned for one memory reliability loses in another

Hand-tuned (SCRIPTED) trust plans from the sweep (`docs/results/normative.md`); no new races (`scripts/miscalibration.py`). Row: the chance of the ice moving the plan was tuned for. Column: the chance it races. Entry: seconds per 5-lap race lost against the plan tuned for that column (± paired SE). Plans are chosen on the 32 even-numbered races and timed on the 32 odd-numbered ones; the slip detector's thresholds were tuned on all 64, so for reacting drivers choosing and timing are not fully separate. Small negative entries are noise. The diagonal is 0 by definition.

## Plan only (no reacting)

| Tuned for (m_dry / m_icy) | races p = 0 | races p = 0.25 | races p = 0.5 | races p = 0.75 | races p = 1 |
|---|---|---|---|---|---|
| p = 0 (1.000 / 0.465) | 0 | +0.54 ± 0.15 | +1.18 ± 0.16 | +4.84 ± 1.07 | +11.55 ± 1.14 |
| p = 0.25 (1.000 / 0.550) | +0.26 ± 0.08 | 0 | +0.00 ± 0.00 | +3.08 ± 0.94 | +9.06 ± 1.03 |
| p = 0.5 (1.000 / 0.550) | +0.26 ± 0.08 | +0.00 ± 0.00 | 0 | +3.08 ± 0.94 | +9.06 ± 1.03 |
| p = 0.75 (0.700 / 0.550) | +10.43 ± 0.10 | +5.00 ± 0.85 | +0.75 ± 1.03 | 0 | +1.28 ± 0.47 |
| p = 1 (0.650 / 0.650) | +18.72 ± 0.19 | +10.82 ± 1.23 | +4.12 ± 1.53 | +1.36 ± 0.51 | 0 |
| ignores the memory (best blind level per column) | +17.98 ± 0.15 | +10.08 ± 1.23 | +3.66 ± 1.50 | +1.36 ± 0.51 | +0.00 ± 0.00 |

## Plan + react to felt ice

| Tuned for (m_dry / m_icy) | races p = 0 | races p = 0.25 | races p = 0.5 | races p = 0.75 | races p = 1 |
|---|---|---|---|---|---|
| p = 0 (1.000 / 0.550) | 0 | +0.29 ± 0.15 | +0.98 ± 0.18 | +2.96 ± 0.42 | +5.46 ± 0.33 |
| p = 0.25 (1.000 / 0.650) | +0.47 ± 0.04 | 0 | +0.00 ± 0.00 | +1.44 ± 0.29 | +3.32 ± 0.22 |
| p = 0.5 (1.000 / 0.650) | +0.47 ± 0.04 | +0.00 ± 0.00 | 0 | +1.44 ± 0.29 | +3.32 ± 0.22 |
| p = 0.75 (1.000 / 0.930) | +3.47 ± 0.19 | +1.30 ± 0.30 | -0.21 ± 0.33 | 0 | +0.08 ± 0.06 |
| p = 1 (1.000 / 1.000) | +3.73 ± 0.20 | +1.37 ± 0.32 | -0.12 ± 0.35 | +0.02 ± 0.05 | 0 |
| ignores the memory (best blind level per column) | +3.73 ± 0.20 | +1.58 ± 0.34 | -0.12 ± 0.35 | +0.02 ± 0.05 | +0.00 ± 0.00 |
