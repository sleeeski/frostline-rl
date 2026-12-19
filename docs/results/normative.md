# Hand-tuned drivers: how much should a driver trust the memory?

SCRIPTED trust plans (`scripts/normative_sweep.py`), chosen on 64 validation races per plan from each setting's own training schedules (never the eval seeds), and re-measured on 64 fresh confirmation races. Planned grip levels (0.28, 0.37, 0.465, 0.55, 0.65, 0.7, 0.775, 0.85, 0.93, 1.0, 1.075, 1.15); m_dry from 0.55. Reaction thresholds tuned per setting over (1, 2, 3, 5) ticks x (0.15, 0.25, 0.35) shortfall.

| Setting | Driver | Best m_dry / m_icy | Trust spread (plans within 2 SE) | Best (s) | Best memory-blind level: s | Memory value (s, confirmation races) | Recoveries | On grid edge |
|---|---|---|---|---|---|---|---|---|
| p0 | plan only | 1.000 / 0.465 | +0.535 (+0.535 to +0.535) | 222.09 | 0.700: 240.49 | +18.95 ± 0.29 | 0.05 | - |
| p0 | plan + react 1 x 0.35 | 1.000 / 0.550 | +0.450 (+0.450 to +0.450) | 219.87 | 1.000: 223.71 | +3.90 ± 0.17 | 0.00 | - |
| base | plan only | 1.000 / 0.550 | +0.450 (+0.450 to +0.450) | 229.24 | 0.700: 240.50 | +12.50 ± 0.88 | 1.52 | - |
| base | plan + react 1 x 0.35 | 1.000 / 0.650 | +0.350 (+0.350 to +0.450) | 222.03 | 1.000: 223.69 | +2.00 ± 0.24 | 0.00 | - |
| p0.5 | plan only | 1.000 / 0.550 | +0.450 (+0.450 to +0.450) | 235.61 | 0.700: 240.67 | +6.06 ± 0.99 | 2.86 | - |
| p0.5 | plan + react 1 x 0.35 | 1.000 / 0.850 | +0.150 (+0.000 to +0.350) | 223.55 | 1.000: 223.68 | +0.08 ± 0.06 | 0.00 | - |
| p0.75 | plan only | 0.700 / 0.550 | +0.150 (+0.100 to +0.150) | 239.30 | 0.650: 240.94 | +1.16 ± 0.37 | 0.27 | - |
| p0.75 | plan + react 1 x 0.35 | 1.000 / 0.930 | +0.070 (+0.000 to +0.070) | 223.79 | 1.000: 223.82 | -0.01 ± 0.04 | 0.00 | - |
| p1 | plan only | 0.650 / 0.650 | +0.000 (+0.000 to +0.000) | 240.85 | 0.650: 240.85 | +0.00 ± 0.00 | 0.05 | - |
| p1 | plan + react 1 x 0.35 | 1.000 / 1.000 | +0.000 (+0.000 to +0.070) | 223.63 | 1.000: 223.63 | +0.00 ± 0.00 | 0.00 | - |
| apex | plan only | 1.000 / 0.775 | +0.225 (+0.225 to +0.225) | 217.19 | 0.775: 221.65 | +4.35 ± 0.32 | 0.41 | - |
| apex | plan + react 5 x 0.35 | 1.000 / 0.930 | +0.070 (+0.070 to +0.070) | 212.36 | 1.000: 212.59 | +0.23 ± 0.05 | 0.00 | - |
| noise | plan only | 1.000 / 0.700 | +0.300 (+0.300 to +0.300) | 238.86 | 0.700: 240.50 | +1.73 ± 0.41 | 0.69 | - |
| noise | plan + react 2 x 0.35 | 1.000 / 0.850 | +0.150 (+0.150 to +0.150) | 224.83 | 1.000: 226.15 | +2.09 ± 0.46 | 0.05 | - |
| apex-noise | plan only | 1.000 / 0.775 | +0.225 (+0.225 to +0.225) | 218.28 | 0.775: 221.65 | +2.98 ± 0.29 | 0.30 | - |
| apex-noise | plan + react 3 x 0.35 | 1.000 / 0.930 | +0.070 (+0.000 to +0.070) | 212.75 | 1.000: 212.86 | +0.19 ± 0.06 | 0.00 | - |
| lock1 | plan only | 1.000 / 0.550 | +0.450 (+0.450 to +0.450) | 226.21 | 1.075: 235.09 | +9.46 ± 0.45 | 1.52 | - |
| lock1 | plan + react 1 x 0.35 | 1.000 / 0.650 | +0.350 (+0.350 to +0.450) | 222.03 | 1.000: 223.69 | +2.00 ± 0.24 | 0.00 | - |
| lock6 | plan only | 1.000 / 0.550 | +0.450 (+0.150 to +0.450) | 233.79 | 0.700: 240.93 | +9.22 ± 1.45 | 1.52 | - |
| lock6 | plan + react 1 x 0.35 | 1.000 / 0.650 | +0.350 (+0.350 to +0.450) | 222.03 | 1.000: 223.69 | +2.00 ± 0.24 | 0.00 | - |
| mu0.3 | plan only | 1.000 / 0.280 | +0.720 (+0.720 to +0.720) | 254.21 | 1.000: 270.77 | +17.81 ± 1.04 | 3.47 | m_icy |
| mu0.3 | plan + react 5 x 0.15 | 1.000 / 0.280 | +0.720 (+0.720 to +0.720) | 255.77 | 1.000: 275.00 | +20.53 ± 1.13 | 3.47 | m_icy |
| mu0.7 | plan only | 0.930 / 0.775 | +0.155 (+0.155 to +0.230) | 212.47 | 0.850: 214.65 | +2.62 ± 0.18 | 0.00 | - |
| mu0.7 | plan + react 1 x 0.15 | 1.000 / 0.930 | +0.070 (+0.070 to +0.070) | 210.26 | 1.000: 210.30 | +0.09 ± 0.02 | 0.00 | - |
| positive | plan only | 1.000 / 0.775 | +0.225 (+0.225 to +0.425) | 215.72 | 0.775: 221.96 | +6.23 ± 0.03 | 0.00 | - |
| positive | plan + react 5 x 0.35 | 1.000 / 0.930 | +0.070 (+0.070 to +0.070) | 212.41 | 1.000: 212.81 | +0.35 ± 0.06 | 0.00 | - |
| positive-zone | plan only | 1.000 / 0.465 | +0.535 (+0.535 to +0.535) | 222.23 | 0.700: 240.91 | +19.70 ± 0.54 | 0.05 | - |
| positive-zone | plan + react 1 x 0.35 | 1.000 / 0.550 | +0.450 (+0.450 to +0.450) | 219.87 | 1.000: 223.71 | +3.90 ± 0.17 | 0.00 | - |

Settings:

- **p0** (p_change): `laps5-p0`
- **base** (p_change): `laps5-p0.25`
- **p0.5** (p_change): `laps5-p0.5`
- **p0.75** (p_change): `laps5-p0.75`
- **p1** (p_change (negative control)): `laps5-p1`
- **apex** (onset): `laps5-p0.25-apex`
- **noise** (noise): `laps5-p0.25-noise0.1`
- **apex-noise** (onset x noise): `laps5-p0.25-apex-noise0.1`
- **lock1** (crash cost): `laps5-p0.25-lock1`
- **lock6** (crash cost): `laps5-p0.25-lock6`
- **mu0.3** (grip contrast): `laps5-p0.25-mu0.3`
- **mu0.7** (grip contrast): `laps5-p0.25-mu0.7`
- **positive** (positive control): `laps5-p0-apex-lock6`
- **positive-zone** (positive control, whole-bend ice): `laps5-p0-lock6`

How to read this
- Trust spread = m_dry - m_icy of the best plan: 0 ignores the memory; larger trusts it more.
  The bracket is the range of spreads among plans within two paired standard errors of the best.
- Memory value = the best memory-blind plan (m_dry = m_icy, any level) minus the best plan, both
  re-raced on the confirmation seeds and paired race by race. It is what this family of drivers
  gains from the memory, against the best driver of the same family that ignores it.
- "On grid edge": the optimum sits at the end of the grid, so the true optimum may lie beyond it.
- These drivers plan the speed before the bend; "react" adds braking for ice once it is felt, with
  the grip estimated from the felt shortfall. They are SCRIPTED references, not policies.

