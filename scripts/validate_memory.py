"""Offline validation of the grip-memory proxy on labelled traces.

Scripted throttle drivers of different aggression (and with random throttle
noise) race random training schedules in ThrottleEnv. For every lap and bend we
record what the proxy gathered that lap and label it with the true grip, read
from the scenario (evaluation only; the proxy never sees it).

    uv run python scripts/validate_memory.py   # docs/results/memory_validation.*, rows in runs/

Questions answered:
  coverage   how often a lap through a bend is informative at all
  separation does evidence on icy laps exceed evidence on dry laps (AUC, threshold)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from frostline.controller import PursuitDriver
from frostline.rl.memory import MIN_TICKS
from frostline.rl.throttle import ThrottleEnv
from frostline.scenario import random_scenario

SENSOR_NOISE = (0.01, 0.02, 0.05)
THRESHOLD = 0.05            # evidence above this reads as "slippery"
OUT = Path(__file__).resolve().parents[1] / "docs" / "results"
RUNS = Path(__file__).resolve().parents[1] / "runs"


class ScriptedThrottle:
    """Pursuit speed plan for an assumed grip, quantised to brake/coast/accelerate,
    with a chance of a random action at each decision."""

    def __init__(self, track, mu: float, noise: float, rng):
        self.plan = PursuitDriver(track, mu_assumed=mu)
        self.noise, self.rng = noise, rng
        self.name = f"plan mu {mu:.2f}" + (f", {noise:.0%} random" if noise else "")

    def act(self, world) -> int:
        if self.noise and self.rng.random() < self.noise:
            return int(self.rng.integers(3))
        d = self.plan.demand(world._speed, world._s)
        return 0 if d < -0.33 else 2 if d > 0.33 else 1


def traces(driver, seeds, noise=0.0):
    """Rows of (driver, seed, lap, bend, ticks, evidence or None, true mu)."""
    rows = []
    for seed in seeds:
        env = ThrottleEnv(random_scenario(seed, obs_noise=noise), seed)
        env.reset(seed=seed)
        sc, mem = env._world.scenario, env.memory
        lap_rows = []
        end_lap = mem.end_lap

        def capture():
            lap = len(lap_rows) // len(mem.names) + 1
            for i, (a, b) in enumerate(mem.bounds):
                n = mem._ticks[i]
                lap_rows.append((driver.name, seed, lap, mem.names[i], n,
                                 mem._sum[i] / n if n >= MIN_TICKS else None,
                                 sc.mu_at((a + b) / 2, lap)))
            end_lap()
        mem.end_lap = capture
        done = False
        while not done:
            _, _, term, trunc, _ = env.step(driver.act(env._world))
            done = term or trunc
        rows += lap_rows
    return rows


def auc(pos, neg) -> float:
    if not pos or not neg:
        return float("nan")
    pos, neg = np.asarray(pos), np.asarray(neg)
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def summarise(rows):
    icy = [r for r in rows if r[6] < 1.0]
    dry = [r for r in rows if r[6] >= 1.0]
    ev_icy = [r[5] for r in icy if r[5] is not None]
    ev_dry = [r[5] for r in dry if r[5] is not None]
    correct = sum(e > THRESHOLD for e in ev_icy) + sum(e <= THRESHOLD for e in ev_dry)
    informative = len(ev_icy) + len(ev_dry)
    return {
        "lap_bends": len(rows),
        "coverage_icy": len(ev_icy) / max(len(icy), 1),
        "coverage_dry": len(ev_dry) / max(len(dry), 1),
        "auc": auc(ev_icy, ev_dry),
        "accuracy_at_threshold": correct / max(informative, 1),
        "dry_evidence_p50_p99_max": [float(np.percentile(ev_dry, q)) for q in (50, 99, 100)] if ev_dry else None,
        "icy_evidence_min_p1_p50": [float(min(ev_icy)), float(np.percentile(ev_icy, 1)),
                                    float(np.percentile(ev_icy, 50))] if ev_icy else None,
    }


def main(n_seeds: int = 12) -> int:
    rng = np.random.default_rng(2026)
    from frostline.track import harbour_circuit
    track = harbour_circuit()
    drivers = [ScriptedThrottle(track, mu, noise, rng)
               for mu in (0.5, 0.6, 0.7, 0.85, 1.0) for noise in (0.0, 0.2)]
    seeds = range(1000, 1000 + n_seeds)         # training-pool schedules
    report, all_rows = {}, []
    for d in drivers:
        rows = traces(d, seeds)
        all_rows += rows
        report[d.name] = summarise(rows)
    report["all drivers, clean sensors"] = summarise(all_rows)
    # Sensor noise, in the env's scaled units: 0.02 is 0.3 m/s^2 on accel_long,
    # 0.2 m/s^2 on accel_lat and 0.5 m/s on speed, per tick.
    for sigma in SENSOR_NOISE:
        rows = []
        for d in drivers[::2]:
            rows += [(f"{r[0]}, noise {sigma}",) + r[1:] for r in traces(d, seeds, sigma)]
        all_rows += rows
        report[f"all drivers, sensor noise {sigma}"] = summarise(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "memory_validation.json").write_text(json.dumps(
        {"threshold": THRESHOLD, "seeds": list(seeds), "summary": report}, indent=1) + "\n")
    RUNS.mkdir(parents=True, exist_ok=True)     # every labelled row, not in git
    (RUNS / "memory_validation_rows.json").write_text(json.dumps(
        [dict(zip(("driver", "seed", "lap", "bend", "informative_ticks", "evidence", "mu"), r))
         for r in all_rows]) + "\n")
    lines = ["| Driver | Icy laps informative | Dry laps informative | AUC | Accuracy at 0.05 | "
             "Dry evidence p99 / max | Icy evidence min |", "|---|---|---|---|---|---|---|"]
    for name, s in report.items():
        dry = s["dry_evidence_p50_p99_max"]
        icy = s["icy_evidence_min_p1_p50"]
        lines.append(f"| {name} | {s['coverage_icy']:.0%} | {s['coverage_dry']:.0%} | {s['auc']:.3f} | "
                     f"{s['accuracy_at_threshold']:.1%} | "
                     f"{f'{dry[1]:.3f} / {dry[2]:.3f}' if dry else '-'} | {f'{icy[0]:.3f}' if icy else '-'} |")
    table = "\n".join(lines)
    (OUT / "memory_validation.md").write_text(table + "\n")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main(*map(int, sys.argv[1:])))
