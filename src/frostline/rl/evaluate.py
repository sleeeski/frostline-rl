"""Paired, counterbalanced evaluation on held-out schedules.

For every evaluation seed, four races are run from the same start:
    stable / shift       identical laps 1-2, different ice on the last lap
    forward / reverse    the change A -> B and its mirror B -> A
Schedules come from the held-out ``eval`` pool, whose bend pairs never occur in
training. The policy never sees the schedule; the evaluator reads it to label
the results.

    results = evaluate(lambda: MyAgent(), seeds=EVAL_SEEDS, memory="on")
    save_results(results, "runs/eval/my_agent")

Per race: completion, timeout, total time (recoveries included), excursions,
recoveries, lap times, and per lap and bend: sector time, approach speed,
braking onset, minimum speed in the bend, time from first ice contact to
braking, and the memory entry shown. Per pair: the last-lap sector time
of the bends that changed, shift minus stable ("shift-lap delta").
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..contracts import EV_RECOVER, PHYSICS_HZ
from ..recording import Recording
from ..scenario import Condition, Scenario
from .throttle import ThrottleEnv

EVAL_SEEDS = tuple(range(100, 132))     # held out from training by convention, and eval pool
VALIDATION_SEEDS = tuple(range(200, 264))   # train pool: for any choice a study must make, so that
                                            # EVAL_SEEDS are never used to tune
CONFIRM_SEEDS = tuple(range(300, 364))      # train pool, never used to choose: re-measures what was
                                            # chosen on VALIDATION_SEEDS, free of selection bias
BRAKE_DEMAND = -0.25                    # demand at or below this counts as braking, so the
                                        # small corrections of a continuous driver do not
APPROACH_M = 30.0                       # a bend's sector starts this far before its zone
BRAKE_WINDOW_M = 60.0                   # braking onset is searched from here on, but never
                                        # before the end of the previous bend's zone


@dataclass
class Race:
    agent: str
    memory: str
    seed: int
    kind: str
    reverse: bool
    scenario: str
    finished: bool
    timed_out: bool
    seconds: float
    excursions: int
    recoveries: int
    lap_seconds: list[float]
    bends: list[dict] = field(default_factory=list)       # one row per lap and bend


def run_race(agent, scenario: Scenario, seed: int, memory: str = "on",
             record: bool = False) -> tuple[Race, Recording | None, list]:
    env = ThrottleEnv(scenario, seed, memory=memory)
    obs, _ = env.reset(seed=seed)
    recorder = env.record(agent.name)
    if hasattr(agent, "bind_scenario"):       # ORACLE reference drivers only (rl/oracle.py)
        agent.bind_scenario(scenario)
    agent.reset()
    while True:
        a = agent.act(obs, env._world.snapshot)
        if isinstance(a, (float, np.floating)):
            obs, _, term, trunc, _ = env.step_demand(a)
        else:
            obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    rec = recorder.finish()
    race = measure(rec, env.memory_tables, env.memory.names, env.memory.bounds,
                   agent.name, memory, seed, env.track.length)
    return race, (rec if record else None), env.memory_tables


def measure(rec: Recording, tables, names, bounds, agent: str, memory: str, seed: int,
            length: float) -> Race:
    snaps, sc = rec.snapshots, rec.scenario
    end = snaps[-1]
    progress = np.array([s.progress for s in snaps])
    speed = np.array([s.speed for s in snaps])
    demand = np.concatenate(([0.0], rec.actions[:, 1]))     # command leading INTO each tick
    locked = np.array([s.recovering for s in snaps])
    reached = np.maximum.accumulate(progress)

    def first(at: float) -> int | None:
        k = int(np.searchsorted(reached, at))
        return k if k < len(snaps) else None

    kind = "shift" if "shift" in sc.name else "stable" if "stable" in sc.name else "-"
    race = Race(agent, memory, seed, kind, "reverse" in sc.name, sc.name, end.finished,
                end.timed_out, end.elapsed_ticks / PHYSICS_HZ, end.excursions,
                sum(EV_RECOVER in s.events for s in snaps),
                [s.last_lap_ticks / PHYSICS_HZ for s in snaps if "lap" in s.events])
    for lap in range(1, sc.laps + 1):
        base = (lap - 1) * length
        shown = tables[lap - 1] if lap - 1 < len(tables) else None
        for i, (name, (a, b)) in enumerate(zip(names, bounds)):
            k0, k_in, k1 = first(base + a - APPROACH_M), first(base + a), first(base + b)
            onset = None
            prev_end = bounds[i - 1][1] - (length if i == 0 else 0.0)
            w0 = first(base + max(a - BRAKE_WINDOW_M, prev_end))      # not the previous bend's braking
            if w0 is not None:
                stop = k1 if k1 is not None else len(snaps)
                for k in range(w0 + 1, stop):
                    if demand[k] <= BRAKE_DEMAND and not locked[k]:
                        onset = round(a - snaps[k].s if abs(snaps[k].s - a) < length / 2
                                      else a - (snaps[k].s - length), 2)
                        break
            # ice on this lap and bend (the evaluator may read the schedule; the policy never does)
            patch = next((p for p in sc.patches if p.name == name and lap in p.laps), None)
            to_brake = None
            if patch is not None:
                k_ice = first(base + patch.s_start)
                if k_ice is not None:
                    stop = k1 if k1 is not None else len(snaps)
                    k = next((k for k in range(k_ice, stop) if demand[k] <= BRAKE_DEMAND and not locked[k]), None)
                    to_brake = None if k is None else round((k - k_ice) / PHYSICS_HZ, 4)
            min_speed = None
            if k_in is not None:
                stop = k1 if k1 is not None else len(snaps)
                if stop > k_in:
                    min_speed = round(float(speed[k_in:stop].min()), 3)
            recovered = 0
            if k0 is not None:
                stop = k1 if k1 is not None else len(snaps)
                recovered = sum(EV_RECOVER in snaps[k].events for k in range(k0, stop))
            race.bends.append({
                "lap": lap, "bend": name, "icy": sc.mu_at((a + b) / 2, lap) < 1.0,
                "sector_s": None if k0 is None or k1 is None else (k1 - k0) / PHYSICS_HZ,
                "approach_speed": None if k_in is None else round(float(speed[k_in]), 3),
                "braking_onset_m": onset,       # metres before the zone start (< 0: inside)
                "min_speed": min_speed,         # slowest point inside the zone (m/s)
                "ice_to_brake_s": to_brake,     # icy bend only: first ice contact to first braking
                "recoveries": recovered,
                "evidence": None if shown is None else round(shown[0][i], 4),
                "valid": None if shown is None else bool(shown[1][i]),
            })
    return race


def _changed(sc: Scenario) -> tuple[set[str], set[str]]:
    """(bends icy before the last lap, bends icy on the last lap)."""
    before = {p.name for p in sc.patches if 1 in p.laps}
    last = {p.name for p in sc.patches if sc.laps in p.laps}
    return before, last


def evaluate(make_agent: Callable[[], object], seeds=EVAL_SEEDS, memory: str = "on",
             split: str = "eval", laps: int = 3, condition: Condition | None = None) -> dict:
    """Paired stable/shift races, forward and reversed, for every seed. ``condition`` sets
    the knobs of the schedules; by default the original study."""
    condition = condition or Condition(laps=laps)
    races, pairs = [], []
    for seed in seeds:
        for reverse in (False, True):
            stable = condition.draw(seed, split, "stable", reverse)
            shift = condition.draw(seed, split, "shift", reverse)
            r_stable, _, _ = run_race(make_agent(), stable, seed, memory)
            r_shift, _, _ = run_race(make_agent(), shift, seed, memory)
            races += [r_stable, r_shift]
            pairs.append(pair_delta(r_stable, r_shift, stable, shift))
    return {"agent": races[0].agent, "memory": memory, "split": split, "seeds": list(seeds),
            "condition": condition.to_dict(), "condition_name": condition.name,
            "git": git_sha(), "code": code_hash(), "summary": summarise(races, pairs),
            "races": [r.__dict__ for r in races], "pairs": pairs}


def pair_delta(r_stable: Race, r_shift: Race, stable: Scenario, shift: Scenario) -> dict:
    """Last-lap sector time, shift minus stable, for the bends the change hit:
    ``newly_icy`` (dry in stable, icy in shift) and ``thawed`` (the reverse)."""
    a, _ = _changed(stable)
    _, b = _changed(shift)
    last = stable.laps

    def total(race: Race, bends: set[str]):
        xs = [r["sector_s"] for r in race.bends if r["lap"] == last and r["bend"] in bends]
        return None if any(x is None for x in xs) else sum(xs)

    def diff(bends):
        s, t = total(r_stable, bends), total(r_shift, bends)
        return None if s is None or t is None else round(t - s, 4)
    return {"seed": r_stable.seed, "reverse": r_stable.reverse, "thawed": sorted(a), "newly_icy": sorted(b),
            "newly_icy_delta_s": diff(b), "thawed_delta_s": diff(a),
            "total_delta_s": round(r_shift.seconds - r_stable.seconds, 4)}


def _stats(xs) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 3), "sd": round(sd, 3),
            "se": round(sd / math.sqrt(len(xs)), 3), "min": round(min(xs), 3), "max": round(max(xs), 3)}


def summarise(races: list[Race], pairs: list[dict]) -> dict:
    out = {}
    for kind in ("stable", "shift"):
        rs = [r for r in races if r.kind == kind]
        out[kind] = {"races": len(rs), "finished": sum(r.finished for r in rs),
                     "timeouts": sum(r.timed_out for r in rs),
                     "seconds_finished": _stats([r.seconds for r in rs if r.finished]),
                     "last_lap_s": _stats([r.lap_seconds[-1] for r in rs if r.finished]),
                     "excursions": _stats([r.excursions for r in rs]),
                     "recoveries": _stats([r.recoveries for r in rs])}
    out["newly_icy_delta_s"] = _stats([p["newly_icy_delta_s"] for p in pairs])
    out["thawed_delta_s"] = _stats([p["thawed_delta_s"] for p in pairs])
    out["total_delta_s"] = _stats([p["total_delta_s"] for p in pairs])
    return out


def git_sha() -> str:
    """Short SHA of HEAD, with "-dirty" when tracked files have uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    try:
        sha = git("rev-parse", "--short", "HEAD")
        return sha + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code_hash(learned: bool = True) -> str:
    """Hash of every source file a race result depends on (simulation, steering, memory,
    observation, policies, measurement). Presentation code is left out, and with
    learned=False so is the PPO code, which scripted drivers never run. Two results with
    the same hash and the same agent came from the same evaluation code, committed or not."""
    root = Path(__file__).resolve().parents[1]
    skip = {"app.py", "cli.py", "headless.py", "sound.py", "report.py"}     # report.py: tables only
    if not learned:
        skip.add("ppo.py")
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if rel.parts[0] == "render" or rel.name in skip:
            continue
        h.update(str(rel).encode() + b"\0" + path.read_bytes())
    return h.hexdigest()[:16]


def save_results(results: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1) + "\n")
    return path
