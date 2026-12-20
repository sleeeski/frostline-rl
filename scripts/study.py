"""Train, evaluate and analyse the PPO agents, one experimental setting ("cell") at a time.

    uv run python scripts/study.py train CELL --variants on masked --seeds 0-4 [--iterations 610]
    uv run python scripts/study.py evaluate CELL [--seeds 0-4]
    uv run python scripts/study.py analyse CELL [CELL ...]

Cells are defined in scripts/settings.py. A run lives in runs/ppo/<condition>/<variant>/seed<n>. Test
races are cached in runs/eval/at_p/<cell>/ and reused only for the same code hash and weights.
FROSTLINE_WORKERS sets the process count (default 2).

Metrics (scripts/metrics.py; positive = the memory matters in the expected direction):
    shuffle_cost_per_bend      s per bend, laps 2+: memory shuffled minus memory in place (same
                               weights, same races)
    shuffle_cost_per_race      the same, summed over laps 2+ of a race (s per race)
    trust                      the pooled min-speed measure: min speed in the bend with the shown
                               memory saying "dry" minus saying "icy", same road state, measured with
                               SHUFFLED memory (m/s; > 0 = slows down for "icy"). Crashes dominate it:
                               a crash on an icy bend the memory calls "dry" sets min speed to 0, so
                               it reads negative for a driver that trusts the memory too much.
    uses_memory                per seed: shuffle_cost_per_bend's 95% CI (over that seed's bends) lies
                               above USES_MEMORY_ABOVE
Each is reported with a 95% t interval over training seeds and a verdict against its smallest effect
of interest (SESOI): no meaningful effect (CI inside +-SESOI), supported (CI > 0), opposite (CI < 0),
or inconclusive. See stats.verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

from metrics import USES_MEMORY_ABOVE, race_time, shuffle_cost, trust
from settings import (CELLS, DOCS, EVAL, MEMORY_MODES, NO_MEMORY_FROM, ROOT, TEST_SEEDS, normative_best,
                      run_dir, seeds_arg, trained_seeds, trials)
from stats import ci, verdict

from frostline.rl.evaluate import code_hash, git_sha, run_race, save_results
from frostline.scenario import Condition

OUT = DOCS / "study"
SESOI = {"shuffle_cost_per_bend": 0.1, "shuffle_cost_per_race": 1.0, "trust": 0.3}


# -- training ---------------------------------------------------------------------

def train_command(cell: str, variant: str, seed: int, iterations: int) -> list[str]:
    c = CELLS[cell][0]
    cmd = [sys.executable, str(ROOT / "scripts" / "train_ppo.py"), "--memory", variant, "--seed", str(seed),
           "--iterations", str(iterations), "--out", str(run_dir(cell, variant, seed)), "--laps", str(c.laps),
           "--onset", c.onset, "--ice-mu", str(c.mu), "--recover-s", str(c.recover_s),
           "--obs-noise", str(c.obs_noise)]
    if c.p_change is not None:
        cmd += ["--p-change", str(c.p_change)]
    return cmd


def _train(job) -> str:
    cell, variant, seed, iterations = job
    out = run_dir(cell, variant, seed)
    if (out / "agent.pt").exists():
        return f"{out}: exists, skipped"
    out.mkdir(parents=True, exist_ok=True)
    with open(out.parent / f"train_seed{seed}.txt", "w") as log:
        code = subprocess.call(train_command(cell, variant, seed, iterations), stdout=log,
                               stderr=subprocess.STDOUT, cwd=ROOT)
    return f"{out}: {'done' if code == 0 else f'FAILED ({code})'}"


# -- evaluation -------------------------------------------------------------------

class EvalJob(NamedTuple):
    cell: str
    kind: str               # "ppo", or a scripted reference: "oracle", "normative"
    variant: str | None     # PPO only: "on" or "masked"
    seed: int | None        # PPO only: training seed
    mode: str               # memory mode during the test: "on", "shuffled" or "masked"
    seeds: range            # test seeds


def _weights(run: Path) -> str:
    return hashlib.sha256((run / "agent.pt").read_bytes()).hexdigest()[:16]


def _cached(path: Path, weights: str | None, seeds) -> dict | None:
    if path.exists():
        r = json.loads(path.read_text())
        if r.get("code") == code_hash() and r.get("weights") == weights and r.get("seeds") == list(seeds):
            return r
    return None


def race_at_p(make_agent, cond: Condition, memory: str, seeds) -> dict:
    """One race per test seed, on held-out schedules drawn with the cell's own p."""
    races = [run_race(make_agent(), cond.draw(seed, "eval"), seed, memory)[0] for seed in seeds]
    return {"agent": races[0].agent, "memory": memory, "seeds": list(seeds), "condition": cond.to_dict(),
            "condition_name": cond.name, "git": git_sha(), "races": [r.__dict__ for r in races]}


def _ppo_run(job: EvalJob) -> Path:
    return run_dir(NO_MEMORY_FROM if job.variant == "masked" else job.cell, job.variant, job.seed)


def _identity(job: EvalJob) -> tuple[Path, str]:
    """Where a job's races are cached, and the weights tag that must match for a cache hit."""
    if job.kind == "ppo":
        return EVAL / job.cell / f"{job.variant}_seed{job.seed}_{job.mode}.json", _weights(_ppo_run(job))
    weights = job.kind if job.kind == "oracle" else f"normative-{normative_best(job.cell)}"
    return EVAL / job.cell / f"{job.kind}_{job.mode}.json", weights


def _agent_factory(job: EvalJob):
    """A zero-argument callable that builds a fresh driver for one race (None: nothing to race)."""
    if job.kind == "ppo":
        import torch
        torch.set_num_threads(1)
        from frostline.rl.ppo import PPOPolicy
        name = f"PPO (learned) {job.cell} {job.variant} seed{job.seed}"
        return partial(PPOPolicy.load, _ppo_run(job) / "agent.pt", name=name)
    # scripted references: the ORACLE, and the best hand-tuned trust plan
    from frostline.track import harbour_circuit
    track = harbour_circuit()
    if job.kind == "oracle":
        from frostline.rl.oracle import OracleThrottle
        return partial(OracleThrottle, track, outside=0.70)
    from frostline.rl.baselines import TrustPlanThrottle
    norm = normative_best(job.cell)
    if norm is None:
        return None
    best, (ticks, short) = norm
    return partial(TrustPlanThrottle, track, best["m_dry"], best["m_icy"], react=True,
                   react_ticks=ticks, react_shortfall=short)


def _evaluate(job: EvalJob) -> str:
    path, weights = _identity(job)
    if _cached(path, weights, job.seeds):
        return f"{path.name}: cached"
    make = _agent_factory(job)
    if make is None:
        return f"{job.cell}: no normative result yet, skipped"
    r = race_at_p(make, CELLS[job.cell][0], job.mode, job.seeds)
    r["code"], r["weights"], r["cell"] = code_hash(), weights, job.cell
    save_results(r, path)
    return f"{path.name}: done"


def evaluation_jobs(cells: list[str], train_seeds: list[int] | None, seeds) -> list[EvalJob]:
    jobs = []
    for c in cells:
        jobs.append(EvalJob(c, "oracle", None, None, "on", seeds))
        jobs += [EvalJob(c, "normative", None, None, m, seeds) for m in ("on", "shuffled")]
        for s in trained_seeds(c, "on"):
            if train_seeds is None or s in train_seeds:
                jobs += [EvalJob(c, "ppo", "on", s, m, seeds) for m in MEMORY_MODES]
        no_memory = CELLS[NO_MEMORY_FROM][0]
        if replace(CELLS[c][0], p_change=no_memory.p_change) == no_memory:     # differs from base in p only
            jobs += [EvalJob(c, "ppo", "masked", s, "masked", seeds) for s in trained_seeds(NO_MEMORY_FROM, "masked")]
    return jobs


# -- analysis ---------------------------------------------------------------------

def _memory_run(cell: str, seed: int) -> dict | None:
    on, shuffled = trials(cell, f"on_seed{seed}_on"), trials(cell, f"on_seed{seed}_shuffled")
    if on is None or shuffled is None:
        return None
    return {"seed": seed, **shuffle_cost(on, shuffled), "trust": trust(shuffled), "race_time": race_time(on)}


def _masked_run(cell: str, seed: int) -> dict | None:
    r = trials(cell, f"masked_seed{seed}_masked")
    if r is None:
        return None
    return {"seed": seed, "race_time": race_time(r)}


def _signed(x, digits: int = 3) -> str:
    return "-" if x is None else f"{x:+.{digits}f}"


def analyse(cell: str) -> tuple[str, dict]:
    mem = [r for s in trained_seeds(cell, "on") if (r := _memory_run(cell, s))]
    nomem = [r for s in trained_seeds(NO_MEMORY_FROM, "masked") if (r := _masked_run(cell, s))]
    cond, factor = CELLS[cell]
    res = {"cell": cell, "condition": cond.to_dict(), "memory_runs": mem, "masked_runs": nomem}
    tests = {m: ci([r[m] for r in mem]) for m in ("shuffle_cost_per_bend", "shuffle_cost_per_race", "trust")}
    lines = [f"## {cell}: `{cond.name}` ({factor})", "",
             f"{len(mem)} memory-trained and {len(nomem)} masked-trained seeds evaluated.", "",
             "| Metric | Mean | 95% CI (over seeds) | SESOI | Verdict |", "|---|---|---|---|---|"]
    for m, iv in tests.items():
        v = verdict(iv, SESOI[m])
        res[m] = {"interval": iv, "verdict": v}
        lines.append(f"| {m} | {'-' if iv is None else f'{iv[0]:+.3f}'} | "
                     f"{'-' if iv is None else f'{iv[1]:+.3f} to {iv[2]:+.3f}'} | {SESOI[m]} | {v} |")
    k, n = sum(r["uses_memory"] for r in mem), len(mem)
    res["seeds_using_memory"] = (k, n)
    lines += ["", f"Uses memory: {k} of {n} memory seeds have a shuffle cost per bend whose CI is above "
              f"{USES_MEMORY_ABOVE} s.", ""]
    norm_on, norm_sh = trials(cell, "normative_on"), trials(cell, "normative_shuffled")
    if norm_on and norm_sh:
        nr = {**shuffle_cost(norm_on, norm_sh), "trust": trust(norm_sh)}
        res["normative"] = nr
        lines += [f"Best hand-tuned driver: shuffle cost {nr['shuffle_cost_per_bend']:+.3f} s per bend, "
                  f"{nr['shuffle_cost_per_race']:+.2f} s per race, trust {nr['trust'] or float('nan'):+.2f} m/s.", ""]
    lines += ["| Seed | Shuffle cost (s/bend) | Shuffle cost (s/race) | Uses memory | Trust (m/s) | Race time (s) |",
              "|---|---|---|---|---|---|"]
    for r in mem:
        lines.append(f"| {r['seed']} | {_signed(r['shuffle_cost_per_bend'])} | {_signed(r['shuffle_cost_per_race'], 2)} | "
                     f"{'yes' if r['uses_memory'] else 'no'} | {_signed(r['trust'], 2)} | "
                     f"{'-' if r['race_time'] is None else format(r['race_time'], '.1f')} |")
    return "\n".join(lines) + "\n", res


NOTES = """
How to read this: see the docstring of scripts/study.py. Intervals are over training seeds (the unit
of evidence). All metrics here are within-policy and paired. "trust" is the measure planned first:
a crash on an icy bend the memory calls "dry" sets the minimum speed to 0, so it reads negative for a
driver that trusts the memory too much. The README's slide-off comparison is the cleaner version. Comparisons between agents trained
with and without memory are in docs/results/results.md. Held-out test races only.
"""


# -- command line -----------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("cells", nargs="+", choices=CELLS)
    t.add_argument("--variants", nargs="+", default=["on", "masked"], choices=["on", "masked"])
    t.add_argument("--seeds", type=seeds_arg, default=seeds_arg("0-4"))
    t.add_argument("--iterations", type=int, default=610)
    e = sub.add_parser("evaluate")
    e.add_argument("cells", nargs="+", choices=CELLS)
    e.add_argument("--seeds", type=seeds_arg, default=None, help="training seeds (default: all found)")
    e.add_argument("--test-seeds", type=int, default=len(TEST_SEEDS), help="first N test seeds (smoke tests)")
    a = sub.add_parser("analyse")
    a.add_argument("cells", nargs="+", choices=CELLS)
    args = p.parse_args(argv)
    workers = int(os.environ.get("FROSTLINE_WORKERS", "2"))

    if args.cmd == "train":
        jobs = [(c, v, s, args.iterations) for c in args.cells for v in args.variants for s in args.seeds]
        with Pool(workers) as pool:
            for msg in pool.imap_unordered(_train, jobs):
                print(msg, flush=True)
    elif args.cmd == "evaluate":
        jobs = evaluation_jobs(args.cells, args.seeds, TEST_SEEDS[:args.test_seeds])
        print(f"{len(jobs)} evaluation jobs, {workers} workers", flush=True)
        with Pool(workers) as pool:
            for msg in pool.imap_unordered(_evaluate, jobs):
                print(msg, flush=True)
    elif args.cmd == "analyse":
        OUT.mkdir(parents=True, exist_ok=True)
        for c in args.cells:
            text, res = analyse(c)
            (OUT / f"{c}.md").write_text(f"# Setting: {c}\n\n" + text + NOTES)
            (OUT / f"{c}.json").write_text(json.dumps(res, indent=1) + "\n")
            print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
