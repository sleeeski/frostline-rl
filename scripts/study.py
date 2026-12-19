"""Train, evaluate and analyse the PPO agents, one experimental setting ("cell") at a time.

    uv run python scripts/study.py train CELL --variants on masked --seeds 0-4 [--iterations 610]
    uv run python scripts/study.py evaluate CELL [--seeds 0-4]
    uv run python scripts/study.py analyse CELL [CELL ...]

Cells are defined in CELLS below (shared with scripts/normative_sweep.py). A run lives in
runs/ppo/<condition>/<variant>/seed<n>. Test races are cached in runs/eval/at_p/<cell>/ and reused
only for the same code hash and weights. FROSTLINE_WORKERS sets the process count (default 2).

Metrics (positive = the memory matters in the expected direction):
    R        s per bend, laps 2+: memory shuffled minus memory on (same weights, same races)
    R_lap    the same, summed over laps 2+ of a race (s per race)
    trust    min speed in the bend with the shown memory saying "dry" minus saying "icy", same road
             state, measured with SHUFFLED memory so the shown value is independent of which bend
             it is (m/s; > 0 = slows down for "icy")
    V        masked-trained minus memory-trained, laps 2+ time with lap-1 skill removed (s per race)
    use      R's 95% CI (over the races of one seed) lies above USE_R
Each is reported with a 95% t interval over training seeds and a verdict against its smallest effect
of interest (SESOI): supported (CI > 0), opposite (CI < 0), no meaningful effect (CI inside
+-SESOI), or inconclusive (add seeds, up to MAX_SEEDS).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

from frostline.rl.evaluate import code_hash, git_sha, run_race, save_results
from frostline.scenario import Condition

ROOT = Path(__file__).resolve().parents[1]
PPO, EVAL = ROOT / "runs" / "ppo", ROOT / "runs" / "eval" / "at_p"
OUT = ROOT / "docs" / "results" / "study"

BASE = dict(laps=5, p_change=0.25)
CELLS = {       # name: (condition, the factor it belongs to)
    "original": (Condition(), "reference: the original study"),
    "p0": (Condition(laps=5, p_change=0.0), "p_change"),
    "base": (Condition(**BASE), "p_change"),
    "p0.5": (Condition(laps=5, p_change=0.5), "p_change"),
    "p0.75": (Condition(laps=5, p_change=0.75), "p_change"),
    "p1": (Condition(laps=5, p_change=1.0), "p_change (negative control)"),
    "early": (Condition(**BASE, onset="early"), "onset"),
    "apex": (Condition(**BASE, onset="apex"), "onset"),
    "noise": (Condition(**BASE, obs_noise=0.1), "noise"),
    "early-noise": (Condition(**BASE, onset="early", obs_noise=0.1), "onset x noise"),
    "apex-noise": (Condition(**BASE, onset="apex", obs_noise=0.1), "onset x noise"),
    "lock1": (Condition(**BASE, recover_s=1.0), "crash cost"),
    "lock6": (Condition(**BASE, recover_s=6.0), "crash cost"),
    "mu0.3": (Condition(**BASE, mu=0.3), "grip contrast"),
    "mu0.7": (Condition(**BASE, mu=0.7), "grip contrast"),
    "positive": (Condition(laps=5, p_change=0.0, onset="apex", recover_s=6.0), "positive control"),
    "positive-zone": (Condition(laps=5, p_change=0.0, recover_s=6.0),
                      "positive control, whole-bend ice"),
}
SESOI = {"R": 0.1, "R_lap": 1.0, "trust": 0.3, "V": 2.0}
USE_R = 0.1             # s per bend: a seed "uses" the memory when R's CI is above this
MAX_SEEDS = 15
ICY_EVIDENCE = 0.2
MEMORY_MODES = ("on", "shuffled")     # tested on memory-trained runs
# Test races: the held-out pool of bend pairs, drawn at each cell's own p. These seeds are used for
# nothing else (training draws from the training pool; tuning used VALIDATION/CONFIRM_SEEDS).
TEST_SEEDS = range(1000, 1128)
NO_MEMORY_FROM = "base"     # masked-trained runs: without memory a policy cannot tell p apart, so
                            # the base runs serve as the no-memory agents in every p cell


# -- runs -------------------------------------------------------------------------

def run_dir(cell: str, variant: str, seed: int) -> Path:
    cond = CELLS[cell][0]
    base = PPO if cond == Condition() else PPO / cond.name
    return base / variant / f"seed{seed}"


def seeds_arg(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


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


def _evaluate(job) -> str:
    cell, kind, variant, seed, mode, seeds = job
    cond = CELLS[cell][0]
    if kind == "ppo":
        run = run_dir(NO_MEMORY_FROM if variant == "masked" else cell, variant, seed)
        weights = _weights(run)
        path = EVAL / cell / f"{variant}_seed{seed}_{mode}.json"
        if _cached(path, weights, seeds):
            return f"{path.name}: cached"
        import torch
        torch.set_num_threads(1)
        from frostline.rl.ppo import PPOPolicy
        name = f"PPO (learned) {cell} {variant} seed{seed}"
        r = race_at_p(lambda: PPOPolicy.load(run / "agent.pt", name=name), cond, mode, seeds)
    else:       # scripted references: the ORACLE, and the best hand-tuned trust plan
        weights = kind if kind == "oracle" else f"normative-{normative_best(cell)}"
        path = EVAL / cell / f"{kind}_{mode}.json"
        if _cached(path, weights, seeds):
            return f"{path.name}: cached"
        from frostline.track import harbour_circuit
        track = harbour_circuit()
        if kind == "oracle":
            from frostline.rl.oracle import OracleThrottle
            make = lambda: OracleThrottle(track, outside=0.70)      # noqa: E731
        else:
            from frostline.rl.baselines import TrustPlanThrottle
            norm = normative_best(cell)
            if norm is None:
                return f"{cell}: no normative result yet, skipped"
            best, (ticks, short) = norm
            make = lambda: TrustPlanThrottle(track, best["m_dry"], best["m_icy"], react=True,  # noqa: E731
                                             react_ticks=ticks, react_shortfall=short)
        r = race_at_p(make, cond, mode, seeds)
    r["code"], r["weights"], r["cell"] = code_hash(), weights, cell
    save_results(r, path)
    return f"{path.name}: done"


def normative_best(cell: str) -> tuple[dict, tuple] | None:
    path = ROOT / "docs" / "results" / "normative_summary.json"
    if not path.exists():
        return None
    for s in json.loads(path.read_text()):
        if s["cell"] == cell:
            return s["react"]["best"], tuple(s["react_setting"])
    return None


def trials(cell: str, name: str) -> dict | None:
    path = EVAL / cell / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


# -- statistics -------------------------------------------------------------------

_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
         10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df: int) -> float:
    if df in _T975:
        return _T975[df]
    return next((_T975[k] for k in sorted(_T975) if k >= df), 1.96)


def ci(xs: list[float]) -> tuple[float, float, float] | None:
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if len(xs) < 2:
        return None
    m, se = statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))
    return m, m - t975(len(xs) - 1) * se, m + t975(len(xs) - 1) * se


def welch(a: list[float], b: list[float]) -> tuple[float, float, float] | None:
    """mean(a) - mean(b) with a Welch 95% interval."""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else len(a) + len(b) - 2
    m = statistics.fmean(a) - statistics.fmean(b)
    t = t975(max(1, int(df)))
    return m, m - t * se, m + t * se


def verdict(interval, sesoi: float) -> str:
    if interval is None:
        return "not enough seeds"
    _, lo, hi = interval
    if lo > 0:
        return "supported" + (" (above SESOI)" if lo > sesoi else "")
    if hi < 0:
        return "opposite direction"
    if -sesoi < lo and hi < sesoi:
        return "no meaningful effect"
    return "inconclusive: add seeds"


# -- per-seed metrics -------------------------------------------------------------

def _bend_pairs(a: dict, b: dict):
    for ra, rb in zip(a["races"], b["races"]):
        assert (ra["seed"], ra["scenario"]) == (rb["seed"], rb["scenario"])
        for ba, bb in zip(ra["bends"], rb["bends"]):
            if ba["lap"] >= 2 and ba["sector_s"] is not None and bb["sector_s"] is not None:
                yield ra, ba, bb


def reliance(on: dict, shuffled: dict) -> dict:
    per_bend, per_race = [], {}
    for ra, ba, bb in _bend_pairs(on, shuffled):
        d = bb["sector_s"] - ba["sector_s"]
        per_bend.append(d)
        k = (ra["seed"], ra["scenario"])
        per_race[k] = per_race.get(k, 0.0) + d
    r = ci(per_bend)
    return {"R": statistics.fmean(per_bend), "R_lap": statistics.fmean(per_race.values()),
            "uses": bool(r and r[1] > USE_R)}


def trust(shuffled: dict) -> float | None:
    """min speed with the shown memory "dry" minus "icy", per road state, averaged over road states."""
    by = {}
    for r in shuffled["races"]:
        for b in r["bends"]:
            if b["lap"] >= 2 and b["valid"] and b.get("min_speed") is not None:
                by.setdefault((b["icy"], b["evidence"] > ICY_EVIDENCE), []).append(b["min_speed"])
    diffs = [statistics.fmean(by[(road, False)]) - statistics.fmean(by[(road, True)])
             for road in (False, True) if by.get((road, False)) and by.get((road, True))]
    return statistics.fmean(diffs) if diffs else None


def skill_adjusted(r: dict) -> float:
    """Laps 2+ time minus (laps - 1) x lap-1 time, averaged over finished races (lower = better)."""
    xs = [sum(x["lap_seconds"][1:]) - (len(x["lap_seconds"]) - 1) * x["lap_seconds"][0]
          for x in r["races"] if x["finished"]]
    return statistics.fmean(xs)


def analyse(cell: str) -> tuple[str, dict]:
    mem, nomem = [], []
    for run in sorted((run_dir(cell, "on", 0).parent).glob("seed*/agent.pt")):
        s = int(run.parent.name[4:])
        on, sh = trials(cell, f"on_seed{s}_on"), trials(cell, f"on_seed{s}_shuffled")
        if on is None or sh is None:
            continue
        row = {"seed": s, **reliance(on, sh), "trust": trust(sh),
               "total": statistics.fmean(x["seconds"] for x in on["races"]),
               "adj": skill_adjusted(on)}
        mem.append(row)
    for run in sorted((run_dir(NO_MEMORY_FROM, "masked", 0).parent).glob("seed*/agent.pt")):
        s = int(run.parent.name[4:])
        r = trials(cell, f"masked_seed{s}_masked")
        if r is not None:
            nomem.append({"seed": s, "adj": skill_adjusted(r),
                          "total": statistics.fmean(x["seconds"] for x in r["races"])})
    res = {"cell": cell, "condition": CELLS[cell][0].to_dict(), "memory_runs": mem, "masked_runs": nomem}
    lines = [f"## {cell}: `{CELLS[cell][0].name}` ({CELLS[cell][1]})", "",
             f"{len(mem)} memory-trained and {len(nomem)} masked-trained seeds evaluated.", "",
             "| Metric | Mean | 95% CI (over seeds) | SESOI | Verdict |", "|---|---|---|---|---|"]
    tests = {}
    for m in ("R", "R_lap", "trust"):
        tests[m] = ci([r[m] for r in mem])
    tests["V"] = welch([r["adj"] for r in nomem], [r["adj"] for r in mem])
    for m, iv in tests.items():
        v = verdict(iv, SESOI[m])
        res[m] = {"interval": iv, "verdict": v}
        lines.append(f"| {m} | {'-' if iv is None else f'{iv[0]:+.3f}'} | "
                     f"{'-' if iv is None else f'{iv[1]:+.3f} to {iv[2]:+.3f}'} | {SESOI[m]} | {v} |")
    k, n = sum(r["uses"] for r in mem), len(mem)
    res["use_rate"] = (k, n)
    lines += ["", f"Use rate: {k} of {n} memory seeds have R's CI above {USE_R} s per bend.", ""]
    norm_on, norm_sh = trials(cell, "normative_on"), trials(cell, "normative_shuffled")
    if norm_on and norm_sh:
        nr = reliance(norm_on, norm_sh)
        res["normative"] = {**nr, "trust": trust(norm_sh)}
        lines.append(f"Best hand-tuned driver: R {nr['R']:+.3f} s per bend, "
                     f"R_lap {nr['R_lap']:+.2f} s, trust {res['normative']['trust'] or float('nan'):+.2f} m/s.")
        lines.append("")
    lines += ["| Seed | R (s/bend) | R_lap (s) | Uses memory | Trust (m/s) | Race time (s) |",
              "|---|---|---|---|---|---|"]
    for r in mem:
        f = lambda x, d=3: "-" if x is None else f"{x:+.{d}f}"    # noqa: E731
        lines.append(f"| {r['seed']} | {f(r['R'])} | {f(r['R_lap'], 2)} | {'yes' if r['uses'] else 'no'} | "
                     f"{f(r['trust'], 2)} | {'-' if r['total'] is None else format(r['total'], '.1f')} |")
    return "\n".join(lines) + "\n", res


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
        seeds = TEST_SEEDS[:args.test_seeds]
        jobs = []
        for c in args.cells:
            jobs += [(c, "oracle", None, None, "on", seeds)]
            jobs += [(c, "normative", None, None, m, seeds) for m in ("on", "shuffled")]
            for run in sorted(run_dir(c, "on", 0).parent.glob("seed*/agent.pt")):
                s = int(run.parent.name[4:])
                if args.seeds is None or s in args.seeds:
                    jobs += [(c, "ppo", "on", s, m, seeds) for m in MEMORY_MODES]
            if replace(CELLS[c][0], p_change=CELLS[NO_MEMORY_FROM][0].p_change) == CELLS[NO_MEMORY_FROM][0]:
                for run in sorted(run_dir(NO_MEMORY_FROM, "masked", 0).parent.glob("seed*/agent.pt")):
                    jobs += [(c, "ppo", "masked", int(run.parent.name[4:]), "masked", seeds)]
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


NOTES = """
How to read this: see the docstring of scripts/study.py. Intervals are
over training seeds (the unit of evidence). R and trust are within-policy and paired; V compares
independently trained runs and removes lap-1 driving skill. Held-out eval schedules only.
"""


if __name__ == "__main__":
    sys.exit(main())
