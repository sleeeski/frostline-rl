"""The pre-registered follow-up experiment (docs/results/preregistration.md).

    uv run python scripts/followup.py train         # every arm, long runs first
    uv run python scripts/followup.py evaluate      # held-out test races for every new agent
    uv run python scripts/followup.py curves        # lap-1 slide-offs at every saved checkpoint
    uv run python scripts/followup.py analyse       # docs/results/followup.md, .json and figures
    uv run python scripts/followup.py all           # the four in order

Runs live in runs/ppo/followup/<arm>/seed<n>, test races in runs/eval/followup/<arm>/. Every step skips
work that is already done, so it can be stopped and restarted. FROSTLINE_WORKERS sets the processes.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from metrics import attributable_bends, race_time, slide_off_lap1  # noqa: E402
from settings import CELLS, DOCS, PPO, ROOT, TEST_SEEDS, run_dir  # noqa: E402
from stats import ci  # noqa: E402

from frostline.rl.evaluate import code_hash, run_race  # noqa: E402
from frostline.scenario import Condition  # noqa: E402

RUNS = PPO / "followup"
EVAL = ROOT / "runs" / "eval" / "followup"
NEW = list(range(10, 20))
LONG = list(range(20, 25))
P0, P1 = Condition(laps=5, p_change=0.0), Condition(laps=5, p_change=1.0)

# name: (train condition, memory, corrupt, corrupt_p, seeds, iterations, test condition, test modes)
ARMS = {
    "A": (P0, "on", None, 0.0, NEW, 610, P0, ("on", "shuffled")),
    "B": (P1, "on", None, 0.0, NEW, 610, P1, ("on", "shuffled")),
    "C": (Condition(laps=5, p_change=0.0, ice_laps=1), "masked", None, 0.0, NEW, 610, P0, ("masked",)),
    "D": (Condition(laps=5, p_change=0.25), "masked", None, 0.0, NEW, 610, CELLS["base"][0], ("masked",)),
    "E": (Condition(laps=2, p_change=0.0), "on", None, 0.0, NEW, 610, Condition(laps=2, p_change=0.0),
          ("on", "shuffled")),
    "F": (P0, "on", "drop", 0.5, NEW, 610, P0, ("on", "shuffled")),
    "G": (P0, "on", "lie", 0.5, NEW, 610, P0, ("on", "shuffled")),
    "A-long": (P0, "on", None, 0.0, LONG, 2440, P0, ("on", "shuffled")),
    "D-long": (Condition(laps=5, p_change=0.25), "masked", None, 0.0, LONG, 2440, CELLS["base"][0],
               ("masked",)),
    # added after seeing the pre-registered results: does the dependence on p vanish with training?
    "B-long": (P1, "on", None, 0.0, LONG, 2440, P1, ("on", "shuffled")),
    "M-long": (Condition(laps=5, p_change=0.5), "on", None, 0.0, LONG, 2440, CELLS["p0.5"][0],
               ("on", "shuffled")),
    # added later still, for the README: 4x-trained memory agents at the remaining p, to see whether
    # trained agents handle a memory that is wrong
    "Q-long": (CELLS["base"][0], "on", None, 0.0, LONG,
               2440, CELLS["base"][0], ("on", "shuffled")),
    "T-long": (CELLS["p0.75"][0], "on", None, 0.0, LONG, 2440, CELLS["p0.75"][0], ("on", "shuffled")),
}
POST_HOC = {"B-long", "M-long", "Q-long", "T-long"}
LABEL = {"A": "memory, p = 0", "B": "memory, p = 1", "C": "no memory, ice on lap 1 only",
         "D": "no memory, p = 0.25", "E": "memory, p = 0, 2-lap races", "F": "memory, p = 0, half absent",
         "G": "memory, p = 0, half lying", "A-long": "memory, p = 0, 4x training",
         "D-long": "no memory, p = 0.25, 4x training", "B-long": "memory, p = 1, 4x training",
         "M-long": "memory, p = 0.5, 4x training", "Q-long": "memory, p = 0.25, 4x training",
         "T-long": "memory, p = 0.75, 4x training"}
# the original agents, for the learning curves
OLD = {"p0": ("p0", "on"), "p0.25": ("base", "on"), "p0.5": ("p0.5", "on"), "p0.75": ("p0.75", "on"),
       "p1": ("p1", "on"), "no memory": ("base", "masked")}


def run_path(arm: str, seed: int) -> Path:
    return RUNS / arm / f"seed{seed}"


# -- training ---------------------------------------------------------------------

def train_command(arm: str, seed: int) -> list[str]:
    cond, memory, corrupt, corrupt_p, _, iterations, _, _ = ARMS[arm]
    cmd = [sys.executable, str(ROOT / "scripts" / "train_ppo.py"), "--memory", memory, "--seed", str(seed),
           "--iterations", str(iterations), "--out", str(run_path(arm, seed)), "--laps", str(cond.laps),
           "--p-change", str(cond.p_change), "--onset", cond.onset, "--ice-mu", str(cond.mu),
           "--recover-s", str(cond.recover_s), "--obs-noise", str(cond.obs_noise)]
    if cond.ice_laps is not None:
        cmd += ["--ice-laps", str(cond.ice_laps)]
    if corrupt is not None:
        cmd += ["--corrupt", corrupt, "--corrupt-p", str(corrupt_p)]
    return cmd


def _train(job: tuple[str, int]) -> str:
    arm, seed = job
    out = run_path(arm, seed)
    if (out / "agent.pt").exists():
        return f"{arm} seed{seed}: exists"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.txt", "w") as log:
        code = subprocess.call(train_command(arm, seed), stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    return f"{arm} seed{seed}: {'done' if code == 0 else f'FAILED ({code})'}"


def train_jobs() -> list[tuple[str, int]]:
    jobs = [(a, s) for a in ARMS for s in ARMS[a][4]]
    return sorted(jobs, key=lambda j: -ARMS[j[0]][5])        # long runs first, so none straggles


# -- evaluation -------------------------------------------------------------------

def _weights(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _evaluate(job: tuple[str, int, str]) -> str:
    import torch
    torch.set_num_threads(1)
    from frostline.rl.ppo import PPOPolicy
    arm, seed, mode = job
    agent = run_path(arm, seed) / "agent.pt"
    out = EVAL / arm / f"seed{seed}_{mode}.json"
    weights, code = _weights(agent), code_hash()
    if out.exists():
        old = json.loads(out.read_text())
        if old.get("weights") == weights and old.get("code") == code:
            return f"{out.name} {arm}: cached"
    cond = ARMS[arm][6]
    make = partial(PPOPolicy.load, agent, name=f"PPO (learned) followup {arm} seed{seed}")
    races = [run_race(make(), cond.draw(s, "eval"), s, mode)[0].__dict__ for s in TEST_SEEDS]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"arm": arm, "seed": seed, "memory": mode, "code": code, "weights": weights,
                               "condition": cond.to_dict(), "seeds": list(TEST_SEEDS), "races": races}) + "\n")
    return f"{out.name} {arm}: done"


def eval_jobs() -> list[tuple[str, int, str]]:
    return [(a, s, m) for a in ARMS for s in ARMS[a][4] for m in ARMS[a][7]
            if (run_path(a, s) / "agent.pt").exists()]


def results(arm: str, mode: str) -> dict[int, dict]:
    out = {}
    for s in ARMS[arm][4]:
        path = EVAL / arm / f"seed{s}_{mode}.json"
        if path.exists():
            out[s] = json.loads(path.read_text())
    return out


# -- learning curves: lap 1 at every checkpoint ------------------------------------

def lap1_placements() -> list[tuple[int, int]]:
    """(one test seed, how many test races share its lap-1 ice) for each distinct lap-1 placement."""
    groups: dict[tuple, list[int]] = {}
    for s in TEST_SEEDS:
        pair = tuple(sorted(p.name for p in P0.draw(s, "eval").patches if 1 in p.laps))
        groups.setdefault(pair, []).append(s)
    return [(seeds[0], len(seeds)) for seeds in groups.values()]


def lap1_rate(weights: Path, memory: str, placements) -> float:
    """Lap-1 slide-off rate over the test races, from one race per distinct lap-1 placement
    (lap 1 is deterministic and identical at every setting; 2-lap races, so it stops early)."""
    from frostline.rl.ppo import PPOPolicy
    short = Condition(laps=2, p_change=0.0)
    hit = total = 0
    for seed, count in placements:
        race = run_race(PPOPolicy.load(weights), short.draw(seed, "eval"), seed, memory)[0].__dict__
        for b in attributable_bends(race):
            if b["lap"] == 1 and b["icy"]:
                total += count
                hit += count * (b["recoveries"] > 0)
    return 100 * hit / total


def _curve(job: tuple[str, str, int, str]) -> str:
    import torch
    torch.set_num_threads(1)
    group, run, seed, memory = job
    run = Path(run)
    out = EVAL / "curves" / f"{group}_seed{seed}.json"
    files = sorted((run / "checkpoints").glob("iter*.pt"))
    tags = {f.stem: _weights(f) for f in files}
    if out.exists() and json.loads(out.read_text()).get("weights") == tags:
        return f"{out.name}: cached"
    placements = lap1_placements()
    points = [(int(f.stem[4:]), lap1_rate(f, memory, placements)) for f in files]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"group": group, "seed": seed, "weights": tags, "points": points}) + "\n")
    return f"{out.name}: done"


def curve_jobs() -> list[tuple[str, str, int, str]]:
    jobs = []
    for group, (cell, variant) in OLD.items():
        for agent in sorted(run_dir(cell, variant, 0).parent.glob("seed*/agent.pt")):
            jobs.append((f"orig {group}", str(agent.parent), int(agent.parent.name[4:]), variant))
    for arm in ARMS:
        for s in ARMS[arm][4]:
            if (run_path(arm, s) / "agent.pt").exists():
                jobs.append((arm, str(run_path(arm, s)), s, ARMS[arm][1]))
    return jobs


# -- analysis ---------------------------------------------------------------------

def exact_permutation(a: list[float], b: list[float]) -> float:
    """Two-sided exact permutation p-value for the difference in means (all splits)."""
    pooled, n = a + b, len(a)
    obs = abs(statistics.fmean(a) - statistics.fmean(b))
    total, sum_all = 0, sum(pooled)
    hits = 0
    for idx in itertools.combinations(range(len(pooled)), n):
        sa = sum(pooled[i] for i in idx)
        d = abs(sa / n - (sum_all - sa) / (len(pooled) - n))
        hits += d >= obs - 1e-9
        total += 1
    return hits / total


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        running = max(running, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def dry_min_speed_lap1(r: dict) -> float | None:
    xs = [b["min_speed"] for race in r["races"] for b in race["bends"]
          if b["lap"] == 1 and not b["icy"] and b["min_speed"] is not None and b["recoveries"] == 0]
    return statistics.fmean(xs) if xs else None


def arm_summary(arm: str) -> dict:
    main_mode = ARMS[arm][7][0]
    on = results(arm, main_mode)
    sh = results(arm, "shuffled") if "shuffled" in ARMS[arm][7] else {}
    seeds = sorted(on)
    lap1 = [slide_off_lap1(on[s]) for s in seeds]
    out = {"arm": arm, "label": LABEL[arm], "seeds": seeds, "lap1": lap1,
           "race_time": [race_time(on[s]) for s in seeds],
           "dry_min_speed_lap1": [dry_min_speed_lap1(on[s]) for s in seeds],
           "lap1_seconds": [statistics.fmean(x["lap_seconds"][0] for x in on[s]["races"]) for s in seeds]}
    if sh:
        out["shuffle_cost"] = [race_time(sh[s]) - race_time(on[s]) for s in seeds if s in sh]
    return out


def fmt(xs, d=0, bounds=(-math.inf, math.inf)) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    iv = ci(xs) if len(xs) > 1 else None
    m = statistics.fmean(xs)
    if not iv:
        return f"{m:.{d}f}"
    lo, hi = max(iv[1], bounds[0]), min(iv[2], bounds[1])
    return f"{m:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def curves() -> dict[str, list]:
    by: dict[str, list] = {}
    for f in sorted((EVAL / "curves").glob("*.json")):
        d = json.loads(f.read_text())
        by.setdefault(d["group"], []).append(d["points"])
    return by


def figures(summ: dict, curve: dict) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    BLUE, GREY, INK = "#257DE0", "#8C8C8C", "#191919"
    arms = [a for a in ("A", "B", "C", "D", "E", "F", "G", "A-long", "D-long", "B-long", "M-long") if summ[a]["lap1"]]
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    for i, a in enumerate(arms):
        vals = summ[a]["lap1"]
        colour = GREY if ARMS[a][1] == "masked" else BLUE
        ax.scatter([i + (k % 5 - 2) * 0.06 for k in range(len(vals))], vals, s=22, color=colour, alpha=0.6, lw=0)
        ax.plot([i - 0.25, i + 0.25], [statistics.fmean(vals)] * 2, color=INK, lw=2)
    ax.set_xticks(range(len(arms)), [f"{a}\n{LABEL[a].replace(', ', chr(10))}" for a in arms], fontsize=7.5)
    ax.set_ylabel("Lap-1 icy bends slid off (%)")
    ax.set_ylim(-4, 104)
    ax.set_title("Follow-up: lap-1 slide-offs per agent (bar = mean); blue = memory, grey = none",
                 fontsize=11, loc="left", color=INK)
    ax.grid(axis="y", color="#E2E2E2", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS / "followup_lap1.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    palette = {"A": ("#0B3C8C", "memory always right"), "A-long": ("#0B3C8C", "memory always right, 4x"),
               "E": ("#5FA0EA", "memory always right, 2-lap races"), "B-long": ("#F47230", "memory useless, 4x"),
               "M-long": ("#9DC3F2", "memory right half the time, 4x"), "C": ("#2CA02C", "no memory, ice only on lap 1"),
               "D": (GREY, "no memory"), "D-long": (GREY, "no memory, 4x")}
    used: list[tuple[float, float, str, str]] = []
    for group, (colour, name) in palette.items():
        runs = curve.get(group)
        if not runs:
            continue
        iters = sorted({it for r in runs for it, _ in r})
        means = [statistics.fmean(v for r in runs for it2, v in r if it2 == it) for it in iters]
        xs = [i * 8192 / 1e6 for i in iters]
        long = group.endswith("long")
        ax.plot(xs, means, "-" if long else "--", color=colour, lw=2 if long else 1.6, zorder=3)
        used.append((xs[-1], means[-1], f"{name} ({len(runs)})", colour))
    for x_end in sorted({round(u[0]) for u in used}):
        group_labels = sorted((u for u in used if round(u[0]) == x_end), key=lambda u: u[1])
        ys = [u[1] for u in group_labels]
        for _ in range(50):  # spread labels that share an end point at least 4.5 points apart
            for i in range(1, len(ys)):
                if ys[i] - ys[i - 1] < 4.5:
                    mid = (ys[i] + ys[i - 1]) / 2
                    ys[i - 1], ys[i] = mid - 2.25, mid + 2.25
        for (x, _, text, colour), y in zip(group_labels, ys):
            ax.text(x + 0.25, y, text, color=colour, fontsize=8.5, va="center")
    ax.axvline(610 * 8192 / 1e6, color="#BBBBBB", lw=1, ls=":")
    ax.text(610 * 8192 / 1e6, 1, " main study's budget", fontsize=8.5, color=GREY, va="bottom")
    ax.set_xlim(0, 25)
    ax.set_xlabel("Training decisions (millions)")
    ax.set_ylabel("Lap-1 icy bends slid off (%)")
    ax.set_ylim(-8, 104)
    ax.set_title("Lap-1 slide-offs at each checkpoint (mean over agents; dashed: 5M decisions, solid: 4x as long)", fontsize=11,
                 loc="left", color=INK, pad=14)
    ax.grid(axis="y", color="#E2E2E2", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS / "followup_curves.png")
    plt.close(fig)


def analyse() -> str:
    summ = {a: arm_summary(a) for a in ARMS}
    lap1 = {a: summ[a]["lap1"] for a in ARMS}
    tests = [("1. Replication: A > B", "A", "B"), ("2. Replication: A > D", "A", "D"),
             ("3. Crowding out vs too little reward: C vs A", "C", "A"), ("4. Exposure: E < A", "E", "A")]
    rows, raw = [], []
    for name, x, y in tests:
        if len(lap1[x]) >= 2 and len(lap1[y]) >= 2:
            p = exact_permutation(lap1[x], lap1[y])
            raw.append(p)
            rows.append([name, f"{statistics.fmean(lap1[x]):.0f}", f"{statistics.fmean(lap1[y]):.0f}", p])
    for row, adj in zip(rows, holm(raw)):
        row.append(adj)
    secondary = []
    for name, x, y in (("F (absent) vs A", "F", "A"), ("G (lying) vs A", "G", "A"), ("F vs G", "F", "G"),
                       ("C vs D", "C", "D"), ("A-long vs A", "A-long", "A"), ("D-long vs D", "D-long", "D")):
        if len(lap1[x]) >= 2 and len(lap1[y]) >= 2 and len(lap1[x]) + len(lap1[y]) <= 22:
            secondary.append((name, statistics.fmean(lap1[x]), statistics.fmean(lap1[y]),
                              exact_permutation(lap1[x], lap1[y])))
    lines = ["# Follow-up experiment: results", "",
             "Pre-registered in [preregistration.md](preregistration.md) before training. Primary measure: per-agent",
             "lap-1 slide-off rate on the held-out test races (%). Exact two-sided permutation tests on per-agent",
             "rates; Holm correction across the four primary tests.", "",
             "## Arms", "",
             "| Arm | Setting | Agents | Lap-1 slide-offs, % (95% CI) | Shuffle cost, s per race | "
             "Lap-1 dry-bend min speed, m/s | Lap-1 time, s | Race time, s |",
             "|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        s = summ[a]
        if not s["seeds"]:
            continue
        lines.append(f"| {a}{' (added later)' if a in POST_HOC else ''} | {LABEL[a]} | {len(s['seeds'])} | {fmt(s['lap1'], 0, (0, 100))} | {fmt(s.get('shuffle_cost', []), 1)} | "
                     f"{fmt(s['dry_min_speed_lap1'], 1)} | {fmt(s['lap1_seconds'], 1)} | {fmt(s['race_time'], 1)} |")
    lines += ["", "## Primary tests", "", "| Test | Mean, first arm | Mean, second arm | p | Holm-adjusted p |",
              "|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.4f} | {r[4]:.4f} |" for r in rows]
    lines += ["", "## Secondary comparisons (descriptive, uncorrected)", "",
              "| Comparison | Mean, first | Mean, second | p |", "|---|---|---|---|"]
    lines += [f"| {n} | {m1:.0f} | {m2:.0f} | {p:.4f} |" for n, m1, m2, p in secondary]
    lines += ["", "## Per agent", ""]
    for a in ARMS:
        if summ[a]["seeds"]:
            lines.append(f"- {a}: " + ", ".join(f"seed {s} {v:.0f}%" for s, v in zip(summ[a]["seeds"], summ[a]["lap1"])))
    curve = curves()
    if curve:
        lines += ["", "## Learning curves (lap-1 slide-offs, mean over agents, by training iteration)", "",
                  "| Group | Agents | " + " | ".join(f"it {i}" for i in range(50, 650, 100)) + " |",
                  "|---|---|" + "---|" * 6]
        for g, runs in sorted(curve.items()):
            vals = []
            for it in range(50, 650, 100):
                v = [x for r in runs for i, x in r if i == it]
                vals.append(f"{statistics.fmean(v):.0f}" if v else "-")
            lines.append(f"| {g} | {len(runs)} | " + " | ".join(vals) + " |")
    lines += ["", "![Lap-1 slide-offs per arm](followup_lap1.png)", "",
              "![Lap-1 slide-offs during training](followup_curves.png)", ""]
    text = "\n".join(lines) + "\n"
    (DOCS / "followup.md").write_text(text)
    (DOCS / "followup.json").write_text(json.dumps({"arms": summ, "primary": rows, "secondary": secondary,
                                                    "curves": curve}, indent=1) + "\n")
    figures(summ, curve)
    return text


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("train", "evaluate", "curves", "analyse", "all"))
    args = p.parse_args(argv)
    workers = int(os.environ.get("FROSTLINE_WORKERS", "2"))
    steps = ("train", "evaluate", "curves", "analyse") if args.step == "all" else (args.step,)
    for step in steps:
        if step == "analyse":
            print(analyse(), flush=True)
            continue
        fn, jobs = {"train": (_train, train_jobs), "evaluate": (_evaluate, eval_jobs),
                    "curves": (_curve, curve_jobs)}[step]
        jobs = jobs()
        print(f"{step}: {len(jobs)} jobs, {workers} workers", flush=True)
        with Pool(workers) as pool:
            for msg in pool.imap_unordered(fn, jobs):
                print(msg, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
