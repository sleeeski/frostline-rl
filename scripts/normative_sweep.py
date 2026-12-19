"""Hand-tuned drivers: how much SHOULD a driver trust last lap's memory?

For every setting (scripts/study.py), SCRIPTED trust plans (rl.baselines.TrustPlanThrottle)
race the setting's own training-distribution schedules. Never the eval seeds. Three stages:

  1. react tuning   the reaction thresholds (ticks x shortfall), tuned per setting on VALIDATION_SEEDS
                    with a fast memory-blind plan, so the reacting driver is fit for every setting
                    (fixed thresholds would be mistuned under sensor noise)
  2. trust grid     planned grip m_dry where the memory says grippy and m_icy where it says
                    slippery, without and with (tuned) reacting, on VALIDATION_SEEDS. The grid
                    contains memory-blind plans (m_dry = m_icy) at every level, so "memory value"
                    is measured against the BEST driver that ignores the memory
  3. confirmation   the best plan and the best memory-blind plan of each setting and mode, re-raced on
                    CONFIRM_SEEDS, which were not used to choose: memory value free of selection bias

Trials are cached in runs/normative/<cell>/ (reused for the same scripted-code hash). Writes
docs/results/normative.md and normative_summary.json. Optima on a grid edge are flagged.

    FROSTLINE_WORKERS=6 uv run python scripts/normative_sweep.py [cell ...]
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

from frostline.rl.baselines import TrustPlanThrottle
from frostline.rl.evaluate import CONFIRM_SEEDS, VALIDATION_SEEDS, code_hash, run_race
from frostline.track import harbour_circuit
from study import CELLS     # the experimental settings, defined once

ROOT = Path(__file__).resolve().parents[1]
RUNS, DOCS = ROOT / "runs" / "normative", ROOT / "docs" / "results"
LEVELS = (0.28, 0.37, 0.465, 0.55, 0.65, 0.70, 0.775, 0.85, 0.93, 1.0, 1.075, 1.15)
M_DRY = tuple(x for x in LEVELS if x >= 0.55)
GRID = [(d, i) for d in M_DRY for i in LEVELS if i <= d]        # includes every m_dry = m_icy
REACT_TICKS = (1, 2, 3, 5)
REACT_SHORTFALL = (0.15, 0.25, 0.35)
TUNE_PLAN = (0.93, 0.93)        # memory-blind and fast: the plan that leans on reacting the most
NO_REACT = (0, 0.0)
# Settings left out of the published table: with ice starting 20 m before the bend, that ice falls
# inside the previous bend's memory zone, so the memory itself is wrong there. The
# original 3-lap setting is not part of this experiment.
UNPUBLISHED = {"early", "early-noise", "original"}


def key(d, i, react, seeds) -> str:
    r = "plan" if react == NO_REACT else f"react{react[0]}x{react[1]:.2f}"
    return f"{seeds}_dry{d:.3f}_icy{i:.3f}_{r}"


def job(args):
    cell, d, i, react, seeds = args
    path = RUNS / cell / f"{key(d, i, react, seeds)}.json"
    code = code_hash(learned=False)
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("code") == code:
            return cached
    cond, _ = CELLS[cell]
    track = harbour_circuit()
    seed_list = VALIDATION_SEEDS if seeds == "val" else CONFIRM_SEEDS
    kw = {} if react == NO_REACT else {"react": True, "react_ticks": react[0], "react_shortfall": react[1]}
    secs, recs, timeouts = [], [], 0
    for seed in seed_list:
        race, _, _ = run_race(TrustPlanThrottle(track, d, i, **kw), cond.draw(seed), seed)
        secs.append(race.seconds)
        recs.append(race.recoveries)
        timeouts += race.timed_out
    out = {"cell": cell, "condition": cond.to_dict(), "m_dry": d, "m_icy": i, "react": list(react),
           "seeds": seeds, "seconds": secs, "recoveries": recs, "timeouts": timeouts, "code": code}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out) + "\n")
    return out


def run(jobs, workers, label):
    print(f"{label}: {len(jobs)} trials, {workers} workers", flush=True)
    out = []
    with Pool(workers) as pool:
        for k, t in enumerate(pool.imap_unordered(job, jobs), 1):
            out.append(t)
            if k % 100 == 0 or k == len(jobs):
                print(f"  [{k}/{len(jobs)}]", flush=True)
    return out


def paired(a: list[float], b: list[float]) -> tuple[float, float]:
    d = [x - y for x, y in zip(a, b)]
    return statistics.fmean(d), statistics.stdev(d) / math.sqrt(len(d))


def best_react(trials: list[dict]) -> tuple[int, float]:
    tune = [t for t in trials if (t["m_dry"], t["m_icy"]) == TUNE_PLAN and t["react"] != list(NO_REACT)
            and t["seeds"] == "val"]
    t = min(tune, key=lambda t: statistics.fmean(t["seconds"]))
    return t["react"][0], t["react"][1]


def choose(trials: list[dict], react) -> dict:
    """Best plan and best memory-blind plan for one react setting, on the validation seeds."""
    pool = {(t["m_dry"], t["m_icy"]): t for t in trials
            if t["seeds"] == "val" and tuple(t["react"]) == tuple(react)}
    mean = {k: statistics.fmean(t["seconds"]) for k, t in pool.items()}
    best = min(mean, key=mean.get)
    blind = min((k for k in mean if k[0] == k[1]), key=mean.get)
    edge = []
    if best[0] in (min(M_DRY), max(M_DRY)):
        edge.append("m_dry")
    if best[1] == min(LEVELS):          # m_icy = m_dry is "ignore the memory", not an edge
        edge.append("m_icy")
    if blind[0] in (min(M_DRY), max(M_DRY)):
        edge.append("blind level")
    near = [k for k in mean if k != best and
            paired(pool[k]["seconds"], pool[best]["seconds"])[0]
            <= 2 * paired(pool[k]["seconds"], pool[best]["seconds"])[1]] + [best]
    return {"best": best, "blind": blind, "pool": pool, "mean": mean, "edge": edge,
            "spreads": sorted(round(k[0] - k[1], 3) for k in near)}


def summarise(cell: str, trials: list[dict]) -> dict:
    react = best_react(trials)
    out = {"cell": cell, "condition": trials[0]["condition"], "react_setting": list(react)}
    for mode, r in (("plan", NO_REACT), ("react", react)):
        c = choose(trials, r)
        conf = {(t["m_dry"], t["m_icy"]): t for t in trials
                if t["seeds"] == "confirm" and tuple(t["react"]) == tuple(r)}
        b, bl = c["best"], c["blind"]
        entry = {
            "best": {"m_dry": b[0], "m_icy": b[1], "spread": round(b[0] - b[1], 3),
                     "seconds": round(c["mean"][b], 3),
                     "recoveries": round(statistics.fmean(c["pool"][b]["recoveries"]), 3)},
            "blind": {"level": bl[0], "seconds": round(c["mean"][bl], 3)},
            "spread_range": [min(c["spreads"]), max(c["spreads"])],
            "edge": c["edge"],
        }
        if b in conf and bl in conf:
            if b == bl:
                entry["memory_value_s"], entry["memory_value_se"] = 0.0, 0.0
            else:
                v, se = paired(conf[bl]["seconds"], conf[b]["seconds"])
                entry["memory_value_s"], entry["memory_value_se"] = round(v, 3), round(se, 3)
        out[mode] = entry
    return out


def fmt(s: dict) -> str:
    rows = []
    for mode, label in (("plan", "plan only"), ("react", f"plan + react {s['react_setting'][0]} x "
                                                         f"{s['react_setting'][1]:.2f}")):
        m = s[mode]
        val = (f"{m['memory_value_s']:+.2f} ± {m['memory_value_se']:.2f}"
               if "memory_value_s" in m else "-")
        edge = ", ".join(m["edge"]) or "-"
        rows.append(f"| {s['cell']} | {label} | {m['best']['m_dry']:.3f} / {m['best']['m_icy']:.3f} | "
                    f"{m['best']['spread']:+.3f} ({m['spread_range'][0]:+.3f} to {m['spread_range'][1]:+.3f}) | "
                    f"{m['best']['seconds']:.2f} | {m['blind']['level']:.3f}: {m['blind']['seconds']:.2f} | "
                    f"{val} | {m['best']['recoveries']:.2f} | {edge} |")
    return "\n".join(rows)


def main(cells: list[str]) -> int:
    unknown = [c for c in cells if c not in CELLS]
    if unknown:
        print(f"unknown cells {unknown}; choose from {list(CELLS)}", file=sys.stderr)
        return 2
    workers = int(os.environ.get("FROSTLINE_WORKERS", "6"))
    tuned = run([(c, *TUNE_PLAN, (k, x), "val") for c in cells for k in REACT_TICKS for x in REACT_SHORTFALL],
                workers, "stage 1, react tuning")
    react = {c: best_react([t for t in tuned if t["cell"] == c]) for c in cells}
    print("  tuned:", react, flush=True)
    grid = run([(c, d, i, r, "val") for c in cells for r in (NO_REACT, react[c]) for d, i in GRID],
               workers, "stage 2, trust grid")
    confirm = []
    for c in cells:
        ts = tuned + [t for t in grid if t["cell"] == c]
        ts = [t for t in ts if t["cell"] == c]
        for r in (NO_REACT, react[c]):
            ch = choose(ts, r)
            confirm += [(c, *ch["best"], r, "confirm"), (c, *ch["blind"], r, "confirm")]
    run(sorted(set(confirm)), workers, "stage 3, confirmation")

    code = code_hash(learned=False)
    summaries = []
    for cell in CELLS:
        trials = [json.loads(f.read_text()) for f in (RUNS / cell).glob("*.json")]
        trials = [t for t in trials if t.get("code") == code]
        if not trials:
            continue
        try:
            r = best_react(trials)
            done = {(t["m_dry"], t["m_icy"], tuple(t["react"])) for t in trials if t["seeds"] == "val"}
            if all((d, i, rr) in done for d, i in GRID for rr in (NO_REACT, r)):
                summaries.append(summarise(cell, trials))
        except ValueError:
            continue
    DOCS.joinpath("normative_summary.json").write_text(json.dumps(summaries, indent=1) + "\n")
    lines = [
        "# Hand-tuned drivers: how much should a driver trust the memory?",
        "",
        f"SCRIPTED trust plans (`scripts/normative_sweep.py`), chosen on {len(VALIDATION_SEEDS)} validation "
        f"races per plan from each setting's own training schedules (never the eval seeds), and re-measured on "
        f"{len(CONFIRM_SEEDS)} fresh confirmation races. Planned grip levels {LEVELS}; m_dry from "
        f"{min(M_DRY)}. Reaction thresholds tuned per setting over {REACT_TICKS} ticks x {REACT_SHORTFALL} shortfall.",
        "",
        "| Setting | Driver | Best m_dry / m_icy | Trust spread (plans within 2 SE) | Best (s) "
        "| Best memory-blind level: s | Memory value (s, confirmation races) | Recoveries | On grid edge |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [fmt(s) for s in summaries if s["cell"] not in UNPUBLISHED]
    lines += ["", "Settings:", ""]
    lines += [f"- **{c}** ({factor}): `{cond.name}`" for c, (cond, factor) in CELLS.items()
              if c not in UNPUBLISHED]
    lines += ["", NOTES]
    DOCS.joinpath("normative.md").write_text("\n".join(lines) + "\n")
    print("wrote docs/results/normative.md", flush=True)
    return 0


NOTES = """How to read this
- Trust spread = m_dry - m_icy of the best plan: 0 ignores the memory; larger trusts it more.
  The bracket is the range of spreads among plans within two paired standard errors of the best.
- Memory value = the best memory-blind plan (m_dry = m_icy, any level) minus the best plan, both
  re-raced on the confirmation seeds and paired race by race. It is what this family of drivers
  gains from the memory, against the best driver of the same family that ignores it.
- "On grid edge": the optimum sits at the end of the grid, so the true optimum may lie beyond it.
- These drivers plan the speed before the bend; "react" adds braking for ice once it is felt, with
  the grip estimated from the felt shortfall. They are SCRIPTED references, not policies.
"""


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or list(CELLS)))
