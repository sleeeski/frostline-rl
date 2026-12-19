"""What does trusting the memory the wrong amount cost? (from the hand-tuned sweep's cache, no new races)

A hand-tuned (SCRIPTED) trust plan tuned for one chance of the ice moving (p_train) races a world
with another (p_test). Every plan of the trust grid was already raced on 64 validation races of
every setting by scripts/normative_sweep.py, so the whole p_train x p_test matrix is read from
runs/normative/.

Plans are chosen on the even-numbered races and timed on the odd-numbered ones, so choosing and
measuring never share a race. Cost = time of the plan chosen for p_train minus time of the plan
chosen for p_test, both on p_test's odd races (paired, s per 5-lap race). The diagonal is 0.

    uv run python scripts/miscalibration.py
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from frostline.rl.evaluate import code_hash
from normative_sweep import NO_REACT, best_react, choose

ROOT = Path(__file__).resolve().parents[1]
RUNS, DOCS = ROOT / "runs" / "normative", ROOT / "docs" / "results"
P_CELLS = ("p0", "base", "p0.5", "p0.75", "p1")
P = {"p0": 0.0, "base": 0.25, "p0.5": 0.5, "p0.75": 0.75, "p1": 1.0}


def load(cell: str) -> list[dict]:
    code = code_hash(learned=False)
    trials = [json.loads(f.read_text()) for f in (RUNS / cell).glob("val_*.json")]
    return [t for t in trials if t.get("code") == code]


def best(pool: dict, keys=None, half: int = 0):
    """The plan with the lowest mean time on one half of the races (0 = even, 1 = odd)."""
    keys = list(keys or pool)
    return min(keys, key=lambda k: statistics.fmean(pool[k]["seconds"][half::2]))


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    return statistics.fmean(d), statistics.stdev(d) / math.sqrt(len(d))


def main() -> int:
    trials = {c: load(c) for c in P_CELLS}
    react = {c: best_react(trials[c]) for c in P_CELLS}
    out, lines = {}, [
        "# Miscalibrated trust: what a driver tuned for one memory reliability loses in another",
        "",
        "Hand-tuned (SCRIPTED) trust plans from the sweep (`docs/results/normative.md`); no new races "
        "(`scripts/miscalibration.py`). Row: the chance of the ice moving the plan was tuned for. Column: "
        "the chance it races. Entry: seconds per 5-lap race lost against the plan tuned for that column "
        "(± paired SE). Plans are chosen on the 32 even-numbered races and timed on the 32 odd-numbered "
        "ones, so choosing and measuring never share a race; small negative entries are noise. The "
        "diagonal is 0 by definition.",
        "",
    ]
    for mode, label in (("plan", "Plan only (no reacting)"), ("react", "Plan + react to felt ice")):
        rset = {c: NO_REACT if mode == "plan" else react[c] for c in P_CELLS}
        pools = {c: choose(trials[c], rset[c])["pool"] for c in P_CELLS}
        tuned = {c: best(pools[c]) for c in P_CELLS}
        blind_plan = {c: best(pools[c], [k for k in pools[c] if k[0] == k[1]]) for c in P_CELLS}
        rows = {}
        for tr in P_CELLS:
            rows[tr] = {}
            for te in P_CELLS:
                rows[tr][te] = (0.0, 0.0) if tr == te else paired(
                    pools[te][tuned[tr]]["seconds"][1::2], pools[te][tuned[te]]["seconds"][1::2])
        blind = {te: paired(pools[te][blind_plan[te]]["seconds"][1::2], pools[te][tuned[te]]["seconds"][1::2])
                 for te in P_CELLS}
        out[mode] = {"plans": {c: list(tuned[c]) for c in P_CELLS},
                     "cost": {tr: {te: [round(v, 3), round(s, 3)] for te, (v, s) in r.items()}
                              for tr, r in rows.items()},
                     "ignore_memory": {te: [round(v, 3), round(s, 3)] for te, (v, s) in blind.items()}}
        head = " | ".join(f"races p = {P[c]:g}" for c in P_CELLS)
        lines += [f"## {label}", "", f"| Tuned for (m_dry / m_icy) | {head} |",
                  "|---" * (len(P_CELLS) + 1) + "|"]
        for tr in P_CELLS:
            cells = " | ".join("0" if tr == te else f"{v:+.2f} ± {s:.2f}" for te, (v, s) in rows[tr].items())
            lines.append(f"| p = {P[tr]:g} ({tuned[tr][0]:.3f} / {tuned[tr][1]:.3f}) | {cells} |")
        cells = " | ".join(f"{v:+.2f} ± {s:.2f}" for v, s in blind.values())
        lines += [f"| ignores the memory (best blind level per column) | {cells} |", ""]
    DOCS.joinpath("miscalibration.md").write_text("\n".join(lines))
    DOCS.joinpath("miscalibration.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
