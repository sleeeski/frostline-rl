"""The experimental settings ("cells") and where their runs and cached test races live.

Shared by every analysis script: study.py trains and evaluates the cells, normative_sweep.py tunes
hand-tuned drivers in them, and results.py, miscalibration.py and make_clip.py read the results.
"""
from __future__ import annotations

import json
from pathlib import Path

from frostline.scenario import Condition

ROOT = Path(__file__).resolve().parents[1]
PPO = ROOT / "runs" / "ppo"                 # trained agents: <condition>/<variant>/seed<n>
EVAL = ROOT / "runs" / "eval" / "at_p"      # cached test races: <cell>/<name>.json
DOCS = ROOT / "docs" / "results"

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
P_CELLS = ("p0", "base", "p0.5", "p0.75", "p1")     # the published sweep over the chance the ice moves

# Test races: the held-out pool of bend pairs, drawn at each cell's own p. These seeds are used for
# nothing else (training draws from the training pool; tuning used VALIDATION/CONFIRM_SEEDS).
TEST_SEEDS = range(1000, 1128)
MEMORY_MODES = ("on", "shuffled")     # how memory-trained runs are tested
NO_MEMORY_FROM = "base"     # masked-trained runs: without memory a policy cannot tell p apart, so
                            # the base runs serve as the no-memory agents in every p cell


def p_of(cell: str) -> float | None:
    return CELLS[cell][0].p_change


def run_dir(cell: str, variant: str, seed: int) -> Path:
    cond = CELLS[cell][0]
    base = PPO if cond == Condition() else PPO / cond.name
    return base / variant / f"seed{seed}"


def trained_seeds(cell: str, variant: str) -> list[int]:
    """Training seeds with a finished agent, in path order."""
    return [int(run.parent.name[4:]) for run in sorted(run_dir(cell, variant, 0).parent.glob("seed*/agent.pt"))]


def seeds_arg(text: str) -> list[int]:
    """Parse "0-4,7" into [0, 1, 2, 3, 4, 7]."""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def trials(cell: str, name: str) -> dict | None:
    """One cached file of test races, e.g. trials("base", "on_seed0_shuffled"); None if missing."""
    path = EVAL / cell / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def trials_per_seed(cell: str, variant: str, mode: str) -> list[dict]:
    """Every PPO training seed's test races for one variant and memory mode, in file-name order."""
    return [json.loads(f.read_text()) for f in sorted((EVAL / cell).glob(f"{variant}_seed*_{mode}.json"))]


def normative_best(cell: str) -> tuple[dict, tuple] | None:
    """The best hand-tuned trust plan with reacting, and its react setting (scripts/normative_sweep.py)."""
    path = DOCS / "normative_summary.json"
    if not path.exists():
        return None
    for s in json.loads(path.read_text()):
        if s["cell"] == cell:
            return s["react"]["best"], tuple(s["react_setting"])
    return None
