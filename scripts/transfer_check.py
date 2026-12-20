"""Post-hoc check (added after the follow-up, the last one): can a PPO agent that relies heavily on its
memory catch the memory when it is wrong?

The 20M-step agents trained at p = 0 (follow-up arm A-long) rely heavily on the memory but never saw it
be wrong in training. Here they race the p = 0.25 test races, where the ice moves, and we count
slide-offs at icy bends the memory wrongly calls dry (metrics.slide_off_by_ice_age). The verdict rule
was fixed before running: about 8% or less (the 20M no-memory agents' rate) means a heavy memory user
can catch a wrong memory; 25% or more means it cannot; in between is inconclusive.

    uv run python scripts/transfer_check.py     # writes docs/results/transfer_check.json
"""

from __future__ import annotations

import json
import os
from functools import partial
from multiprocessing import Pool

import followup as f
from metrics import race_time, slide_off_by_ice_age
from settings import CELLS, DOCS, TEST_SEEDS

from frostline.rl.evaluate import run_race

ARM = "A-long"


def _run(job: tuple[int, str]) -> tuple[int, str, dict]:
    import torch
    torch.set_num_threads(1)
    from frostline.rl.ppo import PPOPolicy
    seed, mode = job
    cond = CELLS["base"][0]
    make = partial(PPOPolicy.load, f.run_path(ARM, seed) / "agent.pt", name=f"PPO (learned) {ARM} seed{seed}")
    races = [run_race(make(), cond.draw(s, "eval"), s, mode)[0].__dict__ for s in TEST_SEEDS]
    return seed, mode, {"races": races}


def main() -> None:
    jobs = [(s, m) for s in f.ARMS[ARM][4] for m in ("on", "shuffled")]
    with Pool(int(os.environ.get("FROSTLINE_WORKERS", 2))) as pool:
        out = pool.map(_run, jobs)
    by = {(s, m): t for s, m, t in out}
    rows = []
    for s in f.ARMS[ARM][4]:
        new, old = slide_off_by_ice_age(by[s, "on"])
        rows.append({"seed": s, "new_ice": new, "old_ice": old, "race_time": race_time(by[s, "on"]),
                     "shuffle_cost": race_time(by[s, "shuffled"]) - race_time(by[s, "on"])})
    (DOCS / "transfer_check.json").write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(f"seed {r['seed']}: new ice {r['new_ice']:.1f}%, old ice {r['old_ice']}, "
              f"race {r['race_time']:.1f} s, shuffle cost {r['shuffle_cost']:+.1f} s")
    news = [r["new_ice"] for r in rows if r["new_ice"] is not None]
    print(f"mean new-ice slide-off {sum(news) / len(news):.1f}%")


if __name__ == "__main__":
    main()
