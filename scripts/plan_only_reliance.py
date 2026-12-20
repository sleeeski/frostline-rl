"""Reliance on the memory of the best SCRIPTED driver that cannot react (no slip detector).

Measured exactly like PPO's in results.py: race time on the 128 test races with the memory scrambled
between bends minus with it in place, at each p. The plan (m_dry, m_icy) is the best plan-only driver
from the sweep (docs/results/normative_summary.json); nothing is tuned here.

    uv run python scripts/plan_only_reliance.py      # writes docs/results/plan_only_reliance.json
"""

from __future__ import annotations

import json
import os
from multiprocessing import Pool

from metrics import race_time
from settings import CELLS, DOCS, P_CELLS, TEST_SEEDS

from frostline.rl.baselines import TrustPlanThrottle
from frostline.rl.evaluate import run_race
from frostline.track import harbour_circuit


def _run(job: tuple[str, str]) -> tuple[str, str, float]:
    cell, mode = job
    plan = next(s for s in json.loads((DOCS / "normative_summary.json").read_text()) if s["cell"] == cell)
    best = plan["plan"]["best"]
    track = harbour_circuit()
    cond = CELLS[cell][0]
    races = []
    for s in TEST_SEEDS:
        driver = TrustPlanThrottle(track, best["m_dry"], best["m_icy"], react=False)
        races.append(run_race(driver, cond.draw(s, "eval"), s, mode)[0].__dict__)
    return cell, mode, race_time({"races": races})


def main() -> None:
    jobs = [(c, m) for c in P_CELLS for m in ("on", "shuffled")]
    with Pool(int(os.environ.get("FROSTLINE_WORKERS", 2))) as pool:
        out = pool.map(_run, jobs)
    times = {(c, m): t for c, m, t in out}
    res = [{"cell": c, "p": CELLS[c][0].p_change, "on": times[c, "on"], "shuffled": times[c, "shuffled"],
            "reliance": times[c, "shuffled"] - times[c, "on"]} for c in P_CELLS]
    (DOCS / "plan_only_reliance.json").write_text(json.dumps(res, indent=1) + "\n")
    for r in res:
        print(f"p = {r['p']}: {r['on']:.1f} s, scrambled {r['shuffled']:.1f} s, reliance {r['reliance']:+.1f} s")


if __name__ == "__main__":
    main()
