"""What is knowing the ice worth, and does crashing pay?

Scripted drivers that differ only in what they believe about grip race matched
random schedules. Run: uv run python scripts/belief_study.py
Uses private grip, so this is analysis of the environment, not a policy result.
"""

import numpy as np

from frostline.controller import PursuitDriver, speed_plan
from frostline.dynamics import PARAMS
from frostline.recording import record_run
from frostline.scenario import random_scenario
from frostline.track import ICE_ZONES, harbour_circuit

TRACK = harbour_circuit()
MARGIN = 0.93                       # plan slightly inside the believed grip


class Believer(PursuitDriver):
    """Pursuit driver with one believed grip value per metre of road and lap."""

    def __init__(self, name, belief):
        self.name, self.belief, self._plans = name, belief, {}
        super().__init__(TRACK)

    def _speed_plan(self):
        return []

    def _plan_for(self, lap):
        t, p = self.track, PARAMS
        budget = [MARGIN * p.gravity * self.belief(s, lap) for s in t.s.tolist()]
        return speed_plan(t._k, budget, t.ds)

    def act(self, snap):
        if snap.lap not in self._plans:
            self._plans[snap.lap] = self._plan_for(snap.lap)
        self._plan = self._plans[snap.lap]
        return super().act(snap)


def believers(sc):
    def any_bend(s, lap):
        return 0.5 if any(a <= s < b for a, b in ICE_ZONES.values()) else 1.0
    return (Believer("knows the truth", sc.mu_at),
            Believer("remembers lap 1", lambda s, lap: sc.mu_at(s, 1)),
            Believer("every bend icy", any_bend),
            Believer("ignores the ice", lambda s, lap: 1.0),
            PursuitDriver(TRACK))


def study(seeds=range(8)):
    """{driver: {"stable"|"shift": (mean seconds, mean recoveries)}}"""
    out = {}
    for kind in ("stable", "shift"):
        for seed in seeds:
            sc = random_scenario(seed, kind=kind)
            for d in believers(sc):
                snaps = record_run(sc, d).snapshots
                out.setdefault(d.name, {}).setdefault(kind, []).append(
                    (snaps[-1].elapsed_ticks / 60, sum("recover" in s.events for s in snaps)))
    return {n: {k: tuple(np.mean(v, axis=0).round(2).tolist()) for k, v in r.items()} for n, r in out.items()}


if __name__ == "__main__":
    print(f"{'driver':18s}{'stable':>10s}{'shift':>10s}   recoveries per race")
    for name, r in study().items():
        print(f"{name:18s}{r['stable'][0]:9.1f}s{r['shift'][0]:9.1f}s   {r['stable'][1]:.1f} / {r['shift'][1]:.1f}")
