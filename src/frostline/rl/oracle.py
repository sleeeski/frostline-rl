"""ORACLE reference driver: the scripted speed plan, fed the TRUE grip of every lap.

This driver reads the hidden grip schedule. It is never a policy and never a baseline a learned
driver could match by fair means; it is the ceiling for the speed-plan family on a schedule.
Results label it ORACLE. It lives apart from rl/baselines.py, which (like every policy-facing
module) is scanned by a test to prove it never touches grip.

The plan is the one MemoryPlanThrottle uses (rl/baselines.py): corner limit sqrt(budget / |k|), then
a backward pass that leaves room to brake, with the same 0.93 margin wherever the grip is known.
Here the grip is known exactly, on every lap, including the first. Because the ice can change at the
line, each lap's plan is built on the road from one lap before to two laps after it, so braking for
an icy bend just past the line starts before the line.

    outside="true"   true grip everywhere (the ceiling)
    outside=0.70     true grip in the ice zones, the baseline's 0.70 hedge elsewhere: exactly what the
                     memory driver would do with a perfect, current memory
"""
from __future__ import annotations


from ..controller import speed_plan
from ..dynamics import PARAMS
from ..scenario import Scenario
from ..track import ICE_ZONES, Track
from .baselines import MARGIN, quantise

LOOKAHEAD_S = 0.25          # the same 0.25 s target lookahead as MemoryPlanThrottle


class OracleThrottle:
    def __init__(self, track: Track, outside: str | float = "true"):
        self.track, self.outside = track, outside
        what = "everywhere" if outside == "true" else f"in the ice zones, {outside:.2f} elsewhere"
        self.name = f"ORACLE plan, true grip {what}"
        self.scenario: Scenario | None = None
        self._plans: dict[int, list[float]] = {}

    def bind_scenario(self, scenario: Scenario) -> None:
        """Called by rl.evaluate.run_race before reset(): this is where the oracle cheats."""
        self.scenario, self._plans = scenario, {}

    def reset(self) -> None:
        if self.scenario is None:
            raise RuntimeError("OracleThrottle needs bind_scenario() before every race")

    def _mu(self, k: int, lap: int) -> float:
        t = self.track
        s = k * t.ds
        if self.outside != "true" and not any(a <= s <= b for a, b in ICE_ZONES.values()):
            return float(self.outside)
        return self.scenario.mu_at(s, min(max(lap, 1), self.scenario.laps))

    def _plan(self, lap: int) -> list[float]:
        """Target speed at index k of [lap-1 | lap | lap+1 | lap+1] (4n points, not cyclic)."""
        if lap in self._plans:
            return self._plans[lap]
        t, p = self.track, PARAMS
        laps = (lap, lap, lap + 1, lap + 1)          # the copy before the line is the same road
        budget, curv = [], []
        for lp in laps:
            for k in range(t.n):
                mu = self._mu(k, lp)
                hedge = self.outside != "true" and mu == float(self.outside)
                budget.append(p.gravity * mu * (1.0 if hedge else MARGIN))
                curv.append(t._k[k])
        plan = speed_plan(curv, budget, t.ds, cyclic=False)
        self._plans[lap] = plan
        return plan

    def act(self, obs, snap):
        t, p, v = self.track, PARAMS, snap.speed
        plan = self._plan(snap.lap)
        k0 = 0 if snap.progress < 0 else t.n        # before the first crossing: the copy before lap 1
        ahead = snap.s + v * LOOKAHEAD_S
        target = plan[min(k0 + int(ahead / t.ds), len(plan) - 1)]
        accel = (target - v) / LOOKAHEAD_S + p.drag * v * v
        return quantise(accel / (p.drive if accel > 0 else p.brake))
