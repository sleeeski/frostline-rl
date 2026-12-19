"""Scripted benchmark driver: pure pursuit plus a curvature-preview speed plan.

It reads public snapshots and centreline geometry, never grip. ``mu_assumed`` is
its one fixed belief about the road.

0.70 is the geometric mean of the dry (1.0) and icy (0.5) grip, i.e. the same
relative error in corner speed either way: too slow on dry road, too fast on ice.
There it overshoots the available grip by 1.4x, so it visibly runs wide and
leaves the road briefly, yet still stays inside the 1.5 m recovery margin.
"""
from __future__ import annotations

import math

from .contracts import Snapshot
from .dynamics import PARAMS
from .track import Track, wrap_angle

MU_ASSUMED = 0.70


def speed_plan(curvature, budget, ds: float, cyclic: bool = True, p=PARAMS) -> list[float]:
    """Fastest speed at each sample from which every later bend can still be met:
    corner limit sqrt(budget / |k|), then a backward sweep with the braking left
    over beside cornering on the friction circle. ``budget`` is the tyre
    acceleration (m/s^2) allowed at each sample. ``cyclic``: the samples are a
    closed loop (swept twice round); otherwise the last sample is a free end.
    The one planner behind the pursuit baseline, the scripted memory plan and the
    ORACLE reference."""
    n = len(curvature)
    plan = [min(p.speed_cap, math.sqrt(g / max(abs(k), 1e-6))) for g, k in zip(budget, curvature)]
    steps = ((i % n, (i + 1) % n) for i in range(2 * n - 1, -1, -1)) if cyclic else \
        ((i, i + 1) for i in range(n - 2, -1, -1))
    for i, j in steps:
        v2 = plan[j] ** 2
        spare = math.sqrt(max(budget[i] ** 2 - (v2 * curvature[j]) ** 2, 0.0))
        plan[i] = min(plan[i], math.sqrt(v2 + 2 * ds * min(spare, p.brake)))
    return plan


class PursuitDriver:
    name = "pursuit"

    def __init__(self, track: Track, mu_assumed: float = MU_ASSUMED,
                 look_base: float = 2.5, look_time: float = 0.35, speed_time: float = 0.25):
        self.track = track
        self.mu_assumed = mu_assumed
        self.look_base, self.look_time, self.speed_time = look_base, look_time, speed_time
        self._plan = self._speed_plan()

    def _speed_plan(self) -> list[float]:
        t = self.track
        return speed_plan(t._k, [self.mu_assumed * PARAMS.gravity] * t.n, t.ds)

    def reset(self) -> None:
        """Stateless: every action depends on the current snapshot alone."""

    def act(self, snap: Snapshot) -> tuple[float, float]:
        return (self.steer(snap.x, snap.y, snap.heading, snap.speed, snap.s),
                self.demand(snap.speed, snap.s))

    def steer(self, x: float, y: float, heading: float, speed: float, s: float) -> float:
        """Lateral control alone: a circular arc through a point on the centreline
        ahead. The throttle-only RL environment uses exactly this, every tick."""
        t, p = self.track, PARAMS
        look = self.look_base + self.look_time * speed
        gx, gy = t.position_at(s + look)
        dx, dy = gx - x, gy - y
        alpha = wrap_angle(math.atan2(dy, dx) - heading)
        if abs(alpha) > math.pi / 2:                # facing the wrong way: full lock
            return math.copysign(1.0, alpha)
        curvature = 2.0 * math.sin(alpha) / max(math.hypot(dx, dy), 1e-6)
        steer = math.atan(curvature * p.wheelbase) / p.max_steer
        return max(-1.0, min(1.0, steer))

    def demand(self, speed: float, s: float) -> float:
        """Longitudinal control alone: meet the plan a moment ahead, drag fed forward."""
        t, p, v = self.track, PARAMS, speed
        ahead = s + v * self.speed_time
        target = self._plan[int((ahead % t.length) / t.ds) % t.n]
        accel = (target - v) / self.speed_time + p.drag * v * v
        demand = accel / (p.drive if accel > 0 else p.brake)
        return max(-1.0, min(1.0, demand))
