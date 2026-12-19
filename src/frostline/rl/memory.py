"""Per-bend grip evidence, carried from one lap to the next.

The proxy (it is a proxy, not a grip sensor): in a tick where the driver asks
the tyres for a lot, compare the tyre acceleration that was commanded with the
one that was achieved. Both come from public telemetry:

    commanded  rx = 5 * demand (drive) or max(9 * demand, -v / dt) (brake)
               ry = v^2 tan(0.38 * steer) / 1.6           applied steer, start-of-tick v
    achieved   ax = accel_long + 0.012 v^2                measured, drag added back
               ay = accel_lat                             measured
    expected   = min(|commanded|, NOMINAL_MU * g)         what dry tyres would deliver
    shortfall  = 1 - |achieved| / expected                0 on dry road, even when saturated

The cap matters: braking hard into a bend saturates the tyres on dry road too,
and a raw commanded-versus-achieved ratio would read that as slippery. The
nominal dry grip is a property of the kart's tyres, like its brake strength; it
is not information about the road.

A tick is *informative* only when the commanded acceleration is at least
``A_MIN`` (6 m/s^2), the kart is on the road, not in a recovery lock, and moving
faster than ``V_MIN``. A quiet straight or a gently taken bend tells nothing
about peak grip, so it leaves the memory alone.

Bookkeeping:
  * evidence is gathered per bend (``track.ICE_ZONES``) during the current lap;
  * the policy only ever sees the table frozen at the last line crossing;
  * at the line, each bend with enough informative ticks this lap takes the new
    mean shortfall and a valid bit; a bend without them keeps its last
    informative value (which may therefore be stale);
  * ``reset`` clears everything between races. Missing entries stay invalid,
    they are never filled with the true grip.
"""
from __future__ import annotations

import math

from ..contracts import DT
from ..dynamics import PARAMS, KartParams
from ..track import ICE_ZONES, Track

A_MIN = 6.0            # m/s^2 commanded before a tick counts as informative
V_MIN = 5.0            # m/s
NOMINAL_MU = 1.0       # the tyres' rated grip on dry tarmac
MIN_TICKS = 4          # informative ticks needed in one bend in one lap
DISTANCE_SCALE = 60.0  # m: distance features saturate at 1 this far out


def shortfall(speed: float, steer: float, demand: float, accel_long: float, accel_lat: float,
              p: KartParams = PARAMS) -> float | None:
    """Shortfall of one tick, or None if the tick is not informative. ``speed``
    is the start-of-tick speed; the rest is the telemetry of that tick."""
    if speed < V_MIN:
        return None
    rx = p.drive * demand if demand >= 0.0 else max(p.brake * demand, -speed / DT)
    ry = speed * speed * math.tan(steer * p.max_steer) / p.wheelbase
    commanded = math.hypot(rx, ry)
    if commanded < A_MIN:
        return None
    expected = min(commanded, NOMINAL_MU * p.gravity)
    achieved = math.hypot(accel_long + p.drag * speed * speed, accel_lat)
    return min(1.0, max(0.0, 1.0 - achieved / expected))


class GripMemory:
    def __init__(self, track: Track, zones: dict[str, tuple[float, float]] = ICE_ZONES,
                 params: KartParams = PARAMS):
        self.track, self.params = track, params
        order = sorted(zones.items(), key=lambda kv: kv[1][0])
        self.names = tuple(name for name, _ in order)
        self.bounds = tuple(b for _, b in order)
        for a, b in self.bounds:
            if not 0.0 <= a < b <= track.length:
                raise ValueError("memory zones must not wrap over the line")
        self.reset()

    def reset(self) -> None:
        n = len(self.names)
        self.value = [0.0] * n          # shown: mean shortfall at the last informative lap
        self.valid = [False] * n
        self.age = [0] * n              # laps since that value was gathered (0 = last lap)
        self._sum = [0.0] * n           # this lap, not yet shown
        self._ticks = [0] * n

    def bend_at(self, s: float) -> int | None:
        for i, (a, b) in enumerate(self.bounds):
            if a <= s < b:
                return i
        return None

    def observe(self, s: float, speed: float, steer: float, demand: float,
                accel_long: float, accel_lat: float, offroad: bool, recovering: bool) -> None:
        """One physics tick of public telemetry."""
        if offroad or recovering:
            return
        i = self.bend_at(s)
        if i is None:
            return
        x = shortfall(speed, steer, demand, accel_long, accel_lat, self.params)
        if x is not None:
            self._sum[i] += x
            self._ticks[i] += 1

    def end_lap(self) -> None:
        """At the line: informative bends overwrite the shown table, the rest age."""
        for i, ticks in enumerate(self._ticks):
            if ticks >= MIN_TICKS:
                self.value[i], self.valid[i], self.age[i] = self._sum[i] / ticks, True, 0
            elif self.valid[i]:
                self.age[i] += 1
        n = len(self.names)
        self._sum, self._ticks = [0.0] * n, [0] * n

    def upcoming(self, s: float) -> tuple[int, int, float, float]:
        """(bend, the bend after it, distance to each start in m). The current bend
        counts as upcoming, at distance 0, until the kart leaves it."""
        L = self.track.length
        for i, (a, b) in enumerate(self.bounds):
            if s < b:
                j = (i + 1) % len(self.bounds)
                d2 = self.bounds[j][0] - s if j else self.bounds[0][0] + L - s
                return i, j, max(0.0, a - s), d2
        return 0, 1, self.bounds[0][0] + L - s, self.bounds[1][0] + L - s
