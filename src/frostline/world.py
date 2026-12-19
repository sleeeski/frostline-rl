"""Deterministic race world: kart + track + rules, advanced in 60 Hz ticks.

Progress is one unwrapped number: 0 is the first pass of the line, the spawn is
at -4, lap n ends at n * length. It is integrated from wrap-aware nearest-road
deltas, so reversing over the line simply lowers it. Gate k (0-based, over the
whole race) sits at progress (k // G) * length + GATES_S[k % G], G = 11.

Counting convention: the line crossing just after the spawn IS gate k = 0 and
counts in ``gates_passed``; it completes no lap. A three-lap race therefore has
1 + 3 * 11 = 34 gate passes, and the passes k = 11, 22, 33 complete the laps.
The race clock and lap 1 start at tick 0 (the green light), not at that crossing,
so lap times always add up to the total.
"""
from __future__ import annotations

import math

from .contracts import (EV_FINISH, EV_GATE, EV_LAP, EV_OFFROAD, EV_RECOVER, EV_TIMEOUT,
                        PHYSICS_HZ, Diagnostics, Snapshot)
from .dynamics import PARAMS, KartParams, step_kart
from .scenario import RECOVER_S, Scenario
from .track import GATES_S, Track, harbour_circuit

SPAWN_PROGRESS = -4.0
RECOVER_MARGIN = 1.5        # m beyond the road edge at which the kart is restored
VALID_MARGIN = 1.0          # m inside the edge: restored poses are pulled in to here
REARM_MARGIN = 0.5          # m inside the edge before a new excursion can be counted
RECOVER_SPEED = 0.0         # m/s, upper bound after a recovery: a standing restart
# Controls are ignored this long by default (Scenario.recover_s sets it per race). With
# 1 s, crashing through ice was faster than slowing down for it; see scripts/belief_study.py.
RECOVER_TICKS = round(RECOVER_S * PHYSICS_HZ)
_WINDOW = 3                 # segments searched either side of the last projection


class World:
    def __init__(self, scenario: Scenario, seed: int = 0, track: Track | None = None,
                 params: KartParams = PARAMS):
        self.scenario = scenario
        self.recover_ticks = round(scenario.recover_s * PHYSICS_HZ)
        self.track = track if track is not None else harbour_circuit()
        self.params = params
        for p in scenario.patches:
            if max(p.s_start, p.s_end) > self.track.length:
                raise ValueError(f"grip patch {p.name!r} lies beyond the {self.track.length:.1f} m lap")
        self.seed = seed
        self.reset()

    # -- lifecycle -------------------------------------------------------
    def reset(self, seed: int | None = None) -> Snapshot:
        """Back to the grid, tick 0. The world itself draws no random numbers;
        the seed is carried for recordings and for seeded schedules."""
        if seed is not None:
            self.seed = seed
        t = self.track
        self._x, self._y = t.position_at(SPAWN_PROGRESS)
        self._heading = t.heading_at(SPAWN_PROGRESS)
        self._speed = self._steer = self._demand = 0.0
        self._ax = self._ay = self._yaw_rate = 0.0
        p = t.project(self._x, self._y)
        self._index, self._s, self._lateral = p.index, p.s, p.lateral
        self._progress = t.delta_s(0.0, p.s)
        self.high_water = self._progress
        self._distance = 0.0
        self.tick = 0
        self._lap = 1
        self._lap_start = 0
        self._last_lap = self._best_lap = None
        self.gate_ticks: list[int] = []
        self.lap_ticks: list[int] = []
        self._next_gate = 0.0                   # progress of the next ordered gate
        self._offroad = False
        self._armed = True                      # next departure counts as an excursion
        self._excursions = 0
        self._lock = 0
        self._valid = (self._progress, self._lateral)
        self.finished = self.timed_out = False
        self._timeout_ticks = round(self.scenario.timeout_s * PHYSICS_HZ)
        self._saturation = 0.0
        self._mu = self.scenario.mu_at(self._s, 1)
        self.events: tuple[str, ...] = ()
        self._snap: Snapshot | None = None
        return self.snapshot

    @property
    def done(self) -> bool:
        return self.finished or self.timed_out

    def step(self, steer: float, demand: float) -> Snapshot:
        """Advance exactly one tick. Once done, nothing moves (events clear)."""
        self.advance(steer, demand)
        return self.snapshot

    # -- simulation ------------------------------------------------------
    def advance(self, steer: float, demand: float) -> None:
        """``step`` without building the Snapshot (used for held env actions)."""
        steer, demand = float(steer), float(demand)
        if not (math.isfinite(steer) and math.isfinite(demand)):
            raise ValueError(f"non-finite action ({steer}, {demand})")
        self._snap = None
        self.events = ()
        if self.finished or self.timed_out:
            return
        steer = -1.0 if steer < -1.0 else 1.0 if steer > 1.0 else steer
        demand = -1.0 if demand < -1.0 else 1.0 if demand > 1.0 else demand
        if self._lock:
            self._lock -= 1
            steer = demand = 0.0
        self._demand = demand
        self.tick += 1

        # 1. motion, with the grip of the road under the start-of-tick pose
        self._mu = self.scenario.mu_at(self._s, self._lap)
        (self._x, self._y, self._heading, self._speed, self._steer,
         self._ax, self._ay, self._yaw_rate, self._saturation) = step_kart(
            self._x, self._y, self._heading, self._speed, self._steer,
            steer, demand, self._mu, self._offroad, self.params)
        self._distance += self._speed / PHYSICS_HZ

        # 2. projection onto nearby road only, walking on if the window edge is hit
        track, hint = self.track, self._index
        p = track.project(self._x, self._y, hint, _WINDOW)
        for _ in range(8):
            if (p.index - hint + _WINDOW) % track.n not in (0, 2 * _WINDOW):
                break
            hint = p.index
            p = track.project(self._x, self._y, hint, _WINDOW)
        self._progress += track.delta_s(self._s, p.s)
        self._index, self._s, self._lateral = p.index, p.s, p.lateral

        # 3. rules
        self._judge_road()
        if EV_RECOVER not in self.events:       # being put back never earns anything
            if self._progress > self.high_water:
                self.high_water = self._progress
            if self._progress >= self._next_gate:
                self._pass_gate()
        if not self.finished and self.tick >= self._timeout_ticks:
            self.timed_out = True
            self.events += (EV_TIMEOUT,)

    def _judge_road(self) -> None:
        half, off = self.track.half_width, abs(self._lateral)
        self._offroad = off > half
        if not self._offroad:
            inside = half - VALID_MARGIN
            self._valid = (self._progress, max(-inside, min(inside, self._lateral)))
        if off <= half - REARM_MARGIN:
            self._armed = True
        elif self._offroad and self._armed:
            self._armed = False
            self._excursions += 1
            self.events += (EV_OFFROAD,)
        if off > half + RECOVER_MARGIN:
            self._recover()

    def _recover(self) -> None:
        """Back to the last valid place on the road, squared up with it. Never
        ahead of where the kart left, even when it was driving backwards."""
        progress, lateral = self._valid
        progress = min(progress, self._progress)
        t = self.track
        self._x, self._y = t.position_at(progress, lateral)
        p = t.project(self._x, self._y)
        self._index, self._s, self._lateral = p.index, p.s, p.lateral
        self._progress = progress + t.delta_s(progress, p.s)    # keep s and progress locked
        self._heading = p.heading
        self._speed = min(self._speed, RECOVER_SPEED)
        self._steer = self._ax = self._ay = self._yaw_rate = 0.0
        self._offroad = False
        self._armed = True
        self._lock = self.recover_ticks
        self.events += (EV_RECOVER,)

    def _pass_gate(self) -> None:
        self.gate_ticks.append(self.tick)
        k, n = len(self.gate_ticks), len(GATES_S)   # k = index of the next gate
        self._next_gate = (k // n) * self.track.length + GATES_S[k % n]
        self.events += (EV_GATE,)
        if k == 1 or (k - 1) % n:
            return
        lap_time = self.tick - self._lap_start
        self.lap_ticks.append(lap_time)
        self._last_lap = lap_time
        self._best_lap = lap_time if self._best_lap is None else min(self._best_lap, lap_time)
        self._lap_start = self.tick
        self.events += (EV_LAP,)
        if self._lap == self.scenario.laps:
            self.finished = True
            self.events += (EV_FINISH,)
        else:
            self._lap += 1

    # -- views -----------------------------------------------------------
    @property
    def snapshot(self) -> Snapshot:
        if self._snap is None:
            self._snap = Snapshot(
                self.tick, self._x, self._y, self._heading, self._speed, self._yaw_rate,
                self._steer, self._demand, self._ax, self._ay, self._s, self._lateral,
                self._progress, self._distance, self._lap, self.scenario.laps,
                len(self.gate_ticks), self.gate_ticks[-1] if self.gate_ticks else -1,
                self.tick, self._lap_start, self._last_lap, self._best_lap,
                self._offroad, self._lock > 0, self._excursions,
                self.finished, self.timed_out, self.events)
        return self._snap

    @property
    def diagnostics(self) -> Diagnostics:
        """Evaluator-only truth for the most recent tick."""
        return Diagnostics(self._mu, self._saturation, self._saturation > 1.0)
