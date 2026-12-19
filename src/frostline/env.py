"""Gymnasium-style environment (no gymnasium dependency, no window, no I/O).

    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step([steer, demand])

One action is held for 4 physics ticks (15 decisions/s). The observation and
``info`` carry no grip information; see ``evaluator_state`` for private truth.
Feature order, units and scaling are documented in docs/ENVIRONMENT.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .contracts import DT, TICKS_PER_ACTION, Diagnostics
from .scenario import Condition, GripPatch, Scenario, load_scenario
from .track import Track, harbour_circuit, wrap_angle
from .world import World

PREVIEW_M = (5.0, 12.0, 24.0, 40.0)

# (name, full scale in physical units). feature = clip(value / scale, -1, 1)
OBS_SPEC = (
    ("speed", 26.0),                # m/s
    ("yaw_rate", 2.0),              # rad/s, + left
    ("lateral", 6.0),               # m, + left; 6 m is where recovery triggers
    ("heading_error_sin", 1.0),     # kart heading minus road heading
    ("heading_error_cos", 1.0),
    ("applied_steer", 1.0),         # slew-limited steer of the latest tick
    ("applied_demand", 1.0),        # demand of the latest tick (0 while locked)
    ("accel_long", 15.0),           # m/s^2, measured, drag included; braking reaches -13.8
    ("accel_lat", 10.0),            # m/s^2, measured, + left
    ("curvature_5m", 0.1),          # 1/m, + left, track geometry only
    ("curvature_12m", 0.1),
    ("curvature_24m", 0.1),
    ("curvature_40m", 0.1),
    ("lap_progress_sin", 1.0),      # of 2 pi s / length
    ("lap_progress_cos", 1.0),
)
OBS_NAMES = tuple(name for name, _ in OBS_SPEC)
OBS_SCALE = tuple(scale for _, scale in OBS_SPEC)
NOISY = tuple(OBS_NAMES.index(n) for n in ("speed", "yaw_rate", "accel_long", "accel_lat"))


@dataclass(frozen=True)
class Box:
    """Minimal stand-in for gymnasium.spaces.Box with uniform bounds."""
    low: float
    high: float
    shape: tuple[int, ...]
    dtype: type = np.float32

    def contains(self, x) -> bool:
        x = np.asarray(x)
        return x.shape == self.shape and bool(np.all((x >= self.low) & (x <= self.high)))

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.low, self.high, self.shape).astype(self.dtype)


class FrostlineEnv:
    observation_space = Box(-1.0, 1.0, (len(OBS_SPEC),))
    action_space = Box(-1.0, 1.0, (2,))

    def __init__(self, scenario: str | Scenario = "dry", seed: int = 0,
                 progress_reward: float = 0.1, time_cost: float = 0.1,
                 track: Track | None = None):
        """reward = progress_reward * new metres past the high-water mark
        - time_cost * simulated seconds.

        ``scenario="random"`` (or random-stable, random-shift, eval...) draws a new
        grip schedule from the seeded schedule stream at every reset, and so does a
        ``Condition`` (training schedules of one research-plan cell)."""
        self.track = track if track is not None else harbour_circuit()
        self.progress_reward = progress_reward
        self.time_cost = time_cost
        self._seed_streams(seed)
        self._source = scenario
        self._world = World(self._draw(), seed, self.track)
        self._seed_streams(seed)                # the draw above was only a placeholder
        self._ready = False

    def _seed_streams(self, seed: int) -> None:
        schedule, noise, cosmetic = np.random.SeedSequence(seed).spawn(3)
        self._seed = seed
        self._schedule_rng = np.random.default_rng(schedule)  # for randomised grip schedules
        self._noise_rng = np.random.default_rng(noise)
        self.cosmetic_rng = np.random.default_rng(cosmetic)

    # -- gymnasium surface -----------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        """``seed`` restarts every random stream; None lets them run on, so
        successive episodes get fresh noise. options: {"scenario": name | Scenario}
        replaces the scenario from this episode on."""
        options = dict(options or {})
        scenario = options.pop("scenario", None)
        if options:
            raise ValueError(f"unknown reset options {sorted(options)}")
        if scenario is not None:
            if not isinstance(scenario, (Scenario, Condition)):
                load_scenario(scenario)         # fail before touching any state
            self._source = scenario
        if seed is not None:
            self._seed_streams(seed)
        self._world = World(self._draw(), self._seed, self.track)
        self._ready = True
        return self._observe(), self._info()

    def step(self, action):
        if not self._ready:
            raise RuntimeError("call reset() before step(), and after an episode has ended")
        steer, demand = action                      # also rejects wrong lengths
        steer = float(steer)
        return self._hold(lambda w: steer, float(demand))

    def _hold(self, steer_of, demand: float, after_tick=None):
        """Advance one decision: ``demand`` held for TICKS_PER_ACTION ticks, steering
        from ``steer_of(world)`` on every tick, ``after_tick(world)`` after each."""
        w = self._world
        before, tick = w.high_water, w.tick
        for _ in range(TICKS_PER_ACTION):
            w.advance(steer_of(w), demand)
            if after_tick is not None:
                after_tick(w)
            if w.finished or w.timed_out:
                self._ready = False
                break
        reward = (self.progress_reward * (w.high_water - before)
                  - self.time_cost * (w.tick - tick) * DT)
        return self._observe(), reward, w.finished, w.timed_out, self._info()

    # -- private truth, for evaluators only --------------------------------
    def evaluator_state(self) -> dict:
        """Hidden state for metrics. Must never be fed to a policy."""
        w = self._world
        diag: Diagnostics = w.diagnostics
        active: tuple[GripPatch, ...] = w.scenario.active(w.snapshot.lap)
        return {"mu": diag.mu, "saturation": diag.saturation, "saturated": diag.saturated,
                "active_patches": active, "scenario": w.scenario, "seed": self._seed,
                "snapshot": w.snapshot}

    # -- helpers -----------------------------------------------------------
    def _draw(self) -> Scenario:
        if isinstance(self._source, Scenario):
            return self._source
        if isinstance(self._source, Condition):     # a research-plan cell: training schedules
            return self._source.draw(int(self._schedule_rng.integers(2 ** 31)))
        return load_scenario(self._source, int(self._schedule_rng.integers(2 ** 31)))

    def _observe(self) -> np.ndarray:
        # reads the world's public motion state directly: building a Snapshot
        # for every decision would cost more than the features themselves
        w, t = self._world, self.track
        s = w._s
        err = wrap_angle(w._heading - t.heading_at(s))
        phase = 2.0 * math.pi * s / t.length
        near, mid, far, farther = PREVIEW_M
        raw = (w._speed, w._yaw_rate, w._lateral, math.sin(err), math.cos(err),
               w._steer, w._demand, w._ax, w._ay,
               t.curvature_at(s + near), t.curvature_at(s + mid),
               t.curvature_at(s + far), t.curvature_at(s + farther),
               math.sin(phase), math.cos(phase))
        obs = [v / k for v, k in zip(raw, OBS_SCALE)]
        noise = w.scenario.obs_noise
        if noise > 0.0:
            for i, e in zip(NOISY, self._noise_rng.normal(0.0, noise, len(NOISY)).tolist()):
                obs[i] += e
        return np.array([-1.0 if v < -1.0 else 1.0 if v > 1.0 else v for v in obs], np.float32)

    def _info(self) -> dict:
        w = self._world
        return {"tick": w.tick, "lap_ticks": tuple(w.lap_ticks), "gates_passed": len(w.gate_ticks),
                "progress": w._progress, "high_water": w.high_water,
                "excursions": w._excursions, "recovering": w._lock > 0}
