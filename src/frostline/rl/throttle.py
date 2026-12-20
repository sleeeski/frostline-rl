"""Throttle-only environment: the tested pursuit controller steers, the agent
chooses brake, coast or accelerate, which keeps the learning problem small.

    env = ThrottleEnv("random", seed=0, memory="on")
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(2)     # 0 brake, 1 coast, 2 accelerate

Each decision holds its demand for 4 physics ticks while the pursuit controller
steers on every tick, exactly as it does in the scripted baseline. Reward, rules,
termination and truncation are those of ``FrostlineEnv``.

Observation: the 15 base features, then six memory features about the bend the
kart is in or approaching next ("bend") and the one after it ("next_bend"):

    bend_distance, bend_evidence, bend_valid,
    next_bend_distance, next_bend_evidence, next_bend_valid

then two race-state features a driver always knows:

    recovery_lock   fraction of the 3 s recovery lock still to run (0 when driving)
    lap             0 on the first lap, 1 on the last (lap - 1) / (laps - 1)

``memory`` selects what the evidence channels carry, with identical shapes:
    "on"        the memory from the previous laps (see memory.py)
    "masked"    evidence and valid bits always 0; distances are kept
    "shuffled"  the real table, entries permuted between bends once per episode

``corrupt`` (training only) hides real entries: from lap 2, each bend's entry is replaced with chance
``corrupt_p`` per lap, by "unmeasured" ("drop": evidence and valid 0) or by "dry" ("lie": evidence 0,
valid 1). It reads no grip: which entries are replaced is a seeded coin, independent of the ice.
                (an evaluation diagnostic: does the spatial association matter?)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..controller import PursuitDriver
from ..env import OBS_NAMES as BASE_NAMES
from ..env import OBS_SCALE, Box, FrostlineEnv
from .memory import DISTANCE_SCALE, GripMemory

DEMANDS = (-1.0, 0.0, 1.0)
MEMORY_NAMES = ("bend_distance", "bend_evidence", "bend_valid",
                "next_bend_distance", "next_bend_evidence", "next_bend_valid")
RACE_NAMES = ("recovery_lock", "lap")
OBS_NAMES = BASE_NAMES + MEMORY_NAMES + RACE_NAMES
MEMORY_SLICE = slice(len(BASE_NAMES), len(BASE_NAMES) + len(MEMORY_NAMES))
MEMORY_MODES = ("on", "masked", "shuffled")


@dataclass(frozen=True)
class Discrete:
    """Minimal stand-in for gymnasium.spaces.Discrete."""
    n: int

    def contains(self, a) -> bool:
        return isinstance(a, (int, np.integer)) and 0 <= int(a) < self.n

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(self.n))


class ThrottleEnv(FrostlineEnv):
    observation_space = Box(-1.0, 1.0, (len(OBS_NAMES),))
    action_space = Discrete(len(DEMANDS))

    def __init__(self, scenario="random", seed: int = 0, memory: str = "on", corrupt: str | None = None,
                 corrupt_p: float = 0.0, **kwargs):
        if memory not in MEMORY_MODES:
            raise ValueError(f"memory must be one of {MEMORY_MODES}, got {memory!r}")
        if corrupt not in (None, "drop", "lie") or not 0.0 <= corrupt_p <= 1.0:
            raise ValueError(f"corrupt must be None, 'drop' or 'lie' with corrupt_p in [0, 1], got "
                             f"{corrupt!r}, {corrupt_p!r}")
        self.memory_mode, self.corrupt, self.corrupt_p = memory, corrupt, corrupt_p
        super().__init__(scenario, seed, **kwargs)
        self.memory = GripMemory(self.track)
        self._steerer = PursuitDriver(self.track)
        self._order = list(range(len(self.memory.names)))
        self._hidden = [False] * len(self.memory.names)
        self.recorder, self.memory_tables = None, []

    def _seed_streams(self, seed: int) -> None:
        super()._seed_streams(seed)
        self._shuffle_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5F]))
        self._sensor_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5E]))
        self._corrupt_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5D]))

    def reset(self, seed: int | None = None, options: dict | None = None):
        obs, info = super().reset(seed, options)
        self.recorder, self.memory_tables = None, []
        self.memory.reset()
        self._laps_seen, self._v0 = 0, 0.0
        n = len(self.memory.names)
        self._order = list(range(n))
        self._hidden = [False] * n
        if self.memory_mode == "shuffled":      # a derangement: no bend keeps its own entry
            shift = int(self._shuffle_rng.integers(1, n))
            perm = self._shuffle_rng.permutation(n).tolist()
            self._order = [0] * n
            for k in range(n):
                self._order[perm[k]] = perm[(k + shift) % n]
        return self._observe(), info

    def step(self, action):
        if isinstance(action, np.ndarray):
            action = action.item()
        if not self.action_space.contains(action):
            raise ValueError(f"action must be 0 (brake), 1 (coast) or 2 (accelerate), got {action!r}")
        if not self._ready:
            raise RuntimeError("call reset() before step(), and after an episode has ended")
        return self._decide(DEMANDS[int(action)])

    def step_demand(self, demand: float):
        """Continuous throttle in [-1, 1], for scripted reference drivers only.
        Learned policies use ``step`` and its three actions."""
        if not self._ready:
            raise RuntimeError("call reset() before step(), and after an episode has ended")
        return self._decide(max(-1.0, min(1.0, float(demand))))

    @property
    def snapshot(self):
        """The public ``Snapshot`` of the current tick: what scripted drivers read."""
        return self._world.snapshot

    def record(self, driver_name: str):
        """Record every tick of the episode just reset into a ``Recording``
        (call right after ``reset``; read it with ``recorder.finish()``)."""
        from ..recording import Recorder
        self.recorder = Recorder(self._world, driver_name)
        self.memory_tables = [self.shown_table()]
        return self.recorder

    def shown_table(self) -> tuple[tuple[float, ...], tuple[bool, ...]]:
        """The per-bend table the policy is shown this lap, after masking or
        shuffling, in ``memory.names`` order."""
        m, n = self.memory, len(self.memory.names)
        if self.memory_mode == "masked":
            return (0.0,) * n, (False,) * n
        shown = [((0.0, self.corrupt == "lie") if self._hidden[i]
                  else (m.value[self._order[i]], m.valid[self._order[i]])) for i in range(n)]
        return tuple(e for e, _ in shown), tuple(v for _, v in shown)

    def _entry(self, i: int) -> tuple[float, float]:
        """(evidence, valid) shown for bend ``i``, after shuffling and corruption."""
        if self._hidden[i]:
            return (0.0, 1.0) if self.corrupt == "lie" else (0.0, 0.0)
        a = self._order[i]
        return (self.memory.value[a], 1.0) if self.memory.valid[a] else (0.0, 0.0)

    def _decide(self, demand: float):
        steer = self._steerer.steer

        def steer_of(w):
            self._steer_cmd = steer(w._x, w._y, w._heading, w._speed, w._s)
            return self._steer_cmd
        self._demand_cmd = demand
        return self._hold(steer_of, demand, self._after_tick)

    def _after_tick(self, w) -> None:
        v, ax, ay = w._speed, w._ax, w._ay
        noise = w.scenario.obs_noise
        if noise > 0.0:     # the memory reads the same noisy sensors as the policy
            ev, ex, ey = self._sensor_rng.normal(0.0, noise, 3).tolist()
            v, ax, ay = max(0.0, v + ev * OBS_SCALE[0]), ax + ex * OBS_SCALE[7], ay + ey * OBS_SCALE[8]
        self.memory.observe(w._s, self._v0, w._steer, w._demand, ax, ay, w._offroad, w._lock > 0)
        self._v0 = v
        if len(w.lap_ticks) > self._laps_seen:
            self._laps_seen = len(w.lap_ticks)
            self.memory.end_lap()
            if self.corrupt is not None:
                self._hidden = (self._corrupt_rng.random(len(self._hidden)) < self.corrupt_p).tolist()
            if self.recorder is not None:
                self.memory_tables.append(self.shown_table())
        if self.recorder is not None:
            self.recorder.append(self._steer_cmd, self._demand_cmd, w.snapshot)

    def memory_features(self) -> np.ndarray:
        m = self.memory
        i, j, d1, d2 = m.upcoming(self._world._s)
        if self.memory_mode == "masked":
            e1 = v1 = e2 = v2 = 0.0
        else:
            (e1, v1), (e2, v2) = self._entry(i), self._entry(j)
        return np.array([min(d1 / DISTANCE_SCALE, 1.0), e1, v1,
                         min(d2 / DISTANCE_SCALE, 1.0), e2, v2], np.float32)

    def _observe(self) -> np.ndarray:
        base = super()._observe()
        if not hasattr(self, "memory"):         # during FrostlineEnv.__init__
            return base
        return np.concatenate((base, self.memory_features(), self.race_features()))

    def race_features(self) -> np.ndarray:
        w = self._world
        laps = w.scenario.laps
        return np.array([w._lock / max(w.recover_ticks, 1), (w._lap - 1) / (laps - 1) if laps > 1 else 0.0],
                        np.float32)
