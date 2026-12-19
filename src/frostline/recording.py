"""Deterministic race recordings: every action and every Snapshot of one run.

Tick indexing: ``snapshots[n]`` is the state AFTER n ticks, so ``snapshots[0]`` is
the spawn and ``len(snapshots) == len(actions) + 1``. ``actions[n]`` is the
command that led from ``snapshots[n]`` to ``snapshots[n + 1]``.

On disk a run is a directory with ``run.json`` (metadata) and ``ticks.npz``
(one column per Snapshot field). Pickle is never used.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from . import __version__
from .contracts import (DT, EV_FINISH, EV_GATE, EV_LAP, EV_OFFROAD, EV_RECOVER, EV_TIMEOUT,
                        Driver, Snapshot)
from .dynamics import PARAMS, KartParams
from .scenario import Scenario
from .track import Track, harbour_circuit
from .world import World

FORMAT = 1
# bit order equals the order in which World emits events within a tick
_EVENTS = (EV_OFFROAD, EV_RECOVER, EV_GATE, EV_LAP, EV_FINISH, EV_TIMEOUT)
_OPTIONAL = ("last_lap_ticks", "best_lap_ticks")     # None is stored as -1
_FIELDS = tuple(f.name for f in fields(Snapshot))


@dataclass
class Recording:
    scenario: Scenario
    seed: int
    driver: str
    assisted: bool
    track_hash: str
    scenario_hash: str
    version: str
    dt: float
    actions: np.ndarray                 # (ticks, 2) float64: steer, demand
    snapshots: list[Snapshot]
    gate_ticks: list[int]
    params: KartParams = field(default=PARAMS)

    def snapshot_at(self, tick: int) -> Snapshot:
        """State after ``tick`` ticks, holding the last one once the run is over."""
        return self.snapshots[max(0, min(int(tick), len(self.snapshots) - 1))]

    def check_compatible(self, track: Track, scenario: Scenario,
                         params: KartParams = PARAMS) -> None:
        if self.track_hash != track.hash:
            raise ValueError(f"recording is from another track ({self.track_hash} != {track.hash})")
        if self.scenario_hash != scenario.hash:
            raise ValueError(f"recording is from another scenario ({self.scenario.name!r} "
                             f"{self.scenario_hash} != {scenario.name!r} {scenario.hash})")
        if self.params != params:
            raise ValueError("recording used different kart parameters")

    def verify(self, track: Track | None = None) -> float:
        """Re-simulate from the actions; largest absolute error over all numeric
        Snapshot fields. Any discrete mismatch (flag, event, gate) gives inf."""
        track = track if track is not None else harbour_circuit()
        self.check_compatible(track, self.scenario, self.params)
        if self.dt != DT:
            raise ValueError(f"recording uses timestep {self.dt}, this build {DT}")
        if len(self.snapshots) != len(self.actions) + 1:
            return math.inf
        world = World(self.scenario, self.seed, track, self.params)
        worst = _difference(world.snapshot, self.snapshots[0])
        for (steer, demand), expected in zip(self.actions.tolist(), self.snapshots[1:]):
            worst = max(worst, _difference(world.step(steer, demand), expected))
        return worst if world.gate_ticks == list(self.gate_ticks) else math.inf

    # -- storage -----------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        columns = {}
        for name in _FIELDS:
            values = [getattr(s, name) for s in self.snapshots]
            if name == "events":
                values = [sum(1 << _EVENTS.index(e) for e in ev) for ev in values]
            elif name in _OPTIONAL:
                values = [-1 if v is None else v for v in values]
            columns["snap_" + name] = np.array(values)
        np.savez_compressed(path / "ticks.npz", actions=self.actions, **columns)
        meta = {"format": FORMAT, "version": self.version, "driver": self.driver,
                "assisted": self.assisted, "seed": self.seed, "dt": self.dt,
                "ticks": len(self.actions), "track_hash": self.track_hash,
                "scenario_hash": self.scenario_hash, "scenario": self.scenario.to_dict(),
                "params": asdict(self.params), "gate_ticks": self.gate_ticks}
        (path / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> "Recording":
        path = Path(directory)
        meta = json.loads((path / "run.json").read_text())
        if not isinstance(meta, dict):
            raise ValueError(f"{path / 'run.json'} is not a recording")
        if meta.get("format") != FORMAT:
            raise ValueError(f"unsupported recording format {meta.get('format')!r} in {path}")
        scenario = Scenario.from_dict(meta["scenario"])
        if scenario.hash != meta["scenario_hash"]:
            raise ValueError(f"scenario in {path} does not match its recorded hash")
        with np.load(path / "ticks.npz", allow_pickle=False) as data:
            actions = data["actions"]
            columns = [data["snap_" + name].tolist() for name in _FIELDS]
        for i, name in enumerate(_FIELDS):
            if name == "events":
                columns[i] = [tuple(e for b, e in enumerate(_EVENTS) if v >> b & 1)
                              for v in columns[i]]
            elif name in _OPTIONAL:
                columns[i] = [None if v < 0 else v for v in columns[i]]
        snapshots = [Snapshot(*row) for row in zip(*columns, strict=True)]
        if actions.shape != (meta["ticks"], 2) or len(snapshots) != meta["ticks"] + 1:
            raise ValueError(f"truncated or inconsistent recording in {path}")
        return cls(scenario, meta["seed"], meta["driver"], meta["assisted"], meta["track_hash"],
                   meta["scenario_hash"], meta["version"], meta["dt"], actions, snapshots,
                   list(meta["gate_ticks"]), KartParams(**meta["params"]))


class Recorder:
    """Collects a run tick by tick. Create it on a world that is still at tick 0."""

    def __init__(self, world: World, driver_name: str):
        first = world.snapshot
        if first.tick != 0:
            raise ValueError("recording must start at tick 0")
        self.driver = driver_name
        self.assisted = False
        self._scenario, self._seed = world.scenario, world.seed
        self._track_hash, self._params = world.track.hash, world.params
        self._actions: list[tuple[float, float]] = []
        self._snapshots = [first]

    def append(self, steer: float, demand: float, snapshot: Snapshot) -> None:
        """Pass the command given to ``World.step`` and the Snapshot it returned.
        Steps of an already finished world (tick unchanged) are ignored."""
        last = self._snapshots[-1]
        if snapshot.tick == last.tick and (last.finished or last.timed_out):
            return
        if snapshot.tick != last.tick + 1:
            raise ValueError(f"expected tick {last.tick + 1}, got {snapshot.tick}")
        self._actions.append((float(steer), float(demand)))
        self._snapshots.append(snapshot)

    def finish(self) -> Recording:
        return Recording(
            self._scenario, self._seed, self.driver, self.assisted, self._track_hash,
            self._scenario.hash, __version__, DT,
            np.array(self._actions, dtype=np.float64).reshape(-1, 2), list(self._snapshots),
            [s.tick for s in self._snapshots if EV_GATE in s.events], self._params)


def record_run(scenario: Scenario, driver: Driver, seed: int = 0,
               track: Track | None = None) -> Recording:
    """Race ``driver`` to the finish or timeout."""
    world = World(scenario, seed, track)
    recorder = Recorder(world, getattr(driver, "name", type(driver).__name__))
    driver.reset()
    snap = world.snapshot
    while not world.done:
        steer, demand = driver.act(snap)
        snap = world.step(steer, demand)
        recorder.append(steer, demand, snap)
    return recorder.finish()


def split_ticks(player: Snapshot, ghost: Recording) -> int | None:
    """Player minus ghost, in ticks, at the player's latest gate (same lap and
    gate for both). None before the first gate or where the ghost never got."""
    k = player.gates_passed - 1
    if not 0 <= k < len(ghost.gate_ticks):
        return None
    return player.gate_tick - ghost.gate_ticks[k]


def _difference(a: Snapshot, b: Snapshot) -> float:
    worst = 0.0
    for name in _FIELDS:
        p, q = getattr(a, name), getattr(b, name)
        if p == q:
            continue
        if p is None or q is None or isinstance(p, (bool, tuple)) or not abs(p - q) < math.inf:
            return math.inf
        worst = max(worst, abs(p - q))
    return worst
