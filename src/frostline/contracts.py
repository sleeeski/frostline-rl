"""Shared interfaces between simulation, presentation and the RL environment.

Dependency rule (enforced by tests):
    contracts, track, scenario  <-  dynamics, world, controller, env, recording
    contracts, track, scenario  <-  render (read-only consumer of Snapshot)
    app / cli may import both sides. Simulation never imports pygame or render.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

PHYSICS_HZ = 60
DT = 1.0 / PHYSICS_HZ
TICKS_PER_ACTION = 4          # env holds one action for 4 physics ticks
GRAVITY = 9.81
WHEELBASE = 1.6
MAX_STEER = 0.38              # rad
SPEED_CAP = 26.0              # m/s

# Event flags that may appear in Snapshot.events on the tick they happen.
EV_GATE = "gate"              # an ordered checkpoint (incl. the line) was passed
EV_LAP = "lap"                # a valid lap was completed
EV_FINISH = "finish"
EV_TIMEOUT = "timeout"
EV_OFFROAD = "offroad"        # excursion started (once per excursion)
EV_RECOVER = "recover"        # kart was restored to the last valid pose


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Public state after a physics tick. Contains NO grip information."""
    tick: int
    x: float
    y: float
    heading: float            # rad, CCW from +x
    speed: float              # m/s, >= 0
    yaw_rate: float           # rad/s, + left
    steer: float              # applied (slew-limited) steering, [-1, 1], + = LEFT
    demand: float             # applied longitudinal demand, [-1, 1]
    accel_long: float         # achieved m/s^2
    accel_lat: float          # achieved m/s^2, + left
    s: float                  # arc length in [0, track.length)
    lateral: float            # m, + left
    progress: float           # unwrapped signed metres from the line; spawn is < 0
    distance: float           # cumulative metres travelled (drives the wheel animation)
    lap: int                  # current lap, 1..total_laps (stays total_laps once finished)
    total_laps: int
    gates_passed: int         # total valid ordered gates so far (monotonic)
    gate_tick: int            # tick of the latest gate, -1 before the first
    elapsed_ticks: int        # race clock; frozen at the finish
    lap_start_tick: int
    last_lap_ticks: int | None
    best_lap_ticks: int | None
    offroad: bool
    recovering: bool
    excursions: int
    finished: bool
    timed_out: bool
    events: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Diagnostics:
    """PRIVATE evaluator truth. Never reaches the policy; the renderer accepts
    it only for the explicitly marked spectator overlay."""
    mu: float
    saturation: float         # requested tyre force / available (>1 = sliding)
    saturated: bool


@dataclass(frozen=True, slots=True)
class FrameContext:
    """Everything besides the player Snapshot that a frame may show."""
    ghost: Snapshot | None = None
    split_ticks: int | None = None          # player - ghost at last shared gate
    countdown: str | None = None            # "3", "2", "1", "GO"
    paused: bool = False
    assisted: bool = False                  # autopilot was used in this run
    ice: tuple | None = None                # GripPatches to paint as frost; None = off
    replay: bool = False
    diagnostics: Diagnostics | None = None  # non-None => spectator overlay on
    patches: tuple = ()                     # active GripPatch, overlay only


class Driver(Protocol):
    def reset(self) -> None: ...
    def act(self, snap: Snapshot) -> tuple[float, float]:
        """Return (steer, demand), each in [-1, 1], from public state only."""
        ...
