"""Reduced planar kart model: one pure function, plain floats, no state.

This is a friction-limited point model with a bicycle steering law. It has no
true sideslip: a saturated kart understeers (runs wide), it does not spin.

Integration order for one tick (all right-hand sides use start-of-tick speed):
    1. steer   <- steer moved towards its command by at most steer_rate * dt
    2. tyres   <- requested (ax, ay) scaled onto the circle of radius mu * g
    3. speed   <- speed + (tyre ax - drag - grass drag) * dt, clamped to [0, cap]
    4. heading <- heading + yaw_rate * dt,  yaw_rate = ay / max(old speed, 0.5)
    5. x, y    <- moved along the NEW heading by NEW speed * dt
Positive steer, yaw and lateral acceleration all mean LEFT.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .contracts import DT, GRAVITY, MAX_STEER, SPEED_CAP, WHEELBASE


@dataclass(frozen=True, slots=True)
class KartParams:
    drive: float = 5.0         # m/s^2 at demand +1
    brake: float = 9.0         # m/s^2 at demand -1
    drag: float = 0.012        # 1/m, quadratic; terminal speed is about 20.4 m/s
    grass_drag: float = 0.6    # 1/s, linear; terminal speed on grass is about 7.4 m/s
    steer_rate: float = 4.0    # full-scale steer units per second (0 to lock in 0.25 s)
    max_steer: float = MAX_STEER
    wheelbase: float = WHEELBASE
    speed_cap: float = SPEED_CAP
    gravity: float = GRAVITY


PARAMS = KartParams()


def tyre_accel(speed: float, steer: float, demand: float, mu: float,
               p: KartParams = PARAMS, dt: float = DT) -> tuple[float, float, float]:
    """Achieved tyre (ax, ay) and saturation = requested / available force."""
    if demand >= 0.0:
        rx = p.drive * demand
    else:
        # never ask the brakes for more than stops the kart within this tick
        rx = max(p.brake * demand, -speed / dt)
    ry = speed * speed * math.tan(steer * p.max_steer) / p.wheelbase
    requested, available = math.hypot(rx, ry), mu * p.gravity
    if requested <= available:
        return rx, ry, (requested / available if available > 0.0 else 0.0)
    scale = available / requested
    return scale * rx, scale * ry, (requested / available if available > 0.0 else math.inf)


def step_kart(x: float, y: float, heading: float, speed: float, steer: float,
              steer_cmd: float, demand: float, mu: float, on_grass: bool = False,
              p: KartParams = PARAMS, dt: float = DT):
    """Advance one tick. Returns
    (x, y, heading, speed, steer, accel_long, accel_lat, yaw_rate, saturation).
    ``accel_long`` is the net achieved change of speed, drag included."""
    slew = p.steer_rate * dt
    d = steer_cmd - steer
    steer = steer_cmd if -slew <= d <= slew else steer + math.copysign(slew, d)

    tx, ay, saturation = tyre_accel(speed, steer, demand, mu, p, dt)
    resist = p.drag * speed * speed
    if on_grass:
        resist += p.grass_drag * speed
    v = speed + (tx - resist) * dt
    v = 0.0 if v < 0.0 else p.speed_cap if v > p.speed_cap else v

    yaw_rate = ay / (speed if speed > 0.5 else 0.5)
    heading += yaw_rate * dt
    if heading > math.pi:
        heading -= 2.0 * math.pi
    elif heading < -math.pi:
        heading += 2.0 * math.pi
    return (x + v * math.cos(heading) * dt, y + v * math.sin(heading) * dt, heading, v,
            steer, (v - speed) / dt, ay, yaw_rate, saturation)
