"""Puffs, ice chips, exhaust and drifting snow.

Everything is emitted from *public* telemetry: speed, applied steering, applied
demand and the off-road flag. Achieved acceleration is deliberately not used,
because achieved-versus-requested would give the hidden grip away.
"""
from __future__ import annotations

import math

import numpy as np

from ..contracts import MAX_STEER, WHEELBASE
from .ground import CAM_H, CX, FOCAL, HORIZON
from .palette import tone
from .pixelart import to_surface

DT = 1 / 60


def requested_lateral(snap) -> float:
    """Lateral acceleration the driver is asking for, m/s^2 (+ left)."""
    return snap.speed ** 2 * math.tan(snap.steer * MAX_STEER) / WHEELBASE


def _hash(a: int, b: int) -> float:
    n = (a * 374761393 + b * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65536.0


# Hand-placed lobes (x, y, r) of a unit cloud; three silhouettes so puffs differ.
_LOBES = (
    ((-0.28, 0.10, 0.60), (0.30, 0.16, 0.58), (0.02, -0.30, 0.62)),
    ((-0.34, -0.06, 0.56), (0.18, -0.22, 0.62), (0.22, 0.30, 0.54), (-0.14, 0.32, 0.48)),
    ((0.0, 0.0, 0.78), (-0.44, 0.26, 0.44), (0.46, 0.20, 0.46)),
)


def _puff(size: int, age: int, ramp: str, form: int = 0) -> np.ndarray:
    """Lumpy cloud: each lobe is lit from the upper left; it dissolves with age."""
    n = size + 2
    yy, xx = (np.mgrid[0:n, 0:n] - (n - 1) / 2) / (size / 2)
    out = np.zeros((n, n, 4), np.uint8)
    cols = np.array([tone(ramp, i) for i in range(5)])
    for lx, ly, r in _LOBES[form % 3]:
        dx, dy = (xx - lx) / r, (yy - ly) / r
        m = dx * dx + dy * dy <= 1
        l = -0.55 * dx - 0.85 * dy + (ly < 0) * 0.15          # noqa: E741
        t = np.where(l > 0.35, 4, np.where(l > -0.25, 3, np.where(l > -0.72, 2, 1)))
        out[m, :3] = cols[t[m]]
        out[m, 3] = 255
    gy, gx = np.mgrid[0:n, 0:n]
    if age == 2:
        out[(gx + gy) % 2 == 0, 3] = 0
    elif age == 1:
        out[((gx + gy) % 2 == 0) & (yy > 0.1), 3] = 0
    return out


class Effects:
    MAX = 220

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._sprites: dict = {}
        rng = np.random.default_rng(1000 + seed)
        self.flakes = rng.random((46, 3)) * (44.0, 44.0, 5.2)
        self.reset()

    def reset(self) -> None:
        self.p: list[list] = []                # x y z vx vy vz age life kind radius
        self.tick = None

    def _emit(self, *v):
        if len(self.p) < self.MAX:
            self.p.append(list(v))

    def update(self, a, b) -> None:
        """Advance from snapshot a to snapshot b, one simulation tick at a time."""
        n = b.tick - a.tick
        for k in range(1, n + 1):
            u = k / n
            self._step(b.tick - n + k, a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, b)

    def _step(self, tick, x, y, s) -> None:
        live = []
        for q in self.p:
            q[6] += 1
            if q[6] < q[7]:
                q[0] += q[3] * DT
                q[1] += q[4] * DT
                q[2] = max(q[2] + q[5] * DT, 0.02)
                if q[8] == "chip":
                    q[5] -= 9.0 * DT
                else:
                    q[3] *= 0.94
                    q[4] *= 0.94
                live.append(q)
        self.p = live
        if s.finished or s.recovering:
            return
        h = lambda i: _hash(tick * 16 + i, self.seed + 7)     # noqa: E731
        c, sn = math.cos(s.heading), math.sin(s.heading)
        ask = requested_lateral(s)
        slip = max(0.0, min((abs(ask) - 4.6) / 5.0, 1.0)) if s.speed > 5 else 0.0
        brake = min(max(-s.demand - 0.25, 0) * 1.4, 1.0) if s.speed > 4 else 0.0
        plow = 1.0 if s.offroad and s.speed > 2 else 0.0
        power = max(slip, brake, plow)
        for side in (-1, 1):
            wx = x - 0.42 * c - side * 0.47 * -sn
            wy = y - 0.42 * sn - side * 0.47 * c
            outward = -math.copysign(1.0, ask) if slip else side
            if power and (tick + (side > 0)) % (3 if power > 0.6 else 5) == 0:
                v = s.speed * 0.80
                ox = -sn * outward * (0.5 + 1.6 * slip)
                oy = c * outward * (0.5 + 1.6 * slip)
                self._emit(wx, wy, 0.10 + 0.06 * h(1), c * v + ox, sn * v + oy, 0.9 + 0.7 * h(2), 0,
                           13 + int(9 * h(3)), "puff", 0.065 + 0.05 * power + 0.035 * h(4))
            if max(slip, plow) > 0.25 and (tick + side) % 2 == 0:
                v = s.speed * (0.5 + 0.35 * h(5))
                k = outward * (1.4 + 2.6 * h(6 + side))
                self._emit(wx, wy, 0.08, c * v - sn * k, sn * v + c * k, 1.6 + 2.0 * h(8), 0,
                           10 + int(9 * h(9)), "chip", 0.03)
        if s.demand > 0.4 and tick % (5 if s.speed < 9 else 9) == 0:
            side = 1 if (tick // 5) % 2 else -1
            self._emit(x - 0.5 * c - side * 0.27 * -sn, y - 0.5 * sn - side * 0.27 * c, 0.42, c * s.speed * 0.90,
                       sn * s.speed * 0.90, 0.8, 0, 8 + tick % 3, "smoke", 0.03)

    def _sprite(self, size, age, ramp, form):
        k = (size, age, ramp, form)
        if k not in self._sprites:
            self._sprites[k] = to_surface(_puff(size, age, ramp, form))
        return self._sprites[k]

    def draw(self, surf, cx, cy, heading) -> None:
        fx, fy = math.cos(heading), math.sin(heading)
        for x, y, z0, _vx, _vy, _vz, age, life, kind, rad in sorted(
                self.p, key=lambda q: -((q[0] - cx) * fx + (q[1] - cy) * fy)):
            qx, qy = x - cx, y - cy
            z = qx * fx + qy * fy
            if z < 1.5:
                continue
            sx = CX + FOCAL * (qx * fy - qy * fx) / z
            sy = HORIZON + FOCAL * (CAM_H - z0) / z
            if kind == "chip":
                n = 2 if z < 5 and age < life * 0.6 else 1
                surf.fill(tone("snow", 4 if age % 3 else 1), (int(sx), int(sy), n, n))
                continue
            t = age / life
            size = max(2 if kind == "smoke" else 3, min(4 if kind == "smoke" else 13, int(2 * rad * (1 + 1.3 * t) * FOCAL / z)))
            sp = self._sprite(size, 0 if t < 0.45 else 1 if t < 0.75 else 2, "snow" if kind == "puff" else "cream",
                              int(life) % 3)
            surf.blit(sp, (int(sx) - size // 2 - 1, int(sy) - size // 2 - 1))

    def draw_snow(self, surf, tick, cx, cy, heading, speed) -> None:
        """Sparse flakes fixed in a wrapping volume: they streak only because we move."""
        fx, fy = math.cos(heading), math.sin(heading)
        t = tick * DT
        f = self.flakes
        gx = (f[:, 0] - 1.2 * t - cx) % 44 - 22
        gy = (f[:, 1] - 0.5 * t - cy) % 44 - 22
        gz = (f[:, 2] - 0.8 * t) % 5.2
        z = gx * fx + gy * fy
        r = gx * fy - gy * fx
        tail = 0.022 * speed
        ok = (z > 2.5) & (z < 20)
        for zz, rr, hh in zip(z[ok].tolist(), r[ok].tolist(), gz[ok].tolist()):
            k = FOCAL / zz
            x0, y0 = CX + rr * k, HORIZON + (CAM_H - hh) * k
            if not (0 <= x0 < 320 and 0 <= y0 < 180) or (112 < x0 < 208 and y0 > 92):
                continue
            k2 = FOCAL / (zz + tail)
            dx, dy = x0 - (CX + rr * k2), y0 - (HORIZON + (CAM_H - hh) * k2)
            n = max(1, min(9, int(max(abs(dx), abs(dy)))))
            col = tone("snow", 4 if zz < 9 else 3)
            for j in range(n):
                u = j / n
                surf.set_at((int(x0 - dx * u), int(y0 - dy * u)), col if j < n * 0.6 else tone("snow", 1))
