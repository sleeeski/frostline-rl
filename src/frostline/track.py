"""Harbour Circuit geometry. Pure NumPy/stdlib; no simulation state, no rendering.

World frame: metres, x right, y up, heading in radians CCW from +x.
``lateral`` offset is positive to the LEFT of travel; signed curvature is
positive for LEFT turns. This module is the only source of course geometry:
dynamics, controller, observation and the ground atlas all use these samples.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# A long home straight, two comparable
# left-hand test bends (crane R~17 m, lighthouse R~15 m) that are both reached at
# speed, and a western loop of slipway, net loft hairpin, quay sprint and kink.
CONTROL_POINTS = (
    (-12, 0), (14, 0), (40, 0), (66, 0), (84, 8), (89, 25), (82, 43), (73, 58),
    (57, 62), (46, 51), (38, 38), (23, 35), (13, 46), (6, 64), (-1, 82),
    (-14, 95), (-32, 92), (-41, 77), (-44, 60), (-53, 46), (-69, 43), (-80, 54),
    (-92, 66), (-109, 62), (-117, 46), (-119, 26), (-118, 6), (-108, -9),
    (-90, -11), (-72, -3), (-54, 3), (-34, 0),
)
START_XY = (15.0, 0.0)
ROAD_WIDTH = 9.0
SAMPLE_SPACING = 0.25
SMOOTH_SIGMA_M = 4.5  # rounds the C1 joints of the spline into continuous curvature

# Named stretches by arc length (s_start, s_end). Landmarks, boards, scenarios
# and telemetry all refer to these.
SECTORS = {
    "start_straight": (0.0, 41.0),
    "crane_bend": (41.0, 100.0),        # test bend A
    "container_s": (100.0, 205.0),
    "lighthouse_run": (205.0, 230.0),
    "lighthouse_turn": (230.0, 298.0),  # test bend B
    "slipway": (298.0, 358.0),
    "net_loft_hairpin": (358.0, 410.0),
    "ferry_sprint": (410.0, 446.0),
    "harbour_bend": (446.0, 500.0),
    "breakwater_kink": (500.0, 545.0),
    "home_straight": (545.0, 596.2),    # ends at the line, s = length
}
# Ordered checkpoints. Gate 0 is the start/finish line.
GATES_S = (0.0, 60.0, 115.0, 165.0, 215.0, 270.0, 330.0, 385.0, 430.0, 480.0, 530.0)
# Where a schedule may put ice: the approach and apex of every real bend.
ICE_ZONES = {
    "crane": (40.0, 96.0),
    "container": (110.0, 152.0),
    "dock": (156.0, 200.0),
    "lighthouse": (228.0, 284.0),
    "slipway": (300.0, 354.0),
    "net_loft": (356.0, 408.0),
    "harbour": (438.0, 494.0),
}


@dataclass(frozen=True)
class Projection:
    s: float            # arc length in [0, length)
    lateral: float      # signed, + left
    heading: float      # tangent heading of the road
    curvature: float    # signed, + left
    index: int          # segment index, pass back as hint


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _catmull_rom(points: np.ndarray, per_seg: int = 400) -> np.ndarray:
    """Closed centripetal Catmull-Rom (alpha = 0.5), Barry-Goldman form."""
    n = len(points)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = (points[(i + k) % n] for k in (-1, 0, 1, 2))
        t0 = 0.0
        t1 = t0 + math.sqrt(np.linalg.norm(p1 - p0))
        t2 = t1 + math.sqrt(np.linalg.norm(p2 - p1))
        t3 = t2 + math.sqrt(np.linalg.norm(p3 - p2))
        t = np.linspace(t1, t2, per_seg, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.concatenate(out)


def _resample(closed: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    ring = np.vstack([closed, closed[:1]])
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
    s = np.arange(n) * cum[-1] / n
    return np.stack([np.interp(s, cum, ring[:, k]) for k in (0, 1)], axis=1), float(cum[-1])


class Track:
    """Closed centreline sampled at equal arc length. Arrays are read-only."""

    def __init__(self, control_points=CONTROL_POINTS, width: float = ROAD_WIDTH,
                 spacing: float = SAMPLE_SPACING, start_xy=START_XY):
        dense = _catmull_rom(np.asarray(control_points, dtype=np.float64))
        dense, length = _resample(dense, len(dense))
        # periodic Gaussian smoothing, by arc length
        ds = length / len(dense)
        half = int(4 * SMOOTH_SIGMA_M / ds)
        k = np.exp(-0.5 * (np.arange(-half, half + 1) * ds / SMOOTH_SIGMA_M) ** 2)
        k /= k.sum()
        pad = np.vstack([dense[-half:], dense, dense[:half]])
        dense = np.stack([np.convolve(pad[:, c], k, mode="valid") for c in (0, 1)], axis=1)
        dense = np.roll(dense, -int(np.argmin(((dense - start_xy) ** 2).sum(1))), axis=0)
        _, length = _resample(dense, 8)
        n = int(round(length / spacing))
        pts, _ = _resample(dense, n)
        pts, length = _resample(pts, n)

        self.width = float(width)
        self.half_width = self.width / 2
        self.n = n
        self.length = length
        self.ds = length / n
        self.points = pts
        self.s = np.arange(n) * self.ds
        d = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        self.tangents = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.normals = np.stack([-self.tangents[:, 1], self.tangents[:, 0]], axis=1)  # left
        self.headings = np.arctan2(self.tangents[:, 1], self.tangents[:, 0])
        dh = np.roll(self.headings, -1) - np.roll(self.headings, 1)
        self.curvature = ((dh + np.pi) % (2 * np.pi) - np.pi) / (2 * self.ds)
        for a in (self.points, self.s, self.tangents, self.normals, self.headings, self.curvature):
            a.setflags(write=False)
        # plain-float copies: scalar lookups are much faster on lists than arrays
        self._x, self._y = pts[:, 0].tolist(), pts[:, 1].tolist()
        self._h, self._k = self.headings.tolist(), self.curvature.tolist()
        h = hashlib.sha256(np.round(pts, 6).tobytes())
        h.update(repr((self.width, n)).encode())
        self.hash = h.hexdigest()[:16]

    # -- queries ---------------------------------------------------------
    def _seg_dist2(self, i: int, x: float, y: float) -> tuple[float, float]:
        j = (i + 1) % self.n
        ax, ay = self._x[i], self._y[i]
        bx, by = self._x[j] - ax, self._y[j] - ay
        t = ((x - ax) * bx + (y - ay) * by) / (bx * bx + by * by)
        t = 0.0 if t < 0 else 1.0 if t > 1 else t
        ex, ey = x - ax - t * bx, y - ay - t * by
        return ex * ex + ey * ey, t

    def project(self, x: float, y: float, hint: int | None = None, window: int = 12) -> Projection:
        """Nearest centreline point. With ``hint`` only nearby segments are
        searched, so a kart can never snap to an unrelated stretch of road."""
        if hint is None:
            d = (self.points[:, 0] - x) ** 2 + (self.points[:, 1] - y) ** 2
            hint, window = int(np.argmin(d)), 2
        best, bi, bt = math.inf, hint, 0.0
        for i in range(hint - window, hint + window + 1):
            i %= self.n
            d2, t = self._seg_dist2(i, x, y)
            if d2 < best:
                best, bi, bt = d2, i, t
        j = (bi + 1) % self.n
        heading = wrap_angle(self._h[bi] + bt * wrap_angle(self._h[j] - self._h[bi]))
        cx = self._x[bi] + bt * (self._x[j] - self._x[bi])
        cy = self._y[bi] + bt * (self._y[j] - self._y[bi])
        side = math.cos(heading) * (y - cy) - math.sin(heading) * (x - cx)
        return Projection(((bi + bt) * self.ds) % self.length, math.copysign(math.sqrt(best), side),
                          heading, self._k[bi] + bt * (self._k[j] - self._k[bi]), bi)

    def _at(self, s: float) -> tuple[int, int, float]:
        u = (s % self.length) / self.ds
        i = int(u)
        return i % self.n, (i + 1) % self.n, u - i

    def curvature_at(self, s: float) -> float:
        i, j, t = self._at(s)
        return self._k[i] + t * (self._k[j] - self._k[i])

    def heading_at(self, s: float) -> float:
        i, j, t = self._at(s)
        return wrap_angle(self._h[i] + t * wrap_angle(self._h[j] - self._h[i]))

    def position_at(self, s: float, lateral: float = 0.0) -> tuple[float, float]:
        i, j, t = self._at(s)
        h = self.heading_at(s)
        return (self._x[i] + t * (self._x[j] - self._x[i]) - lateral * math.sin(h),
                self._y[i] + t * (self._y[j] - self._y[i]) + lateral * math.cos(h))

    def delta_s(self, a: float, b: float) -> float:
        """Shortest signed arc distance from a to b (wrap-aware)."""
        return (b - a + self.length / 2) % self.length - self.length / 2


@lru_cache(maxsize=1)
def harbour_circuit() -> Track:
    return Track()
