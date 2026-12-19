"""Ground atlas and the perspective floor.

The atlas is painted from the same centreline samples the physics uses. It is
stored as palette indices at 16 px/m for the near field; farther rows read
averaged colour mips and integrate along the depth footprint of the row, which
is what keeps kerbs and paint from crawling near the horizon.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pygame

from .palette import HAZE, bayer, mix, rgb, snap15
from .skyline import SUN_HEADING

W, H = 320, 180
CX, HORIZON, FOCAL, CAM_H = 160, 54, 160.0, 2.4
FAR = 110.0
PPM = 16                                  # atlas pixels per metre
X0, Y0, X1, Y1 = -158.0, -46.0, 140.0, 142.0
KERB = (4.5, 5.35)
QUAY = (-133.0, -24.0, 112.0, 120.0)      # island edges; dark sea outside
APRONS = (                                 # concrete pads: x0, y0, x1, y1
    (91.0, -24.0, 112.0, 50.0), (42.0, 10.0, 74.0, 44.0), (-133.0, -24.0, -114.0, 74.0),
    (14.0, 58.0, 70.0, 80.0), (-30.0, 8.0, -4.0, 26.0), (-12.0, -24.0, 44.0, -9.0),
    (-72.0, 12.0, -48.0, 34.0), (-78.0, 62.0, -54.0, 82.0),
)

# index -> colour
_M = {
    "sea0": rgb("26305E"), "sea1": rgb("2E3F74"), "sea2": rgb("3D5A92"), "glint": rgb("C88A9C"),
    "floe1": rgb("A9CCE6"), "floe0": rgb("7396CC"), "wall": rgb("1D2148"), "edge": rgb("E9D7C4"),
    "con0": rgb("77749A"), "con1": rgb("8B89AA"), "con2": rgb("A09DB8"), "yellow": rgb("F0B04A"),
    "snow0": rgb("7EA4DC"), "snow1": rgb("92C9E8"), "snow2": rgb("C4E0EC"), "snow3": rgb("E9EAE6"),
    "snow4": rgb("FFF4DC"),
    "tar0": rgb("3C3A5C"), "tar1": rgb("4C4B69"), "tar2": rgb("595973"), "tar3": rgb("64647E"),
    "tar4": rgb("7C7C98"),
    "paint": rgb("FFF4DC"), "paint0": rgb("C9BFC6"), "cyan": rgb("2CD2CC"), "cyan0": rgb("1890A4"),
    "cream": rgb("FFF4DC"), "cream0": rgb("C8AEBC"), "coral": rgb("F04E62"), "ink": rgb("1C1C3A"),
}
IDX = {k: i for i, k in enumerate(_M)}
SHADOW_BIT = 32


def _colours() -> np.ndarray:
    base = np.zeros((64, 3))
    for k, i in IDX.items():
        base[i] = _M[k]
        if k.startswith(("tar", "paint", "cyan", "cream")):       # evening shade stays faint on the road
            base[i + SHADOW_BIT] = mix(np.array(_M[k]) * 0.90, rgb("4A4A8C"), 0.10)
            continue
        base[i + SHADOW_BIT] = mix(np.array(_M[k]) * np.array((0.60, 0.62, 0.80)), rgb("4A4A8C"), 0.22)
    return snap15(base)


COLOURS = _colours()


def _noise(shape, cell, seed, stretch=(1, 1)):
    """Smooth value noise on the atlas grid; cell in pixels."""
    rng = np.random.default_rng(seed)
    h, w = shape
    ny, nx = int(h / cell / stretch[0]) + 3, int(w / cell / stretch[1]) + 3
    g = rng.random((ny, nx)).astype(np.float32)

    def axis(n, c):
        t = np.arange(n, dtype=np.float32) / c
        i = t.astype(int)
        f = t - i
        return i, f * f * (3 - 2 * f)
    iy, fy = axis(h, cell * stretch[0])
    ix, fx = axis(w, cell * stretch[1])
    row = g[:, ix] * (1 - fx) + g[:, ix + 1] * fx
    return row[iy] * (1 - fy)[:, None] + row[iy + 1] * fy[:, None]


def racing_line(track) -> np.ndarray:
    """Lateral offset of the worn rubber line per centreline sample."""
    k = np.asarray(track.curvature)
    half = int(11 / track.ds)
    ker = np.exp(-0.5 * (np.arange(-half, half + 1) * track.ds / 5.5) ** 2)
    ker /= ker.sum()
    sm = np.convolve(np.concatenate([k[-half:], k, k[:half]]), ker, "valid")
    wide = int(26 / track.ds)
    ker = np.ones(2 * wide + 1) / (2 * wide + 1)
    mean = np.convolve(np.concatenate([sm[-wide:], sm, sm[:wide]]), ker, "valid")
    return np.clip((sm - 0.55 * mean) * 70, -2.7, 2.7)


def _base(h, w, q):
    """Snow, quay and sea at PPM / q."""
    ppm = PPM // q
    xs = X0 + (np.arange(w) + 0.5) / ppm
    ys = Y0 + (np.arange(h) + 0.5) / ppm
    d = bayer(h, w).astype(np.float32) - 0.5
    sh = (h, w)
    # wind-blown snow: long soft ridges, lit on the sun side
    n = _noise(sh, 7.0 * ppm, 3, (1, 1.7)) * 0.66 + _noise(sh, 2.6 * ppm, 4, (1, 2.2)) * 0.28 \
        + _noise(sh, 0.8 * ppm, 5, (1, 2.0)) * 0.06
    slope = (n - np.roll(n, (ppm // 2, ppm // 2), (0, 1))) * 2.4
    v = n * 0.9 + slope * 0.9 + d * 0.05
    out = np.full(sh, IDX["snow2"], np.uint8)
    out[v < 0.34] = IDX["snow1"]
    out[v < 0.20] = IDX["snow0"]
    out[v > 0.50] = IDX["snow3"]
    out[v > 0.64] = IDX["snow4"]
    # concrete pads, swept but drifted over
    drift = _noise(sh, 2.6 * ppm, 9, (1, 2)) * 0.7 + _noise(sh, 0.9 * ppm, 10) * 0.3 + d * 0.10
    gx, gy = np.floor(xs / 4.0), np.floor(ys / 4.0)
    slab = np.where(((gx[None] * 7 + gy[:, None] * 3) % 5) < 2, IDX["con0"], IDX["con1"]).astype(np.uint8)
    joint = ((xs % 4.0) < 0.14)[None] | ((ys % 4.0) < 0.14)[:, None]
    slab[joint] = IDX["con0"]
    bay = ((xs % 8.0) > 7.7)[None] & ((ys % 12.0) < 8.5)[:, None]
    slab[bay] = IDX["yellow"]
    slab[drift > 0.60] = IDX["snow1"]
    slab[drift > 0.64] = IDX["snow2"]
    slab[drift > 0.72] = IDX["snow3"]
    pad = np.zeros(sh, bool)
    for x0, y0, x1, y1 in APRONS:
        pad[np.ix_((ys > y0) & (ys < y1), (xs > x0) & (xs < x1))] = True
    out[pad] = slab[pad]
    # signed distance to the island edge, positive on land
    qx0, qy0, qx1, qy1 = QUAY
    land = np.minimum(np.minimum(xs - qx0, qx1 - xs)[None], np.minimum(ys - qy0, qy1 - ys)[:, None])
    rim = (land > 0) & (land < 2.6)
    out[rim] = IDX["con1"]
    out[(land > 1.5) & (land < 1.85)] = IDX["yellow"]
    out[(land >= 0) & (land < 0.6)] = IDX["edge"]
    tick = (((xs[None] + ys[:, None]) % 2.4) < 1.2)
    out[(land >= 0.6) & (land < 0.9) & tick] = IDX["con0"]
    # sea: banded swell, broken ice near the quay
    wv = _noise(sh, 1.2 * ppm, 21, (1, 5)) * 0.6 + _noise(sh, 5 * ppm, 22, (1, 2)) * 0.4 + d * 0.06
    sea = np.full(sh, IDX["sea0"], np.uint8)
    sea[wv > 0.50] = IDX["sea1"]
    sea[wv > 0.66] = IDX["sea2"]
    sea[wv > 0.76] = IDX["glint"]
    fl = _noise(sh, 3.2 * ppm, 31) * 0.65 + _noise(sh, 1.2 * ppm, 32) * 0.35
    fl = np.where(land > -14, fl + 0.06, fl - 0.05)
    floe = fl > 0.63
    sea[floe] = IDX["floe1"]
    sea[floe & ~np.roll(floe, (max(ppm // 4, 1),) * 2, (0, 1))] = IDX["floe0"]
    wet = land < 0
    out[wet] = sea[wet]
    out[(land < 0) & (land > -1.1)] = IDX["wall"]
    out[(land < 0) & (land > -0.35)] = IDX["floe0"]
    for e in (0, -1):                                    # clamped lookups continue as open sea
        out[e, :] = IDX["sea0"]
        out[:, e] = IDX["sea0"]
    return out


def _arrow(ds, lat):
    """Left-turn road arrow, 5.5 m long."""
    stem = (np.abs(lat) < 0.28) & (ds > 0) & (ds < 3.4)
    arm = (np.abs(ds - 3.2) < 0.45) & (lat > -0.28) & (lat < 1.1)
    head = (lat >= 1.0) & (lat < 2.3) & (np.abs(ds - 3.2) < (2.3 - lat) * 0.95)
    return stem | arm | head


def _road(atlas, track):
    """Refine road, kerbs and snowbanks at full resolution."""
    h, w = atlas.shape
    # coarse nearest-sample map, refined per texel below
    cell = 2
    cx = np.arange(X0 + cell / 2, X1, cell)
    cy = np.arange(Y0 + cell / 2, Y1, cell)
    P = np.asarray(track.points)[::2].astype(np.float32)
    best = np.empty((len(cy), len(cx)), np.int32)
    dist = np.empty((len(cy), len(cx)), np.float32)
    for j, yv in enumerate(cy):
        d2 = (cx[:, None] - P[None, :, 0]) ** 2 + (yv - P[None, :, 1]) ** 2
        best[j] = d2.argmin(1) * 2
        dist[j] = np.sqrt(d2.min(1))
    near = (dist < 10.6).repeat(PPM * cell, 0).repeat(PPM * cell, 1)
    iy, ix = np.nonzero(near)
    gi = best[iy // (PPM * cell), ix // (PPM * cell)]
    x = (X0 + (ix + 0.5) / PPM).astype(np.float32)
    y = (Y0 + (iy + 0.5) / PPM).astype(np.float32)
    px, py = (np.asarray(track.points)[:, k].astype(np.float32) for k in (0, 1))
    tx, ty = (np.asarray(track.tangents)[:, k].astype(np.float32) for k in (0, 1))
    nx, ny = -ty, tx
    k = np.asarray(track.curvature).astype(np.float32)
    n, dsamp = track.n, track.ds
    for _ in range(4):
        dx, dy = x - px[gi], y - py[gi]
        along = dx * tx[gi] + dy * ty[gi]
        lat = dx * nx[gi] + dy * ny[gi]
        gi = (gi + np.rint(along / np.maximum(1 - k[gi] * lat, 0.35) / dsamp).astype(np.int32)) % n
    dx, dy = x - px[gi], y - py[gi]
    along = dx * tx[gi] + dy * ty[gi]
    lat = dx * nx[gi] + dy * ny[gi]
    s = (gi * dsamp + along) % track.length
    a = np.abs(lat)
    out = atlas[iy, ix]
    dth = bayer(h, w)[iy, ix].astype(np.float32)
    wob = _noise((h // 4, w // 4), 10, 40)[iy // 4, ix // 4]
    fine = _noise((h // 4, w // 4), 3, 41, (1, 1))[iy // 4, ix // 4]

    # plowed bank: one lit face, one blue face
    sun = np.array([math.cos(SUN_HEADING), math.sin(SUN_HEADING)], np.float32)
    side = np.sign(lat)
    facing = side * (nx[gi] * sun[0] + ny[gi] * sun[1])          # >0: outer face is lit
    top = 6.35 + (wob - 0.5) * 0.8
    foot = 7.7 + (wob - 0.5) * 2.2 + (fine - 0.5)
    land_ok = out > IDX["wall"]
    bank = (a > KERB[1]) & (a < foot) & land_ok
    inner = bank & (a < top)
    outer = bank & ~inner
    out[inner] = np.where(facing[inner] < 0.25 - dth[inner] * 0.5, IDX["snow4"], IDX["snow2"])
    out[outer] = np.where(facing[outer] > 0.25 - dth[outer] * 0.5, IDX["snow3"], IDX["snow1"])
    crest = bank & (np.abs(a - top) < 0.16)
    out[crest] = IDX["snow4"]
    toe = bank & (foot - a < 0.22)
    out[toe] = IDX["snow0"]
    out[(a > KERB[1]) & (a < KERB[1] + 0.22)] = IDX["snow0"]     # cold seam against the kerb

    # tarmac
    r = a <= 4.5
    tar = np.full(len(a), IDX["tar2"], np.uint8)
    tar[wob + dth * 0.10 > 0.70] = IDX["tar3"]
    speck = (ix * 7 + iy * 13 + (ix * iy) % 11) % 97
    tar[speck == 0] = IDX["tar3"]
    tar[speck == 41] = IDX["tar1"]
    joints = round(track.length / 8)
    jl = track.length / joints
    tar[(s % jl) < 0.10] = IDX["tar1"]
    # worn line and braking marks
    line = racing_line(track).astype(np.float32)
    ks = np.abs(k)
    for off, wid, ph, span in ((0.0, 0.17, 0, 0.0), (0.9, 0.10, 31, 0.018), (-0.7, 0.10, 67, 0.018),
                               (1.7, 0.08, 113, 0.030)):
        c = line[gi] * (1 - 0.12 * off) + off * np.sign(line[gi] + 1e-3) * -1.0
        drift_ = off * 0.5 * np.sin((s + ph) / 9.0)
        for g in (-0.47, 0.47):
            m = np.abs(lat - c - g - drift_) < wid * (0.8 + 0.5 * fine)
            on = m if span == 0 else m & (ks[gi] > span) & (np.sin((s + ph) / 7.0) > -0.35 + 0.3 * dth)
            tar[on] = np.where(ks[gi][on] > 0.012 + 0.016 * dth[on], IDX["tar0"], IDX["tar1"])
    # snow dust blown onto the edges
    tar[(a > 3.7 + (wob - 0.4) * 1.1) & (dth > 0.80) & (a < 4.1)] = IDX["tar4"]
    # edge line
    worn = fine > 0.90
    e = (a > 4.02) & (a < 4.30)
    tar[e] = np.where(worn[e], IDX["paint0"], IDX["paint"])
    # painted left arrows before the crane bend and the lighthouse turn
    for at in (14.0, 30.0, 206.0, 220.0):
        m = _arrow((s - at + track.length / 2) % track.length - track.length / 2, lat)
        tar[m] = np.where(worn[m], IDX["tar4"], IDX["paint"])
    # grid brackets behind the line, then the line
    for back, lt in ((3.6, 2.1), (3.6, -2.1), (10.6, 2.1), (10.6, -2.1)):
        q = (s + back - track.length + track.length / 2) % track.length - track.length / 2
        u = lat - lt
        m = ((np.abs(q - 1.6) < 0.10) & (np.abs(u) < 1.1)) | \
            ((np.abs(np.abs(u) - 1.0) < 0.10) & (q > 0.3) & (q < 1.6))
        tar[m] = IDX["paint"]
    line_s = (s + 0.75) % track.length
    chk = line_s < 1.5
    tile = (np.floor(line_s / 0.75) + np.floor((lat + 4.5) / 0.75)) % 2 == 0
    tar[chk] = np.where(tile[chk], IDX["paint"], IDX["ink"])
    out[r] = tar[r]

    # kerbs: an even number of ~2 m blocks so the pattern closes
    blocks = round(track.length / 4) * 2
    b = np.floor(s / (track.length / blocks)).astype(int) % 2 == 0
    kb = (a > KERB[0]) & (a <= KERB[1])
    low = a > KERB[1] - 0.24
    ked = a < KERB[0] + 0.10
    out[kb] = np.where(b[kb], np.where(low[kb], IDX["cyan0"], IDX["cyan"]),
                       np.where(low[kb], IDX["cream0"], IDX["cream"]))
    out[kb & ked] = IDX["tar0"]
    atlas[iy, ix] = out


class Ground:
    """Vectorised floor. ``draw`` writes rows HORIZON+1..179 of the frame."""

    def __init__(self, track, shadows=()):
        w, h = int((X1 - X0) * PPM), int((Y1 - Y0) * PPM)
        q = 2
        atlas = _base(h // q, w // q, q).repeat(q, 0).repeat(q, 1)
        _road(atlas, track)
        if shadows:
            s = pygame.Surface((w, h), 0, 8)
            for poly in shadows:
                pygame.draw.polygon(s, 1, [((x - X0) * PPM, (y - Y0) * PPM) for x, y in poly])
            sh = pygame.surfarray.array2d(s).T.astype(bool)
            atlas[sh] |= SHADOW_BIT
        self.aw, self.ah = w, h
        self.track, self._frost = track, {}
        self.atlas = atlas.ravel()
        c = COLOURS.astype(np.uint32)
        packed = (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
        # colour mips at 8, 4, 2 px/m
        c16 = COLOURS.astype(np.uint16)
        rgbm = (c16[atlas[::2, ::2]] + c16[atlas[1::2, ::2]] + c16[atlas[::2, 1::2]] + c16[atlas[1::2, 1::2]]) // 4
        self.mips = []
        for lv in range(3):
            m = rgbm.astype(np.uint32)
            self.mips.append((PPM >> (lv + 1), m.shape[1], m.shape[0],
                              ((m[..., 0] << 16) | (m[..., 1] << 8) | m[..., 2]).ravel()))
            hh, ww = rgbm.shape[0] // 2, rgbm.shape[1] // 2
            rgbm = rgbm[:hh * 2, :ww * 2].reshape(hh, 2, ww, 2, 3).sum((1, 3)) // 4

        rows = np.arange(HORIZON + 1, H)
        self.depth = (FOCAL * CAM_H / (rows - HORIZON)).astype(np.float32)
        self.off = ((np.arange(W) - CX) / FOCAL).astype(np.float32)
        self.haze = np.clip((self.depth - 16) / (FAR * 0.94 - 16), 0, 1) ** 0.85
        self.first = int(np.argmax(self.depth <= 10.2))          # rows from here on are crisp
        near = self.depth[self.first:]
        self._near_d = near
        lut = packed[None, :].repeat(len(near), 0)
        self.lut = lut.ravel().astype(np.uint32)
        self._rowoff = (np.arange(len(near), dtype=np.int32) * 64)[:, None]
        # far rows: list of (sub depths, mip) groups
        self.groups = []
        edges = [0] + [int(np.argmax(self.depth <= z)) for z in (40.5, 20.5)] + [self.first]
        for lv, taps, a, b in ((2, 8, edges[0], edges[1]), (1, 5, edges[1], edges[2]), (0, 3, edges[2], edges[3])):
            y = rows[a:b, None] - HORIZON + (np.arange(taps) + 0.5) / taps - 0.5
            d = np.minimum(FOCAL * CAM_H / y, 320.0).astype(np.float32).ravel()
            self.groups.append((lv, taps, a, b, d))
        hz = np.array(HAZE, np.float32)
        self._hz_mul = (256 * (1 - self.haze[:self.first])).astype(np.uint32)[:, None]
        add = (hz[None] * self.haze[:self.first, None] * 256).astype(np.uint32)
        self._hz_rb = ((add[:, 0] >> 8) << 16 | (add[:, 2] >> 8))[:, None]
        self._hz_g = add[:, 1][:, None] & 0xFF00

    def draw(self, frame: np.ndarray, cx: float, cy: float, heading: float) -> None:
        fx, fy = math.cos(heading), math.sin(heading)
        rx, ry = fy, -fx
        off = self.off

        def lookup(d, ppm, w, h):
            gx = ((cx - X0 + d * fx) * ppm)[:, None] + (d * rx * ppm)[:, None] * off
            gy = ((cy - Y0 + d * fy) * ppm)[:, None] + (d * ry * ppm)[:, None] * off
            ix = np.clip(gx, 0, w - 1).astype(np.int32)
            iy = np.clip(gy, 0, h - 1).astype(np.int32)
            return iy * w + ix
        i = self.atlas.take(lookup(self._near_d, PPM, self.aw, self.ah)).astype(np.int32)
        frame[HORIZON + 1 + self.first:] = self.lut.take(i + self._rowoff)
        for lv, taps, a, b, d in self.groups:
            ppm, w, h, pix = self.mips[lv]
            p = pix.take(lookup(d, ppm, w, h)).reshape(b - a, taps, W)
            rb = (p & 0xFF00FF).sum(1, dtype=np.uint32)
            g = (p & 0x00FF00).sum(1, dtype=np.uint32)
            r_ = (rb >> 16) // taps
            b_ = (rb & 0xFFFF) // taps
            g_ = (g >> 8) // taps
            mul = self._hz_mul[a:b]
            rb = (((r_ * mul) >> 8) << 16) | ((b_ * mul) >> 8)
            rb = rb + self._hz_rb[a:b]
            g = (g_ * mul + self._hz_g[a:b]) & 0xFF00
            frame[HORIZON + 1 + a:HORIZON + 1 + b] = (rb | g) & 0xF8F8F8


    FROST_PPM = 8
    ICE = (None, rgb("6F83AC"), rgb("92C9E8"), rgb("DDF0F2"))

    def _frost_map(self, patch) -> np.ndarray:
        """Frost level 0..3 on the atlas grid: sheets with feathered ends and
        pale wind streaks along the road."""
        q, t = self.FROST_PPM, self.track
        w, h = int((X1 - X0) * q), int((Y1 - Y0) * q)
        out = np.zeros(h * w, np.uint8)
        span = (patch.s_end - patch.s_start) % t.length
        u = np.arange(0, span, 0.09)                              # along, across
        v = np.arange(-4.0, 4.0, 0.09)
        n = (len(u), len(v))
        sheet = _noise(n, 22, 61, (1.8, 1)) * 0.6 + _noise(n, 8, 62, (1.6, 1)) * 0.4
        streak = _noise(n, 7, 63, (9, 1))
        ends = np.minimum(1.0, np.minimum(u, span - u) / 7.0)[:, None]
        sides = np.minimum(1.0, (4.0 - np.abs(v)) / 1.3)[None]
        cover = sheet - 0.62 * (1 - np.minimum(ends, sides))      # frays out towards the edges
        level = (cover > 0.30).astype(np.uint8) + (cover > 0.40)  # tarmac shows through the gaps
        level[(level == 2) & (streak > 0.68)] = 3
        s = patch.s_start + u
        pts = np.array([t.position_at(a) for a in s])
        hd = np.array([t.heading_at(a) for a in s])
        x = pts[:, :1] - np.sin(hd)[:, None] * v
        y = pts[:, 1:] + np.cos(hd)[:, None] * v
        cell = ((y - Y0) * q).astype(int) * w + ((x - X0) * q).astype(int)
        np.maximum.at(out, cell.ravel(), level.ravel())
        return out

    def frost_level(self, patches, cx: float, cy: float, heading: float):
        """(first screen row, frost level 0..3 per pixel). Only called when the
        ice is meant to be shown (``FrameContext.ice``)."""
        if patches not in self._frost:
            self._frost[patches] = np.maximum.reduce([self._frost_map(p) for p in patches])
        q = self.FROST_PPM
        w, h = int((X1 - X0) * q), int((Y1 - Y0) * q)
        fx, fy = math.cos(heading), math.sin(heading)
        a = int(np.argmax(self.depth < 80.0))
        d = self.depth[a:]
        gx = ((cx - X0 + d * fx) * q)[:, None] + (d * fy * q)[:, None] * self.off
        gy = ((cy - Y0 + d * fy) * q)[:, None] - (d * fx * q)[:, None] * self.off
        cells = np.clip(gy, 0, h - 1).astype(np.int32) * w + np.clip(gx, 0, w - 1).astype(np.int32)
        return HORIZON + 1 + a, self._frost[patches].take(cells)

    def frost(self, frame: np.ndarray, top: int, level: np.ndarray, mirror: np.ndarray) -> None:
        """Paint ice over the floor. ``mirror`` is the reflected scene, (W, H, 3)."""
        rows, cols = np.nonzero(level)
        if len(rows) == 0:
            return
        table = np.zeros((4, 3), np.float32)
        table[1:] = self.ICE[1:]
        hz = self.haze[top - HORIZON - 1:][rows][:, None]
        lv = level[rows, cols]
        # a glassy sheet reflects most; its thin rim and the snow streaks stay matte.
        # Like real ice it mirrors more at a grazing angle, i.e. further away.
        y = top + rows
        shine = np.array((0, 0.34, 0.74, 0.30), np.float32)[lv] * np.clip(1.16 - (y - HORIZON) / 210, 0, 1)
        ripple = np.rint(np.sin(y * 1.9) * (y - HORIZON) / 62).astype(int)     # broken into bands
        seen = mirror[np.clip(cols + ripple, 0, W - 1), y].astype(np.float32)
        seen = seen * (0.90, 0.97, 1.0) + (4, 10, 16)                           # seen through cold glass
        tint = table[lv] * np.where(lv == 2, 0.86, 1.0)[:, None]
        c = tint * (1 - shine[:, None]) + seen * shine[:, None]
        c = np.clip(c * (1 - hz * 0.6) + np.array(HAZE, np.float32) * hz * 0.6, 0, 255).astype(np.uint32) & 0xF8
        frame[y, cols] = c[:, 0] << 16 | c[:, 1] << 8 | c[:, 2]


def project(cx: float, cy: float, heading: float, x: float, y: float):
    """World point on the road -> (screen x, screen y, depth)."""
    fx, fy = math.cos(heading), math.sin(heading)
    qx, qy = x - cx, y - cy
    z = qx * fx + qy * fy
    if z <= 0.3:
        return None
    return CX + FOCAL * (qx * fy - qy * fx) / z, HORIZON + FOCAL * CAM_H / z, z


@lru_cache(maxsize=2)
def ground_for(track, shadows=()) -> Ground:
    return Ground(track, shadows)

