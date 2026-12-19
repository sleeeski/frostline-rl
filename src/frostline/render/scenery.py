"""Trackside world: sculpted landmarks, hand-placed props and their shadows."""
from __future__ import annotations

import hashlib
import math
import os
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import font
from ..track import SECTORS
from .ground import QUAY
from .palette import INK, RAMP_ID, bayer, rgb, tone
from .pixelart import Scene, Sprite, Xf, contour, from_grid, rot
from .skyline import SUN_HEADING
from .sprites import _paint

VIEW_INK = rgb("241F48")
R = RAMP_ID


def canvas(w, h):
    return np.zeros((h, w, 4), np.uint8)


def rect(a, x0, y0, x1, y1, c):
    a[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = (*c, 255)


def snow_heap(sc, x, y, r, h=None, group=90):
    sc.ell(Xf(None, (x, y, 0)), (r, r * 0.8, h or r * 0.45), "snow", group=group, bias=0.06)


# -- small props -------------------------------------------------------------

def pole():
    sc = Scene()

    def band(p, n, r, b):
        r[np.floor((p[:, 2] + 0.8) / 0.34) % 2 == 0] = R["cream"]
    sc.cyl(Xf(None, (0, 0, 0.82)), 0.085, 0.8, "coral", group=1, paint=_paint(band))
    sc.ell(Xf(None, (0, 0, 1.64)), (0.12, 0.12, 0.09), "snow", group=2)
    snow_heap(sc, 0, 0, 0.30)
    return Sprite(sc.render(34, 78, 17, 72, 12, 40, crease=99, floor=0), 40, (17, 72))


def tyres(alt: int):
    sc = Scene()
    for k in range(3):
        sc.cyl(Xf(None, (0, 0, 0.16 + 0.31 * k)), 0.50, 0.155, ("coral", "cream")[(k + alt) % 2],
               rd=0.10, group=k, bias=-0.06)
    sc.ell(Xf(None, (0, 0, 0.93)), (0.47, 0.47, 0.15), "snow", group=5, bias=0.05)
    return Sprite(sc.render(46, 50, 23, 42, 15, 34, crease=0.2), 34, (23, 42))


_CHEV = """
...####......
....####.....
.....####....
......####...
.......####..
......####...
.....####....
....####.....
...####......"""


def chevron(direction: int):
    """Direction board; +1 points left, -1 points right."""
    a = canvas(84, 74)
    for x in (12, 68):
        rect(a, x, 20, x + 4, 72, tone("steel", 1))
        rect(a, x, 20, x + 1, 72, tone("steel", 3))
    rect(a, 2, 4, 82, 32, tone("coral", 2))
    rect(a, 2, 4, 82, 6, tone("coral", 3))
    rect(a, 2, 29, 82, 32, tone("coral", 1))
    g = [r for r in _CHEV.strip("\n").split("\n")]
    for k in range(3):
        for j, row in enumerate(g):
            for i, c in enumerate(row):
                if c == "#":
                    xx = 6 + k * 25 + i * 2
                    col = tone("cream", 3 if j < 5 else 2)
                    if direction > 0:
                        xx = 82 - xx
                    rect(a, xx, 8 + j * 2 + (j > 4) * 0, xx + 2, 10 + j * 2, col)
    for x in range(2, 82):                                    # snow lip with drips
        d = 3 + (x // 3 * 7 % 5 < 2) + 2 * (x // 4 * 5 % 7 < 2)
        rect(a, x, 2, x + 1, 2 + d, tone("snow", 4))
        rect(a, x, 1 + d, x + 1, 2 + d, tone("snow", 2))
    return Sprite(contour(a, VIEW_INK), 32, (42, 72))


def braking(n: int):
    """Countdown board with n diagonal stripes."""
    a = canvas(46, 66)
    rect(a, 20, 40, 25, 65, tone("steel", 1))
    rect(a, 20, 40, 22, 65, tone("steel", 3))
    rect(a, 3, 4, 43, 44, tone("cream", 3))
    rect(a, 3, 4, 43, 6, tone("cream", 4))
    rect(a, 41, 4, 43, 44, tone("cream", 2))
    rect(a, 3, 42, 43, 44, tone("cream", 1))
    for k in range(n):
        c = 23 + (k - (n - 1) / 2) * 11
        for y in range(9, 40):
            x = int(round(c + (24 - y) * 0.30))
            rect(a, x - 3, y, x + 4, y + 1, tone("coral", 3 if y < 20 else 2))
            rect(a, x + 3, y, x + 4, y + 1, tone("coral", 1))
    for x in range(3, 43):
        d = 3 + (x // 3 * 7 % 5 < 2) + (x // 4 * 5 % 7 < 2)
        rect(a, x, 2, x + 1, 2 + d, tone("snow", 4))
        rect(a, x, 1 + d, x + 1, 2 + d, tone("snow", 1))
    return Sprite(contour(a, VIEW_INK), 34, (23, 64))


def lamp(side: int):
    """Quay lamp; the arm reaches over the road (side +1: arm to the right)."""
    ppm = 20
    a = canvas(92, 138)
    cx, cy = 62, 24
    yy, xx = np.mgrid[0:138, 0:92]
    d = np.hypot(xx - cx, (yy - cy) * 1.1)
    b = bayer(138, 92)
    glow = np.clip(1 - d / 23, 0, 1) * 0.55
    a[glow > b] = (*tone("peach", 3), 255)
    a[(d < 9) & ((xx + yy) % 2 == 0)] = (*tone("window", 3), 255)
    st = [tone("ink", i) for i in range(5)]
    rect(a, 28, 22, 32, 134, st[1])
    rect(a, 28, 22, 29, 134, st[4])
    rect(a, 31, 22, 32, 134, st[0])
    rect(a, 26, 116, 34, 134, st[1])
    rect(a, 26, 116, 28, 134, st[3])
    rect(a, 26, 96, 34, 99, tone("gold", 3))
    for k in range(30):
        y = 22 - int(5 * math.sin(k / 30 * math.pi / 2))
        rect(a, 30 + k, y, 31 + k, y + 3, st[1])
        rect(a, 30 + k, y - 1, 31 + k, y, tone("snow", 4))
    rect(a, 55, 16, 70, 20, st[1])
    rect(a, 54, 14, 71, 16, tone("snow", 4))
    rect(a, 56, 20, 69, 24, tone("window", 4))
    rect(a, 57, 24, 68, 25, tone("window", 2))
    for k, w in enumerate((7, 10, 13)):
        rect(a, 30 - w, 131 + k * 2, 30 + w, 133 + k * 2, tone("snow", 3 if k else 4))
    if side < 0:
        a = a[:, ::-1]
    return Sprite(a, ppm, (30 if side > 0 else 61, 136))


def pine(seed: int, height: float):
    """Snow-laden spruce: drooping tiers, lit from the left."""
    rng = np.random.default_rng(seed)
    ppm = 17
    H = int(height * ppm)
    W = int(H * 0.62) | 1
    a = canvas(W + 4, H + 6)
    cx = W // 2 + 2
    rect(a, cx - 2, H - 9, cx + 3, H + 2, tone("wood", 0))
    rect(a, cx - 2, H - 9, cx, H + 2, tone("wood", 1))
    tiers = 6
    y0s = np.linspace(2, H * 0.74, tiers)
    for t in range(tiers - 1, -1, -1):
        top, hh = int(y0s[t]), int(H * (0.17 + 0.022 * t))
        half = (0.16 + 0.84 * (t + 1) / tiers) * W / 2
        jag = rng.integers(0, 5, 2 * W)
        for x in range(-int(half), int(half) + 1):
            u = abs(x) / max(half, 1)
            yt = top + int(u ** 1.25 * hh * 0.72)
            yb = top + hh - int((1 - u) * 1) + jag[x + W] // 2 - int(3 * (abs((x % 8) - 4) / 4)) + int(u * 2)
            for y in range(yt, min(yb, H + 2)):
                k = (y - yt) / max(yb - yt, 1)
                snow = (y - yt) < 2 + jag[x + W] * (0.5 if x < 0 else 0.3) + 2 * (1 - u)
                if snow:
                    c = tone("snow", 4 if x < half * 0.15 and y - yt < 4 else 3 if x < half * 0.45 else 1)
                else:
                    lum = 2.6 - 1.5 * k - 1.2 * (x / max(half, 1))
                    c = tone("pine", int(np.clip(lum + (0.5 if (x + y) % 2 else 0), 0, 3)))
                a[y, cx + x] = (*c, 255)
    for k, w in enumerate((8, 12, 15)):
        rect(a, cx - w, H - 1 + k * 2, cx + w, H + 1 + k * 2, tone("snow", 4 - k // 2))
    return Sprite(contour(a, VIEW_INK), ppm, (cx, H + 3))


def crates():
    sc = Scene()

    def slats(p, n, r, b):
        b[(np.floor((p[:, 2] + 2) * 7) % 2 == 0)] -= 0.22
        b[(np.abs(np.abs(p[:, 0]) - 0.42) < 0.06)] += 0.15

    def fish(p, n, r, b):
        top = n[:, 2] > 0.7
        r[top] = np.where((np.floor(p[top, 0] * 9) + np.floor(p[top, 1] * 5)) % 2 == 0, R["steel"], R["blue"])
        slats(p, n, r, b)
    for x, y, z, c, pa, yw in ((-0.62, 0, 0.36, "wood", slats, 8), (0.55, 0.1, 0.36, "teal", fish, -10),
                               (-0.1, 0.15, 1.02, "amber", fish, 14)):
        sc.box(Xf(rot("z", yw), (x, y, z)), (0.55, 0.42, 0.33), c, group=int(z * 10 + x * 4), paint=_paint(pa))
    snow_heap(sc, -0.9, -0.2, 0.5)
    snow_heap(sc, 0.9, -0.3, 0.42)
    return Sprite(sc.render(92, 64, 46, 54, 16, 34, crease=0.1, floor=0, ink=VIEW_INK), 34, (46, 54))


def bollard():
    sc = Scene()
    sc.cyl(Xf(None, (0, 0, 0.32)), 0.24, 0.32, "char", r1=0.18, rd=0.05, group=1)
    sc.cyl(Xf(None, (0, 0, 0.68)), 0.30, 0.10, "gold", rd=0.08, group=2)
    sc.ell(Xf(None, (0, 0, 0.78)), (0.26, 0.26, 0.10), "snow", group=3)
    sc.torus(Xf(None, (0, 0, 0.26)), 0.27, 0.07, "cream", group=4)
    return Sprite(sc.render(36, 46, 18, 40, 15, 36, crease=0.1, floor=0, ink=VIEW_INK), 36, (18, 40))


def buoy():
    sc = Scene()
    sc.cyl(Xf(None, (0, 0, 0.3)), 0.9, 0.35, "coral", rd=0.1, group=1)
    sc.cyl(Xf(None, (0, 0, 1.5)), 0.55, 0.9, "coral", r1=0.18, group=2)
    sc.ell(Xf(None, (0, 0, 2.6)), (0.24, 0.24, 0.24), "window", group=3)
    return Sprite(sc.render(44, 66, 22, 58, 10, 18, crease=0.2, floor=0, ink=VIEW_INK), 18, (22, 58))


def _penguin(sc, x, y, hat, size=1.0, lift=0.0, flap=0.0, kind=0):
    t = Xf(None, (x, y, lift))
    g = int(x * 10) * 10 + int(y * 10) * 1000
    s = size
    coat = "char" if kind == 0 else "steel"
    sc.ell(t.at(0, 0, 0.42 * s), (0.30 * s, 0.26 * s, 0.44 * s), coat, group=g)
    sc.ell(t.at(0, -0.09 * s, 0.38 * s), (0.22 * s, 0.22 * s, 0.35 * s), "cream", group=g, bias=-0.03)
    sc.ell(t.at(0, 0, 0.92 * s), (0.25 * s, 0.23 * s, 0.22 * s), coat, group=g + 1)
    sc.ell(t.at(0, -0.12 * s, 0.88 * s), (0.17 * s, 0.14 * s, 0.13 * s), "cream", group=g + 1)
    sc.ell(t.at(0, -0.28 * s, 0.88 * s), (0.07 * s, 0.12 * s, 0.05 * s), "orange" if kind == 0 else "ink", group=g + 2)
    for e in (-1, 1):
        sc.ell(t.at(e * 0.09 * s, -0.25 * s, 0.97 * s), (0.032 * s,) * 3, "ink", group=g + 2, bias=-0.5)
        sc.beam(t, (e * 0.26 * s, 0, 0.62 * s), (e * (0.40 + 0.1 * flap) * s, -0.05, (0.35 + 0.5 * flap) * s),
                0.075 * s, coat, group=g + 3)
        sc.ell(t.at(e * 0.13 * s, -0.2 * s, 0.03), (0.11 * s, 0.15 * s, 0.05), "orange" if kind == 0 else "char", group=g + 2)
    sc.torus(t.at(0, 0, 0.74 * s), 0.18 * s, 0.075 * s, hat, group=g + 4)
    if size > 0.8:
        sc.ell(t.at(0, 0.02, 1.07 * s), (0.22 * s, 0.21 * s, 0.14 * s), hat, group=g + 5)
        sc.ell(t.at(0, 0.02, 1.22 * s), (0.07 * s,) * 3, "cream", group=g + 6)


def fans(seed: int, frame: int):
    """A little group of spectators on a snowbank."""
    sc = Scene()
    hats = ("coral", "teal", "gold", "plum", "blue")
    for k in range(3):
        hop = 0.16 if (k + frame) % 2 else 0.0
        _penguin(sc, -0.78 + k * 0.78, 0.12 * (k % 2), hats[(seed * 2 + k) % 5], (1.0, 0.74, 1.06)[(k + seed) % 3],
                 0.22 + hop, 1.0 if (k + frame) % 2 else 0.2, kind=int((k + seed) % 4 == 2))
    snow_heap(sc, 0, 0.1, 1.45, 0.34, group=-5)
    return Sprite(sc.render(112, 66, 56, 56, 10, 34, crease=0.1, floor=0, ink=VIEW_INK), 34, (56, 56))


def grandstand(frame: int):
    """Timber stand with a striped awning, bunting and three rows of fans."""
    sc = Scene()
    hats = ("coral", "teal", "gold", "plum", "blue", "cream")

    def plank(p, n, r, b):
        b[np.floor(p[:, 0] * 2.0) % 2 == 0] -= 0.12
    for row in range(3):
        z = 0.5 + row * 0.75
        sc.box(Xf(None, (0, row * 0.9, z / 2)), (4.4, 0.45, z / 2), "wood", group=row, paint=_paint(plank), bias=-0.1)
        for k in range(7):
            j = (k * 5 + row * 3) % 7
            hop = 0.14 if (k + row + frame) % 3 == 0 else 0
            _penguin(sc, -3.75 + k * 1.2 + (row % 2) * 0.3, row * 0.9 - 0.1, hats[(k * 2 + row * 3) % 6],
                     1.12 + 0.05 * (j % 3), z + hop, 1.0 if hop else 0.1, kind=int(j == 3))

    def awn(p, n, r, b):
        r[np.floor((p[:, 0] + 20) / 0.8) % 2 == 0] = R["cream"]
    for sx in (-4.45, 4.45):
        sc.beam(Xf(), (sx, 0, 0), (sx, 0, 4.3), 0.09, "cream", group=50, square=True)
        sc.beam(Xf(), (sx, 2.4, 0), (sx, 2.4, 4.9), 0.09, "cream", group=50, square=True, bias=-0.2)
    sc.box(Xf(rot("x", 14), (0, 1.1, 4.55)), (4.9, 1.6, 0.07), "coral", group=51, paint=_paint(awn), bias=-0.05)
    sc.box(Xf(None, (0, -0.48, 4.05)), (4.9, 0.04, 0.24), "coral", group=51, paint=_paint(awn))
    sc.box(Xf(None, (0, 1.2, 4.98)), (4.7, 0.8, 0.10), "snow", group=52, bias=0.1)
    a = sc.render(208, 120, 104, 108, 8, 20, crease=0.25, dither=0.0, floor=0, ink=VIEW_INK)
    _bunting(a, 14, 195, 33, 7, 8)
    return Sprite(a, 20, (104, 108))


def _bunting(a, x0, x1, y, sag, size):
    cols = ("coral", "cream", "teal", "gold")
    k = 0
    for x in range(x0, x1):
        t = (x - x0) / (x1 - x0)
        yy = y + int(sag * 4 * t * (1 - t))
        a[yy, x] = (*INK, 255)
        u = (x - x0) % (size + 2)
        if u == 0:
            k += 1
        if u < size:
            d = int((size / 2 - abs(u - size / 2 + 0.5)) * 1.7) + 1
            for j in range(d):
                a[yy + 1 + j, x] = (*tone(cols[k % 4], 3 if u < size / 2 else 2), 255)


# -- landmarks ----------------------------------------------------------------

def gantry():
    """Start gantry across the road. Clear opening 12.4 m, truss and headline."""
    ppm = 17
    sc = Scene()
    for sx in (-6.6, 6.6):
        for oy in (0, 0.9):
            sc.beam(Xf(), (sx, oy, 0), (sx, oy, 7.0), 0.20, "steel", group=1, square=True, bias=-0.1 * oy)
        for z in np.arange(0.6, 6.8, 1.1):
            sc.beam(Xf(), (sx, 0, z), (sx, 0.9, z + 1.1), 0.09, "steel", group=2, square=True)

        def hazard(p, n, r, b):
            m = np.floor((p[:, 0] + p[:, 2]) / 0.42) % 2 == 0
            r[m] = R["ink"]
        sc.box(Xf(None, (sx, -0.1, 0.65)), (0.48, 0.55, 0.65), "gold", group=3, paint=_paint(hazard))
        snow_heap(sc, sx, -0.5, 0.9, 0.3)
    sc.box(Xf(None, (0, 0.3, 5.75)), (6.9, 0.35, 1.15), "char", group=4, bias=-0.16)
    for z, c in ((6.95, "coral"), (4.62, "coral")):
        sc.box(Xf(None, (0, -0.05, z)), (7.05, 0.42, 0.13), c, group=5)
    sc.box(Xf(None, (0, 0.1, 7.14)), (7.0, 0.45, 0.12), "snow", group=6, bias=0.12)
    w, h = 270, 142
    ox, oy = w // 2, 134
    a = sc.render(w, h, ox, oy, 2, ppm, crease=0.3, dither=0.12, floor=0, ink=VIEW_INK)
    m = font.mask("FROSTLINE", font.BIG, 1)
    m = m.repeat(2, 0).repeat(2, 1)
    th, tw = m.shape
    x0, y0 = ox - tw // 2, oy - int(6.78 * ppm) + 4
    for y in range(th):
        c = tone("cream", 4) if y < 2 else tone("cream", 3) if y < 9 else tone("gold", 3) if y < 15 else tone("gold", 2)
        row = np.nonzero(m[y])[0]
        sh = row + x0 + 1
        a[y0 + y + 1, sh] = (*tone("ink", 0), 255)
        a[y0 + y, row + x0] = (*c, 255)
    for k in range(8):                                        # chequers beside the headline
        for j in range(4):
            for sx in (-1, 1):
                x = ox + sx * (tw // 2 + 6 + k * 5) - (5 if sx < 0 else 0)
                if abs(x - ox) < 6.5 * ppm:
                    rect(a, x, y0 - 1 + j * 5, x + 5, y0 + 4 + j * 5,
                         tone("cream", 3) if (j + k) % 2 else tone("ink", 1))
    for x in range(ox - 112, ox + 112, 18):                   # lamp row
        rect(a, x, oy - 78 + 2, x + 5, oy - 78 + 4, tone("window", 4))
        rect(a, x + 1, oy - 78 + 4, x + 4, oy - 78 + 5, tone("window", 2))
    rng = np.random.default_rng(2)
    for x in range(ox - 119, ox + 119):                       # icicles
        d = int(rng.integers(0, 3)) + (x * 13 % 17 < 3) * 3
        top = oy - int(6.83 * ppm)
        rect(a, x, top, x + 1, top + d // 2, tone("snow", 3))
    return Sprite(a, ppm, (ox, oy), haze_max=0.42)


def lighthouse():
    ppm = 15
    sc = Scene()
    rng = np.random.default_rng(8)
    for _ in range(16):
        x, y, r = rng.uniform(-5, 5), rng.uniform(-2.5, 2.0), rng.uniform(0.7, 1.5)
        sc.ell(Xf(rot("z", rng.uniform(0, 90)), (x, y, 0.1)), (r * 1.2, r, r * 0.75), "char", group=100 + _, bias=-0.04)
        sc.ell(Xf(None, (x - 0.1, y, r * 0.34)), (r * 0.95, r * 0.8, r * 0.5), "snow", group=100 + _)

    def stripes(p, n, r, b):
        r[np.floor((p[:, 2] + 20.2) / 2.3) % 2 == 0] = R["cream"]
        win = (np.abs(p[:, 0] + 0.2) < 0.26) & (p[:, 1] < 0) & ((p[:, 2] + 20) % 4.6 < 0.9)
        r[win] = R["window"]
        b[win] += 0.2
    sc.cyl(Xf(None, (0, 0, 6.8)), 2.35, 6.0, "coral", r1=1.45, group=1, paint=_paint(stripes), bias=-0.02)
    sc.cyl(Xf(None, (0, 0, 12.9)), 2.15, 0.22, "ink", group=2, bias=0.15)
    sc.torus(Xf(None, (0, 0, 13.75)), 2.05, 0.08, "cream", group=3)
    for k in range(12):
        an = k * math.pi / 6
        c, s = 2.05 * math.cos(an), 2.05 * math.sin(an)
        sc.beam(Xf(), (c, s, 13.0), (c, s, 13.75), 0.06, "cream", group=3)

    def glass(p, n, r, b):
        m = np.floor(np.arctan2(p[:, 1], p[:, 0]) / (math.pi / 4) + 0.5) % 1
        b += 0.35
        frame = np.abs((np.arctan2(p[:, 1], p[:, 0]) / (math.pi / 4)) % 1 - 0.5) > 0.42
        r[frame] = R["ink"]
        b[frame] -= 0.5 + m[frame] * 0
    sc.cyl(Xf(None, (0, 0, 14.1)), 1.15, 1.0, "window", group=4, paint=_paint(glass))
    sc.cyl(Xf(None, (0, 0, 15.6)), 1.55, 0.55, "coral", r1=0.35, group=5)
    sc.ell(Xf(None, (0, 0, 15.55)), (1.3, 1.3, 0.75), "snow", group=6, bias=0.05)
    sc.beam(Xf(), (0, 0, 16), (0, 0, 17.4), 0.09, "ink", group=7)
    # keeper's hut
    hut = Xf(rot("z", 22), (4.6, 0.4, 0))

    def wall(p, n, r, b):
        b[np.floor(p[:, 2] * 3.2) % 2 == 0] -= 0.12
        w = (np.abs(np.abs(p[:, 0]) - 0.8) < 0.34) & (np.abs(p[:, 2] - 0.15) < 0.42) & (n[:, 1] < -0.5)
        r[w] = R["window"]
        b[w] += 0.3
    sc.box(hut.at(0, 0, 1.5), (1.9, 1.5, 1.3), "rust", group=8, paint=_paint(wall))
    for sx in (-1, 1):
        sc.box(hut @ Xf(rot("x", sx * 34), (0, sx * -0.85, 3.3)), (2.15, 1.15, 0.16), "snow", group=9, bias=0.04)
    sc.box(hut.at(1.1, 0.2, 4.0), (0.25, 0.25, 0.7), "rust", group=10)
    a = sc.render(220, 290, 92, 272, 4, ppm, crease=0.3, dither=0.12, floor=0, ink=VIEW_INK)
    # stippled beam glow
    yy, xx = np.mgrid[0:290, 0:220]
    cy = 272 - int(14.1 * ppm)
    d = np.hypot(xx - 92, yy - cy)
    g = (np.clip(1 - d / 40, 0, 1) * 0.6 > bayer(290, 220)) & (a[..., 3] == 0)
    a[g] = (*tone("window", 3), 255)
    return Sprite(a, ppm, (92, 272), haze_max=0.6)


_LOGOS = {
    "fish": ["#....####..", "##.#######.", ".########.#", ".##########", "##.#######.", "#....####.."],
    "flake": ["..#.#.#..", "#..###..#", ".#.###.#.", "#########", ".#.###.#.", "#..###..#", "..#.#.#.."],
    "anchor": ["...###...", "...#.#...", "...###...", ".#######.", "....#....", "#...#...#", "##..#..##", ".#######.",
               "...###..."],
    "wave": ["..##....##..", ".####..####.", "##..####..##", "............", "..##....##..", ".####..####.",
             "##..####..##"],
}
LOGOS = {k: np.array([[c == "#" for c in r] for r in v]) for k, v in _LOGOS.items()}
CW, CD, CH = 3.0, 1.25, 1.32               # container half extents


def _container(sc, xf, ramp, logo, group, snow=True):
    lg = LOGOS[logo]

    def skin(p, n, r, b):
        side = np.abs(n[:, 1]) > 0.7
        end = np.abs(n[:, 0]) > 0.7
        rib = np.floor((p[:, 0] + 10) / 0.20) % 2 == 0
        b[side & rib] -= 0.17
        edge = (np.abs(p[:, 2]) > CH - 0.16)
        b[edge & (side | end)] += 0.14
        post = side & (np.abs(p[:, 0]) > CW - 0.16)
        b[post] += 0.14
        # logo, 0.17 m per stencil pixel
        u = np.floor((p[:, 0] * np.sign(-n[:, 1] + 1e-9)) / 0.17 + lg.shape[1] / 2).astype(int)
        v = np.floor(lg.shape[0] / 2 - p[:, 2] / 0.17).astype(int)
        ok = side & (u >= 0) & (u < lg.shape[1]) & (v >= 0) & (v < lg.shape[0])
        m = ok.copy()
        m[ok] = lg[v[ok], u[ok]]
        r[m] = R["cream"] if ramp != "cream" else R["blue"]
        b[m] += 0.05
        # doors: centre seam, four locking bars
        seam = end & (np.abs(p[:, 1]) < 0.06)
        b[seam] -= 0.5
        for c in (-0.85, -0.38, 0.38, 0.85):
            bar = end & (np.abs(p[:, 1] - c) < 0.06)
            r[bar] = R["steel"]
            b[bar] += 0.1
    sc.box(xf, (CW, CD, CH), ramp, group=group, paint=_paint(skin), bias=-0.05)
    if snow:
        sc.box(xf.at(0, 0, CH + 0.12), (CW - 0.05, CD - 0.05, 0.14), "snow", group=group, bias=0.1)
        for k in range(5):
            sc.ell(xf.at(-2.3 + k * 1.15, -0.2, CH + 0.2), (0.75, 1.0, 0.24), "snow", group=group, bias=0.05)


STACKS = {
    "a": ((0, 0, 0, 0, "coral", "flake"), (0.5, 0, 1, 4, "teal", "fish"), (-0.3, 0, 2, -3, "amber", "wave")),
    "b": ((0, 0, 0, 0, "blue", "anchor"), (-0.4, 0, 1, 0, "cream", "fish")),
    "c": ((0, 0, 0, 0, "amber", "fish"), (6.3, 0, 0, 0, "plum", "flake"), (3.0, 0, 1, 2, "coral", "anchor")),
    "d": ((0, 0, 0, 0, "teal", "wave"), (6.4, 0.2, 0, 0, "coral", "flake"), (0.2, 0, 1, 0, "blue", "fish"),
          (6.2, 0.1, 1, 0, "gold", "anchor"), (2.8, 0, 2, 5, "cream", "wave")),
}


def stack_view(name: str, yaw: float):
    items = STACKS[name]
    mx = sum(i[0] for i in items) / len(items)
    sc = Scene()
    root = Xf(rot("z", yaw))
    top = max(i[2] for i in items)
    for k, (x, y, lv, tw, ramp, logo) in enumerate(items):
        xf = root @ Xf(rot("z", tw), (x - mx, y, CH + lv * (2 * CH + 0.03)))
        covered = any(abs(o[0] - x) < 3.5 and o[2] == lv + 1 for o in items)
        _container(sc, xf, ramp, logo, k, snow=not covered)
    for x in np.arange(-2.2, 2.3, 1.1) * (1 if name in "ab" else 2.2):
        t = root.t + root.r @ np.array([x, -1.3 if abs(yaw) < 90 else 1.3, 0])
        snow_heap(sc, t[0], t[1], 0.95, 0.35)
    ppm = 14
    w = 220 if len(items) > 2 and name in "cd" else 124
    h = int((top + 1) * 2.7 * ppm) + 34
    return Sprite(sc.render(w, h, w // 2, h - 18, 5, ppm, ss=2, crease=0.25, dither=0.0, floor=0, ink=VIEW_INK), ppm, (w // 2, h - 18))


def crane_view(yaw: float):
    """Ship-to-shore crane: amber portal, long girder, trolley with a box."""
    ppm = 11
    sc = Scene()
    t = Xf(rot("z", yaw))
    A = "amber"

    def hazard(p, n, r, b):
        r[np.floor((p[:, 0] + p[:, 1] + p[:, 2]) / 0.7) % 2 == 0] = R["ink"]
    for sx in (-1, 1):
        for sy in (-1, 1):
            sc.beam(t, (sx * 5.4, sy * 3.6, 0), (sx * 4.4, sy * 3.0, 13.4), 0.46, A, group=1 + sx + 3 * sy, square=True)
            sc.box(t.at(sx * 5.4, sy * 3.6, 0.8), (0.9, 0.9, 0.8), "gold", group=10, paint=_paint(hazard))
        sc.beam(t, (sx * 5.1, -3.4, 5.0), (sx * 5.1, 3.4, 5.0), 0.34, A, group=11, square=True)
        sc.beam(t, (sx * 5.1, -3.3, 5.0), (sx * 4.5, 3.0, 12.6), 0.22, A, group=12, square=True, bias=-0.1)
    for sy in (-1, 1):
        sc.beam(t, (-5.1, sy * 3.4, 5.6), (5.1, sy * 3.4, 5.6), 0.42, A, group=13 + sy, square=True)
        sc.beam(t, (-4.8, sy * 3.2, 6.0), (0, sy * 3.1, 12.4), 0.22, A, group=14 + sy, square=True, bias=-0.06)
        sc.beam(t, (4.8, sy * 3.2, 6.0), (0, sy * 3.1, 12.4), 0.22, A, group=14 + sy, square=True, bias=-0.06)
        # girder: two chords with lacing
        sc.beam(t, (-11, sy * 1.5, 13.0), (15.5, sy * 1.5, 13.0), 0.30, A, group=20 + sy, square=True)
        sc.beam(t, (-11, sy * 1.5, 14.7), (15.5, sy * 1.5, 14.7), 0.26, A, group=20 + sy, square=True)
        for k in range(15):
            x = -11 + k * 1.77
            up = k % 2
            sc.beam(t, (x, sy * 1.5, 13.0 + 1.7 * up), (x + 1.77, sy * 1.5, 14.7 - 1.7 * up), 0.13, A,
                    group=20 + sy, square=True, bias=-0.08)
        sc.beam(t, (-11, sy * 1.5, 15.02), (15.5, sy * 1.5, 15.02), 0.16, "snow", group=20 + sy, square=True, bias=0.1)
        sc.beam(t, (-3.6, sy * 1.6, 14.8), (-0.6, sy * 0.6, 19.2), 0.26, A, group=24, square=True)
        sc.beam(t, (3.0, sy * 1.6, 14.8), (-0.6, sy * 0.6, 19.2), 0.26, A, group=24, square=True)
    for x in (14.2, 8.2, -10.4):
        sc.beam(t, (-0.6, 0, 19.1), (x, 0, 14.9), 0.09, "ink", group=25, bias=0.15)
    sc.ell(t.at(-0.6, 0, 19.5), (0.42, 0.42, 0.42), "coral", group=26, bias=0.2)
    sc.ell(t.at(15.5, 0, 15.4), (0.36, 0.36, 0.36), "coral", group=26, bias=0.2)

    def house(p, n, r, b):
        b[np.floor(p[:, 0] * 3) % 2 == 0] -= 0.12
    sc.box(t.at(-8.6, 0, 16.2), (2.1, 1.6, 1.1), "cream", group=27, paint=_paint(house), bias=-0.1)
    sc.box(t.at(-8.6, 0, 17.45), (2.2, 1.7, 0.18), "snow", group=27, bias=0.1)

    def cab(p, n, r, b):
        g = (np.abs(p[:, 2] + 0.05) < 0.5) & (np.abs(n[:, 2]) < 0.5)
        r[g] = R["window"]
        b[g] += 0.2
    sc.box(t.at(6.2, 0, 11.9), (1.1, 1.0, 0.95), A, group=28, paint=_paint(cab))
    for x in (8.6, 11.0):
        sc.beam(t, (x, 0, 13.0), (x, 0, 9.9), 0.07, "ink", group=29)
    sc.box(t.at(9.8, 0, 13.0), (1.6, 1.4, 0.3), "ink", group=29, bias=0.1)
    _container(sc, t.at(9.8, 0, 8.7), "teal", "flake", 30)
    for sx in (-1, 1):
        p = t.r @ np.array([sx * 5.4, -3.6, 0])
        snow_heap(sc, p[0], p[1], 1.8, 0.6)
    w, h = 366, 244
    return Sprite(sc.render(w, h, 183, 232, 3, ppm, ss=3, crease=0.5, dither=0.0, floor=0, ink=VIEW_INK), ppm, (183, 232), haze_max=0.34)


def _hull(sc, t, stern, bow, half_beam, deck, sheer, ramp, paint, bias=0.0, taper=0.45, n=26):
    """Slab-sided hull along +x: square stern, pointed bow, deck rising forward.
    Built from thin slices, so it keeps a ship's outline from every side."""
    length = bow - stern
    for i in range(n):
        u = (i + 0.5) / n
        v = max(0.0, (u - (1 - taper)) / taper)              # 0 amidships .. 1 at the stem
        hy = half_beam * max(0.06, 1 - v ** 2.2) * (0.9 if i == 0 else 1.0)
        top = deck + sheer * v ** 1.8
        # normalised height goes to the painter, so stripes follow the sheer line
        sc.box(t.at(stern + u * length, 0, top / 2), (length / n * 0.62, hy, top / 2), ramp, group=1,
               paint=paint(top, stern + u * length), bias=bias)


def ferry_view(yaw: float):
    """Night ferry: ink hull, cream decks, warm windows, striped funnel."""
    ppm = 7
    sc = Scene()
    t = Xf(rot("z", yaw))

    def hull(top, x0):
        def skin(p, n, r, b):
            z = p[:, 2] + top / 2
            r[z > top - 0.7] = R["cream"]
            r[z < 0.6] = R["coral"]
            port = (np.abs(z - top * 0.55) < 0.32) & (((p[:, 0] + x0 + 40) % 1.6) < 0.6) & (x0 < 14)
            r[port] = R["window"]
            b[port] += 0.4
        return _paint(skin)
    _hull(sc, t, -19, 22, 4.2, 4.1, 1.9, "blue", hull, bias=-0.22)

    def deck(p, n, r, b):
        g = (np.abs(p[:, 2]) < 0.42) & (np.abs(n[:, 2]) < 0.5) & (((p[:, 0] + p[:, 1] + 40) % 1.3) < 0.75)
        r[g] = R["window"]
        b[g] -= 0.02 + 0.45 * (n[g, 1] < -0.5) * (abs(yaw % 180 - 90) > 75)
    for k, (x, hx, hy, z) in enumerate(((-1.5, 15, 3.7, 5.2), (-1.5, 13, 3.4, 7.2), (2.5, 7.5, 3.0, 9.2))):
        sc.box(t.at(x, 0, z), (hx, hy, 1.0), "cream", group=2 + k, paint=_paint(deck), bias=-0.06)
        sc.box(t.at(x, 0, z + 1.05), (hx + 0.2, hy + 0.2, 0.14), "snow", group=2 + k, bias=0.1)

    def band(p, n, r, b):
        r[np.abs(p[:, 2] - 0.3) < 0.55] = R["cream"]
    sc.cyl(t @ Xf(rot("y", -8), (-6, 0, 10.4)), 1.9, 2.4, "coral", r1=1.6, group=8, paint=_paint(band))
    sc.cyl(t @ Xf(rot("y", -8), (-6.35, 0, 12.8)), 1.75, 0.25, "ink", group=9)
    sc.beam(t, (5, 0, 10), (5, 0, 14.5), 0.16, "cream", group=10)
    sc.beam(t, (3.4, 0, 12.6), (6.6, 0, 12.6), 0.12, "cream", group=10)
    for x in (-13, -9.5):
        for sy in (-1, 1):
            sc.ell(t.at(x, sy * 3.6, 8.7), (1.5, 0.6, 0.6), "orange", group=11)
    w, h = 336, 120
    a = sc.render(w, h, 168, 108, 3, ppm, ss=3, crease=0.5, dither=0.0, floor=0, ink=VIEW_INK)
    # water line
    cols = np.nonzero(a[104:109, :, 3].any(0))[0]
    if len(cols):
        for x in range(cols.min() - 3, cols.max() + 4):
            if x % 7 < 5:
                rect(a, x, 107, x + 1, 109, tone("snow", 2 if x % 3 else 4))
    return Sprite(a, ppm, (168, 108), haze_max=0.55)


def cabin(yaw: float):
    """Harbour office: rust timber, warm windows, deep snow roof."""
    sc = Scene()
    t = Xf(rot("z", yaw))

    def wall(p, n, r, b):
        b[np.floor((p[:, 2] + 9) * 3) % 2 == 0] -= 0.14
        al = np.where(np.abs(n[:, 1]) > 0.5, p[:, 0], p[:, 1])
        w = (np.abs((al + 9) % 1.9 - 0.95) < 0.42) & (np.abs(p[:, 2] - 0.15) < 0.5)
        fr = (np.abs((al + 9) % 1.9 - 0.95) < 0.55) & (np.abs(p[:, 2] - 0.15) < 0.64)
        r[fr] = R["cream"]
        r[w] = R["window"]
        b[w] += 0.25
    sc.box(t.at(0, 0, 1.5), (3.6, 2.2, 1.5), "rust", group=1, paint=_paint(wall))
    for sy in (-1, 1):
        sc.box(t @ Xf(rot("x", sy * 35), (0, sy * -1.25, 3.75)), (3.95, 1.72, 0.22), "snow", group=2, bias=0.02)
    sc.box(t.at(0, 0, 3.4), (3.5, 1.3, 0.6), "rust", group=1, bias=-0.1)
    sc.box(t.at(2.0, 0.7, 5.0), (0.36, 0.36, 0.9), "char", group=3)
    for k in range(5):
        p = t.r @ np.array([-3.4 + 1.7 * k, -2.3, 0])
        snow_heap(sc, p[0], p[1], 1.1, 0.4)
    return Sprite(sc.render(170, 112, 85, 98, 5, 18, ss=2, crease=0.25, dither=0.0, floor=0, ink=VIEW_INK), 18, (85, 98))


def tugboat(yaw: float):
    sc = Scene()
    t = Xf(rot("z", yaw))

    def hull(top, x0):
        def skin(p, n, r, b):
            z = p[:, 2] + top / 2
            r[z > top - 0.4] = R["gold"]
            r[z < 0.35] = R["coral"]
        return _paint(skin)
    _hull(sc, t, -5.2, 5.8, 2.2, 1.7, 1.3, "teal", hull, bias=-0.16, taper=0.6)
    sc.box(t.at(0.6, 0, 2.8), (2.0, 1.3, 1.3), "cream", group=2)

    def win(p, n, r, b):
        g = (np.abs(p[:, 2]) < 0.35) & (np.abs(n[:, 2]) < 0.5)
        r[g] = R["window"]
        b[g] += 0.25
    sc.box(t.at(1.0, 0, 4.7), (1.3, 1.1, 0.75), "rust", group=3, paint=_paint(win))
    sc.box(t.at(1.0, 0, 5.55), (1.5, 1.3, 0.14), "snow", group=3)
    sc.cyl(t.at(-1.6, 0, 4.2), 0.6, 1.1, "coral", group=4)
    return Sprite(sc.render(150, 96, 75, 88, 4, 11, ss=3, crease=0.3, dither=0.12, floor=0, ink=VIEW_INK), 11, (75, 88))


def ghost_diamond():
    return from_grid("""
...k...
..kwk..
.kwttk.
kwttttk
.kttdk.
..kdk..
...k...""", {"k": INK, "w": tone("teal", 4), "t": tone("teal", 3), "d": tone("teal", 1)})


# -- placement ----------------------------------------------------------------

class Prop:
    """One billboard. ``views`` maps a view index to a Sprite, lazily."""
    __slots__ = ("x", "y", "kind", "yaw", "half_width", "height", "drift")

    def __init__(self, x, y, kind, yaw=None, half_width=0.5, height=1.0, drift=None):
        self.x, self.y, self.kind, self.yaw = x, y, kind, yaw
        self.half_width, self.height, self.drift = half_width, height, drift


VIEW_STEP = 15.0
_STEP = {"ferry": 5.0, "tug": 5.0}             # long shapes click visibly at 15 degrees
_STATIC = {
    "pole": pole, "tyre0": lambda: tyres(0), "tyre1": lambda: tyres(1), "left": lambda: chevron(1),
    "right": lambda: chevron(-1), "brake3": lambda: braking(3), "brake2": lambda: braking(2),
    "brake1": lambda: braking(1), "lampL": lambda: lamp(1), "lampR": lambda: lamp(-1),
    "pine0": lambda: pine(1, 5.2), "pine1": lambda: pine(2, 6.6), "pine2": lambda: pine(3, 4.0),
    "crates": crates, "bollard": bollard, "buoy": buoy, "gantry": gantry, "lighthouse": lighthouse,
    **{f"fans{s}{f}": (lambda s=s, f=f: fans(s, f)) for s in range(4) for f in (0, 1)},
    **{f"stand{f}": (lambda f=f: grandstand(f)) for f in (0, 1)},
}
_TURNING = {
    **{f"stack_{k}": (lambda yaw, k=k: stack_view(k, yaw)) for k in STACKS},
    "crane": crane_view, "ferry": ferry_view, "cabin": cabin, "tug": tugboat,
}
_SYMMETRIC = {"ferry": 360, "tug": 360}
SIZE = {                                    # half width, height in metres, for clearance and shadows
    "pole": (0.15, 1.6), "tyre0": (0.5, 1.0), "tyre1": (0.5, 1.0), "left": (1.25, 1.5), "right": (1.25, 1.5),
    "brake3": (0.65, 1.9), "brake2": (0.65, 1.9), "brake1": (0.65, 1.9), "lampL": (0.3, 5.6), "lampR": (0.3, 5.6),
    "pine0": (1.5, 5.2), "pine1": (1.9, 6.6), "pine2": (1.2, 4.0), "crates": (1.2, 1.4), "bollard": (0.3, 0.8),
    "buoy": (0.9, 0), "fans": (1.45, 1.2), "stand": (5.0, 4.8), "stack_a": (3.2, 8), "stack_b": (3.2, 5.4),
    "stack_c": (6.3, 5.4), "stack_d": (6.3, 8), "crane": (6.5, 14), "ferry": (4, 0), "cabin": (4.0, 5),
    "tug": (2, 0), "lighthouse": (4.5, 14), "gantry": (0.6, 7),
}


_SPRITES: dict[tuple[str, int], Sprite] = {}
_disk = {"loaded": False, "known": 0}


def sprite(kind: str, view: int = 0) -> Sprite:
    sp = _SPRITES.get((kind, view))
    if sp is None:
        sp = _STATIC[kind]() if kind in _STATIC else _TURNING[kind](view * _STEP.get(kind, VIEW_STEP))
        _SPRITES[kind, view] = sp
    return sp


def _cache_file() -> Path:
    """Sculpted art is kept between launches, keyed by the code that made it."""
    h = hashlib.sha256(np.__version__.encode())
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.read_bytes())
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "frostline" / f"art-{h.hexdigest()[:16]}.npz"


def load_cache() -> None:
    """Optional speed-up; any problem just means painting again."""
    if _disk["loaded"]:
        return
    _disk["loaded"] = True
    try:
        with np.load(_cache_file(), allow_pickle=False) as d:
            for name in d.files:
                if name.endswith("/i"):
                    kind, view, _ = name.split("/")
                    _SPRITES.setdefault((kind, int(view)), Sprite.restore(
                        d[name], d[f"{kind}/{view}/p"], d[f"{kind}/{view}/m"]))
    except (OSError, ValueError, KeyError, BadZipFile):
        pass
    _disk["known"] = len(_SPRITES)


def save_cache() -> None:
    if len(_SPRITES) <= _disk["known"]:
        return
    data = {}
    for (kind, view), sp in _SPRITES.items():
        data[f"{kind}/{view}/i"], data[f"{kind}/{view}/p"] = sp.index, sp.pal
        data[f"{kind}/{view}/m"] = np.array([sp.ppm, sp.ax, sp.ay, sp.haze_max])
    try:
        path = _cache_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        for old in path.parent.glob("art-*.npz"):
            old.unlink(missing_ok=True)
        tmp = path.with_name(f"tmp-{os.getpid()}.npz")
        np.savez(tmp, **data)
        tmp.replace(path)
        _disk["known"] = len(_SPRITES)
    except OSError:
        pass


def view_index(kind: str, yaw: float, bearing: float) -> int:
    """Which baked view shows an object with heading ``yaw`` seen along ``bearing``."""
    rel = math.degrees(yaw - bearing) + 90.0               # model x axis points right when broadside
    period = _SYMMETRIC.get(kind, 360)
    step = _STEP.get(kind, VIEW_STEP)
    return int(round((rel % period) / step)) % int(period / step)


def clearance(track, x, y) -> float:
    p = np.asarray(track.points)
    return float(np.sqrt(((p - (x, y)) ** 2).sum(1).min()))


@lru_cache(maxsize=2)
def build(track):
    """Return (props, shadow polygons). Purely geometric and deterministic."""
    L = track.length
    props: list[Prop] = []
    k = np.asarray(track.curvature)

    def add(kind, x, y, yaw=None, margin=1.0, force=False, drift=None):
        base = kind.rstrip("01") if kind.startswith(("fans", "stand")) else kind
        base = "fans" if base.startswith("fans") else base
        hw, h = SIZE[base]
        if not force and clearance(track, x, y) < track.half_width + margin + min(hw, 4.2):
            return False
        for p in props:                                  # big things do not interpenetrate
            if hw > 1.0 and p.half_width > 1.0 and math.hypot(p.x - x, p.y - y) < (hw + p.half_width) * 0.62:
                return False
        props.append(Prop(x, y, kind, yaw, hw, h, drift))
        return True

    def at(kind, s, lat, yaw=None, **kw):
        x, y = track.position_at(s, lat)
        return add(kind, x, y, None if yaw is None else track.heading_at(s) + math.radians(yaw), **kw)

    # gantry posts straddle the road; the sprite is the one thing above it
    gx, gy = track.position_at(0.6)
    props.append(Prop(gx, gy, "gantry", None, 0.6, 7))

    # landmarks first so small props give way to them
    add("crane", 103.5, 9.0, math.radians(68), force=True)
    add("lighthouse", -11.0, 110.5, force=True)
    # A ship is one billboard with a flat waterline, which is only true from afar:
    # keep them well off the quay (tests check that no waterline touches land).
    add("ferry", 152.0, -24.0, math.radians(78), force=True, drift=(0.0, 0.6, 30.0))
    add("ferry", -186.0, 8.0, math.radians(-90), force=True)
    add("tug", -154.0, 66.0, math.radians(-80), force=True)
    add("tug", 136.0, 45.0, math.radians(120), force=True)

    # home straight
    at("stand", 10.0, -11.5)
    at("stand", -14.0, -11.8)
    at("cabin", 25.0, -12.5, -8)
    at("cabin", -6.0, 14.0, 6)
    # container yard inside the crane bend and walls of the S
    for kind, x, y, yaw in (("stack_d", 60, 22, 8), ("stack_a", 72, 24, 84), ("stack_b", 70, 37, 95),
                            ("stack_c", 58, 33, 2), ("stack_b", 49, 24, 80), ("stack_a", 64, 45, 20),
                            ("stack_d", 60, 74, 4), ("stack_a", 46, 66, 75), ("stack_c", 41, 58, 60),
                            ("stack_b", 34, 52, 20), ("stack_d", 25, 54, 100), ("stack_a", 32, 62, 10),
                            ("stack_c", 84, 63, 120), ("stack_b", 76, 71, 35), ("stack_d", 101, 33, 88),
                            ("stack_a", 100, 46, 80), ("stack_b", 24, 23, 15), ("stack_c", 36, 24, 170),
                            ("stack_b", 47, 35, 50), ("stack_a", 8, 24, 70), ("stack_c", -18, 17, 5),
                            ("stack_b", -22, -13, 10)):
        add(kind, x, y, math.radians(yaw), margin=1.6)
    # slipway and net loft
    for kind, x, y, yaw in (("cabin", -62, 70, 20), ("stack_b", -70, 76, 70), ("stack_a", -58, 24, 15),
                            ("stack_c", -66, 18, 100), ("cabin", -92, 40, 95), ("stack_b", -84, 12, 40)):
        add(kind, x, y, math.radians(yaw), margin=1.6)
    at("stand", 337.0, 12.0)
    at("cabin", 428.0, 13.0, 90)

    # braking boards ahead of the crane bend and the lighthouse turn, on the outside
    for start in (SECTORS["crane_bend"][0], SECTORS["lighthouse_turn"][0]):
        for n, d in ((3, 24.0), (2, 16.0), (1, 8.0)):
            at(f"brake{n}", start - d + 4.0, -6.9)

    # bends: tyre walls and direction boards on the outside
    s, i = 0.0, 0
    while s < L:
        c = float(k[int(s / track.ds) % track.n])
        if abs(c) > 0.030:
            out = -math.copysign(1, c)
            at(f"tyre{(i // 2) % 2}", s, out * 7.05, margin=0.9)
        s += 1.12
        i += 1
    s = 0.0
    while s < L:
        c = float(k[int(s / track.ds) % track.n])
        if abs(c) > 0.034:
            at("left" if c > 0 else "right", s, -math.copysign(8.3, c), margin=1.2)
            s += 7.0
        else:
            s += 1.0

    # snow poles on both sides
    n = round(L / 8)
    for j in range(n):
        for side in (-1, 1):
            at("pole", j * L / n + 2.0, side * 6.2, margin=1.0)

    # lamps along straights, fans where there is something to see
    for s, side in ((20, 1), (38, 1), (-18, 1), (-34, 1), (108, -1), (130, 1), (150, -1), (178, 1), (198, -1),
                    (212, 1), (232, -1), (300, 1), (318, -1), (360, 1), (412, 1), (426, 1), (440, 1), (502, -1),
                    (520, 1), (548, 1), (90, -1)):
        at("lampL" if side > 0 else "lampR", s, side * 7.8)
    for j, (s, lat) in enumerate(((3, 8), (7, 8.2), (30, -8.6), (34, 8.4), (46, 8), (72, 8.2), (76, 8.0), (104, -9),
                                  (128, 8), (156, -8.6), (196, -8.8), (240, 8), (246, 8), (262, 8.2), (290, -9),
                                  (304, 8.4), (334, -8), (342, -8), (366, 8.4), (378, 8.2), (386, 8.2), (420, 8.4),
                                  (456, 8), (464, 8), (498, 8.4), (526, -8.6), (560, 8.4), (574, 8.4), (580, 8.2),
                                  (586, -8.4))):
        at(f"fans{j % 4}", s, lat)
    for s, lat in ((15, 8.8), (-24, -8.6), (97, 8.8), (119, 9), (143, -9), (170, 9), (210, 9), (308, 9.4), (350, -9),
                   (416, 9.4), (434, 8.8), (510, 9), (566, -9)):
        at("crates", s, lat)

    # bollards along the quay, buoys outside it
    qx0, qy0, qx1, qy1 = QUAY
    for y in np.arange(-18, qy1 - 3, 6.0):
        add("bollard", qx0 + 1.1, y)
        add("bollard", qx1 - 1.1, y)
    for x in np.arange(qx0 + 6, 108, 9.0):
        add("bollard", x, qy1 - 1.1)
        add("bollard", x, qy0 + 1.1)
    for x, y in ((-140, 46), (-143, 2), (-139, -12), (121, 22), (124, -14), (118, 62), (60, 130), (-34, 129), (-90, 128), (10, -34),
                 (70, -33)):
        add("buoy", x, y)

    # spruces: a seeded scatter that respects everything already placed
    rng = np.random.default_rng(20)
    tries = 0
    while tries < 1600:
        tries += 1
        x, y = rng.uniform(qx0 + 6, qx1 - 22), rng.uniform(qy0 + 4, qy1 - 4)
        c = clearance(track, x, y)
        if c < 9.5 or (-12 < x < 48 and -24 < y < -8) or (40 < x < 76 and 8 < y < 46) or (x > 80 and y < 50):
            continue
        if rng.random() > math.exp(-(c - 9.5) / 14):
            continue
        if any(math.hypot(p.x - x, p.y - y) < 2.4 + p.half_width for p in props):
            continue
        add(f"pine{int(rng.integers(0, 3))}", x, y)

    # long evening shadows, cast away from the low sun
    dx, dy = -math.cos(SUN_HEADING), -math.sin(SUN_HEADING)
    nx, ny = -dy, dx
    shadows = []

    def cast(x, y, w0, w1, length, start=0.0):
        a, b = (x + dx * start, y + dy * start), (x + dx * length, y + dy * length)
        shadows.append(((a[0] + nx * w0, a[1] + ny * w0), (b[0] + nx * w1, b[1] + ny * w1),
                        (b[0] - nx * w1, b[1] - ny * w1), (a[0] - nx * w0, a[1] - ny * w0)))
    for p in props:
        if p.height <= 0:
            continue
        ln = p.height * 1.9
        if p.kind.startswith("pine"):
            cast(p.x, p.y, p.half_width * 0.8, 0.1, ln)
        elif p.kind == "gantry":
            h = track.heading_at(0.6)
            for e in (-6.6, 6.6):
                cast(p.x - math.sin(h) * e, p.y + math.cos(h) * e, 0.25, 0.25, 9)
        elif p.kind == "crane":
            for ex, ey in ((-4.5, -4), (4.5, -3), (-3, 5), (5, 4.5)):
                cast(p.x + ex, p.y + ey, 0.5, 0.45, 7)
        elif p.kind == "lighthouse":
            cast(p.x, p.y, 2.4, 1.9, 9)
        elif p.kind.startswith("stack"):
            cast(p.x, p.y, min(p.half_width, 4.0) * 0.8, min(p.half_width, 4.0) * 0.8, min(ln * 0.6, 7))
        elif p.kind in ("cabin",) or p.kind.startswith("stand"):
            cast(p.x, p.y, 2.6, 2.6, 5.5)
        else:
            cast(p.x, p.y, p.half_width * 0.75, p.half_width * 0.6, min(ln, 6.0))
    return tuple(props), tuple(shadows)

