"""360 degree winter-sunset panorama, painted once and scrolled by heading."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .palette import HAZE, bayer, mix, rgb, snap15, tone

WIDTH = 1005                 # round(2 * pi * 160): one pixel per pixel-angle at centre
HEIGHT = 58                  # reaches three rows below the horizon, under the far haze
HORIZON = 54
SUN_HEADING = math.radians(23)

# zenith -> horizon, stepped lilac to peach
SKY = [rgb(c) for c in ("54508E", "6A5E9E", "8670AC", "A682B4", "C694B0", "E0A4A4", "F4B294", "FFC48E", "FFD8A0")]


def column(heading: float) -> int:
    """Panorama column that shows a given world heading (left turn = lower x)."""
    return int(round((math.pi - heading) % (2 * math.pi) / (2 * math.pi) * WIDTH)) % WIDTH


def _noise(rng, n, knots):
    k = rng.random(knots)
    t = np.arange(n) / n * knots
    i = t.astype(int)
    f = t - i
    f = f * f * (3 - 2 * f)
    return k[i % knots] * (1 - f) + k[(i + 1) % knots] * f


def _warm(x):
    """1 towards the sun, 0 opposite."""
    d = (x - column(SUN_HEADING) + WIDTH / 2) % WIDTH - WIDTH / 2
    return np.exp(-(d / 190.0) ** 2)


def _sky() -> np.ndarray:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    warm = _warm(xx)
    lev = (yy / 53.0) ** 1.12 * (len(SKY) - 1.6) * (0.80 + 0.20 * warm) + 0.5 * warm
    sx, sy = column(SUN_HEADING), 31
    dx = (xx - sx + WIDTH / 2) % WIDTH - WIDTH / 2
    r = np.hypot(dx, (yy - sy) * 1.15)
    lev += 2.6 * np.exp(-(r / 24.0) ** 2) + 0.8 * np.exp(-(r / 60.0) ** 2)
    base = np.floor(lev)
    idx = base + (lev - base > 0.30 + 0.40 * bayer(HEIGHT, WIDTH)[:, :]) * 1
    img = np.array(SKY)[np.clip(idx, 0, len(SKY) - 1).astype(int)]

    # long stepped cloud bars, lit from below
    rng = np.random.default_rng(1207)
    for _ in range(46):
        cy = int(rng.integers(4, 44))
        cx, ln = int(rng.integers(0, WIDTH)), int(rng.integers(24, 92))
        rows = 2 + int(cy < 26) + int(rng.random() < 0.4)
        for j in range(rows):
            off = int(rng.integers(-9, 10))
            half = int(ln * (0.5 - 0.11 * abs(j - 0.6)))
            xs = np.arange(cx + off - half, cx + off + half) % WIDTH
            w = _warm(xs)[:, None]
            lit = np.array(mix(SKY[min(3 + cy // 7, 8)], tone("cream", 3), 0.45))
            dark = np.array(mix(SKY[min(1 + cy // 9, 5)], tone("plum", 3), 0.35))
            col = lit if j == rows - 1 else np.array(mix(dark, lit, 0.3 * j))
            here = img[cy + j, xs]
            edge = np.minimum(np.arange(len(xs)), np.arange(len(xs))[::-1])
            keep = (edge > 4) | ((np.arange(len(xs)) + j) % 2 == 0)
            mixd = here * (1 - (0.60 + 0.25 * w)) + col * (0.60 + 0.25 * w)
            img[cy + j, xs[keep]] = mixd[keep]
    # the sun: pale disc, one glow ring, two cloud cuts
    disc = np.hypot(dx, yy - sy)
    img[disc < 13.5] = np.where(((xx + yy) % 2 == 0)[disc < 13.5][:, None], rgb("FFE0A8"), img[disc < 13.5])
    img[disc < 10.6] = rgb("FFEBB8")
    img[disc < 9.2] = rgb("FFF8DE")
    for y, a, b in ((sy + 3, -12, 4), (sy + 6, -3, 13)):
        m = (yy == y) & (dx >= a) & (dx <= b)
        img[m] = rgb("FFCB92")
    return img


def _put(a, x, y0, y1, col):
    a[max(y0, 0):y1, np.asarray(x) % WIDTH] = (*col, 255)


def _crane(a, x, base, h, d, col, lit):
    """Quay crane silhouette with a raised boom towards d (+1 / -1)."""
    top = base - h
    legw = max(4, h // 4)
    for lx in (x, x + legw):
        _put(a, lx, top + h // 5, base, col)
    for yy in range(top + h // 3, base - 2, max(4, h // 4)):
        for k in range(legw):
            _put(a, x + k, yy, yy + 1, col)
    for k in range(legw):                                  # X brace
        yy = base - 2 - int(k * (h * 0.35) / legw)
        _put(a, x + k, yy, yy + 1, col)
    jib = int(h * 0.95)
    for k in range(-h // 3, jib):                          # girder and gently raised boom
        yy = top + h // 5 - (max(0, k - legw) // 5)
        _put(a, x + (k if d > 0 else legw - k), yy, yy + 2, col)
    y0, y1 = top - h // 6, top + h // 5 - (jib - legw) // 5
    for k in range(legw // 2, jib):                        # stays
        yy = y0 + int((k - legw // 2) * (y1 - y0) / (jib - legw // 2))
        _put(a, x + (k if d > 0 else legw - k), yy, yy + 1, col)
    for k in range(-h // 3, legw // 2):
        yy = y0 + int((legw // 2 - k) * (top + h // 5 - y0) / (legw // 2 + h // 3))
        _put(a, x + (k if d > 0 else legw - k), yy, yy + 1, col)
    _put(a, x + legw // 2, top - h // 6, top + h // 5, col)
    _put(a, x + (jib if d > 0 else legw - jib), y1 - 1, y1, lit)


def _far_layer() -> np.ndarray:
    """Blue islands and the hazy far port."""
    a = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    rng = np.random.default_rng(77)
    xs = np.arange(WIDTH)
    w = _warm(xs)
    for k, (amp, lift, c) in enumerate(((11, -2, rgb("9C8EC0")), (8, -3, rgb("7E7CB4")))):
        h = amp * np.maximum(_noise(rng, WIDTH, 17 + 9 * k) * 1.7 - 0.45, 0) + lift
        h += _noise(rng, WIDTH, 130) * 2 * (h > 1)
        for x in xs:
            n = int(h[x])
            if n > 0:
                col = mix(c, rgb("F0A898"), 0.35 * w[x])
                a[HORIZON - n:HEIGHT, x] = (*col, 255)
                if n > 4 and (x + n) % 3:
                    a[HORIZON - n, x] = (*mix(col, rgb("F4D8DC"), 0.55), 255)     # snow line
    col, lit = rgb("8E78AC"), rgb("FFC07C")
    for x in (40, 128, 236, 262, 372, 395, 470, 560, 655, 742, 768, 880, 964):
        _crane(a, x, HORIZON, int(rng.integers(13, 21)), 1 if rng.random() < .5 else -1, col, lit)
    return a


def _near_layer() -> np.ndarray:
    """Violet warehouses and bigger cranes, a few lit windows."""
    a = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    rng = np.random.default_rng(5)
    body, dark, roof = rgb("5A4E88"), rgb("4A4278"), rgb("C8B4D4")
    lamp = rgb("FFD07A")
    sea = [(0, 60), (330, 352), (424, 486), (520, 560), (800, 860)]      # gaps showing the far shore
    for x in (96, 300, 590, 706, 930):
        _crane(a, x, HORIZON, int(rng.integers(25, 32)), 1 if rng.random() < .5 else -1, rgb("54487E"), rgb("FF8A6A"))
    x = 0
    while x < WIDTH - 14:
        w, h = int(rng.integers(16, 44)), int(rng.integers(5, 12))
        if any(p < x + w and x < q for p, q in sea):
            x += 6
            continue
        w = min(w, WIDTH - x)
        kind = rng.integers(0, 3)
        for k in range(w):
            if kind == 0:                                  # saw-tooth shed
                top = h + 3 - (k % 8) // 2
            elif kind == 1:                                # gable
                top = h + 3 - abs(k - w // 2) * 3 // max(w // 2, 1)
            else:                                          # stacked boxes
                top = h - 2 + 3 * ((k // 9 * 7) % 3 > 0)
            a[HORIZON - top:HEIGHT, x + k] = (*(body if k < w - 3 else dark), 255)
            a[HORIZON - top, x + k] = (*roof, 255)
            if kind == 2 and k % 9 == 8:
                a[HORIZON - top + 1:HEIGHT, x + k] = (*dark, 255)
        for k in range(3, w - 4, 5):
            if rng.random() < 0.55 and kind != 2:
                a[HORIZON - h + 4, x + k:x + k + 2] = (*lamp, 255)
        if rng.random() < 0.35:                            # stack
            sx = x + int(w * 0.7)
            a[HORIZON - h - 9:HORIZON - h, sx:sx + 2] = (*dark, 255)
            a[HORIZON - h - 9, sx:sx + 2] = (*rgb("FF8A6A"), 255)
        x += w + int(rng.integers(0, 9))
    return a


@lru_cache(maxsize=1)
def layers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sky, far, near) as arrays. The last rows dissolve into ground haze."""
    sky = _sky()
    for y in range(HORIZON, HEIGHT):
        sky[y] = HAZE
    far, near = _far_layer(), _near_layer()
    for lay in (far, near):
        m = lay[..., 3] > 0
        for y in range(HORIZON - 3, HEIGHT):
            t = min(1.0, (y - HORIZON + 4) / 5)
            row = m[y] & ((np.arange(WIDTH) + y) % 2 == 0) if t < 0.5 else m[y]
            lay[y, row, :3] = np.array(mix((0, 0, 0), HAZE, t)) + lay[y, row, :3] * (1 - t)
        lay[..., :3] = snap15(lay[..., :3])
    return snap15(sky), far, near
