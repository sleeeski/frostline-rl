"""Drivers and rally kart. Rear view, about 50 x 43 px at the chase distance.

Model units are screen pixels at that distance (40 px = 1 m). The kart is
sculpted once; poses differ by real yaw, roll, wheel angle and body language.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .palette import INK, RAMP_ID, RAMPS, snap15
from .pixelart import Scene, Xf, contour, from_grid, rot, to_surface

POSES = (-1.0, -0.5, 0.0, 0.5, 1.0)      # + = LEFT, like everything else
W, H = 96, 72
OX, OY = 48, 62                           # contact point inside the canvas
CHARACTERS = ("kip", "kajo")

# Personal bumper emblems, drawn by hand: 11 x 7.
EMBLEM = {
    "kip": """
..kkk......
.kkkkk..oo.
kkwwkkoooo.
kkwwkkooooo
kkkkkkoooo.
.kkkkk..oo.
..kkk......""",
    "kajo": """
t....ttt...
tt.ttttttt.
.ttttttkttt
.tttttttttt
.ttttttttt.
tt.ttttttt.
t....ttt...""",
}
_EMB_KEY = {"k": ("ink", 0), "w": ("cream", 4), "o": ("orange", 2), "t": ("blue", 1)}

LIVERY = {
    "kip": dict(body="coral", stripe="cream", pod="coral", hub="gold"),
    "kajo": dict(body="teal", stripe="gold", pod="teal", hub="cream"),
}


def _ramp(name):
    return RAMP_ID[name]


def _paint(rule):
    """Wrap a rule (p, n, ramp, bias) -> None that edits ramp/bias arrays."""
    def f(p, n):
        r = np.full(len(p), -1)
        b = np.zeros(len(p))
        rule(p, n, r, b)
        return r, b
    return f


def _tyre_paint(frame: int, half: float, lugs: int, hub: str):
    def rule(p, n, r, b):
        a = np.arctan2(p[:, 1], p[:, 0]) / (2 * math.pi) * lugs + frame * 0.5
        a = a + np.abs(p[:, 2]) / half * 0.5                 # chevron tread
        tread = np.abs(p[:, 2]) < half * 0.82
        b[tread & (np.floor(a * 2) % 2 == 0)] -= 0.34
        b[tread & (np.floor(a * 2) % 2 == 1)] += 0.14
        rad = np.hypot(p[:, 0], p[:, 1])
        side = np.abs(n[:, 2]) > 0.8
        hubm = side & (rad < half * 1.02)
        r[hubm] = _ramp(hub)
        b[hubm] += 0.12
        b[side & (rad < half * 0.40)] -= 0.5
    return _paint(rule)


def _kart(sc: Scene, root: Xf, body: Xf, steer: float, frame: int, who: str) -> None:
    lv = LIVERY[who]
    ax = Xf(rot("y", 90))
    # rear axle and tyres: they turn with the chassis but do not roll with it
    sc.beam(root, (-17, -13, 8), (17, -13, 8), 1.6, "steel", group=1)
    for sx in (-1, 1):
        sc.cyl(root @ Xf(None, (sx * 18.6, -13, 8.2)) @ ax, 8.2, 5.4, "rubber", rd=2.0, group=2 + sx,
               paint=_tyre_paint(frame, 5.4, 9, lv["hub"]), bias=-0.10)
        w = root @ Xf(None, (sx * 17.5, 16, 6.6)) @ Xf(rot("z", steer * 24))
        sc.cyl(w @ ax, 6.6, 3.8, "rubber", rd=1.6, group=5 + sx,
               paint=_tyre_paint(frame, 3.8, 8, lv["hub"]), bias=-0.12)
    stripe = _ramp(lv["stripe"])

    def nose(p, n, r, b):
        r[np.abs(p[:, 0]) < 2.2] = stripe
    sc.box(body.at(0, 14, 8), (9, 13, 4), lv["body"], rd=3, group=10, paint=_paint(nose), bias=-0.12)
    sc.box(body.at(0, 2, 5), (14, 17, 2.2), "steel", rd=1, group=10, bias=-0.15)

    def pod(p, n, r, b):
        band = (p[:, 1] > -6) & (p[:, 1] < -1)
        r[band] = stripe
        b[p[:, 2] < -2.2] -= 0.25
    for sx in (-1, 1):
        sc.box(body.at(sx * 13.2, 1, 8.6), (4.6, 9.5, 4.2), lv["pod"], rd=2.4, group=12 + sx, paint=_paint(pod), bias=-0.10)

    # engine: finned block behind the seat, twin upswept pipes
    def fins(p, n, r, b):
        b[np.floor(p[:, 2] * 0.7) % 2 == 0] -= 0.3
    sc.box(body.at(0, -10, 11.5), (7.5, 4, 4.5), "steel", rd=1, group=15, paint=_paint(fins))

    def hole(p, n, r, b):
        end = n[:, 2] > 0.7
        inner = end & (np.hypot(p[:, 0], p[:, 1]) < 1.5)
        r[inner] = _ramp("ink")
        b[inner] -= 0.8
    for sx in (-1, 1):
        sc.beam(body, (sx * 8.5, -8, 11), (sx * 11, -20, 14.5), 2.3, "gold", group=16 + sx, paint=_paint(hole))

    # bumper: rolled bar carrying the emblem plate
    emb = [r.ljust(11, ".") for r in EMBLEM[who].strip("\n").split("\n")]

    def plate(p, n, r, b):
        ix = np.floor(p[:, 0] + 5.5).astype(int)
        iy = np.floor(3.5 - p[:, 2]).astype(int)
        ok = (n[:, 1] < -0.6) & (ix >= 0) & (ix < 11) & (iy >= 0) & (iy < 7)
        for j in np.nonzero(ok)[0]:
            c = emb[iy[j]][ix[j]]
            if c in _EMB_KEY:
                name, t = _EMB_KEY[c]
                r[j] = _ramp(name)
                b[j] = (t + 0.5) / 5 - 0.72
    sc.beam(body, (-15, -20, 6.2), (15, -20, 6.2), 2.4, lv["stripe"], group=20)
    sc.box(body.at(0, -22, 7), (7.4, 1.2, 5), "cream", rd=0.8, group=21, paint=_paint(plate), bias=0.02)

    # bucket seat with a piped edge
    def seat(p, n, r, b):
        edge = (np.abs(p[:, 0]) > 5.4) | (p[:, 2] > 4.0)
        r[edge] = _ramp(lv["body"])
    sc.box(body.at(0, -6, 15.6), (7.2, 2.2, 5.6), "char", rd=2, group=22, paint=_paint(seat))


def _kip(sc: Scene, t: Xf, head: Xf) -> None:
    sc.ell(t.at(0, 1, 18), (10.6, 8.4, 9.5), "char", group=30, bias=-0.10)
    for sx in (-1, 1):                                           # stubby wings on the wheel
        sc.beam(t, (sx * 9, 0, 21), (sx * 8, 11, 17), 3.4, "char", r1=2.4, group=31 + sx)
    sc.torus(t.at(0, 1, 24.0), 6.2, 2.3, "coral", group=34)        # scarf wrap

    def helmet(p, n, r, b):
        z, x, y = p[:, 2], p[:, 0], p[:, 1]
        band = (z > -0.8) & (z < 2.4)
        r[band] = _ramp("ink")
        b[band] += 0.10
        buckle = band & (np.abs(x) < 2.1) & (y < 0)
        r[buckle] = _ramp("gold")
        b[buckle] += 0.25
        fleece = z < -4.6
        r[fleece] = _ramp("cream")
        seam = (np.abs(x) < 0.6) & (z > 2.4)
        b[seam] -= 0.26
    sc.ell(head.at(0, 0, 0), (11.2, 10.6, 10.2), "saffron", group=35, paint=_paint(helmet), bias=-0.20)
    def bill(p, n, r, b):                                        # banded puffin bill
        r[p[:, 1] < -1.2] = _ramp("char")
        r[(p[:, 1] >= -1.2) & (p[:, 1] < 0.4)] = _ramp("gold")
    for sx in (-1, 1):                                           # white cheeks show behind the flaps
        sc.ell(head.at(sx * 5.4, 4.0, -4.6), (7.4, 8.2, 6.6), "cream", group=41)
    sc.ell(head.at(0, 14, -2.2), (2.8, 7.0, 5.0), "orange", group=36, paint=_paint(bill))   # beak
    sc.ell(head.at(0, 0, 10.6), (2.0, 2.0, 1.5), "gold", group=37)      # button

    def flap(p, n, r, b):
        r[p[:, 2] < -2.4] = _ramp("cream")
    for sx in (-1, 1):
        f = head @ Xf(rot("y", -sx * 24), (sx * 11.6, 0.5, -5.8))
        sc.ell(f, (3.4, 4.4, 6.2), "saffron", group=38 + sx, paint=_paint(flap), bias=-0.20)


def _kajo(sc: Scene, t: Xf, head: Xf) -> None:
    def vest(p, n, r, b):
        band = (np.abs(p[:, 2] - 1.5) < 1.5)
        r[band] = _ramp("cream")
        r[p[:, 2] < -5] = _ramp("char")
    sc.ell(t.at(0, 1, 18.5), (12.2, 9.2, 9.5), "gold", group=30, paint=_paint(vest), bias=-0.04)
    for sx in (-1, 1):
        sc.beam(t, (sx * 10, 0, 21), (sx * 9, 11, 16), 3.6, "char", r1=2.6, group=31 + sx)
    sc.ell(t.at(0, 1, 25), (8.8, 7.6, 4.6), "char", group=34)     # thick seal neck
    sc.ell(head.at(0, 0.5, -2.4), (12.4, 11.2, 9.4), "char", group=35, bias=0.06)
    for sx in (-1, 1):                                            # puffy muzzle, nose, whiskers, eye
        sc.ell(head.at(sx * 3.2, 11.0, -5.4), (4.6, 4.8, 4.2), "cream", group=36, bias=-0.1)
        sc.ell(head.at(sx * 8.4, 7.8, -0.8), (1.9, 1.9, 2.2), "ink", group=42, bias=-0.5)
        for k in (-1, 0, 1):
            sc.beam(head, (sx * 5, 12, -5 + k), (sx * 13, 11, -5.5 + k * 3.2), 0.42, "cream", group=43)
    sc.ell(head.at(0, 15.6, -3.6), (2.4, 1.8, 1.8), "ink", group=37, bias=-0.4)

    def knit(p, n, r, b):
        a = np.arctan2(p[:, 1], p[:, 0]) / (2 * math.pi) * 18
        b[np.floor(a) % 2 == 0] -= 0.20
    sc.ell(head.at(0, -1.0, 4.2), (10.2, 9.4, 7.2), "teal", group=38, paint=_paint(knit), bias=-0.22)

    def cuff(p, n, r, b):
        a = np.arctan2(p[:, 1], p[:, 0]) / (2 * math.pi) * 26
        b[np.floor(a) % 2 == 0] -= 0.16
    sc.torus(head @ Xf(None, (0, -1.0, 3.6)), 8.7, 2.2, "teal", group=39, paint=_paint(cuff), bias=-0.02)

    def fluff(p, n, r, b):
        b[(np.floor(p[:, 0] * 0.8) + np.floor(p[:, 2] * 0.8)) % 3 == 0] -= 0.2
    sc.ell(head.at(0, -0.6, 13.6), (4.4, 4.2, 4.0), "cream", group=40, paint=_paint(fluff))


@lru_cache(maxsize=64)
def kart_art(who: str, pose: int, frame: int, lift: int = 0) -> np.ndarray:
    """(H, W, 4) art for pose index 0..4 (full right .. full left)."""
    s = POSES[pose]
    yaw = {0.0: 0, 0.5: 13, 1.0: 25}[abs(s)] * np.sign(s)
    sc = Scene()
    root = Xf(rot("z", yaw), (0, 13 * math.cos(math.radians(yaw)), 0))
    body = root.turn("y", s * 4.5, (0, 0, 4))                  # chassis rolls outward
    _kart(sc, root, body, s, frame, who)
    seat = body.turn("y", -s * 15, (0, 0, 8))                   # driver leans into the bend
    head = seat @ Xf(rot("z", s * (36 if who == "kip" else 58)), (0, 1, 33 if who == "kip" else 32))
    (_kip if who == "kip" else _kajo)(sc, seat, head)
    return sc.render(W, H, OX, OY, elev=21, ss=3, dither=0.0)


def _ribbon(out, x, y, side, base, length, f, phase, width, lag) -> None:
    """One cloth tail: narrow at the knot, widening, striped along its length."""
    n = 110
    t = np.arange(n) / (n - 1)
    w = phase * math.pi / 4 - t * 7.4 - lag
    a = base + np.sin(w) * (0.30 + 0.75 * f) * np.minimum(t * 2.0, 1.0)
    px = x + np.cumsum(side * np.cos(a)) * length / n
    py = y + np.cumsum(np.sin(a)) * length / n
    twist = np.cos(w - 0.5)
    half = width * (0.45 + 0.75 * t) * (0.62 + 0.38 * np.abs(twist))     # foreshortened at each fold
    k = np.linspace(-1, 1, 19)[None, :]
    j = half[:, None] * k
    back = (twist < 0)[:, None]
    tone = np.where(back, np.where(k < 0.1, 2, 1), np.where(k < -0.5, 4, np.where(k < 0.4, 3, 2)))
    stripe = (((t * 3.6) % 1.0 > 0.74) & (t < 0.97))[:, None]            # repeats, so never a single cuff
    col = np.where(stripe[..., None], RAMPS[RAMP_ID["cream"]][np.minimum(tone, 3)],
                   RAMPS[RAMP_ID["coral"]][tone])
    ix = np.rint(px[:, None] - np.sin(a)[:, None] * side * 0.5 * j).astype(int)
    iy = np.rint(py[:, None] + j * np.maximum(np.cos(a), 0.55)[:, None]).astype(int)
    cut = (t > 0.90)[:, None] & (k > ((1 - t) / 0.10 * 2 - 1)[:, None])  # end cut on the diagonal
    ok = ~cut & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    out[iy[ok], ix[ok], :3] = col[ok]
    out[iy[ok], ix[ok], 3] = 255


def scarf_art(pose: int, speed: float, phase: int) -> np.ndarray:
    """Two long coral tails from a knot at the nape; they hang, then stream.

    ``phase`` is 0..7. The tails trail to the outside of the bend.
    """
    s = POSES[pose]
    side = 1.0 if s >= 0 else -1.0
    f = min(speed / 17.0, 1.0)
    kx, ky = OX - s * 6.0 + side * 2.0, OY - 25.0
    hang = (1 - f) * 1.35
    out = np.zeros((H, W, 4), np.uint8)
    for base, length, width, lag in ((hang + 0.34 - 0.12 * abs(s), 24 + 5 * f, 2.3, 2.2),
                                     (hang * 0.8 - 0.30 - 0.12 * abs(s), 31 + 7 * f, 2.9, 0.0)):
        tail = np.zeros_like(out)
        _ribbon(tail, kx, ky, side, base, length, f, phase, width, lag)
        tail = contour(tail)
        m = tail[..., 3] > 0
        out[m] = tail[m]
    ramp = RAMPS[RAMP_ID["coral"]]
    for dy, row in enumerate(("kkkk.", "k443k", "k432k", "k321k", ".kkk.")):     # the knot
        for dx, c in enumerate(row):
            if c != ".":
                out[int(ky) - 2 + dy, int(kx) - 2 + dx] = (*(INK if c == "k" else ramp[int(c)]), 255)
    return out


def ghost_art(art: np.ndarray) -> np.ndarray:
    """Turquoise stipple that keeps the sprite's own value structure, at final size."""
    solid = art[..., 3] > 0
    p = np.pad(solid, 1)
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    yy, xx = np.mgrid[0:art.shape[0], 0:art.shape[1]]
    lum = art[..., :3].astype(int) @ np.array([3, 5, 2]) // 10
    tones = snap15(np.array([(20, 74, 108), (26, 150, 168), (57, 231, 215), (196, 255, 238)]))
    body = tones[np.digitize(lum, (58, 112, 186))]
    out = np.zeros_like(art)
    show = inner & (((xx + yy) % 2 == 0) | (lum < 58))          # dark forms solid, light forms open
    out[show, :3] = body[show]
    out[show, 3] = 255
    out[solid & ~inner] = (*tones[3], 255)
    return out


SHADOW = from_grid("""
......kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk......
..kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk..
kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk
kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk
.kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk.
...k.k.kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk.k.k....
""", {"k": INK})


class KartSprites:
    """Screen-ready surfaces for one driver."""

    def __init__(self, who: str):
        if who not in CHARACTERS:
            raise ValueError(f"unknown character {who!r}")
        self.who = who
        self.surf = [[to_surface(kart_art(who, p, f)) for f in (0, 1)] for p in range(5)]
        self.shadow = to_surface(SHADOW)
        self._scarf: dict = {}

    def scarf(self, pose: int, speed: float, phase: int):
        level = int(min(speed / 17.0, 1.0) * 4 + 0.5)
        k = (pose, level, phase % 8)
        if k not in self._scarf:
            self._scarf[k] = to_surface(scarf_art(pose, level * 4.25, phase % 8))
        return self._scarf[k]
