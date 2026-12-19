"""Pixel-art toolkit.

``Scene`` is a tiny sculpting bench: sprites are modelled from a few dozen
solids, sampled on the *native* pixel grid and reduced to five-tone ramps.
The result is then treated like drawn pixel art: majority vote per pixel,
ink contour, interior contour lines where one form overlaps another. That
gives every steering pose the same volumes and the same light.

``Sprite`` stores art as RGBA with hard alpha plus its metre scale, and hands
out cached integer-size versions. Reductions are area-voted and snapped back to
the sprite's own colours, so far props neither blur nor drop outlines.
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from .palette import HAZE_FAR, INK, RAMP_ID, RAMPS, bayer, snap15

# -- transforms ----------------------------------------------------------


def rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


class Xf:
    """Rigid transform; ``a @ b`` applies b first."""

    def __init__(self, r=None, t=(0, 0, 0)):
        self.r = np.eye(3) if r is None else r
        self.t = np.asarray(t, float)

    def __matmul__(self, o: "Xf") -> "Xf":
        return Xf(self.r @ o.r, self.r @ o.t + self.t)

    def at(self, x, y, z) -> "Xf":
        return self @ Xf(None, (x, y, z))

    def turn(self, axis, deg, about=(0, 0, 0)) -> "Xf":
        p = np.asarray(about, float)
        r = rot(axis, deg)
        return self @ Xf(r, p - r @ p)


# -- solids (signed distance, local space) --------------------------------

def _box(p, h, rd):
    q = np.abs(p) - (h - rd)
    return np.sqrt((np.maximum(q, 0) ** 2).sum(-1)) + np.minimum(q.max(-1), 0) - rd


def _cyl(p, r0, r1, hl, rd):
    t = np.clip((p[..., 2] / hl + 1) / 2, 0, 1)
    a = np.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2) - (r0 + (r1 - r0) * t - rd)
    b = np.abs(p[..., 2]) - (hl - rd)
    k = 1.0 / math.hypot(1.0, (r1 - r0) / (2 * hl))
    return (np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - rd) * k


def _torus(p, r, rd):
    q = np.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2) - r
    return np.hypot(q, p[..., 2]) - rd


class Scene:
    """x right, y into the screen, z up. Units are whatever px_per_unit says."""

    LIGHT = np.array([-0.46, -0.50, 0.73])

    def __init__(self):
        self.prims = []

    def _add(self, sdf, ext, xf, ramp, group, paint, bias, gain):
        self.prims.append((sdf, np.asarray(ext, float), xf, RAMP_ID[ramp], group, paint, bias, gain))

    def ell(self, xf, r, ramp, group=0, paint=None, bias=0.0, gain=1.0):
        r = np.asarray(r, float)
        self._add((r,), r, xf, ramp, group, paint, bias, gain)

    def box(self, xf, h, ramp, rd=0.0, group=0, paint=None, bias=0.0, gain=1.0):
        h = np.asarray(h, float)
        if rd == 0:
            self.prims.append((h, h, xf, RAMP_ID[ramp], group, paint, bias, gain))
            return
        self._add(lambda p: _box(p, h, rd), h, xf, ramp, group, paint, bias, gain)

    def cyl(self, xf, r0, hl, ramp, r1=None, rd=0.0, group=0, paint=None, bias=0.0, gain=1.0):
        r1 = r0 if r1 is None else r1
        self._add(lambda p: _cyl(p, r0, r1, hl, rd), (max(r0, r1), max(r0, r1), hl), xf, ramp, group,
                  paint, bias, gain)

    def torus(self, xf, r, rd, ramp, group=0, paint=None, bias=0.0, gain=1.0):
        self._add(lambda p: _torus(p, r, rd), (r + rd, r + rd, rd), xf, ramp, group, paint, bias, gain)

    def beam(self, xf, a, b, r, ramp, r1=None, group=0, square=False, paint=None, bias=0.0, gain=1.0):
        """Limb or strut from a to b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        n = np.linalg.norm(d)
        z = d / n
        x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0], z)
        x /= np.linalg.norm(x)
        m = xf @ Xf(np.stack([x, np.cross(z, x), z], 1), (a + b) / 2)
        if square:
            self.box(m, (r, r, n / 2), ramp, 0, group, paint, bias, gain)
        else:
            self.cyl(m, r, n / 2 + r * 0.6, ramp, r1, r * 0.6, group, paint, bias, gain)

    # -- sampling ----------------------------------------------------------
    def render(self, w: int, h: int, ox: float, oy: float, elev: float = 24.0, ppu: float = 1.0,
               ss: int = 3, dither: float = 0.35, ink=INK, crease: float = 2.2,
               outline: bool = True, steps: int = 22, floor: float = -1e9) -> np.ndarray:
        """Return (h, w, 4) uint8. (ox, oy) is the pixel of the local origin."""
        e = math.radians(elev)
        view = np.array([0, math.cos(e), -math.sin(e)])
        up = np.array([0, math.sin(e), math.cos(e)])
        right = np.array([1.0, 0, 0])
        W, H = w * ss, h * ss
        u = ((np.arange(W) + 0.5) / ss - ox) / ppu
        v = (oy - (np.arange(H) + 0.5) / ss) / ppu
        zbuf = np.full((H, W), 1e9)
        key = np.full((H, W), -1, np.int32)
        lam = np.zeros((H, W))
        grp = np.full((H, W), -1, np.int32)
        light = self.LIGHT / np.linalg.norm(self.LIGHT)
        for n, (sdf, ext, xf, ramp, group, paint, bias, gain) in enumerate(self.prims):
            cu, cv, cd = xf.t @ right, xf.t @ up, xf.t @ view
            bu, bv, bound = (float(np.abs(a @ xf.r) @ ext) for a in (right, up, view))
            x0, x1 = np.searchsorted(u, [cu - bu, cu + bu])
            y0, y1 = np.searchsorted(-v, [-cv - bv, -cv + bv])
            if x0 >= x1 or y0 >= y1:
                continue
            # ray origins straight in local space; everything is affine in (u, v)
            o = u[None, x0:x1, None] * (right @ xf.r) + (v[y0:y1, None, None] * (up @ xf.r)
                                                         + ((cd - bound) * view - xf.t) @ xf.r)
            d = view @ xf.r
            slab = isinstance(sdf, np.ndarray)
            if slab:
                dd = np.where(np.abs(d) < 1e-9, 1e-9, d)
                near = o * (-1 / dd) - np.abs(sdf / dd)
                t = np.maximum(np.maximum(near[..., 0], near[..., 1]), near[..., 2])
                fars = near + 2 * np.abs(sdf / dd)
                hit = t < np.minimum(np.minimum(fars[..., 0], fars[..., 1]), fars[..., 2])
            elif isinstance(sdf, tuple):           # ellipsoid: solve in the unit-sphere space
                oo, dd = o / ext, d / ext
                qa, qb = dd @ dd, oo @ dd
                disc = qb * qb - qa * ((oo * oo).sum(-1) - 1)
                hit = disc > 0
                t = (-qb - np.sqrt(np.maximum(disc, 0))) / qa
            else:
                t = np.zeros(o.shape[:2])
                for _ in range(steps):
                    t += sdf(o + t[..., None] * d)
                hit = (t < 2 * bound) & (np.abs(sdf(o + t[..., None] * d)) < 0.06 / ppu)
            depth = cd - bound + t
            hit &= depth < zbuf[y0:y1, x0:x1]
            if floor > -1e8:                       # nothing is drawn below ground level
                hit &= (o + t[..., None] * d) @ xf.r[2] + xf.t[2] >= floor
            if not hit.any():
                continue
            p = o[hit] + t[hit][:, None] * d
            g = np.zeros_like(p)
            if slab:
                g[np.arange(len(p)), near[hit].argmax(-1)] = -np.sign(d)[near[hit].argmax(-1)]
            elif isinstance(sdf, tuple):
                g = p / (ext * ext)
            else:
                q = 0.05 / ppu
                for k in range(3):
                    dp = np.zeros(3)
                    dp[k] = q
                    g[:, k] = sdf(p + dp) - sdf(p - dp)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            nw = g @ xf.r.T
            lm = (nw @ light) * 0.62 * gain + 0.40 + 0.10 * nw[:, 2] + bias
            rr = np.full(len(p), ramp)
            if paint is not None:
                pr, pb = paint(p, g)
                rr = np.where(pr >= 0, pr, rr)
                lm = lm + pb
            zbuf[y0:y1, x0:x1][hit] = depth[hit]
            key[y0:y1, x0:x1][hit] = n * 64 + rr
            lam[y0:y1, x0:x1][hit] = lm
            grp[y0:y1, x0:x1][hit] = group

        def cells(a):
            return a.reshape(h, ss, w, ss).transpose(0, 2, 1, 3).reshape(h, w, ss * ss)
        K, L, Z, G = cells(key), cells(lam), cells(zbuf), cells(grp)
        solid = (K >= 0).sum(-1) * 2 >= ss * ss
        mixed = (K != K[..., :1]).any(-1)                # only contested pixels need a vote
        Km = K[mixed]
        pick = np.zeros(K.shape[:2] + (1,), np.intp)
        pick[mixed, 0] = ((Km[..., None] == Km[..., None, :]).sum(-1) * (Km >= 0) - Z[mixed] * 1e-7).argmax(-1)
        k = np.take_along_axis(K, pick, -1)
        same = K == k
        L = (L * same).sum(-1) / same.sum(-1)
        z = np.take_along_axis(Z, pick, -1)[..., 0]
        g = np.take_along_axis(G, pick, -1)[..., 0]
        k = k[..., 0]
        solid &= k >= 0
        tone = np.clip(np.floor(L * 5 + (bayer(h, w) - 0.5) * dither), 0, 4).astype(int)
        # interior contour: the farther of two overlapping forms gives way
        z = np.where(solid, z, 1e9)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            zn, gn, sn = (np.roll(a, (dy, dx), (0, 1)) for a in (z, g, solid))
            line = solid & sn & (gn != g) & (z - zn > crease / ppu)
            tone[line] = 0
        out = np.zeros((h, w, 4), np.uint8)
        out[solid, :3] = RAMPS[(k % 64)[solid], tone[solid]]
        out[solid, 3] = 255
        return contour(out, ink) if outline else out


# -- 2D helpers ------------------------------------------------------------

def contour(a: np.ndarray, color=INK, diagonal: bool = False) -> np.ndarray:
    """Add a one pixel contour outside the silhouette."""
    s = a[..., 3] > 0
    p = np.pad(s, 1)
    n = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    if diagonal:
        n |= p[:-2, :-2] | p[2:, 2:] | p[:-2, 2:] | p[2:, :-2]
    out = a.copy()
    out[n & ~s] = (*color, 255)
    return out


def from_grid(text: str, key: dict[str, tuple[int, int, int]]) -> np.ndarray:
    """Hand-drawn pixels: one character per pixel, '.' is transparent."""
    rows = [r for r in text.strip("\n").split("\n")]
    w = max(map(len, rows))
    out = np.zeros((len(rows), w, 4), np.uint8)
    for y, r in enumerate(rows):
        for x, c in enumerate(r):
            if c in key:
                out[y, x] = (*key[c], 255)
    return out


def paste(dst: np.ndarray, src: np.ndarray, x: int, y: int) -> None:
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    m = s[..., 3] > 0
    dst[y0:y1, x0:x1][m] = s[m]


def to_surface(a: np.ndarray) -> pygame.Surface:
    """RGBA with hard alpha -> colour-keyed surface (fast, display independent)."""
    key = (255, 0, 255)
    rgb = np.where(a[..., 3:] > 0, a[..., :3], np.array(key, np.uint8)).astype(np.uint8)
    s = pygame.Surface((a.shape[1], a.shape[0]), 0, 32)
    pygame.surfarray.blit_array(s, rgb.transpose(1, 0, 2))
    s.set_colorkey(key, pygame.RLEACCEL)
    return s


def to_array(s: pygame.Surface) -> np.ndarray:
    return pygame.surfarray.array3d(s).transpose(1, 0, 2)


def trim(a: np.ndarray, ax: float, ay: float) -> tuple[np.ndarray, float, float]:
    ys, xs = np.nonzero(a[..., 3])
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return a[y0:y1, x0:x1], ax - x0, ay - y0


def _pool(v: np.ndarray, m: int) -> np.ndarray:
    """Area sums of axis 0 into m bins."""
    n = v.shape[0]
    c = np.zeros((n + 1,) + v.shape[1:], np.float32)
    np.cumsum(v, 0, out=c[1:])
    e = np.linspace(0, n, m + 1)
    i = np.minimum(e.astype(int), n - 1)
    ce = c[i] + (e - i).astype(np.float32).reshape(-1, *([1] * (v.ndim - 1))) * v[i]
    return ce[1:] - ce[:-1]


class Sprite:
    """World-scaled art. ``anchor`` (pixels) sits on the world point.

    Pixels are palette indices (0 = clear). Reduced sizes are area-voted, get
    hard alpha and are snapped to the sprite's own palette; haze is applied to
    the palette, since drawn size and distance determine each other. Enlarged
    sizes are plain nearest-neighbour.
    """

    COVER = 0.42

    def __init__(self, art: np.ndarray, px_per_m: float, anchor: tuple[float, float] | None = None,
                 haze=HAZE_FAR, far: float = 110.0, haze_max: float = 0.72, ghost=None):
        ax, ay = anchor if anchor else (art.shape[1] / 2, art.shape[0])
        art, self.ax, self.ay = trim(art, ax, ay)
        self.ppm = px_per_m
        self.ghost = ghost                    # recolouring applied at the final size
        self.h, self.w = art.shape[:2]
        solid = art[..., 3] > 0
        c = art[solid].astype(np.uint32)
        packed, own = np.unique((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2], return_inverse=True)
        self.pal = np.stack([packed >> 16, packed >> 8 & 255, packed & 255], 1).astype(np.uint8)
        # 4-bit colour cube -> nearest own colour
        g = np.stack(np.meshgrid(*[np.arange(16) * 17.0] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
        self.cube = np.empty(4096, np.uint8)
        pal = self.pal.astype(float)
        d = (g[:, 0] ** 2).sum(1)[:, None] - 2 * g[:, 0] @ pal.T + (pal ** 2).sum(1)
        self.cube[:] = d.argmin(1) + 1
        self.index = np.zeros((self.h, self.w), np.uint8)
        self.index[solid] = own + 1
        v = np.concatenate([art[..., :3] * solid[..., None], solid[..., None] * 1.0], -1).astype(np.float32)
        self.mips = [v]                       # premultiplied colour + coverage
        while min(v.shape[:2]) >= 8:
            v = v[:v.shape[0] // 2 * 2, :v.shape[1] // 2 * 2]
            v = (v[::2, ::2] + v[1::2, ::2] + v[::2, 1::2] + v[1::2, 1::2]) / 4
            self.mips.append(v)
        self.haze, self.far, self.haze_max = np.array(haze, float), far, haze_max
        self.cache: dict = {}

    @classmethod
    def restore(cls, index: np.ndarray, pal: np.ndarray, meta: np.ndarray) -> "Sprite":
        art = np.zeros((*index.shape, 4), np.uint8)
        m = index > 0
        art[m, :3], art[m, 3] = pal[index[m].astype(int) - 1], 255
        ppm, ax, ay, haze_max = map(float, meta)
        return cls(art, ppm, (ax, ay), haze_max=haze_max)

    @staticmethod
    def quantise(h: float) -> int:
        step = 1 if h < 40 else 2 if h < 80 else 4 if h < 160 else 8 if h < 320 else 16
        return int(h / step + 0.5) * step

    def at_scale(self, scale: float, stipple: bool = False):
        """``scale`` is screen px per metre. Returns (surface, dx, dy) or None."""
        h = scale * self.h / self.ppm
        if h < 1.5:
            return None
        q = self.quantise(h)
        if q > self.h * 1.02 and not stipple and self.ghost is None:       # near: enlarge on the fly
            src = self.cache.get(0)
            if src is None:
                src = self.cache[0] = self._surface(self.index, 0.0)
            k = q / self.h
            return (pygame.transform.scale(src, (max(1, int(self.w * k + 0.5)), q)),
                    int(self.ax * k + 0.5), int(self.ay * k + 0.5))
        hit = self.cache.get((q, stipple))
        if hit is None:
            hit = self.cache[(q, stipple)] = self._bake(q, stipple)
        return hit

    def reduced(self, w: int, h: int) -> np.ndarray:
        v = self.mips[0]
        for m in self.mips[1:]:
            if m.shape[0] < h * 1.5 or m.shape[1] < w * 1.5:
                break
            v = m
        H, W = v.shape[:2]
        v = _pool(_pool(v, h).transpose(1, 0, 2), w).transpose(1, 0, 2)
        cover = v[..., 3]
        c = (v[..., :3] / np.maximum(cover[..., None], 1e-6) / 17.0 + 0.5).astype(np.int32).clip(0, 15)
        idx = self.cube[c[..., 0] * 256 + c[..., 1] * 16 + c[..., 2]]
        return np.where(cover >= self.COVER * (H / h) * (W / w), idx, 0).astype(np.uint8)

    def _surface(self, idx: np.ndarray, haze: float) -> pygame.Surface:
        pal = snap15(self.pal * (1 - haze) + self.haze * haze)
        s = pygame.Surface((idx.shape[1], idx.shape[0]), 0, 8)
        s.set_palette([(255, 0, 255)] + pal.tolist())
        pygame.surfarray.blit_array(s, idx.T)
        s.set_colorkey(0)
        return s

    def _bake(self, h: int, stipple: bool):
        k = h / self.h
        w = max(1, int(round(self.w * k)))
        if k < 0.98:
            idx = self.reduced(w, h)
        else:
            yi = ((np.arange(h) + 0.5) / k).astype(int).clip(0, self.h - 1)
            xi = ((np.arange(w) + 0.5) * self.w / w).astype(int).clip(0, self.w - 1)
            idx = self.index[yi][:, xi]
        z = 160.0 / (k * self.ppm)
        t = np.clip((z - 14) / (self.far - 14), 0, 1) ** 0.8 * self.haze_max
        at = int(round(self.ax * k)), int(round(self.ay * k))
        if self.ghost:
            a = np.zeros((h, w, 4), np.uint8)
            a[idx > 0, :3] = self.pal[idx[idx > 0].astype(int) - 1]
            a[idx > 0, 3] = 255
            return to_surface(self.ghost(a)), *at
        if stipple:
            idx = idx * (np.indices(idx.shape).sum(0) % 2).astype(np.uint8)
        return self._surface(idx, round(float(t) * 12) / 12), *at


__all__ = ["Scene", "Sprite", "Xf", "contour", "from_grid", "paste", "to_array", "to_surface", "trim"]
