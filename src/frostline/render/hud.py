"""Timing HUD, countdown, banners, results card and the spectator overlay."""
from __future__ import annotations

import math

import numpy as np
import pygame

from . import font
from .palette import CORAL, GLACIER, GOLD, INK, WHITE, rgb, tone
from .pixelart import contour, from_grid, to_surface

M = 7                                       # safe margin
MAP_W, MAP_H = 52, 40
OLD_ICE = tone("blue", 4)


def clock(ticks: int | None) -> str:
    """Ticks at 60 Hz -> MM:SS.cc, truncated like a real timer."""
    if ticks is None:
        return "--:--.--"
    cs = ticks * 100 // 60
    return f"{cs // 6000:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def split_text(ticks: int) -> str:
    cs = abs(ticks) * 100 // 60
    body = f"{cs // 100:02d}.{cs % 100:02d}" if cs < 6000 else clock(abs(ticks))
    return ("-" if ticks < 0 else "+") + body


class Type:
    """Cached glyph surfaces. Digits occupy a fixed cell, so timers never jitter."""

    def __init__(self):
        self.glyphs: dict = {}
        self.lines: dict = {}

    def glyph(self, ch, face, fnt):
        k = (ch, face, id(fnt))
        if k not in self.glyphs:
            self.glyphs[k] = (to_surface(font.text_art(ch, face, fnt)), fnt[ch].shape[1] + 1)
        return self.glyphs[k]

    def width(self, text, fnt=font.BIG):
        return sum(fnt[c].shape[1] + 1 for c in text.upper()) - 1

    def draw(self, surf, text, x, y, face="gold", fnt=font.BIG, align="l"):
        """(x, y) is the top-left (or top-right/centre) of the cap height."""
        text = text.upper()
        if align != "l":
            w = self.width(text, fnt)
            x = x - w if align == "r" else x - w // 2
        for ch in text:
            g, adv = self.glyph(ch, face, fnt)
            if ch != " ":
                surf.blit(g, (x - 1, y - 1))
            x += adv

    def headline(self, text, scale=4, depth=3):
        k = (text, scale, depth)
        if k not in self.lines:
            m = font.mask(text, font.BIG, 1).repeat(scale, 0).repeat(scale, 1)
            n = scale // 2
            p = np.pad(m, 1)                       # chamfer the stair corners
            for _ in range(n):
                q = p.copy()
                for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    a, b = np.roll(p, dy, 0), np.roll(p, dx, 1)
                    q |= a & b & ~p & np.roll(p, (dy, dx), (0, 1))
                c = p.copy()
                for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    a, b = np.roll(p, dy, 0), np.roll(p, dx, 1)
                    c &= a | b
                p = q & (c | ~p)
            self.lines[k] = to_surface(font.bevel(p, depth))
        return self.lines[k]


_ARROWS = {
    0: "w....|www..|wwwww|www..|w....", 1: "..www|wwwww|.wwww|..www|...ww",
}


def _arrow_art(i: int) -> np.ndarray:
    """Eight headings, hand-set: 0 = east, counter-clockwise."""
    g = _ARROWS[i % 2].split("|")
    a = from_grid("\n".join(g), {"w": WHITE})
    a = np.rot90(a, i // 2)
    return contour(np.pad(a, ((1, 1), (1, 1), (0, 0))), INK, diagonal=True)


class MiniMap:
    def __init__(self, track):
        p = np.asarray(track.points)
        lo, hi = p.min(0), p.max(0)
        self.k = min((MAP_W - 5) / (hi[0] - lo[0]), (MAP_H - 5) / (hi[1] - lo[1]))
        self.lo, self.hi = lo, hi
        self.oy = (MAP_H - (hi[1] - lo[1]) * self.k) / 2
        self.track = track
        a = np.zeros((MAP_H, MAP_W, 4), np.uint8)
        xy = np.array([self.at(x, y) for x, y in p])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                a[xy[:, 1] + dy, xy[:, 0] + dx] = (*INK, 255)
        a[xy[:, 1], xy[:, 0]] = (*tone("violet", 4), 255)
        sx, sy = self.at(*track.position_at(0.0))
        a[sy - 3:sy + 4, sx] = (*CORAL, 255)
        a[sy - 3:sy + 4, sx + 1] = (*INK, 255)
        self.base = to_surface(a)
        self.arrows = [to_surface(_arrow_art(i)) for i in range(8)]
        self.diamond = to_surface(from_grid("..k..\n.kwk.\nkwttk\n.ktk.\n..k..",
                                            {"k": INK, "w": tone("teal", 4), "t": GLACIER}))

    def at(self, x, y):
        return (int(2 + (x - self.lo[0]) * self.k), int(MAP_H - 1 - self.oy - (y - self.lo[1]) * self.k))

    def draw(self, surf, snap, ghost, patches=(), old=()):
        """``patches`` are painted coral; ``old`` (the spectator replay's ice of
        the previous lap) in pale blue underneath."""
        ox, oy = M, 180 - M - MAP_H
        surf.blit(self.base, (ox, oy))
        for group, colour in ((old, OLD_ICE), (patches, CORAL)):
            for p in group:
                n = int(((p.s_end - p.s_start) % self.track.length) / 2) + 1
                for i in range(n):
                    x, y = self.at(*self.track.position_at(p.s_start + i * 2))
                    surf.fill(colour, (ox + x, oy + y, 2, 2))
        if ghost is not None:
            x, y = self.at(ghost.x, ghost.y)
            surf.blit(self.diamond, (ox + x - 2, oy + y - 2))
        x, y = self.at(snap.x, snap.y)
        i = int(round(snap.heading / (math.pi / 4))) % 8
        surf.blit(self.arrows[i], (ox + x - 3, oy + y - 3))


def plaque(w: int, h: int) -> pygame.Surface:
    """Riveted harbour sign: chamfered ink plate, amber rim, stippled violet field."""
    a = np.zeros((h, w, 4), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    cut = np.minimum(np.minimum(xx + yy, (w - 1 - xx) + yy), np.minimum(xx + h - 1 - yy, w - 1 - xx + h - 1 - yy))
    d = np.minimum(np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)), (cut - 5) * 0.75)
    a[d >= 0] = (*INK, 255)
    a[d >= 1] = (*tone("amber", 3), 255)
    a[(d >= 1) & (yy > h * 0.5)] = (*tone("amber", 2), 255)
    a[(d >= 1) & (yy < 4)] = (*tone("amber", 4), 255)
    a[d >= 3] = (*INK, 255)
    f = d >= 4
    a[f] = (*rgb("2C2A54"), 255)
    a[f & (yy > h * 0.55) & ((xx + yy) % 2 == 0)] = (*rgb("383660"), 255)
    a[f & (yy > h * 0.78)] = (*rgb("383660"), 255)
    for cx in (9, w - 10):
        for cy in (9, h - 10):
            a[cy - 1:cy + 1, cx - 1:cx + 1] = (*tone("gold", 4), 255)
            a[cy, cx] = (*tone("gold", 1), 255)
    return to_surface(a)


class Hud:
    def __init__(self, track):
        self.t = Type()
        self.map = MiniMap(track)
        self.track = track
        self.card = None
        self.tag_bg: dict = {}

    def tag(self, surf, text, cx, y, face="cream", fill=None):
        """Small stencilled plate for state labels."""
        w = self.t.width(text, font.SMALL) + 9
        k = (w, fill)
        if k not in self.tag_bg:
            a = np.zeros((13, w, 4), np.uint8)
            a[:] = (*INK, 255)
            a[1:-1, 1:-1] = (*(fill or rgb("383660")), 255)
            for yy in (0, -1):
                for xx in (0, -1):
                    a[yy, xx, 3] = 0
            self.tag_bg[k] = to_surface(a)
        x = cx - w // 2
        surf.blit(self.tag_bg[k], (x, y))
        self.t.draw(surf, text, x + 5, y + 3, face, font.SMALL)

    def draw(self, surf, snap, ctx, lap_times=(), card_rise: float = 0.0) -> None:
        t = self.t
        done = card_rise > 0.0
        t.draw(surf, "LAP", M, M, "cream")
        t.draw(surf, f"{snap.lap}/{snap.total_laps}", M + 31, M)
        t.draw(surf, "BEST", M, M + 14, "cream", font.SMALL)
        t.draw(surf, clock(snap.best_lap_ticks), M + 30, M + 14, "gold", font.SMALL)
        right = 320 - M - 1
        t.draw(surf, clock(snap.elapsed_ticks), right, M, align="r")
        t.draw(surf, "TIME", right - t.width("00:00.00") - 8, M, "cream", align="r")
        if ctx.split_ticks is not None:
            t.draw(surf, split_text(ctx.split_ticks), right, M + 14,
                   "teal" if ctx.split_ticks < 0 else "coral", align="r")
        self.map.draw(surf, snap, ctx.ghost, ctx.patches if ctx.diagnostics else ())
        kmh = int(snap.speed * 3.6 + 0.5)
        t.draw(surf, "KM/H", right, 180 - M - 7, "cream", font.SMALL, "r")
        t.draw(surf, f"{kmh:03d}", right - 28, 180 - M - 9, align="r")

        self._moments(surf, snap, ctx, done)
        if done:
            self._results(surf, snap, ctx, lap_times, card_rise)
        y = 28
        if ctx.paused:
            h = t.headline("PAUSED", 3, 2)
            surf.blit(h, (160 - h.get_width() // 2, 56))
        for on, text, face, fill in ((ctx.replay, "REPLAY", "cream", None),
                                     (ctx.assisted, "AUTOPILOT", "gold", None),
                                     (snap.recovering, "RECOVERY", "cream", tone("coral", 1))):
            if on and not done:
                self.tag(surf, text, 160, y if not ctx.diagnostics else y + 18, face, fill)
                y += 14
        if ctx.diagnostics is not None and not done:
            self._spectator(surf, ctx.diagnostics)

    def _moments(self, surf, snap, ctx, done) -> None:
        t = self.t
        if ctx.countdown:
            h = t.headline(ctx.countdown, 5)
            surf.blit(h, (160 - h.get_width() // 2, 62 - h.get_height() // 2))
            return
        if done or ctx.paused:
            return
        since = snap.elapsed_ticks - snap.lap_start_tick
        if snap.lap > 1 and snap.last_lap_ticks is not None and not snap.finished:
            if since < 42:
                text = "FINAL LAP" if snap.lap == snap.total_laps else f"LAP {snap.lap}"
                h = t.headline(text, 3, 2)
                rise = (6, 3, 1)[since // 3] if since < 9 else 0
                surf.blit(h, (160 - h.get_width() // 2, 40 + rise))
            elif since < 42 + 72:
                new = snap.last_lap_ticks == snap.best_lap_ticks
                t.draw(surf, clock(snap.last_lap_ticks), 160, 42, "teal" if new else "gold", align="c")
                t.draw(surf, "BEST LAP" if new else "LAP TIME", 160, 55, "cream", font.SMALL, "c")
        if snap.finished:
            h = t.headline("FINISH", 3, 2)
            surf.blit(h, (160 - h.get_width() // 2, 40))
        elif snap.timed_out:
            h = t.headline("TIME UP", 3, 2)
            surf.blit(h, (160 - h.get_width() // 2, 40))

    def _results(self, surf, snap, ctx, laps, rise) -> None:
        t = self.t
        w, h = 168, 112
        if self.card is None:
            self.card = plaque(w, h)
        x, y = 160 - w // 2, int(30 + (1 - rise) * 150)
        surf.blit(self.card, (x, y))
        head = t.headline("FINISH" if snap.finished else "TIME UP", 2, 1)
        surf.blit(head, (160 - head.get_width() // 2, y + 3))
        ly = y + 34
        t.draw(surf, "TIME", x + 17, ly, "cream")
        t.draw(surf, clock(snap.elapsed_ticks), x + w - 18, ly, "gold", align="r")
        ly += 16
        first_best = next((n for n, v in laps if v == snap.best_lap_ticks), None)
        for n, v in list(laps)[-3:]:
            best = n == first_best
            t.draw(surf, f"LAP {n}", x + 17, ly, "cream" if best else "dim", font.SMALL)
            if best:
                t.draw(surf, "BEST", x + 62, ly, "teal", font.SMALL)
            t.draw(surf, clock(v), x + w - 18, ly, "teal" if best else "cream", font.SMALL, "r")
            ly += 11
        if ctx.split_ticks is not None:
            t.draw(surf, "GHOST", x + 17, ly + 1, "cream", font.SMALL)
            t.draw(surf, split_text(ctx.split_ticks), x + w - 18, ly,
                   "teal" if ctx.split_ticks < 0 else "coral", align="r")
        note = "ASSISTED RUN" if ctx.assisted else "ICE SHOWN" if ctx.ice is not None else "R  RACE AGAIN" if not ctx.replay else "REPLAY"
        t.draw(surf, note, 160, y + h + 5, "cream", font.SMALL, "c")

    def _spectator(self, surf, d) -> None:
        t = self.t
        self.tag(surf, "SPECTATOR", 160, 7, "cream", tone("coral", 1))
        x, y = 119, 21
        pygame.draw.rect(surf, INK, (x, y, 82, 22))
        pygame.draw.rect(surf, rgb("2C2A54"), (x + 1, y + 1, 80, 20))
        t.draw(surf, f"GRIP {d.mu:.2f}", x + 5, y + 3, "teal" if d.mu > 0.8 else "coral", font.SMALL)
        t.draw(surf, "SLIP", x + 5, y + 11, "cream", font.SMALL)
        n = 9
        lit = int(min(d.saturation / 1.4, 1.0) * n + 0.5)
        for i in range(n):
            col = GLACIER if i < n * 0.6 else GOLD if i < n * 5 / 7 else CORAL
            surf.fill(col if i < lit else rgb("4A4278"), (x + 34 + i * 5, y + 12, 4, 5))
