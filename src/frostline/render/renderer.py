"""Snapshot -> 320 x 180 frame. Reads the simulation, never touches it."""
from __future__ import annotations

import math

import numpy as np
import pygame

from ..contracts import EV_RECOVER, FrameContext, Snapshot
from . import ground, scenery, skyline
from .effects import Effects, requested_lateral
from .hud import Hud
from .palette import CORAL
from .pixelart import Sprite, to_surface
from .sprites import CHARACTERS, OX, OY, KartSprites, ghost_art, kart_art

SIZE = (320, 180)
CAM_BACK = 4.0
SMOOTH_S = 0.080
HORIZON, CX, FOCAL, CAM_H = ground.HORIZON, ground.CX, ground.FOCAL, ground.CAM_H
CONTACT_Y = int(HORIZON + FOCAL * CAM_H / CAM_BACK)          # 150
PLAYER_RECT = pygame.Rect(130, 104, 60, 50)
FINISH_HOLD = 70                                              # frames before the results card
# Crash animation. The simulation puts a kart that leaves the road straight back on it at a
# standstill and locks the controls; this only dresses that up: a burst of snow hides the jump,
# the kart tumbles once in a hop, then blinks until the lock ends.
SPIN_TICKS, POOF_TICKS, BLINK_TICKS = 36, 40, 5


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Renderer:
    """Same snapshot sequence in, same pixels out. The returned surface is reused."""

    def __init__(self, track, character: str = "kajo", cosmetic_seed: int = 0, shake: bool = False):
        self.track = track
        self.character, self.shake = character, shake
        scenery.load_cache()
        self.props, shadows = scenery.build(track)
        rival = CHARACTERS[1 - CHARACTERS.index(character)]
        self.ground = ground.ground_for(track, shadows)
        self.kart = KartSprites(character)
        self.ghost = [Sprite(kart_art(rival, p, 0), 40.0, (OX, OY - 1), haze_max=0.0, ghost=ghost_art) for p in range(5)]
        self.diamond = to_surface(scenery.ghost_diamond())
        self.sky, far, near = (to_surface(a if a.shape[2] == 4 else np.dstack([a, np.full(a.shape[:2], 255, np.uint8)]))
                               for a in skyline.layers())
        self.far, self.near = far, near
        self.hud = Hud(track)
        self.fx = Effects(cosmetic_seed)
        self.frame = pygame.Surface(SIZE, 0, 32)
        self._grid = np.zeros((SIZE[1], SIZE[0]), np.uint32)
        self._mirror_surf = pygame.Surface(SIZE, 0, 32)
        self._checker = (np.indices(SIZE).sum(0) % 2).astype(bool)
        self.px = np.array([p.x for p in self.props])
        self.py = np.array([p.y for p in self.props])
        self.reach = np.array([p.half_width for p in self.props])
        self.movers = [(i, p) for i, p in enumerate(self.props) if p.drift]
        self.reset()

    def reset(self) -> None:
        self.prev: Snapshot | None = None
        self.cam_heading = 0.0
        self.lap_times: list[tuple[int, int]] = []
        self.hold = 0
        self.jolt = 0
        self.crash_tick = None
        self.fx.reset()

    # -- camera --------------------------------------------------------------
    def _follow(self, s: Snapshot) -> None:
        p = self.prev
        if p is None or EV_RECOVER in s.events and s.tick != p.tick or not 0 <= s.tick - p.tick <= 30 \
                or math.hypot(s.x - p.x, s.y - p.y) > 1.0 + 0.6 * abs(s.tick - p.tick):
            if p is not None and s.tick < p.tick:
                self.reset()
            self.cam_heading = s.heading
            self.fx.reset()
            self.jolt = 12 if s.recovering else 0
        else:
            n = s.tick - p.tick
            turn = _wrap(s.heading - p.heading)
            gain = 1 - math.exp(-1 / 60 / SMOOTH_S)
            for k in range(1, n + 1):
                target = p.heading + turn * k / n
                self.cam_heading = _wrap(self.cam_heading + gain * _wrap(target - self.cam_heading))
            if n:
                self.fx.update(p, s)
                self.jolt = max(0, self.jolt - n)
                if s.offroad and not p.offroad or s.recovering and not p.recovering:
                    self.jolt = 12
        if s.last_lap_ticks is not None and (p is None or s.last_lap_ticks != p.last_lap_ticks
                                             or s.lap_start_tick != p.lap_start_tick or s.finished and not p.finished):
            n = s.total_laps if s.finished else s.lap - 1
            if all(q != n for q, _ in self.lap_times):
                self.lap_times.append((n, s.last_lap_ticks))
        self.hold = self.hold + 1 if s.finished or s.timed_out else 0
        self.prev = s

    def camera(self, s: Snapshot) -> tuple[float, float, float]:
        h = self.cam_heading
        return s.x - CAM_BACK * math.cos(h), s.y - CAM_BACK * math.sin(h), h

    @staticmethod
    def pose(s: Snapshot) -> int:
        """Pose from what the driver asks for, never from what the tyres deliver."""
        ask = requested_lateral(s) / 9.81
        v = s.steer if abs(s.steer) > abs(ask) else ask
        a = abs(v)
        return 2 + int(math.copysign(2 if a > 0.52 else 1 if a > 0.18 else 0, v))

    # -- frame ---------------------------------------------------------------
    def render(self, snapshot: Snapshot, ctx: FrameContext = FrameContext()) -> pygame.Surface:
        s = snapshot
        if not s.recovering:
            self.crash_tick = None
        elif self.crash_tick is None or EV_RECOVER in s.events and s.tick != self.crash_tick \
                or self.prev is not None and not self.prev.recovering:
            self.crash_tick = s.tick
        self._follow(s)
        cx, cy, h = self.camera(s)
        f = self.frame
        self._sky(cx, cy, h)
        self.ground.draw(self._grid, cx, cy, h)
        view = pygame.surfarray.pixels2d(f)
        view[:, HORIZON + 4:] = self._grid[HORIZON + 4:].T
        del view
        if ctx.ice:
            top, level = self.ground.frost_level(ctx.ice, cx, cy, h)
            if level.any():
                self.ground.frost(self._grid, top, level, self._mirror(s, cx, cy, h, top, level))
            view = pygame.surfarray.pixels2d(f)
            view[:, HORIZON + 4:] = self._grid[HORIZON + 4:].T
            del view
        if ctx.diagnostics is not None:
            self._patches(ctx.patches, cx, cy, h)
        near = self._billboards(s, ctx.ghost, cx, cy, h)
        self._player(s)
        self.fx.draw(f, cx, cy, h)
        for sp, x, y in near:
            f.blit(sp, (x, y))
        self.fx.draw_snow(f, s.tick, cx, cy, h, s.speed)
        if self.shake and self.jolt:
            f.scroll(0, (1, -1)[self.jolt // 2 % 2])
        rise = min(1.0, max(0, self.hold - FINISH_HOLD) / 14)
        self.hud.draw(f, s, ctx, self.lap_times, 1 - (1 - rise) ** 2)
        return f

    def _sky(self, cx, cy, h) -> None:
        f = self.frame
        x0 = skyline.column(h) - CX
        side = (cx * math.sin(h) - cy * math.cos(h)) * 0.20     # a hint of parallax for the near quay
        for lay, shift in ((self.sky, 0), (self.far, 0), (self.near, int(side))):
            x = (x0 + shift) % skyline.WIDTH
            f.blit(lay, (-x, 0))
            if x + SIZE[0] > skyline.WIDTH:
                f.blit(lay, (skyline.WIDTH - x, 0))

    def _visible(self, s, cx, cy, h):
        """Far-to-near [(depth, prop index, kind, view)] and the lateral offsets."""
        fx, fy = math.cos(h), math.sin(h)
        for i, p in self.movers:
            vx, vy, span = p.drift
            u = (s.tick / 60 * math.hypot(vx, vy)) % (2 * span)
            u = u if u < span else 2 * span - u
            self.px[i], self.py[i] = p.x + (vx and u), p.y + (vy and u)
        qx, qy = self.px - cx, self.py - cy
        z = qx * fx + qy * fy
        r = qx * fy - qy * fx
        vis = np.nonzero((z > 1.0) & (z < 150.0) & (np.abs(r) < z + self.reach * 4 + 3))[0]
        order = vis[np.argsort(-z[vis], kind="stable")]
        items = []
        for i in order.tolist():
            p = self.props[i]
            kind, view = p.kind, 0
            if kind[:4] == "tyre" and i % 2 and z[i] > 42:       # thin the far tyre wall: less confetti
                continue
            if p.yaw is not None:
                view = scenery.view_index(kind, p.yaw, math.atan2(self.py[i] - cy, self.px[i] - cx))
            elif kind[:4] in ("fans", "stan"):
                kind = f"{kind}{(s.tick // 16 + i) % 2}"
            items.append((float(z[i]), i, kind, view))
        return items, r

    def _billboards(self, s, ghost, cx, cy, h):
        fx, fy = math.cos(h), math.sin(h)
        items, r = self._visible(s, cx, cy, h)
        if ghost is not None:
            gz = (ghost.x - cx) * fx + (ghost.y - cy) * fy
            gr = (ghost.x - cx) * fy - (ghost.y - cy) * fx
            inside = abs(gz - CAM_BACK) < 1.1 and abs(gr) < 0.7        # same spot as the player: hide it
            if 2.2 < gz < 90 and not inside:
                items.append((gz, -1, "", 0))
                items.sort(key=lambda t: -t[0])
        near = []
        f = self.frame
        for zz, i, kind, view in items:
            k = FOCAL / zz
            if i < 0:
                self._ghost(ghost, zz, cx, cy, fx, fy, near)
                continue
            hit = scenery.sprite(kind, view).at_scale(k)
            if hit is None:
                continue
            surf, ax, ay = hit
            x = int(round(CX + float(r[i]) * k)) - ax
            y = int(round(HORIZON + CAM_H * k)) - ay
            if x > 320 or x + surf.get_width() < 0:
                continue
            if zz < CAM_BACK + 0.4:
                if kind != "gantry" and PLAYER_RECT.colliderect((x, y, surf.get_width(), surf.get_height())):
                    surf = scenery.sprite(kind, view).at_scale(k, stipple=True)[0]
                near.append((surf, x, y))
            else:
                f.blit(surf, (x, y))
        return near

    def _mirror(self, s, cx, cy, h, top, level) -> np.ndarray:
        """The scene as a flat mirror on the road shows it: the sky upside down
        about the horizon, every billboard upside down about its own foot."""
        m = self._mirror_surf
        f = self.frame                                       # holds sky and floor at this point
        m.fill(f.get_at((0, 0)))
        m.blit(pygame.transform.flip(f.subsurface((0, 0, 320, HORIZON)), False, True), (0, HORIZON))
        hit = np.nonzero(level.any(0))[0]
        x0, x1, y1 = int(hit[0]), int(hit[-1]), top + int(np.nonzero(level.any(1))[0][-1])
        y0 = top + int(np.nonzero(level.any(1))[0][0])
        items, r = self._visible(s, cx, cy, h)
        for zz, i, kind, view in items:
            k = FOCAL / zz
            base = int(round(HORIZON + CAM_H * k))
            if base > y1 or kind == "gantry":
                continue
            got = scenery.sprite(kind, view).at_scale(k)
            if got is None:
                continue
            surf, ax, ay = got
            x = int(round(CX + float(r[i]) * k)) - ax
            if x > x1 + 4 or x + surf.get_width() < x0 - 4 or base + ay < y0:
                continue
            m.blit(pygame.transform.flip(surf, False, True), (x, base - (surf.get_height() - 1 - ay)))
        kart = self.kart.surf[self.pose(s)][int(s.distance / 0.62) % 2]
        m.blit(pygame.transform.flip(kart, False, True), (CX - OX, CONTACT_Y - kart.get_height() + OY))
        return pygame.surfarray.array3d(m)

    def _ghost(self, g, zz, cx, cy, fx, fy, near) -> None:
        k = FOCAL / zz
        hit = self.ghost[self.pose(g)].at_scale(k)
        if hit is None:
            return
        surf, ax, ay = hit
        x = CX + ((g.x - cx) * fy - (g.y - cy) * fx) * k
        y = HORIZON + CAM_H * k
        blits = [(surf, int(round(x)) - ax, int(round(y)) - ay),
                 (self.diamond, int(round(x)) - 3, int(round(y - k * 1.28)) - 8 + (g.tick // 12 % 2))]
        if zz < CAM_BACK - 0.05:
            near.extend(blits)
        else:
            for b in blits:
                self.frame.blit(b[0], b[1:])

    def _player(self, s: Snapshot) -> None:
        f = self.frame
        pose = self.pose(s)
        x, y = CX - OX, CONTACT_Y - OY + 1
        f.blit(self.kart.shadow, (CX - 26, CONTACT_Y - 4))
        dip = 1 if s.demand < -0.15 and s.speed > 0.5 else 0
        age = None if self.crash_tick is None else s.tick - self.crash_tick
        frame = int(s.distance / 0.62) % 2
        phase = int(s.distance * 1.1 + s.tick * 0.07)
        if age is not None and age < SPIN_TICKS:
            t = age / SPIN_TICKS
            kart = self.kart.surf[2][frame]
            turned = pygame.transform.rotate(kart, -45 * round(8 * t))     # 45 degree steps keep it crisp
            hop = round(10 * math.sin(math.pi * t))
            centre = (x + kart.get_width() // 2, y + kart.get_height() // 2 - hop)
            f.blit(turned, turned.get_rect(center=centre))
        elif age is None or (age // BLINK_TICKS) % 2 == 0:
            f.blit(self.kart.surf[pose][frame], (x, y + dip))
            f.blit(self.kart.scarf(pose, s.speed, phase), (x, y + dip)) if self.character == "kip" else None
        if age is not None and age < POOF_TICKS:
            self._poof(age)

    def _poof(self, age: int) -> None:
        """Snow thrown up around the kart as it is put back on the road."""
        t = age / POOF_TICKS
        stage = 0 if t < 0.45 else 1 if t < 0.75 else 2
        for i in range(6):
            a = i * math.pi / 3 + 0.4
            r = 10 + 34 * (1 - (1 - t) ** 2)
            size = int(20 + 12 * t) - (i % 2) * 5
            sp = self.fx._sprite(size, stage, "snow", i)
            px = CX + r * 1.6 * math.cos(a) - sp.get_width() / 2
            py = CONTACT_Y - 14 + r * 0.7 * math.sin(a) - sp.get_height() / 2
            self.frame.blit(sp, (round(px), round(py)))

    def _patches(self, patches, cx, cy, h) -> None:
        """Spectator only: stippled coral over the slippery stretches."""
        if not patches:
            return
        mask = pygame.Surface(SIZE, 0, 8)
        for p in patches:
            span = (p.s_end - p.s_start) % self.track.length
            n = max(2, int(span))
            prev = None
            for i in range(n + 1):
                s = p.s_start + span * i / n
                a = ground.project(cx, cy, h, *self.track.position_at(s, 4.0))
                b = ground.project(cx, cy, h, *self.track.position_at(s, -4.0))
                ok = a and b and min(a[2], b[2]) > 1.0 and max(a[2], b[2]) < 95
                cur = (a[:2], b[:2]) if ok else None
                if cur and prev:
                    pygame.draw.polygon(mask, 1, (prev[0], prev[1], cur[1], cur[0]))
                prev = cur
        m = pygame.surfarray.array2d(mask).astype(bool) & self._checker
        m[:, :HORIZON + 3] = False
        px = pygame.surfarray.pixels2d(self.frame)
        c = CORAL
        px[m] = c[0] << 16 | c[1] << 8 | c[2]
        del px

    def prewarm(self, snapshots) -> None:
        """Bake the views and sizes a lap will need, then forget the state."""
        self.reset()
        want, path = {}, []
        for s in snapshots:
            self._follow(s)
            cam = self.camera(s)
            path.append((s, cam))
            for off in (0.0, -3.0, 3.0):                   # and what other lines through it would see
                for _, _, kind, view in self._visible(s, cam[0] + off * math.sin(cam[2]),
                                                      cam[1] - off * math.cos(cam[2]), cam[2])[0]:
                    want[kind, view] = None
        for kind, view in want:
            scenery.sprite(kind, view)
        scenery.save_cache()
        for s, cam in path:
            self._billboards(s, None, *cam)
        for pose in range(5):
            for n in range(40):
                self.kart.scarf(pose, n // 8 * 4.25, n % 8)
        laps = {s.total_laps for s in snapshots}
        for text in ["3", "2", "1", "GO"]:
            self.hud.t.headline(text, 5)
        for text in ["PAUSED", "FINISH", "FINAL LAP"] + [f"LAP {n}" for m in laps for n in range(2, m)]:
            self.hud.t.headline(text, 3, 2)
        self.reset()


__all__ = ["CONTACT_Y", "Renderer", "SIZE"]
