"""Spectator comparison replay of two runs at one bend.

Two recorded runs from the same start: the MAIN run is drawn as the kart, the
OTHER as the ghost, with gate splits. On top of the normal HUD:

  * the minimap is the overhead inset: ice of the current lap in coral, ice of
    the previous lap in pale blue, both karts;
  * a labelled memory strip shows the table the main run's policy is shown
    this lap (one cell per bend: coral = remembered slippery, teal = remembered
    grippy, dark = nothing remembered), the upcoming bend outlined;
  * frost is painted, because a spectator is allowed to see the ice;
  * the clip holds one frame at the main run's braking onset for the chosen
    bend, then plays through both exits and shows the exit delta.

Every caption says what drove each kart. A scripted driver is labelled SCRIPTED.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame

from ..contracts import PHYSICS_HZ, FrameContext
from ..recording import Recording, split_ticks
from ..rl.evaluate import BRAKE_DEMAND
from . import font
from .hud import MAP_H, M, split_text
from .palette import CORAL, GOLD, INK, rgb, tone
from .renderer import Renderer

SHORT = {"crane": "CR", "container": "CO", "dock": "DK", "lighthouse": "LH",
         "slipway": "SL", "net_loft": "NL", "harbour": "HB"}
SLIPPERY = 0.1          # evidence above this is drawn as "remembered slippery"
APPROACH_M = 60.0       # braking onset is searched from this far before the ice zone
SECTOR_LEAD_M = 30.0    # a bend's sector starts this far before its zone (as in rl.evaluate)


@dataclass
class Memory:
    """The per-lap tables a run's policy was shown (``ThrottleEnv.memory_tables``)."""
    names: tuple[str, ...]
    bounds: tuple[tuple[float, float], ...]
    tables: list            # tables[lap - 1] = (values, valid bits)
    mode: str = "on"

    def save(self, directory: str | Path) -> Path:
        path = Path(directory) / "memory.json"
        path.write_text(json.dumps({"names": self.names, "bounds": self.bounds, "mode": self.mode,
                                    "tables": [[list(v), list(ok)] for v, ok in self.tables]}) + "\n")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> "Memory | None":
        path = Path(directory) / "memory.json"
        if not path.is_file():
            return None
        d = json.loads(path.read_text())
        return cls(tuple(d["names"]), tuple(tuple(b) for b in d["bounds"]),
                   [(tuple(v), tuple(ok)) for v, ok in d["tables"]], d.get("mode", "on"))


def crossing(rec: Recording, progress: float) -> int | None:
    """First tick at which a run's progress reaches ``progress``."""
    reached = np.maximum.accumulate([s.progress for s in rec.snapshots])
    k = int(np.searchsorted(reached, progress))
    return k if k < len(rec.snapshots) else None


def braking_onset(rec: Recording, lap: int, zone: tuple[float, float], length: float,
                  after: float | None = None) -> int | None:
    """First braking tick for ``zone``: searched from APPROACH_M before it, but
    not before ``after`` (the end of the previous bend, whose braking is not this one's)."""
    base = (lap - 1) * length
    start = zone[0] - APPROACH_M if after is None else max(zone[0] - APPROACH_M, after)
    k0, k1 = crossing(rec, base + start), crossing(rec, base + zone[1])
    if k0 is None:
        return None
    for k in range(k0 + 1, k1 if k1 is not None else len(rec.snapshots)):
        s = rec.snapshots[k]
        if rec.actions[k - 1, 1] <= BRAKE_DEMAND and not s.recovering:
            return k
    return None


class Comparison:
    def __init__(self, track, main: Recording, other: Recording, memory: Memory | None,
                 main_label: str, other_label: str):
        self.track, self.main, self.other, self.memory = track, main, other, memory
        self.main_label, self.other_label = _printable(main_label), _printable(other_label)
        self.renderer = Renderer(track)
        self.renderer.prewarm(main.snapshots[::3])
        self.hud = self.renderer.hud
        self.caption: tuple[str, ...] | None = None

    # -- one frame ----------------------------------------------------------------
    def frame(self, tick: int) -> pygame.Surface:
        snap = self.main.snapshot_at(tick)
        ghost = self.other.snapshot_at(tick)
        sc = self.main.scenario
        now = sc.active(snap.lap)
        old = sc.active(snap.lap - 1) if snap.lap > 1 else ()
        ctx = FrameContext(ghost=ghost, split_ticks=split_ticks(snap, self.other), ice=now)
        f = self.renderer.render(snap, ctx)
        if snap.finished or snap.timed_out:
            return f
        self.hud.map.draw(f, snap, ghost, now, old)
        self._legend(f)
        self._strip(f, snap)
        if self.caption:
            self._caption(f, *self.caption)
        return f

    def _legend(self, f) -> None:
        t = self.hud.t
        x, y = M, 180 - M - MAP_H - 18
        for row, (colour, text) in enumerate(((CORAL, "ICE NOW"), (tone("blue", 4), "ICE LAST LAP"))):
            yy = y + row * 9
            pygame.draw.rect(f, INK, (x, yy + 1, 6, 6))
            f.fill(colour, (x + 1, yy + 2, 4, 4))
            t.draw(f, text, x + 9, yy, "cream", font.SMALL)
        self.hud.tag(f, "SPECTATOR REPLAY", 160, 7, "cream", tone("coral", 1))

    def _strip(self, f, snap) -> None:
        t, mem = self.hud.t, self.memory
        x0, y0, cw, gap = 104, 146, 15, 1
        width = 7 * (cw + gap) - gap
        t.draw(f, f"KART  {self.main_label}", 160, 180 - M - 15, "gold", font.SMALL, "c")
        t.draw(f, f"GHOST  {self.other_label}", 160, 180 - M - 6, "teal", font.SMALL, "c")
        if mem is None:
            t.draw(f, "NO MEMORY INPUT", 160, y0 + 2, "dim", font.SMALL, "c")
            return
        lap = snap.lap
        values, valid = mem.tables[min(lap - 1, len(mem.tables) - 1)]
        label = "MEMORY MASKED" if mem.mode == "masked" else "MEMORY SHUFFLED" if mem.mode == "shuffled" \
            else f"MEMORY FROM LAP {lap - 1}" if lap > 1 else "MEMORY  EMPTY ON LAP 1"
        t.draw(f, label, 160, y0 - 9, "cream", font.SMALL, "c")
        upcoming = next((i for i, (a, b) in enumerate(mem.bounds) if snap.s < b), 0)
        x0 = 160 - width // 2
        for i, name in enumerate(mem.names):
            x = x0 + i * (cw + gap)
            fill = (tone("coral", 2) if values[i] > SLIPPERY else tone("teal", 2)) if valid[i] else rgb("2C2A54")
            pygame.draw.rect(f, GOLD if i == upcoming else INK, (x - 1, y0 - 1, cw + 2, 11))
            pygame.draw.rect(f, fill, (x, y0, cw, 9))
            t.draw(f, SHORT.get(name, name[:2].upper()), x + cw // 2 + 1, y0 + 2,
                   "cream" if valid[i] else "dim", font.SMALL, "c")

    def _caption(self, f, head: str, *lines: str) -> None:
        h = self.hud.t.headline(head, 2, 1)
        f.blit(h, (160 - h.get_width() // 2, 26))
        y = 26 + h.get_height() + 3
        for line in lines:
            self.hud.tag(f, line, 160, y, "gold")
            y += 14

    # -- the clip -------------------------------------------------------------------
    def clip(self, lap: int, bend: str, every: int = 4, before_s: float = 3.0, after_s: float = 2.0,
             hold_s: float = 2.0):
        """Yields (frame copy, delay in hundredths): from ``before_s`` ahead of the
        main run's braking onset for ``bend`` on ``lap`` until ``after_s`` past the
        later of the two exits, holding ``hold_s`` at the onset."""
        mem, L = self.memory, self.track.length
        names = mem.names if mem else tuple(SHORT)
        from ..track import ICE_ZONES
        zone = ICE_ZONES[bend]
        ends = sorted(b for a, b in ICE_ZONES.values() if b <= zone[0])
        previous = ends[-1] if ends else max(b for _, b in ICE_ZONES.values()) - L
        onset = braking_onset(self.main, lap, zone, L, previous)
        start_at = crossing(self.main, (lap - 1) * L + zone[0])
        hold = onset if onset is not None else start_at
        exit_main = crossing(self.main, (lap - 1) * L + zone[1])
        exit_other = crossing(self.other, (lap - 1) * L + zone[1])
        in_main = crossing(self.main, (lap - 1) * L + zone[0] - SECTOR_LEAD_M)
        in_other = crossing(self.other, (lap - 1) * L + zone[0] - SECTOR_LEAD_M)
        if hold is None or None in (exit_main, exit_other, in_main, in_other):
            raise ValueError(f"the runs do not both get through {bend} on lap {lap}")
        first = max(0, hold - int(before_s * PHYSICS_HZ))
        last = min(len(self.main.snapshots) - 1, max(exit_main, exit_other) + int(after_s * PHYSICS_HZ))
        self.renderer.reset()
        for tick in range(max(0, first - 30), first):           # settle the camera smoothing
            self.renderer.render(self.main.snapshot_at(tick),
                                 FrameContext(ghost=self.other.snapshot_at(tick)))
        delay = round(100 * every / PHYSICS_HZ)
        i = names.index(bend) if bend in names else None
        remembered = "NOTHING REMEMBERED"
        if mem and i is not None:
            values, valid = mem.tables[min(lap - 1, len(mem.tables) - 1)]
            if valid[i]:
                remembered = "MEMORY SAYS " + ("SLIPPERY" if values[i] > SLIPPERY else "GRIPPY")
        icy = self.main.scenario.mu_at(sum(zone) / 2, lap) < 1.0
        for tick in range(first, last + 1, every):
            self.caption = None
            if tick >= exit_main and tick < exit_main + int(2.5 * PHYSICS_HZ):
                sector = (exit_main - in_main) - (exit_other - in_other)
                self.caption = ("BEND EXIT", f"{'LOST' if sector > 0 else 'GAINED'} "
                                f"{abs(sector) / PHYSICS_HZ:.2f} S IN THIS BEND",
                                f"GAP TO GHOST NOW {split_text(exit_main - exit_other)}")
            elif self.main.snapshot_at(tick).recovering:
                self.caption = ("OFF THE ROAD", "3 S RECOVERY")
            yield pygame.Surface.copy(self.frame(tick)), delay
            if hold <= tick < hold + every:
                metres = zone[0] - self.main.snapshots[hold].s
                where = f"{abs(metres):.0f} M {'BEFORE' if metres >= 0 else 'INTO'} THE BEND"
                self.caption = ("BRAKES" if onset is not None else "NO BRAKING", where, remembered,
                                "ICE HERE NOW" if icy else "NO ICE HERE NOW")
                held = pygame.Surface.copy(self.frame(tick))
                yield held, round(hold_s * 100)


def _printable(text: str) -> str:
    """Upper case, and only glyphs the small pixel font has."""
    out = "".join(c if c in font.SMALL else " " if c in "_,;" else "" for c in text.upper())
    return " ".join(out.split())


def to_array(surface: pygame.Surface, scale: int = 1) -> np.ndarray:
    a = pygame.surfarray.array3d(surface).transpose(1, 0, 2)
    if scale > 1:
        a = np.repeat(np.repeat(a, scale, 0), scale, 1)
    return np.ascontiguousarray(a)


__all__ = ["Comparison", "Memory", "braking_onset", "crossing", "to_array"]
