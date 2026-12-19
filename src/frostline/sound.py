"""Small synthesised sound set. Everything is generated here with NumPy; a
missing or broken audio device simply leaves the game silent."""
from __future__ import annotations

import numpy as np

RATE = 22050
GEARS = 22


def _square(f, n, duty=0.5):
    ph = (np.arange(n) * f / RATE) % 1.0
    return np.where(ph < duty, 1.0, -1.0)


def _env(n, attack=0.004, release=0.05):
    t = np.arange(n) / RATE
    return np.minimum(1, t / attack) * np.minimum(1, (n / RATE - t) / release)


def _note(f, dur, vol=0.3, duty=0.25):
    n = int(dur * RATE)
    tri = 2 * np.abs(2 * ((np.arange(n) * f / 2 / RATE) % 1.0) - 1) - 1
    return (_square(f, n, duty) * 0.6 + tri * 0.4) * _env(n) * vol


def engine_loop(level: int) -> np.ndarray:
    """Seamless two-stroke putter; ``level`` 0..GEARS-1 raises the pitch."""
    f = 46 * 2 ** (level / GEARS * 1.9)
    cycles = 12
    n = int(round(cycles * RATE / f))
    ph = np.arange(n) / n * cycles
    saw = 1 - 2 * (ph % 1.0)
    pop = np.exp(-(ph % 1.0) * 7) * np.sin(2 * np.pi * ph * 5)
    sub = np.sin(2 * np.pi * ph / 2)
    w = 0.45 * saw + 0.55 * pop + 0.25 * sub
    return np.round(np.tanh(w) * 24) / 24 * 0.20             # few bits, on purpose


def skid_loop() -> np.ndarray:
    n = RATE // 2
    f = np.fft.rfftfreq(n, 1 / RATE)
    rng = np.random.default_rng(3)
    spec = (np.exp(-((f - 1900) / 500) ** 2) + 0.5 * np.exp(-((f - 3300) / 700) ** 2)) \
        * np.exp(2j * np.pi * rng.random(len(f)))
    w = np.fft.irfft(spec, n)                                 # periodic, therefore seamless
    return w / np.abs(w).max() * 0.22


def jingle(kind: str) -> np.ndarray:
    notes = {"lap": ((659, .07), (988, .07), (880, .07), (1319, .20)),
             "best": ((659, .07), (784, .07), (988, .07), (1319, .07), (1175, .07), (1568, .28)),
             "finish": ((523, .12), (659, .12), (587, .12), (784, .24), (0, .04), (880, .12), (784, .12),
                        (1047, .50)),
             "beep": ((440, .18),), "go": ((880, .42),), "thud": ((82, .05), (62, .10))}[kind]
    return np.concatenate([_note(f, d) if f else np.zeros(int(d * RATE)) for f, d in notes])


class Audio:
    """Silent no-op unless the mixer really opened."""

    def __init__(self, mute: bool = False):
        self.on = False
        if mute:
            return
        try:
            import pygame
            pygame.mixer.init(RATE, -16, 2, 512)
            self.pg = pygame
            pygame.mixer.set_num_channels(8)
            self.engine = [self._make(engine_loop(i)) for i in range(GEARS)]
            self.skid = self._make(skid_loop())
            self.fx = {k: self._make(jingle(k)) for k in ("lap", "best", "finish", "beep", "go", "thud")}
            self.ch = [pygame.mixer.Channel(i) for i in range(4)]
            self.level, self.side = -1, 0
            self.ch[2].play(self.skid, -1)
            self.ch[2].set_volume(0)
            self.on = True
        except Exception as exc:                               # any backend failure means: play silently
            print(f"sound off ({exc})")

    def _make(self, w):
        a = (np.clip(w, -1, 1) * 32767).astype(np.int16)
        _, _, channels = self.pg.mixer.get_init()
        return self.pg.sndarray.make_sound(np.repeat(a[:, None], channels, 1) if channels > 1 else a)

    def play(self, name: str) -> None:
        if self.on:
            self.ch[3].play(self.fx[name])

    def drive(self, speed: float, demand: float, slide: float, active: bool = True) -> None:
        """``slide`` 0..1 comes from requested forces only, like the skid puffs."""
        if not self.on:
            return
        if not active:
            self.quiet()
            return
        level = min(GEARS - 1, int(speed / 21 * (GEARS - 4) + (3 if demand > 0 else 0)))
        if level != self.level:
            self.ch[self.side].fadeout(60)
            self.side ^= 1
            self.ch[self.side].play(self.engine[level], -1, fade_ms=50)
            self.level = level
        self.ch[self.side].set_volume(0.75 if demand > 0 else 0.5)
        self.ch[2].set_volume(slide * 0.7)

    def quiet(self) -> None:
        if self.on and self.level >= 0:
            self.ch[0].fadeout(120)
            self.ch[1].fadeout(120)
            self.ch[2].set_volume(0)
            self.level = -1
