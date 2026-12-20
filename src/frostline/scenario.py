"""Scenario files: race length and the hidden grip schedule, by arc length."""
from __future__ import annotations

import functools
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from .track import ICE_ZONES

RECOVER_S = 3.0     # with 1 s, crashing through ice was faster than slowing down for it


@dataclass(frozen=True, slots=True)
class GripPatch:
    name: str
    s_start: float
    s_end: float              # may be < s_start: the patch wraps over the line
    mu: float
    laps: tuple[int, ...]     # 1-based laps on which the patch is active

    def __post_init__(self):
        if not (math.isfinite(self.mu) and self.mu > 0):
            raise ValueError(f"patch {self.name!r}: mu must be finite and > 0, got {self.mu}")
        if not all(math.isfinite(s) and s >= 0 for s in (self.s_start, self.s_end)):
            raise ValueError(f"patch {self.name!r}: bounds must be finite and >= 0")
        if not all(isinstance(n, int) and n >= 1 for n in self.laps):
            raise ValueError(f"patch {self.name!r}: laps are 1-based integers")

    def covers(self, s: float) -> bool:
        if self.s_start <= self.s_end:
            return self.s_start <= s < self.s_end
        return s >= self.s_start or s < self.s_end


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    laps: int = 3
    base_mu: float = 1.0
    timeout_s: float = 225.0    # 75 s per lap for the original three laps
    obs_noise: float = 0.0    # std in scaled feature units, dynamic sensors only
    patches: tuple[GripPatch, ...] = ()
    recover_s: float = RECOVER_S    # controls ignored this long after a recovery (cost of a crash)

    def __post_init__(self):
        if not (isinstance(self.laps, int) and self.laps >= 1):
            raise ValueError(f"laps must be an integer >= 1, got {self.laps!r}")
        if not (math.isfinite(self.base_mu) and self.base_mu > 0):
            raise ValueError(f"base_mu must be finite and > 0, got {self.base_mu}")
        if not (math.isfinite(self.timeout_s) and self.timeout_s > 0):
            raise ValueError(f"timeout_s must be finite and > 0, got {self.timeout_s}")
        if not (math.isfinite(self.obs_noise) and self.obs_noise >= 0):
            raise ValueError(f"obs_noise must be finite and >= 0, got {self.obs_noise}")
        if not (math.isfinite(self.recover_s) and self.recover_s >= 0):
            raise ValueError(f"recover_s must be finite and >= 0, got {self.recover_s}")

    def active(self, lap: int) -> tuple[GripPatch, ...]:
        return tuple(p for p in self.patches if lap in p.laps)

    def mu_at(self, s: float, lap: int) -> float:
        for p in self.patches:
            if lap in p.laps and p.covers(s):
                return p.mu
        return self.base_mu

    @property
    def hash(self) -> str:
        d = asdict(self)
        if d["recover_s"] == RECOVER_S:     # added later: at its default, old hashes stay valid
            del d["recover_s"]
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        d = dict(d)
        d["patches"] = tuple(GripPatch(**{**p, "laps": tuple(p["laps"])}) for p in d.get("patches", ()))
        return cls(**d)


# -- randomised schedules --------------------------------------------------------

# Icy bends come in pairs. These six pairs never occur in training, neither before
# nor after a change, so evaluation schedules are unseen as a whole while every
# single bend has still been icy in training.
HELD_OUT = tuple(frozenset(p) for p in (
    ("crane", "lighthouse"), ("container", "slipway"), ("dock", "net_loft"),
    ("lighthouse", "harbour"), ("container", "net_loft"), ("crane", "slipway")))
_PAIRS = tuple(frozenset((a, b)) for i, a in enumerate(ICE_ZONES) for b in tuple(ICE_ZONES)[i + 1:])
POOLS = {"train": tuple(p for p in _PAIRS if p not in HELD_OUT), "eval": HELD_OUT}


ONSETS = ("zone", "apex", "early")
EARLY_M = 20.0          # "early" ice starts this far before the bend: it is felt while braking
SECONDS_PER_LAP = 75.0  # timeout budget per lap (225 s for the original three laps)


@functools.lru_cache(maxsize=None)
def ice_extent(zone: str, onset: str = "zone") -> tuple[float, float]:
    """Where a bend's ice lies. zone: the whole bend (the original study). apex: from the
    point of peak curvature on, so it cannot be felt before the braking had to start.
    early: from EARLY_M before the bend, so it is felt on the way in."""
    a, b = ICE_ZONES[zone]
    if onset == "zone":
        return a, b
    if onset == "early":
        return a - EARLY_M, b
    if onset == "apex":
        from .track import harbour_circuit
        t = harbour_circuit()
        apex = max((a + (b - a) * i / 200 for i in range(201)), key=lambda x: abs(t.curvature_at(x)))
        return round(apex, 2), b
    raise ValueError(f"onset must be one of {ONSETS}, got {onset!r}")


def random_scenario(seed: int, split: str = "train", kind: str | None = None, reverse: bool = False,
                    laps: int = 3, mu: float = 0.5, obs_noise: float = 0.0, *,
                    p_change: float | None = None, onset: str = "zone",
                    recover_s: float = RECOVER_S, ice_laps: int | None = None) -> Scenario:
    """Two icy bends for laps 1..laps-1. On the last lap a "stable" schedule keeps
    them and a "shift" schedule moves the ice to two other bends.

    With one seed, "stable" and "shift" share every lap but the last: a matched
    pair. ``reverse`` runs the same change backwards, for counterbalancing.

    ``p_change`` (training schedules only, kind=None): instead of the single change
    before the last lap, at EVERY lap line the icy pair is redrawn at random from the
    pool with this probability (it may land on the same bends again). 0 never changes;
    1 redraws every lap, so last lap's ice says nothing about this lap's beyond the
    base rate. ``onset``, ``mu`` and
    ``recover_s`` set where the ice lies in a bend, how slippery it is and how long a
    crash locks the controls. ``ice_laps`` (with ``p_change`` only): laps after this one are dry. The
    defaults are the original study, drawn identically."""
    if kind not in (None, "stable", "shift"):
        raise ValueError(f"kind must be stable or shift, got {kind!r}")
    if split not in POOLS:
        raise ValueError(f"split must be train or eval, got {split!r}")
    if laps < 2:
        raise ValueError("a schedule needs at least two laps")
    if p_change is not None and not 0.0 <= p_change <= 1.0:
        raise ValueError(f"p_change must be in [0, 1], got {p_change}")
    if ice_laps is not None and (p_change is None or not 1 <= ice_laps <= laps):
        raise ValueError(f"ice_laps needs p_change and must be in [1, {laps}], got {ice_laps}")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), tuple(POOLS).index(split)]))
    pool = POOLS[split]
    # every draw happens whatever the options are, or the pairs would not match
    first = pool[int(rng.integers(len(pool)))]
    others = [p for p in pool if not p & first]
    second = others[int(rng.integers(len(others)))]
    drawn = ("stable", "shift")[int(rng.integers(2))]
    timeout = SECONDS_PER_LAP * laps

    def patches(per_lap: list[frozenset]) -> tuple[GripPatch, ...]:
        out = []
        for z in ICE_ZONES:
            on = tuple(lap for lap, pair in enumerate(per_lap, 1) if z in pair)
            if on:
                out.append(GripPatch(z, *ice_extent(z, onset), mu, on))
        return tuple(out)

    if p_change is not None and kind is None:
        per_lap = [first]
        for _ in range(laps - 1):       # the draws continue the same stream as the pair above
            change = rng.random() < p_change
            pick = pool[int(rng.integers(len(pool)))]       # independent of the current pair
            per_lap.append(pick if change else per_lap[-1])
        if ice_laps is not None:
            per_lap = [pair if lap <= ice_laps else frozenset() for lap, pair in enumerate(per_lap, 1)]
        return Scenario(f"{split}-p{p_change:g}-{seed}", laps, timeout_s=timeout, obs_noise=obs_noise,
                        patches=patches(per_lap), recover_s=recover_s)

    kind = kind or drawn
    if reverse:
        first, second = second, first
    last = first if kind == "stable" else second
    name = f"{split}-{kind}{'-reverse' if reverse else ''}-{seed}"
    if onset == "zone":     # the original construction, so the original schedules stay identical
        def ice(zones, on):
            return tuple(GripPatch(z, *ICE_ZONES[z], mu, on) for z in ICE_ZONES if z in zones)
        return Scenario(name, laps, timeout_s=timeout, obs_noise=obs_noise, recover_s=recover_s,
                        patches=ice(first, tuple(range(1, laps))) + ice(last, (laps,)))
    return Scenario(name, laps, timeout_s=timeout, obs_noise=obs_noise, recover_s=recover_s,
                    patches=patches([first] * (laps - 1) + [last]))


@dataclass(frozen=True, slots=True)
class Condition:
    """One experimental setting: the knobs of the randomised schedules a policy is
    trained and evaluated on. The defaults are the original study.

    Training draws ``draw(seed)`` (kind None: changes follow ``p_change``, or the original
    stable/shift coin when it is None). Evaluation always uses the paired stable/shift
    schedules under the same knobs, so every cell is measured the same way."""
    laps: int = 3
    p_change: float | None = None
    onset: str = "zone"
    mu: float = 0.5
    recover_s: float = RECOVER_S
    obs_noise: float = 0.0
    ice_laps: int | None = None

    def __post_init__(self):
        if self.onset not in ONSETS:
            raise ValueError(f"onset must be one of {ONSETS}, got {self.onset!r}")
        random_scenario(0, laps=self.laps, mu=self.mu, obs_noise=self.obs_noise,     # validates
                        p_change=self.p_change, onset=self.onset, recover_s=self.recover_s,
                        ice_laps=self.ice_laps)

    def draw(self, seed: int, split: str = "train", kind: str | None = None,
             reverse: bool = False) -> Scenario:
        return random_scenario(seed, split, kind, reverse, self.laps, self.mu, self.obs_noise,
                               p_change=self.p_change, onset=self.onset, recover_s=self.recover_s,
                               ice_laps=self.ice_laps)

    @property
    def name(self) -> str:
        """"default", or the knobs that differ from it, e.g. "laps5-p0.25-apex"."""
        parts = []
        if self.laps != 3:
            parts.append(f"laps{self.laps}")
        if self.p_change is not None:
            parts.append(f"p{self.p_change:g}")
        if self.onset != "zone":
            parts.append(self.onset)
        if self.mu != 0.5:
            parts.append(f"mu{self.mu:g}")
        if self.recover_s != RECOVER_S:
            parts.append(f"lock{self.recover_s:g}")
        if self.obs_noise:
            parts.append(f"noise{self.obs_noise:g}")
        if self.ice_laps is not None:
            parts.append(f"ice{self.ice_laps}")
        return "-".join(parts) or "default"

    def to_dict(self) -> dict:
        return asdict(self)


def load_scenario(name_or_path: str | Path, seed: int = 0) -> Scenario:
    """A packaged scenario ("dry", "shift"), a JSON path, or a random schedule
    drawn from ``seed``: random, random-stable, random-shift (training pool) and
    eval, eval-stable, eval-shift (held-out pool)."""
    family, _, kind = str(name_or_path).partition("-")
    if family in ("random", "eval") and kind in ("", "stable", "shift"):
        return random_scenario(seed, "train" if family == "random" else "eval", kind or None)
    path = Path(name_or_path)
    if path.suffix == ".json":
        return Scenario.from_dict(json.loads(path.read_text()))
    ref = resources.files("frostline") / "scenarios" / f"{name_or_path}.json"
    if not ref.is_file():
        raise ValueError(f"unknown scenario {str(name_or_path)!r}")
    return Scenario.from_dict(json.loads(ref.read_text()))
