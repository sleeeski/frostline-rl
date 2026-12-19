"""Scripted throttle drivers for the evaluation harness. All are SCRIPTED and
must be credited as such. They read the public snapshot and, for the memory
driver, the memory channels of the observation; none of them reads grip.

Agent protocol (learned policies implement the same two methods):
    reset()                      called at the start of every episode
    act(obs, snap) -> action     obs: the policy observation; snap: public Snapshot.
                                 Return an int (0 brake, 1 coast, 2 accelerate), or a
                                 float demand in [-1, 1] for continuous scripted drivers.
"""
from __future__ import annotations


from ..controller import PursuitDriver, speed_plan
from ..dynamics import PARAMS
from ..track import Track
from ..env import OBS_NAMES as BASE_OBS, OBS_SCALE
from .memory import GripMemory, shortfall
from .throttle import OBS_NAMES

_I = {name: OBS_NAMES.index(name) for name in OBS_NAMES}
_SCALE = dict(zip(BASE_OBS, OBS_SCALE))
MARGIN = 0.93           # plan a little inside a believed grip (not the hedge, as the baseline)
ICE_EVIDENCE = 0.1      # evidence above this is read as "slippery"


def quantise(demand: float) -> int:
    return 0 if demand < -0.33 else 2 if demand > 0.33 else 1


class PlanThrottle:
    """The pursuit baseline's speed plan for one assumed grip. ``continuous``
    sends its demand as is (the reference baseline); otherwise it is quantised
    to brake, coast and accelerate, like a learned policy's actions."""

    def __init__(self, track: Track, mu: float = 0.70, continuous: bool = False):
        self.plan = PursuitDriver(track, mu_assumed=mu)
        self.continuous = continuous
        self.name = f"pursuit plan, grip {mu:.2f}" + ("" if continuous else ", 3 actions")

    def reset(self) -> None:
        pass

    def act(self, obs, snap):
        d = self.plan.demand(snap.speed, snap.s)
        return d if self.continuous else quantise(d)


class MemoryPlanThrottle:
    """Plans each bend for the grip its memory entry suggests: icy (0.5) if the
    shown evidence says slippery, dry (1.0) if it says grippy, and the
    baseline's hedge (0.70) where the entry is invalid. Reads only the two
    bends the observation shows, so with masked memory it IS the baseline plan."""

    def __init__(self, track: Track, unknown: float = 0.70, icy: float = 0.5, dry: float = 1.0):
        self.track, self.unknown, self.icy, self.dry = track, unknown, icy, dry
        self.zones = GripMemory(track)
        self.name = "memory plan (scripted)"
        self._plans: dict[tuple, list[float]] = {}

    def reset(self) -> None:
        self.belief = [self.unknown] * len(self.zones.names)
        self._plan = self._plan_for(tuple(self.belief))

    def act(self, obs, snap):
        i, j, _, _ = self.zones.upcoming(snap.s)
        changed = False
        for bend, ev, ok in ((i, obs[_I["bend_evidence"]], obs[_I["bend_valid"]]),
                             (j, obs[_I["next_bend_evidence"]], obs[_I["next_bend_valid"]])):
            mu = (self.icy if ev > ICE_EVIDENCE else self.dry) if ok > 0.5 else self.unknown
            if self.belief[bend] != mu:
                self.belief[bend], changed = mu, True
        if changed:
            self._plan = self._plan_for(tuple(self.belief))
        t, p, v = self.track, PARAMS, snap.speed
        ahead = snap.s + v * 0.25
        target = self._plan[int((ahead % t.length) / t.ds) % t.n]
        accel = (target - v) / 0.25 + p.drag * v * v
        return quantise(accel / (p.drive if accel > 0 else p.brake))

    def _plan_for(self, belief: tuple) -> list[float]:
        if belief in self._plans:
            return self._plans[belief]
        t, p = self.track, PARAMS
        mu = [self.unknown] * t.n
        for (a, b), m in zip(self.zones.bounds, belief):
            for k in range(int(a / t.ds), min(int(b / t.ds) + 1, t.n)):
                mu[k] = m
        budget = [p.gravity * m * (1.0 if m == self.unknown else MARGIN) for m in mu]
        plan = speed_plan(t._k, budget, t.ds)
        self._plans[belief] = plan
        return plan


REACT_SHORTFALL = 0.25  # default: live shortfall above this, on an informative tick, reads as ice
REACT_TICKS = 2         # default: consecutive informative decisions needed


class TrustPlanThrottle(MemoryPlanThrottle):
    """Hand-tuned driver: the memory plan with explicit trust.

    It plans each bend for a grip that depends only on what the memory shows: ``m_dry``
    where the memory says grippy, ``m_icy`` where it says slippery, and the hedge 0.70
    where the entry is invalid. These are planned grips (safety margin included), so
    m_dry = m_icy = 0.70 ignores the memory (the baseline's plan), and m_dry = 0.93,
    m_icy = 0.465 is MemoryPlanThrottle. Trust spread = m_dry - m_icy.

    ``react``: also brake for ice it FEELS. On informative ticks inside a bend (from the
    observation, so sensor noise applies), a shortfall above ``react_shortfall`` on
    ``react_ticks`` informative decisions in a row replans that bend until the next lap,
    for the grip the felt shortfall implies: MARGIN x (1 - mean shortfall), since a
    saturated tyre's shortfall is 1 - grip. Reads the observation and the public snapshot
    only, never grip. SCRIPTED.
    """

    def __init__(self, track: Track, m_dry: float, m_icy: float, react: bool = False,
                 unknown: float = 0.70, react_ticks: int = REACT_TICKS,
                 react_shortfall: float = REACT_SHORTFALL):
        super().__init__(track, unknown=unknown, icy=m_icy, dry=m_dry)
        self.m_dry, self.m_icy, self.react = m_dry, m_icy, react
        self.react_ticks, self.react_shortfall = react_ticks, react_shortfall
        self.name = (f"trust plan dry {m_dry:.3f} icy {m_icy:.3f}"
                     + (f" + react ({react_ticks} x {react_shortfall:.2f})" if react else "") + " (scripted)")

    def reset(self) -> None:
        super().reset()
        self._lap, self._felt, self._streak = 1, {}, []

    def act(self, obs, snap):
        if snap.lap != self._lap:               # a new lap: forget what was felt
            self._lap, self._felt, self._streak = snap.lap, {}, []
        if self.react:
            self._sense(obs, snap)
        i, j, _, _ = self.zones.upcoming(snap.s)
        changed = False
        for bend, ev, ok in ((i, obs[_I["bend_evidence"]], obs[_I["bend_valid"]]),
                             (j, obs[_I["next_bend_evidence"]], obs[_I["next_bend_valid"]])):
            if bend in self._felt:
                mu = self._felt[bend]
            else:
                mu = (self.icy if ev > ICE_EVIDENCE else self.dry) if ok > 0.5 else self.unknown
            if self.belief[bend] != mu:
                self.belief[bend], changed = mu, True
        if changed:
            self._plan = self._plan_for(tuple(self.belief))
        t, p, v = self.track, PARAMS, snap.speed
        target = self._plan[int(((snap.s + v * 0.25) % t.length) / t.ds) % t.n]
        accel = (target - v) / 0.25 + p.drag * v * v
        return quantise(accel / (p.drive if accel > 0 else p.brake))

    def _sense(self, obs, snap) -> None:
        bend = self.zones.bend_at(snap.s)
        if bend is None or snap.offroad or snap.recovering:
            self._streak = []
            return
        x = shortfall(obs[_I["speed"]] * _SCALE["speed"], obs[_I["applied_steer"]], obs[_I["applied_demand"]],
                      obs[_I["accel_long"]] * _SCALE["accel_long"],
                      obs[_I["accel_lat"]] * _SCALE["accel_lat"])
        if x is None:
            return                              # not informative: neither evidence nor its absence
        self._streak = self._streak + [x] if x > self.react_shortfall else []
        if len(self._streak) >= self.react_ticks and bend not in self._felt:
            felt_mu = 1.0 - sum(self._streak) / len(self._streak)
            self._felt[bend] = min(self.unknown, max(0.2, MARGIN * felt_mu))

    def _plan_for(self, belief: tuple) -> list[float]:
        """Planned grips are used as they are: the margin is already inside m_dry and m_icy."""
        if belief in self._plans:
            return self._plans[belief]
        t, p = self.track, PARAMS
        mu = [self.unknown] * t.n
        for (a, b), m in zip(self.zones.bounds, belief):
            for k in range(int(a / t.ds), min(int(b / t.ds) + 1, t.n)):
                mu[k] = m
        plan = speed_plan(t._k, [p.gravity * m for m in mu], t.ds)
        self._plans[belief] = plan
        return plan
