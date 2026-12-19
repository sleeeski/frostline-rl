"""Independent acceptance tests of the motion model, race rules, determinism and leakage.

The oracles here are written from the model's equations and brute-force geometry.
They deliberately do not call step_kart, Track.project or World's own counters to
compute an expected value. Confirmed defects are xfail(strict=True): when one is
fixed the test XPASSes, the suite fails, and the marker should be removed.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import json
import math
import os
import pickle
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import frostline
from frostline.contracts import Snapshot
from frostline.controller import PursuitDriver
from frostline.dynamics import step_kart
from frostline.env import OBS_NAMES, OBS_SCALE, FrostlineEnv
from frostline.headless import verify_command
from frostline.recording import Recording, record_run
from frostline.scenario import GripPatch, Scenario, load_scenario
from frostline.track import GATES_S, harbour_circuit
from frostline.world import World

T = harbour_circuit()
L = T.length
HZ, G = 60, 9.81
DRY = load_scenario("dry")
SHIFT = load_scenario("shift")


# --------------------------------------------------------------------------
# oracles
# --------------------------------------------------------------------------
_A = np.asarray(T.points)
_B = np.roll(_A, -1, axis=0)
_D = _B - _A
_LEN = np.hypot(_D[:, 0], _D[:, 1])
_CUM = np.concatenate([[0.0], np.cumsum(_LEN)])


def nearest(x, y):
    """Global brute force over every centreline segment: (s, signed lateral)."""
    qx, qy = x - _A[:, 0], y - _A[:, 1]
    t = np.clip((qx * _D[:, 0] + qy * _D[:, 1]) / _LEN ** 2, 0.0, 1.0)
    ex, ey = qx - t * _D[:, 0], qy - t * _D[:, 1]
    d2 = ex * ex + ey * ey
    i = int(np.argmin(d2))
    side = _D[i, 0] * qy[i] - _D[i, 1] * qx[i]
    return float(_CUM[i] + t[i] * _LEN[i]), math.copysign(math.sqrt(d2[i]), side)


def wrap(d, period):
    return (d + period / 2) % period - period / 2


def centre(s, lat=0.0):
    """Point on the polyline at arc length s, offset left by lat."""
    s %= _CUM[-1]
    i = min(int(np.searchsorted(_CUM, s, side="right")) - 1, len(_LEN) - 1)
    u = _D[i] / _LEN[i]
    p = _A[i] + u * (s - _CUM[i])
    return p[0] - lat * u[1], p[1] + lat * u[0]


def spec_tick(x, y, h, v, steer, cmd_steer, cmd_u, mu, grass):
    """One tick of the motion model, re-derived independently in the simulator's integration order."""
    steer += min(max(cmd_steer - steer, -4.0 / HZ), 4.0 / HZ)
    rax = 5 * max(cmd_u, 0.0) + 9 * min(cmd_u, 0.0)
    rax = max(rax, -v * HZ)                  # brakes only ever stop the kart, never reverse it
    ray = v * v * math.tan(steer * 0.38) / 1.6
    scale = min(1.0, mu * G / max(math.hypot(rax, ray), 1e-8))
    ax = scale * rax - 0.012 * v * v - (0.6 * v if grass else 0.0)
    ay = scale * ray
    nv = min(max(v + ax / HZ, 0.0), 26.0)
    r = ay / max(v, 0.5)
    h += r / HZ
    return x + nv * math.cos(h) / HZ, y + nv * math.sin(h) / HZ, h, nv, steer, ay, r


def drive(snap, lat=0.0, v=9.0, direction=1):
    """A crude follower, independent of PursuitDriver; direction -1 laps backwards."""
    gx, gy = centre(snap.s + direction * (2.5 + 0.3 * snap.speed), lat)
    a = wrap(math.atan2(gy - snap.y, gx - snap.x) - snap.heading, 2 * math.pi)
    if abs(a) > 1.6:
        return math.copysign(1.0, a), 0.5 if snap.speed < 4 else -0.5
    k = 2 * math.sin(a) / math.hypot(gx - snap.x, gy - snap.y)
    return (max(-1.0, min(1.0, math.atan(k * 1.6) / 0.38)),
            max(-1.0, min(1.0, (v - snap.speed) * 1.5)))


class Audit:
    """Steps a world while re-deriving physics and rules from raw XY."""

    def __init__(self, scenario, **kw):
        self.w = World(scenario, **kw)
        self.sc = scenario
        p = self.w.snapshot
        self.s0, self.lat = nearest(p.x, p.y)
        self.prog = wrap(self.s0, L)
        self.high = self.prog
        self.gates, self.laps = [], []
        self.crossings, self.deep, self.deep_armed = 0, 0, True
        self.recoveries = 0

    def gate_progress(self, k):
        return (k // len(GATES_S)) * L + GATES_S[k % len(GATES_S)]

    def step(self, steer, demand):
        w, p = self.w, self.w.snapshot
        lap = 1 + len(self.laps)
        mu = self.sc.mu_at(p.s, lap)
        cs, cu = (0.0, 0.0) if p.recovering else (steer, demand)
        ex = spec_tick(p.x, p.y, p.heading, p.speed, p.steer, max(-1, min(1, cs)),
                       max(-1, min(1, cu)), mu, abs(self.lat) > 4.5)
        q = w.step(steer, demand)
        assert q.tick == p.tick + 1 == q.elapsed_ticks
        s, lat = nearest(ex[0], ex[1])
        ds = wrap(s - self.s0, L)
        assert abs(ds) < 1.5                         # no jump to another stretch
        prog = self.prog + ds
        was_out, out = abs(self.lat) > 4.5, abs(lat) > 4.5
        self.crossings += out and not was_out
        if out and self.deep_armed:
            self.deep, self.deep_armed = self.deep + 1, False
        if abs(lat) < 3.0:
            self.deep_armed = True

        # private truth agrees with an independent evaluation
        assert w.diagnostics.mu == mu
        if abs(abs(lat) - 6.0) > 1e-6:
            assert ("recover" in q.events) == (abs(lat) > 6.0)
        if "recover" in q.events:
            self.recoveries += 1
            s, lat = nearest(q.x, q.y)
            back = self.prog + wrap(s - self.s0, L)
            # restored by arbitrarily far, so only the size of a *forward* move is knowable
            # re-projecting onto the polyline may land up to 2.5 cm further on
            assert q.progress <= prog + 0.025
            assert wrap(s - q.progress, L) == pytest.approx(0, abs=0.02)
            assert abs(lat) <= 4.5 and q.speed <= 3.0 and q.recovering
            assert q.gates_passed == p.gates_passed
            prog = q.progress if q.progress < back - 1 else min(back, q.progress + 0.02)
            self.deep_armed = True
        else:
            assert q.x == pytest.approx(ex[0], abs=1e-9)
            assert q.y == pytest.approx(ex[1], abs=1e-9)
            assert abs(wrap(q.heading - ex[2], 2 * math.pi)) < 1e-9
            assert (q.speed, q.steer, q.accel_lat, q.yaw_rate) == pytest.approx(
                (ex[3], ex[4], ex[5], ex[6]), abs=1e-9)
            assert q.accel_long == pytest.approx((q.speed - p.speed) * HZ, abs=1e-9)
            assert q.lateral == pytest.approx(lat, abs=2e-3)
            assert abs(wrap(q.s - s, L)) < 5e-3
            assert q.offroad == (abs(lat) > 4.5) or abs(abs(lat) - 4.5) < 2e-3
            # gates, from raw XY alone
            if prog >= self.gate_progress(len(self.gates)):
                k = len(self.gates)
                self.gates.append(q.tick)
                if k and k % len(GATES_S) == 0:
                    self.laps.append(q.tick)
            self.high = max(self.high, prog)
        self.s0, self.lat, self.prog = s, lat, prog

        assert 0.0 <= q.speed <= 26.0
        assert all(math.isfinite(z) for z in (q.x, q.y, q.heading, q.speed, q.accel_long))
        assert 0.0 <= q.s < L
        assert abs(wrap(q.progress - q.s, L)) < 1e-6
        assert w.high_water == pytest.approx(self.high, abs=0.06)
        assert self.deep <= q.excursions <= self.crossings
        assert w.gate_ticks == self.gates and q.gates_passed == len(self.gates)
        assert [sum(w.lap_ticks[:i + 1]) for i in range(len(w.lap_ticks))] == self.laps
        assert q.finished == (len(self.laps) == self.sc.laps)
        return q


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def test_projection_matches_brute_force_and_road_does_not_overlap():
    rng = np.random.default_rng(1)
    for s, lat in zip(rng.uniform(0, L, 1500), rng.uniform(-6, 6, 1500)):
        x, y = centre(s, lat)
        bs, blat = nearest(x, y)
        for p in (T.project(x, y), T.project(x, y, hint=int(s / T.ds) % T.n)):
            assert abs(wrap(p.s - bs, L)) < 5e-3
            assert p.lateral == pytest.approx(blat, abs=2e-3)
    assert np.ptp(_LEN) < 1e-3 and abs(_LEN.mean() - 0.25) < 0.01
    # recovery corridors (6 m each side) of separate stretches never meet
    d = np.hypot(*(_A[:, None, k] - _A[None, :, k] for k in (0, 1)))
    arc = np.abs(np.arange(T.n)[:, None] - np.arange(T.n)[None]) * T.ds
    assert d[np.minimum(arc, L - arc) > 25].min() > 12.0
    assert 1 / np.abs(T.curvature).max() > 6.0       # centre of curvature outside the corridor


def test_curvature_from_three_points_and_signs():
    for s in np.linspace(0, L, 200, endpoint=False):
        a, b, c = (np.array(centre(s + d)) for d in (-2.0, 0.0, 2.0))
        u, w = b - a, c - b
        k = 2 * (u[0] * w[1] - u[1] * w[0]) / (
            np.linalg.norm(u) * np.linalg.norm(w) * np.linalg.norm(c - a))
        assert T.curvature_at(s) == pytest.approx(k, abs=4e-3)
    assert T.curvature.sum() * T.ds == pytest.approx(2 * math.pi, abs=1e-6)   # one left-hand loop


# --------------------------------------------------------------------------
# dynamics + rules against the oracle, under hostile driving
# --------------------------------------------------------------------------
def _noise(seed):
    r, a = random.Random(seed), [0.0, 0.0]

    def act(snap):
        if snap.tick % 13 == 0:
            a[:] = [r.choice((-1, 1, r.uniform(-1.5, 1.5))), r.choice((1, 1, -1, r.uniform(-1, 1)))]
        return a
    return act


def _swerver(seed):
    """Follows the road at silly offsets and sometimes turns round."""
    r, m = random.Random(seed), [0.0, 9.0, 1]

    def act(snap):
        if snap.tick % 150 == 0:
            m[:] = [r.uniform(-7, 7), r.uniform(4, 16), r.choice((1, 1, 1, -1))]
        return drive(snap, *m)
    return act


ICE = Scenario("ice", patches=(GripPatch("wrap", 350, 120, 0.5, (1, 3)),
                               GripPatch("mid", 150, 300, 0.2, (1, 2, 3))))


@pytest.mark.parametrize("make,scenario,ticks", [
    (_noise(1), DRY, 4000), (_noise(2), ICE, 4000), (_swerver(3), DRY, 8000),
    (_swerver(4), ICE, 8000), (_swerver(5), SHIFT, 8000),
    (PursuitDriver(T).act, SHIFT, 9000), (lambda s: (1, 1), DRY, 1500),
], ids=["noise", "noise-ice", "swerve", "swerve-ice", "swerve-shift", "pursuit", "circles"])
def test_world_matches_independent_model(make, scenario, ticks):
    a = Audit(scenario)
    for _ in range(ticks):
        a.step(*make(a.w.snapshot))
        if a.w.done:
            break
    if scenario is SHIFT and a.w.finished:
        assert len(a.laps) == 3 and sum(a.w.lap_ticks) == a.w.tick


def test_friction_budget_from_the_trajectory_alone():
    rng = random.Random(8)
    for mu in (1.0, 0.5, 0.1):
        x = y = h = v = st = 0.0
        for i in range(4000):
            if i % 20 == 0:
                cs, cu = rng.uniform(-1, 1), rng.choice((1, 1, 1, -1, 0.3))
            nx, ny, nh, nv, ns, *_ = step_kart(x, y, h, v, st, cs, cu, mu)
            ay = wrap(nh - h, 2 * math.pi) * HZ * max(v, 0.5)
            ax = (nv - v) * HZ + 0.012 * v * v
            if nv > 0:
                assert math.hypot(ax, ay) <= mu * G + 1e-6
            assert abs(ns - st) <= 4.0 / HZ + 1e-12 and nv >= 0
            assert math.hypot(nx - x, ny - y) == pytest.approx(nv / HZ, abs=1e-9)
            x, y, h, v, st = nx, ny, nh, nv, ns


@pytest.mark.parametrize("mu", [1.0, 0.5])
def test_stopping_distance_with_drag(mu):
    """dv/ds = -(b + c v^2)/v  =>  d = ln(1 + c v0^2 / b) / 2c."""
    v0, b = 19.0, min(9.0, mu * G)
    x, v = 0.0, v0
    while v > 0:
        x, _, _, v, *_ = step_kart(x, 0, 0, v, 0, 0, -1, mu)
    assert x == pytest.approx(math.log(1 + 0.012 * v0 ** 2 / b) / 0.024, abs=v0 / HZ)


def test_rest_is_rest_and_low_speed_yaw_is_bounded():
    for steer in (-1, 0, 1):
        for u in (0, -1):
            w = World(DRY)
            first = w.snapshot
            for _ in range(300):
                q = w.step(steer, u)
            assert (q.x, q.y, q.heading, q.speed, q.distance) == (
                first.x, first.y, first.heading, 0.0, 0.0)
    for v in np.linspace(0, 1, 50):
        r = step_kart(0, 0, 0, float(v), 1, 1, 1, 1.0)[7]
        assert abs(r) <= v * v * math.tan(0.38) / 1.6 / max(v, 0.5) + 1e-12


def test_constant_entry_speed_runs_wide_on_low_grip():
    """Same entry speed and the same steering law through bend A."""
    worst = {}
    for mu in (1.0, 0.5):
        w = World(Scenario("x", patches=(GripPatch("a", 40, 96, mu, (1, 2, 3)),)))
        worst[mu] = 0.0
        while w.snapshot.progress < 100 and "recover" not in w.snapshot.events:
            q = w.step(*drive(w.snapshot, v=11.0))
            if q.progress > 40:
                worst[mu] = min(worst[mu], q.lateral)    # left bend: wide is to the right
    assert worst[0.5] < worst[1.0] - 1.0


@pytest.mark.parametrize("bad", [(math.nan, 0), (0, math.inf), (0, -math.inf), (math.nan,) * 2])
def test_non_finite_actions_do_not_corrupt_state(bad):
    env, twin = FrostlineEnv(), FrostlineEnv()
    env.reset(), twin.reset()
    for _ in range(10):
        env.step([0.1, 1]), twin.step([0.1, 1])
    with pytest.raises(ValueError):
        env.step(bad)
    assert env.step([0, 1])[0].tobytes() == twin.step([0, 1])[0].tobytes()


# --------------------------------------------------------------------------
# lap rules and reward farming
# --------------------------------------------------------------------------
def test_reversing_over_the_line_and_back_gives_nothing():
    a = Audit(DRY)
    while a.w.snapshot.progress < 10:
        a.step(*drive(a.w.snapshot, v=6))
    for target in (-12, 8, -12, 8):
        d = 1 if target > 0 else -1
        while (a.w.snapshot.progress - target) * d < 0:
            q = a.step(*drive(a.w.snapshot, v=5, direction=d))
    assert q.gates_passed == 1 and q.lap == 1 and q.last_lap_ticks is None
    assert a.w.high_water < 25


def test_infield_cut_earns_no_gate():
    """Leave after the first corner and aim straight at the last one, for a long time."""
    a = Audit(DRY)
    while a.w.snapshot.progress < 45:
        a.step(*drive(a.w.snapshot, v=8))
    tx, ty = centre(340)
    driven0, water0 = a.w.snapshot.distance, a.w.high_water
    for _ in range(3000):
        s = a.w.snapshot
        b = wrap(math.atan2(ty - s.y, tx - s.x) - s.heading, 2 * math.pi)
        q = a.step(max(-1, min(1, 2 * b)), 1 if s.speed < 10 else 0)
        if "recover" in q.events:
            assert q.progress < s.progress
    assert a.recoveries >= 2
    # crawling on along the road is legal; arriving near s = 340 would be a shortcut.
    # Audit has already checked every gate against an independent lap count.
    assert q.lap == 1 and a.w.high_water < 335
    assert a.w.high_water - water0 < q.distance - driven0   # all of it was driven


def test_episode_return_telescopes_and_cannot_be_farmed():
    for act in (_swerver(11), _noise(12), lambda s: (1, 1)):
        env = FrostlineEnv()
        env.reset()
        snap = env.evaluator_state()["snapshot"]
        start, best, total, ended = snap.progress, snap.progress, 0.0, False
        while not ended:
            _, r, term, trunc, info = env.step(act(env.evaluator_state()["snapshot"]))
            best = max(best, info["progress"])
            assert -0.1 * 4 / HZ - 1e-12 <= r <= 0.1 * 4 * 26 / HZ
            total += r
            ended = term or trunc
        ticks = info["tick"]
        # progress is sampled every 4 ticks here, hence the tolerance of one decision
        assert total == pytest.approx(0.1 * (best - start) - 0.1 * ticks / HZ, abs=0.2)


def test_idle_times_out_exactly_and_is_truncated():
    env = FrostlineEnv()
    env.reset()
    total = 0.0
    for n in range(1, 3376):
        obs, r, term, trunc, info = env.step([0, 0])
        total += r
        assert not term and trunc == (n == 3375)
    assert info["tick"] == 13500 and total == pytest.approx(-22.5)     # 225 s
    assert env.observation_space.contains(obs)
    with pytest.raises(RuntimeError):
        env.step([0, 0])
    env.reset()
    assert env.step([0, 0])[2:4] == (False, False)


@pytest.mark.parametrize("ticks", [601, 602, 603, 604])
def test_timeout_inside_a_held_action(ticks):
    env = FrostlineEnv(Scenario("short", timeout_s=ticks / HZ))
    env.reset()
    trunc = False
    while not trunc:
        _, r, term, trunc, info = env.step([0, 0])
        assert not term
    assert info["tick"] == ticks
    assert r == pytest.approx(-0.1 * ((ticks - 1) % 4 + 1) / HZ)


@pytest.fixture(scope="module")
def dry_run():
    return record_run(DRY, PursuitDriver(T), 41)


@pytest.fixture(scope="module")
def shift_run():
    return record_run(SHIFT, PursuitDriver(T), 41)


def test_finish_at_the_last_legal_tick_beats_the_timeout(dry_run):
    n = len(dry_run.actions)
    for limit, finished in ((n, True), (n - 1, False)):
        w = World(dataclasses.replace(DRY, timeout_s=limit / HZ))
        for a in dry_run.actions:
            w.step(*a)
        assert (w.finished, w.timed_out, w.tick) == (finished, not finished, limit)
        frozen = dataclasses.replace(w.snapshot, events=())
        for _ in range(50):
            w.step(1, 1)
        assert w.snapshot == frozen


def test_baseline_meets_the_spec(dry_run, shift_run):
    end = dry_run.snapshots[-1]
    laps = np.diff([dry_run.gate_ticks[k] if k else 0 for k in (0, 11, 22, 33)]) / HZ
    assert end.finished and end.excursions == 0 and len(laps) == 3
    # target lap time on the 596 m track: 31-54 s
    assert all(31 <= x <= 54 for x in laps)
    assert sum(laps) * HZ == pytest.approx(end.elapsed_ticks)
    assert shift_run.snapshots[-1].elapsed_ticks > end.elapsed_ticks + HZ


@pytest.mark.parametrize("lat", [4.0, -4.0])
def test_recovery_after_driving_near_the_edge_is_local(lat):
    """A kart that never left the road must not be sent back most of a lap.

    Spec: 'restore the last valid pose'. On-road (|lateral| < 4.5) with zero
    excursions is valid by every other rule in the simulator."""
    w = World(DRY)
    while w.snapshot.progress < 20:
        w.step(*drive(w.snapshot, v=8))
    while w.snapshot.progress < 200:
        w.step(*drive(w.snapshot, lat, v=8))
    assert w.snapshot.excursions == 0
    on_road = None
    while "recover" not in w.snapshot.events:
        if not w.snapshot.offroad:
            on_road = w.snapshot.progress
        w.step(math.copysign(1, lat), 1)
    assert w.snapshot.progress > on_road - 5.0


# --------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------
NOISY = dataclasses.replace(SHIFT, name="noisy", obs_noise=0.05)

_DIGEST = """
import hashlib, sys, dataclasses, random
from frostline.env import FrostlineEnv
from frostline.scenario import load_scenario
env = FrostlineEnv(dataclasses.replace(load_scenario("shift"), name="noisy", obs_noise=0.05), 9)
h, r = hashlib.sha256(), random.Random(3)
for ep in range(2):
    obs, info = env.reset(seed=5 if ep == 0 else None)
    for _ in range(700):
        obs, rew, a, b, info = env.step([r.uniform(-.4, .4), r.uniform(-.2, 1)])
        h.update(obs.tobytes() + repr((rew, a, b, sorted(info.items()),
                                       env.evaluator_state()["snapshot"])).encode())
print(h.hexdigest())
"""


def test_identical_across_processes_and_hash_seeds():
    out = {subprocess.run([sys.executable, "-c", _DIGEST], capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONHASHSEED": s}).stdout for s in ("0", "1", "4242")}
    assert len(out) == 1 and len(out.pop().strip()) == 64


def _trace(env, seed, n=300, others=()):
    out = [env.reset(seed=seed)[0].tobytes()]
    r = random.Random(seed)
    for _ in range(n):
        for o in others:
            o.step([0.2, 1])
        out.append(env.step([r.uniform(-0.3, 0.3), r.uniform(0, 1)])[0].tobytes())
    return out


def test_reset_reuse_fresh_copy_and_interleaving():
    env = FrostlineEnv(NOISY, 7)
    ref = _trace(env, 7)
    _trace(env, 8, 137)
    assert _trace(env, 7) == ref                       # dirty env, reset
    other = FrostlineEnv(ICE, 1)
    other.reset()
    assert _trace(FrostlineEnv(NOISY, 99), 7, others=(other,)) == ref
    assert _trace(FrostlineEnv(NOISY, 7), 8) != ref
    for clone in (copy.deepcopy(env), pickle.loads(pickle.dumps(env))):
        assert clone.step([0, 1])[0].shape == (15,)
        assert _trace(clone, 7) == ref
    global_before = (random.getstate(), np.random.get_state()[1].tobytes())
    _trace(env, 7)
    assert (random.getstate(), np.random.get_state()[1].tobytes()) == global_before


def test_observers_and_pauses_have_no_effect(shift_run):
    w = World(SHIFT)
    for i, (a, expect) in enumerate(zip(shift_run.actions[:1500], shift_run.snapshots[1:])):
        for _ in range(i % 3):                         # any number of frames drawn per tick
            w.snapshot, w.diagnostics, w.done
        assert w.step(*a) == expect


def test_recording_survives_disk_and_rejects_damage(tmp_path, shift_run, dry_run, capsys):
    good = shift_run.save(tmp_path / "good")
    assert Recording.load(good).verify() == 0.0
    meta, blob = json.loads((good / "run.json").read_text()), (good / "ticks.npz").read_bytes()
    bad = tmp_path / "bad"
    dry_run.save(bad)

    def code():
        return verify_command(types.SimpleNamespace(run=str(bad)))

    (bad / "run.json").write_text(json.dumps(meta))    # shift metadata on dry ticks
    assert code() == 1
    r = random.Random(0)
    for _ in range(12):
        b = bytearray(blob)
        b[r.randrange(len(b))] ^= 1 << r.randrange(8)
        (bad / "ticks.npz").write_bytes(b)
        assert code() == 1
    (bad / "ticks.npz").write_bytes(blob)
    assert code() == 0
    for key, value in (("track_hash", "0" * 16), ("scenario_hash", "0" * 16), ("dt", 1 / 50),
                       ("scenario", dry_run.scenario.to_dict()),
                       ("gate_ticks", meta["gate_ticks"][:-1])):
        (bad / "run.json").write_text(json.dumps({**meta, key: value}))
        assert code() == 1, key
    both = {**meta, "scenario": dry_run.scenario.to_dict(), "scenario_hash": dry_run.scenario_hash}
    (bad / "run.json").write_text(json.dumps(both))     # consistently forged: physics disagrees
    assert code() == 1
    for other in (dataclasses.replace(SHIFT, base_mu=0.99),
                  dataclasses.replace(SHIFT, patches=SHIFT.patches[:1])):
        with pytest.raises(ValueError):
            shift_run.check_compatible(T, other)
    capsys.readouterr()


# --------------------------------------------------------------------------
# leakage
# --------------------------------------------------------------------------
@pytest.mark.parametrize("start,end,lap,noise", [
    (45, 60, 1, 0.0), (45, 60, 1, 0.05), (205, 270, 1, 0.0), (300, 350, 1, 0.05),
    (592, 60, 2, 0.0)])
def test_hidden_grip_is_invisible_until_the_motion_differs(start, end, lap, noise):
    """Two worlds that differ only in hidden grip. All public outputs must be
    bit-identical until the achieved motion itself is different."""
    base = Scenario("a", obs_noise=noise)
    loud = Scenario("loud", obs_noise=noise, patches=(GripPatch("p", start, end, 0.05, (lap,)),))
    a, b = FrostlineEnv(base), FrostlineEnv(loud)
    ra, rb = a.reset(seed=3), b.reset(seed=3)
    assert ra[0].tobytes() == rb[0].tobytes() and ra[1] == rb[1]
    driver, inside = PursuitDriver(T), False
    for n in range(2000):
        act = driver.act(a.evaluator_state()["snapshot"])
        was = a.evaluator_state()["snapshot"]
        oa, ob = a.step(act), b.step(act)
        sa, sb = (e.evaluator_state()["snapshot"] for e in (a, b))
        inside |= b.evaluator_state()["mu"] == 0.05
        if (sa.x, sa.y, sa.speed, sa.heading, sa.accel_lat, sa.accel_long) != (
                sb.x, sb.y, sb.speed, sb.heading, sb.accel_lat, sb.accel_long):
            break
        assert oa[0].tobytes() == ob[0].tobytes() and oa[1:] == ob[1:] and sa == sb
        assert set(vars(a)) == set(vars(b))
    assert inside                          # never diverged before the ice was reached
    lap_start = (lap - 1) * L
    assert was.progress > lap_start + (start if start < L - 10 else start - L) - 2


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_driving_on_ice_without_saturating_reveals_nothing(noise):
    """A whole gentle lap on low grip is bit-identical to dry: merely being on
    the patch (as opposed to exceeding its grip) must not show anywhere."""
    icy = Scenario("i", obs_noise=noise, patches=(GripPatch("p", 5, 590, 0.7, (1, 2, 3)),))
    a, b = FrostlineEnv(Scenario("d", obs_noise=noise)), FrostlineEnv(icy)
    a.reset(seed=1), b.reset(seed=1)
    for _ in range(1650):
        act = drive(a.evaluator_state()["snapshot"], v=6)
        oa, ob = a.step(act), b.step(act)
        assert not b.evaluator_state()["saturated"]
        assert oa[0].tobytes() == ob[0].tobytes() and oa[1:] == ob[1:]
        assert a.evaluator_state()["snapshot"] == b.evaluator_state()["snapshot"]
    assert oa[4]["progress"] > 590


def test_public_surface_is_exactly_the_audited_set():
    """A new public field must be audited for leakage before this list grows."""
    assert {f.name for f in dataclasses.fields(Snapshot)} == set(
        "tick x y heading speed yaw_rate steer demand accel_long accel_lat s lateral progress "
        "distance lap total_laps gates_passed gate_tick elapsed_ticks lap_start_tick "
        "last_lap_ticks best_lap_ticks offroad recovering excursions finished timed_out "
        "events".split())
    env = FrostlineEnv("shift")
    assert set(env.reset()[1]) == set(
        "tick lap_ticks gates_passed progress high_water excursions recovering".split())
    public = {k for k in vars(env) if not k.startswith("_")}
    assert public == {"track", "progress_reward", "time_cost", "cosmetic_rng"}


# --------------------------------------------------------------------------
# observation, for RL
# --------------------------------------------------------------------------
def test_observation_recomputed_from_raw_pose(shift_run):
    env = FrostlineEnv("shift")
    env.reset()
    f = dict(zip(OBS_NAMES, range(99)))
    for i in range(0, len(shift_run.actions) - 4, 4):
        obs, *_ = env.step(shift_run.actions[i])
        assert obs.dtype == np.float32 and np.all(np.abs(obs) <= 1)
        if i % 28:
            continue
        q = env.evaluator_state()["snapshot"]
        phys = obs * np.array(OBS_SCALE)
        s, lat = nearest(q.x, q.y)
        assert phys[f["lateral"]] == pytest.approx(lat, abs=3e-3)
        (ax, ay), (bx, by) = centre(s - 0.5), centre(s + 0.5)
        err = wrap(q.heading - math.atan2(by - ay, bx - ax), 2 * math.pi)
        assert phys[f["heading_error_sin"]] == pytest.approx(math.sin(err), abs=0.01)
        assert phys[f["heading_error_cos"]] == pytest.approx(math.cos(err), abs=0.01)
        for d in (5, 12, 24, 40):                       # i.e. also across the line
            h = [centre(s + d + e) for e in (-1.0, 0.0, 1.0)]
            t1, t2 = (math.atan2(h[j + 1][1] - h[j][1], h[j + 1][0] - h[j][0]) for j in (0, 1))
            assert phys[f[f"curvature_{d}m"]] == pytest.approx(
                wrap(t2 - t1, 2 * math.pi), abs=5e-3)
        ang = math.atan2(phys[f["lap_progress_sin"]], phys[f["lap_progress_cos"]])
        assert abs(wrap(ang / (2 * math.pi) * L - s, L)) < 0.01
        assert phys[f["speed"]] == pytest.approx(q.speed, abs=1e-5)
        assert phys[f["yaw_rate"]] == pytest.approx(q.yaw_rate, abs=1e-5)
        assert phys[f["accel_lat"]] == pytest.approx(q.accel_lat, abs=1e-5)


def test_bounds_hold_for_random_policies_with_heavy_noise():
    rng = np.random.default_rng(0)
    env = FrostlineEnv(dataclasses.replace(ICE, obs_noise=0.5), 1)
    lo, hi = np.full(15, np.inf), np.full(15, -np.inf)
    for seed in range(3):
        env.reset(seed=seed)
        hold = np.zeros(2)
        for n in range(2250):
            if n % 8 == 0:
                hold = rng.uniform(-1, 1, 2) + (0, 0.5)
            obs, r, term, trunc, _ = env.step(hold)
            assert env.observation_space.contains(obs) and math.isfinite(r)
            lo, hi = np.minimum(lo, obs), np.maximum(hi, obs)
            if term or trunc:
                break
    assert np.all(hi - lo > 0.5)                       # no dead or badly scaled feature


def test_action_is_held_for_four_ticks_and_float32_is_accepted():
    env, w = FrostlineEnv("shift"), World(SHIFT)
    env.reset()
    rng = np.random.default_rng(2)
    for _ in range(400):
        act = rng.uniform(-1, 1, 2).astype(np.float32) * np.float32(1.2)
        _, _, _, _, info = env.step(act)
        for _ in range(4):
            q = w.step(*map(float, act))
        assert env.evaluator_state()["snapshot"] == q and info["tick"] == q.tick


def _full_brake_obs(mu, speed=19.5):
    env = FrostlineEnv(Scenario("b", patches=(GripPatch("p", 25, 60, mu, (1, 2, 3)),)))
    env.reset()
    env._world._speed = speed                          # reachable: the baseline does 19.6
    while env._world.snapshot.progress < 26:
        env.step([0, 1])
    obs = env.step([0, -1])[0]
    i = OBS_NAMES.index("accel_long")
    return float(obs[i]) * OBS_SCALE[i], env.evaluator_state()["snapshot"].accel_long


def test_full_braking_deceleration_is_observable():
    """Measured acceleration is the only grip evidence the policy gets. On-road
    braking reaches 9 + 0.012 v^2 = 13.6 m/s^2 at 19.6 m/s, so it must not be clipped."""
    for mu in (0.5, 1.0):
        observed, actual = _full_brake_obs(mu)
        assert observed == pytest.approx(actual, abs=1e-4)


# --------------------------------------------------------------------------
# isolation
# --------------------------------------------------------------------------
def test_simulation_needs_no_pygame_clock_or_global_rng():
    code = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'pygame' or name in ('frostline.render', 'frostline.app'):
            raise ImportError('blocked ' + name)
sys.meta_path.insert(0, Block())
import time, random, numpy as np
def boom(*a, **k): raise AssertionError('clock or global rng used')
from frostline import contracts, track, scenario, dynamics, world, controller, env, recording, headless, cli
for m, names in ((time, ('time', 'perf_counter', 'monotonic', 'time_ns')),
                 (random, ('random', 'uniform', 'seed')),
                 (np.random, ('rand', 'normal', 'uniform', 'seed', 'random'))):
    for n in names: setattr(m, n, boom)
t = track.Track()
r = recording.record_run(scenario.load_scenario('shift'), controller.PursuitDriver(t), 0, t)
assert r.snapshots[-1].finished and 'pygame' not in sys.modules
e = env.FrostlineEnv('shift'); e.reset(); e.step([0, 1])
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    root = Path(frostline.__file__).parent
    for name in "contracts track scenario dynamics world controller env recording".split():
        tree = ast.parse((root / f"{name}.py").read_text())
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not names & {"pygame", "time", "random", "datetime", "secrets", "render", "app"}, name


# --------------------------------------------------------------------------
# input validation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    {"laps": 0}, {"base_mu": float("nan")}, {"base_mu": -1.0}, {"timeout_s": -5.0}, {"obs_noise": -0.1},
    {"patches": [{"name": "x", "s_start": 0.0, "s_end": 5.0, "mu": float("nan"), "laps": [1]}]},
    {"patches": [{"name": "x", "s_start": 0.0, "s_end": 5.0, "mu": 0.5, "laps": [0]}]},
    {"patches": [{"name": "x", "s_start": 900.0, "s_end": 950.0, "mu": 0.5, "laps": [1]}]},
])
def test_invalid_scenarios_are_rejected(change):
    with pytest.raises(ValueError):
        World(type(DRY).from_dict({**DRY.to_dict(), **change}))
