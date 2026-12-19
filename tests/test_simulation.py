"""Quantitative tests of motion, rules, driver, environment and recordings."""
import dataclasses
import json
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from frostline import headless
from frostline.contracts import DT, GRAVITY, PHYSICS_HZ, Diagnostics
from frostline.controller import PursuitDriver
from frostline.dynamics import PARAMS, step_kart, tyre_accel
from frostline.env import NOISY, OBS_NAMES, OBS_SCALE, FrostlineEnv
from frostline.recording import Recorder, Recording, record_run, split_ticks
from frostline.scenario import GripPatch, load_scenario
from frostline.track import GATES_S, Track, harbour_circuit, wrap_angle
from frostline.world import RECOVER_SPEED, RECOVER_TICKS, SPAWN_PROGRESS, World

TRACK = harbour_circuit()
LENGTH = TRACK.length
DRY = load_scenario("dry")


@pytest.fixture(scope="module")
def dry():
    return record_run(DRY, PursuitDriver(TRACK), seed=41)


@pytest.fixture(scope="module")
def shift():
    return record_run(load_scenario("shift"), PursuitDriver(TRACK), seed=41)


def place(world, progress, lateral=0.0, turn=0.0, speed=10.0):
    """Test fixture: put the kart somewhere without touching the race rules."""
    world._x, world._y = TRACK.position_at(progress, lateral)
    p = TRACK.project(world._x, world._y)
    world._index, world._s, world._lateral, world._progress = p.index, p.s, p.lateral, progress
    world._heading, world._speed = wrap_angle(p.heading + turn), speed
    world._valid = (progress, lateral)
    world._snap = None


def drive(world, steer, demand, ticks):
    return [world.step(steer, demand) for _ in range(ticks)]


def stopping_distance(v0, mu):
    x, v = 0.0, v0
    state = (0.0, 0.0, 0.0, v0, 0.0)
    for _ in range(3000):
        x, *_, v, steer, _, _, _, _ = out = step_kart(*state, 0.0, -1.0, mu)
        state = out[:5]
        if v == 0.0:
            return x
    raise AssertionError("never stopped")


# -- dynamics ------------------------------------------------------------
@pytest.mark.parametrize("mu", [1.0, 0.5])
def test_braking_distance_matches_closed_form(mu):
    a, c, v0 = min(PARAMS.brake, mu * GRAVITY), PARAMS.drag, 18.0
    exact = math.log(1 + c * v0 * v0 / a) / (2 * c)
    assert stopping_distance(v0, mu) == pytest.approx(exact, rel=0.02)


def test_ice_lengthens_braking_materially():
    assert stopping_distance(18.0, 0.5) > 1.5 * stopping_distance(18.0, 1.0)


def test_no_creep_no_reverse_and_finite_at_rest():
    for steer in (-1.0, 0.0, 1.0):
        for demand in (0.0, -0.3, -1.0):
            out = step_kart(1.0, 2.0, 0.3, 0.0, steer, steer, demand, 1.0)
            assert out[:4] == (1.0, 2.0, 0.3, 0.0)
            assert all(math.isfinite(v) for v in out)
    w = World(DRY)
    start = w.snapshot
    end = drive(w, 0.7, 0.0, 300)[-1]
    assert (end.x, end.y, end.heading, end.speed, end.distance) == (
        start.x, start.y, start.heading, 0.0, 0.0)
    assert end.tick == 300


def test_tyre_force_respects_shared_budget():
    saturated = 0
    for mu in (0.1, 0.5, 1.0):
        for v in np.linspace(0.0, 26.0, 27):
            for steer in np.linspace(-1, 1, 9):
                for demand in np.linspace(-1, 1, 9):
                    ax, ay, sat = tyre_accel(float(v), float(steer), float(demand), mu)
                    force = math.hypot(ax, ay)
                    assert force <= mu * GRAVITY * (1 + 1e-12)
                    assert ay * steer >= 0                      # + steer pushes left
                    if sat > 1:
                        saturated += 1
                        assert force == pytest.approx(mu * GRAVITY)
    assert saturated > 500


def test_combined_demand_reduces_cornering():
    _, alone, _ = tyre_accel(12.0, 0.3, 0.0, 1.0)
    _, braking, _ = tyre_accel(12.0, 0.3, -1.0, 1.0)
    assert braking < 0.8 * alone


def test_steering_is_slew_limited():
    steer, trace = 0.0, []
    for _ in range(30):
        steer = step_kart(0, 0, 0, 5.0, steer, 1.0, 0.0, 1.0)[4]
        trace.append(steer)
    assert max(np.diff([0.0] + trace)) <= PARAMS.steer_rate * DT + 1e-12
    ticks = round(PHYSICS_HZ / PARAMS.steer_rate)
    assert trace[ticks - 1] == pytest.approx(1.0) and trace[ticks - 2] < 0.95


def test_low_grip_runs_wide_at_equal_entry_speed():
    """Constant steer wanting 0.9 g at 13 m/s, coasting, for one second."""
    v0 = 13.0
    steer = math.atan(0.9 * GRAVITY * PARAMS.wheelbase / v0 ** 2) / PARAMS.max_steer
    lateral = {}
    for mu in (1.0, 0.5):
        state = (0.0, 0.0, 0.0, v0, steer)
        for _ in range(60):
            state = step_kart(*state, steer, 0.0, mu)[:5]
        lateral[mu] = state[1]
    assert lateral[1.0] > 3.0
    assert lateral[0.5] < 0.7 * lateral[1.0]


def test_grass_slows_the_kart():
    road = grass = (0.0, 0.0, 0.0, 15.0, 0.0)
    for _ in range(60):
        road = step_kart(*road, 0.0, 1.0, 1.0, False)[:5]
        grass = step_kart(*grass, 0.0, 1.0, 1.0, True)[:5]
    assert grass[3] < road[3] - 4.0
    assert grass[3] > 5.0                                     # but it can drive out


# -- world rules ---------------------------------------------------------
def test_spawn_and_first_crossing():
    w = World(DRY)
    s = w.snapshot
    assert s.progress == pytest.approx(SPAWN_PROGRESS, abs=0.01)
    assert (s.tick, s.speed, s.lap, s.gates_passed, s.gate_tick) == (0, 0.0, 1, 0, -1)
    while not w.gate_ticks:
        s = w.step(0.0, 1.0)
    assert s.events == ("gate",)
    assert (s.gates_passed, s.lap, s.last_lap_ticks, s.lap_start_tick) == (1, 1, None, 0)


def test_gates_are_ordered_and_timed_within_one_tick(dry):
    snaps, n = dry.snapshots, len(GATES_S)
    assert len(dry.gate_ticks) == 1 + 3 * n
    for k, tick in enumerate(dry.gate_ticks):
        target = k // n * LENGTH + GATES_S[k % n]
        assert snaps[tick - 1].progress < target <= snaps[tick].progress
        assert snaps[tick].gates_passed == k + 1 and snaps[tick].gate_tick == tick


def test_laps_add_up_and_progress_is_continuous_over_the_line(dry):
    snaps = dry.snapshots
    laps = [s.last_lap_ticks for s in snaps if "lap" in s.events]
    assert len(laps) == 3 and sum(laps) == snaps[-1].elapsed_ticks
    assert snaps[-1].best_lap_ticks == min(laps)
    steps = np.diff([s.progress for s in snaps])
    assert steps.min() >= 0.0 and steps.max() < 0.5
    wraps = sum(b.s < a.s - LENGTH / 2 for a, b in zip(snaps, snaps[1:]))
    assert wraps == 4
    for s in snaps[::50]:
        assert s.progress % LENGTH == pytest.approx(s.s, abs=1e-6)


def test_oscillating_over_the_line_awards_nothing():
    w = World(DRY)
    place(w, -1.0)
    drive(w, 0.0, 0.0, 20)
    assert w.snapshot.gates_passed == 1
    for _ in range(3):                                       # back, then forward again
        place(w, w._progress, turn=math.pi)
        back = drive(w, 0.0, 0.0, 40)[-1]
        assert back.progress < 0
        place(w, w._progress)
        ahead = drive(w, 0.0, 0.0, 40)[-1]
        assert ahead.progress > 0
    assert (ahead.gates_passed, ahead.lap, ahead.last_lap_ticks) == (1, 1, None)


def test_a_full_lap_backwards_awards_nothing():
    w = World(DRY)
    driver = PursuitDriver(TRACK)
    place(w, -1.0)
    drive(w, 0.0, 0.0, 20)
    for progress in np.arange(0.0, -2 * LENGTH, -0.25):
        place(w, float(progress), turn=math.pi, speed=5.0)
        s = w.step(0.0, 0.0)
        assert s.gates_passed == 1 and s.lap == 1
    place(w, w._progress, speed=5.0)                          # turn round, regain one lap
    while w._progress < -5.0:
        s = w.step(*driver.act(w.snapshot))
        assert s.gates_passed == 1 and s.last_lap_ticks is None


def test_infield_shortcut_is_rejected():
    w = World(DRY)
    place(w, 20.0, turn=math.pi / 2, speed=15.0)              # straight across the infield
    w._next_gate, w.gate_ticks = GATES_S[1], [1]
    snaps = drive(w, 0.0, 1.0, 90)
    recover = next(s for s in snaps if "recover" in s.events)
    assert recover.progress <= 20.0 + 1e-3
    assert snaps[-1].gates_passed == 1


def test_teleport_to_other_road_earns_no_gate():
    w = World(DRY)
    place(w, 50.0)
    w._next_gate, w.gate_ticks = GATES_S[1], [1]
    w._x, w._y = TRACK.position_at(226.0)
    s = w.step(0.0, 0.0)
    assert "recover" in s.events and s.gates_passed == 1
    assert s.progress <= 50.0 + 1e-3


def test_excursion_and_recovery():
    w = World(DRY)
    snaps = drive(w, 0.0, 1.0, 1200)                         # never steers at all
    i = next(i for i, s in enumerate(snaps) if "recover" in s.events)
    before, now = snaps[i - 1], snaps[i]
    off = [s for s in snaps[:i + 1] if "offroad" in s.events]
    assert len(off) == 1 and now.excursions == 1
    assert abs(before.lateral) <= TRACK.half_width + 1.5
    assert abs(now.lateral) <= TRACK.half_width - 1.0 + 1e-6
    assert now.progress < before.progress and now.speed <= RECOVER_SPEED < before.speed
    assert now.heading == pytest.approx(TRACK.heading_at(now.s), abs=1e-6)
    assert now.elapsed_ticks == before.elapsed_ticks + 1       # the clock never stops
    locked = snaps[i + 1:i + 1 + RECOVER_TICKS]
    assert all(s.demand == 0.0 for s in locked)
    assert [s.recovering for s in locked] == [True] * (RECOVER_TICKS - 1) + [False]
    assert snaps[i + 1 + RECOVER_TICKS].demand == 1.0


def test_recovery_while_reversing_is_no_forward_teleport():
    w = World(DRY)
    place(w, 30.0, lateral=3.0, turn=math.radians(150), speed=12.0)
    previous = w._progress
    for _ in range(120):
        s = w.step(0.0, 1.0)
        assert s.progress <= previous + 1e-3
        previous = s.progress
        if "recover" in s.events:
            return
    raise AssertionError("no recovery")


def test_grazing_the_edge_counts_once():
    w = World(DRY)
    w._armed = True
    for lateral, expected in ((4.6, 1), (4.45, 1), (4.6, 1), (3.9, 1), (4.6, 2)):
        place(w, 20.0, lateral=lateral, speed=0.0)
        assert w.step(0.0, 0.0).excursions == expected


def test_timeout():
    w = World(dataclasses.replace(DRY, timeout_s=2.0))
    s = drive(w, 0.0, 0.5, 120)[-1]
    assert s.timed_out and not s.finished and s.events == ("timeout",) and s.tick == 120
    frozen = w.step(1.0, 1.0)
    assert frozen == dataclasses.replace(s, events=())


def test_finish_freezes_state_and_clock(dry):
    w = World(DRY)
    for steer, demand in dry.actions:
        s = w.step(steer, demand)
    assert s.finished and w.done and s.events == ("gate", "lap", "finish")
    assert s.lap == s.total_laps == 3
    for _ in range(100):
        assert w.step(-1.0, 1.0) == dataclasses.replace(s, events=())


def test_action_validation():
    w = World(DRY)
    for bad in (math.nan, math.inf, -math.inf):
        for action in ((bad, 0.0), (0.0, bad)):
            with pytest.raises(ValueError):
                w.step(*action)
    assert w.tick == 0
    other = World(DRY)
    for _ in range(100):
        assert w.step(5.0, 9.0) == other.step(1.0, 1.0)


def test_reset_reproduces_run_and_seed_is_kept():
    w = World(DRY, seed=7)
    first = drive(w, 0.1, 1.0, 400)
    w.reset()
    assert w.seed == 7 and drive(w, 0.1, 1.0, 400) == first


# -- driver --------------------------------------------------------------
def test_pursuit_finishes_dry_cleanly(dry):
    end = dry.snapshots[-1]
    laps = [s.last_lap_ticks / PHYSICS_HZ for s in dry.snapshots if "lap" in s.events]
    assert end.finished and end.excursions == 0
    assert all(31.0 <= t <= 54.0 for t in laps)     # target lap time on the 596 m track
    assert max(abs(s.lateral) for s in dry.snapshots) < 1.0
    home = [s.speed for s in dry.snapshots if s.s > 545.0 or s.s < 41.0]
    assert max(home) >= 19.0


def test_pursuit_is_smooth(dry):
    assert np.abs(np.diff(dry.actions[:, 0])).max() < 0.03
    straight = [a[0] for a, s in zip(dry.actions, dry.snapshots) if s.s > 575.0 or s.s < 15.0]
    assert np.abs(straight).max() < 0.02


def test_shift_costs_time_exactly_where_the_ice_is(dry, shift):
    end = shift.snapshots[-1]
    assert end.finished and end.elapsed_ticks > dry.snapshots[-1].elapsed_ticks + 3 * PHYSICS_HZ

    def widest(rec, lap, a, b):
        return max(abs(s.lateral) for s in rec.snapshots if s.lap == lap and a <= s.s < b)

    for lap in (1, 2, 3):
        crane, lighthouse = widest(shift, lap, 41, 105), widest(shift, lap, 225, 290)
        icy, clear = (crane, lighthouse) if lap < 3 else (lighthouse, crane)
        assert icy > 2.0 and clear < 1.0
    assert widest(dry, 1, 0, LENGTH) < 1.0


# -- environment -----------------------------------------------------------
def rollout(env, actions, seed):
    obs, _ = env.reset(seed=seed)
    out = [obs]
    for a in actions:
        out.append(env.step(a)[0])
    return np.array(out)


def test_env_contract():
    env = FrostlineEnv("dry", seed=3)
    with pytest.raises(RuntimeError):
        env.step([0, 0])
    obs, info = env.reset(seed=3)
    assert obs.shape == (len(OBS_NAMES),) and obs.dtype == np.float32
    rng = np.random.default_rng(0)
    for _ in range(600):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample(rng))
        assert env.observation_space.contains(obs) and math.isfinite(reward)
    assert info["tick"] == 2400 and not (terminated or truncated)
    with pytest.raises(ValueError):
        env.step([math.nan, 0.0])
    with pytest.raises(ValueError):
        env.reset(options={"grip": 1})


def test_observation_values_in_physical_units():
    env = FrostlineEnv("dry")
    env.reset()
    place(env._world, 50.0, lateral=1.5, turn=0.2, speed=13.0)
    obs = dict(zip(OBS_NAMES, env._observe() * np.array(OBS_SCALE), strict=True))
    assert obs["speed"] == pytest.approx(13.0, abs=1e-5)
    assert obs["lateral"] == pytest.approx(1.5, abs=1e-3)
    assert obs["heading_error_sin"] == pytest.approx(math.sin(0.2), abs=1e-3)
    for d in (5, 12, 24, 40):
        assert obs[f"curvature_{d}m"] == pytest.approx(TRACK.curvature_at(50.0 + d), abs=1e-4)
    assert obs["lap_progress_sin"] == pytest.approx(math.sin(2 * math.pi * 50 / LENGTH), abs=1e-4)


def test_env_holds_action_for_four_ticks_like_the_world():
    env, w = FrostlineEnv("shift"), World(load_scenario("shift"))
    env.reset()
    for i in range(300):
        action = (0.3 * math.sin(i / 9), 0.8)
        env.step(action)
        for _ in range(4):
            s = w.step(*action)
        assert env.evaluator_state()["snapshot"] == dataclasses.replace(s)


def test_termination_truncation_and_reward(dry):
    env = FrostlineEnv(DRY)
    env.reset()
    total, terminated, truncated = 0.0, False, False
    driver = PursuitDriver(TRACK)
    while not (terminated or truncated):
        snap = env.evaluator_state()["snapshot"]
        _, r, terminated, truncated, info = env.step(driver.act(snap))
        total += r
    assert terminated and not truncated
    expected = 0.1 * (3 * LENGTH - SPAWN_PROGRESS) - 0.1 * info["tick"] * DT
    assert total == pytest.approx(expected, abs=0.1)
    with pytest.raises(RuntimeError):
        env.step([0, 0])

    env = FrostlineEnv(dataclasses.replace(DRY, timeout_s=1.0))
    env.reset()
    for _ in range(15):
        _, r, terminated, truncated, _ = env.step([0.0, 0.0])
        assert r == pytest.approx(-0.1 * 4 * DT)
    assert truncated and not terminated


def test_no_reward_for_regained_progress():
    env = FrostlineEnv(DRY)
    env.reset()
    w = env._world
    rewards, regained = [], 0.0
    for _ in range(400):
        mark, progress = w.high_water, w._progress
        _, r, *_ = env.step([0.0, 1.0])
        if w._progress <= mark and w.high_water == mark:
            assert r == pytest.approx(-0.1 * 4 * DT)
            regained += max(w._progress - progress, 0.0)
        rewards.append(r)
    assert regained > 10.0 and w._excursions >= 2
    paid = sum(rewards) + 0.1 * w.tick * DT
    assert paid == pytest.approx(0.1 * (w.high_water - SPAWN_PROGRESS), abs=2e-3)


# -- leakage -----------------------------------------------------------------
def test_hidden_grip_change_is_invisible_until_physics_diverge(dry):
    """Near-zero grip waits at the lighthouse; noisy sensors, same actions."""
    patch = GripPatch("loud", 228.0, 284.0, 0.05, (1, 2, 3))
    plain = dataclasses.replace(DRY, obs_noise=0.02)
    loud = dataclasses.replace(plain, patches=(patch,))
    actions = dry.actions[::4][:400]
    envs = [FrostlineEnv(s) for s in (plain, loud)]
    first = [e.reset(seed=5) for e in envs]
    assert np.array_equal(first[0][0], first[1][0]) and first[0][1] == first[1][1]
    diverged_at = None
    for i, a in enumerate(actions):
        (oa, *ra), (ob, *rb) = (e.step(a) for e in envs)
        sa, sb = (e.evaluator_state()["snapshot"] for e in envs)
        if sa == sb:
            assert diverged_at is None
            assert np.array_equal(oa, ob) and ra == rb
        elif diverged_at is None:
            diverged_at = i
            assert patch.covers(sb.s)
            assert not np.array_equal(oa, ob)
    assert diverged_at is not None and diverged_at > 100


def test_observation_is_a_function_of_motion_not_grip():
    obs, mus = [], []
    for mu in (1.0, 0.05):
        env = FrostlineEnv(dataclasses.replace(DRY, base_mu=mu))
        env.reset(seed=1)
        place(env._world, 60.0, speed=8.0)
        env.step([0.0, 0.0])                                  # coasting asks nothing of the tyres
        obs.append(env._observe())
        mus.append(env.evaluator_state()["mu"])
    assert mus == [1.0, 0.05] and np.array_equal(*obs)


def test_public_outputs_name_no_private_truth(shift):
    env = FrostlineEnv("shift")
    _, info = env.reset()
    public = set(info) | set(OBS_NAMES) | {f.name for f in dataclasses.fields(shift.snapshots[0])}
    private = {f.name for f in dataclasses.fields(Diagnostics)}
    assert not public & (private | {"patches", "grip", "scenario", "seed", "ghost"})
    assert all(isinstance(v, (int, float, tuple)) for v in info.values())


def test_noise_is_seeded_and_touches_sensors_only(dry):
    noisy = dataclasses.replace(DRY, obs_noise=0.05)
    actions = dry.actions[::4][:100]
    clean = rollout(FrostlineEnv(DRY), actions, 1)
    a, b, c = (rollout(FrostlineEnv(noisy), actions, seed) for seed in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    still = [i for i in range(len(OBS_NAMES)) if i not in NOISY]
    assert np.array_equal(a[:, still], clean[:, still])
    assert np.std((a - clean)[10:, NOISY[1]]) == pytest.approx(0.05, rel=0.3)


def test_cosmetic_stream_does_not_disturb_noise(dry):
    noisy = dataclasses.replace(DRY, obs_noise=0.05)
    e1, e2 = FrostlineEnv(noisy), FrostlineEnv(noisy)
    e1.reset(seed=4), e2.reset(seed=4)
    for a in dry.actions[:40]:
        e2.cosmetic_rng.random(17)
        assert np.array_equal(e1.step(a)[0], e2.step(a)[0])


# -- recordings ----------------------------------------------------------------
def test_recording_round_trip(shift, tmp_path):
    shift.save(tmp_path / "run")
    back = Recording.load(tmp_path / "run")
    assert back.snapshots == shift.snapshots
    assert np.array_equal(back.actions, shift.actions) and back.actions.dtype == np.float64
    for name in ("scenario", "seed", "driver", "assisted", "track_hash", "scenario_hash",
                 "version", "dt", "gate_ticks", "params"):
        assert getattr(back, name) == getattr(shift, name)
    assert back.driver == "pursuit" and back.verify() == 0.0
    assert b"pickle" not in (tmp_path / "run" / "run.json").read_bytes()


def test_snapshot_indexing(dry):
    assert len(dry.snapshots) == len(dry.actions) + 1
    assert all(s.tick == i for i, s in enumerate(dry.snapshots))
    assert dry.snapshot_at(-5) is dry.snapshots[0]
    assert dry.snapshot_at(77).tick == 77
    assert dry.snapshot_at(10**9) is dry.snapshots[-1]


def test_verify_detects_tampering(dry):
    def altered(**kw):
        return dataclasses.replace(dry, **kw)

    snaps = list(dry.snapshots)
    snaps[900] = dataclasses.replace(snaps[900], x=snaps[900].x + 0.01)
    assert altered(snapshots=snaps).verify() == pytest.approx(0.01)
    actions = dry.actions.copy()
    actions[300, 0] += 0.05
    assert altered(actions=actions).verify() > 1e-3
    assert altered(gate_ticks=dry.gate_ticks[:-1]).verify() == math.inf
    assert altered(snapshots=dry.snapshots[:-1]).verify() == math.inf


def test_incompatible_recordings_are_rejected(dry, shift):
    dry.check_compatible(TRACK, DRY)
    with pytest.raises(ValueError, match="scenario"):
        dry.check_compatible(TRACK, shift.scenario)
    with pytest.raises(ValueError, match="track"):
        dry.check_compatible(Track(width=8.0), DRY)


def test_splits_use_lap_and_gate(dry, shift):
    assert split_ticks(shift.snapshots[0], dry) is None
    for snap in shift.snapshots[::97]:
        if snap.gates_passed:
            k = snap.gates_passed - 1
            assert split_ticks(snap, dry) == shift.gate_ticks[k] - dry.gate_ticks[k]
    assert split_ticks(shift.snapshots[-1], dry) > 0
    assert split_ticks(dry.snapshots[-1], shift) < 0
    short = dataclasses.replace(dry, gate_ticks=dry.gate_ticks[:3])
    assert split_ticks(shift.snapshots[-1], short) is None


def test_recorder_guards(dry):
    w = World(DRY)
    rec = Recorder(w, "human")
    rec.assisted = True
    s = w.step(0.0, 1.0)
    rec.append(0.0, 1.0, s)
    with pytest.raises(ValueError):
        rec.append(0.0, 1.0, s)
    with pytest.raises(ValueError):
        Recorder(w, "late")
    run = rec.finish()
    assert run.assisted and run.driver == "human" and run.verify() == 0.0


# -- commands and isolation -------------------------------------------------------
def test_run_and_verify_commands(tmp_path, capsys):
    out = tmp_path / "base"
    args = SimpleNamespace(scenario="dry", seed=41, driver="pursuit", record=str(out))
    assert headless.run_command(args) == 0
    assert "lap 3" in capsys.readouterr().out
    assert headless.verify_command(SimpleNamespace(run=str(out))) == 0
    assert "OK" in capsys.readouterr().out

    rec = Recording.load(out)
    rec.actions[500, 1] = -1.0
    rec.save(out)
    assert headless.verify_command(SimpleNamespace(run=str(out))) == 1
    meta = json.loads((out / "run.json").read_text())
    meta["scenario"]["base_mu"] = 0.4
    (out / "run.json").write_text(json.dumps(meta))
    assert headless.verify_command(SimpleNamespace(run=str(out))) == 1
    assert headless.verify_command(SimpleNamespace(run=str(tmp_path / "none"))) == 1


def test_bench_command(capsys):
    args = SimpleNamespace(scenario="dry", seed=1, steps=2000, no_render=True)
    assert headless.bench_command(args) == 0
    assert "decisions/s" in capsys.readouterr().out


def test_simulation_never_imports_presentation():
    code = ("import sys, frostline.env, frostline.headless, frostline.recording;"
            "bad = [m for m in sys.modules if m.split('.')[0] == 'pygame'"
            " or m.startswith(('frostline.render', 'frostline.app'))];"
            "sys.exit(str(bad) if bad else 0)")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("recover_s", [1.0, 6.0])
def test_recovery_lock_follows_the_scenario(recover_s):
    """The cost of a crash is set per scenario through Scenario.recover_s."""
    import dataclasses
    w = World(dataclasses.replace(DRY, recover_s=recover_s))
    snaps = drive(w, 0.0, 1.0, 1200)
    i = next(i for i, s in enumerate(snaps) if "recover" in s.events)
    ticks = round(recover_s * 60)
    locked = snaps[i + 1:i + 1 + ticks]
    assert [s.recovering for s in locked] == [True] * (ticks - 1) + [False]
    assert snaps[i + 1 + ticks].demand == 1.0


def test_recover_s_at_its_default_keeps_old_hashes():
    import dataclasses
    assert dataclasses.replace(DRY, recover_s=3.0).hash == DRY.hash
    assert dataclasses.replace(DRY, recover_s=1.0).hash != DRY.hash
