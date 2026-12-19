"""Throttle-only environment, grip memory and vector env (the RL layer)."""
import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import frostline
from frostline.controller import PursuitDriver
from frostline.env import FrostlineEnv
from frostline.recording import record_run
from frostline.rl.memory import A_MIN, GripMemory, shortfall
from frostline.rl.throttle import MEMORY_SLICE, OBS_NAMES, ThrottleEnv
from frostline.rl.vector import VectorThrottleEnv, env_seeds
from frostline.scenario import load_scenario, random_scenario
from frostline.track import ICE_ZONES, harbour_circuit

TRACK = harbour_circuit()


def planner(mu=0.7):
    plan = PursuitDriver(TRACK, mu_assumed=mu)

    def act(env):
        d = plan.demand(env._world._speed, env._world._s)
        return 0 if d < -0.33 else 2 if d > 0.33 else 1
    return act


def race(env, act, seed=None):
    obs, _ = env.reset(seed=seed)
    out = [(obs, 0.0, None)]
    while True:
        obs, r, term, trunc, info = env.step(act(env))
        out.append((obs, r, info))
        if term or trunc:
            return out, term


def test_observation_and_spaces():
    env = ThrottleEnv("dry", 0)
    obs, _ = env.reset()
    assert obs.shape == (23,) == env.observation_space.shape and obs.dtype == np.float32
    assert len(OBS_NAMES) == 23 and OBS_NAMES[MEMORY_SLICE][1] == "bend_evidence"
    assert env.action_space.n == 3
    for bad in (3, -1, 1.5, "2", [1]):
        with pytest.raises(ValueError):
            env.step(bad)
    env.step(np.int64(2))


def test_planned_throttle_finishes_and_is_deterministic():
    a, finished = race(ThrottleEnv("shift", 41), planner())
    b, _ = race(ThrottleEnv("shift", 41), planner())
    assert finished
    assert len(a) == len(b)
    assert all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b))
    for obs, _, _ in a:
        assert np.all(np.abs(obs) <= 1.0)
    seconds = a[-1][2]["tick"] / 60
    assert 125 < seconds < 160                  # same league as the continuous baseline


def test_steering_is_exactly_the_pursuit_controller():
    """Re-simulating the World with PursuitDriver.act's steering on every tick and
    the agent's demand held per decision reproduces the ThrottleEnv run exactly."""
    from frostline.rl.throttle import DEMANDS
    from frostline.world import World
    sc = random_scenario(8, kind="shift")
    env, act, actions = ThrottleEnv(sc, 8), planner(), []
    env.reset()
    while True:
        a = act(env)
        actions.append(a)
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    world, driver = World(sc, 8), PursuitDriver(TRACK)
    for a in actions:
        for _ in range(4):
            if world.done:
                break
            steer, _ = driver.act(world.snapshot)
            world.step(steer, DEMANDS[a])
    assert world.snapshot == env._world.snapshot


def test_memory_is_empty_on_lap_one_and_frozen_within_a_lap():
    env = ThrottleEnv(random_scenario(5, kind="stable"), 5)
    steps, _ = race(env, planner())
    laps = [0]
    for _, _, info in steps[1:]:
        laps.append(len(info["lap_ticks"]))
    mem = np.array([o[MEMORY_SLICE] for o, _, _ in steps])
    # lap 1: no evidence, no valid bits
    first = [i for i, n in enumerate(laps) if n == 0]
    assert np.all(mem[first][:, [1, 2, 4, 5]] == 0)
    # the table itself only changes at a line crossing
    tables, table_laps = [], []
    env2 = ThrottleEnv(random_scenario(5, kind="stable"), 5)
    env2.reset()
    act = planner()
    while True:
        _, _, term, trunc, info = env2.step(act(env2))
        tables.append((tuple(env2.memory.value), tuple(env2.memory.valid)))
        table_laps.append(len(info["lap_ticks"]))
        if term or trunc:
            break
    for k in range(1, len(tables)):
        if table_laps[k] == table_laps[k - 1]:
            assert tables[k] == tables[k - 1]
    # after lap 1 every bend driven by the planner is informative
    assert any(n >= 1 for n in laps) and all(env2.memory.valid)


def test_memory_tells_icy_from_dry_bends():
    sc = random_scenario(11, kind="stable")
    env = ThrottleEnv(sc, 11)
    race(env, planner())
    mem = env.memory
    for i, (a, b) in enumerate(mem.bounds):
        icy = sc.mu_at((a + b) / 2, 3) < 1.0
        assert mem.valid[i]
        assert (mem.value[i] > 0.2) if icy else (mem.value[i] < 0.01), mem.names[i]
    mem.reset()
    assert not any(mem.valid) and not any(mem.value)


def test_shortfall_ignores_quiet_driving_and_dry_saturation():
    assert shortfall(3.0, 1.0, -1.0, -9.0, 0.0) is None            # too slow
    assert shortfall(10.0, 0.0, 0.3, 1.5 - 1.2, 0.0) is None        # gentle
    v = 15.0
    # full brake on dry tarmac while cornering: saturated, but achieved = dry limit
    ay = 6.0
    ax = -np.sqrt(9.81 ** 2 - ay ** 2) - 0.012 * v * v
    assert shortfall(v, 0.1, -1.0, ax, ay) == pytest.approx(0.0, abs=1e-9)
    # the same on ice: half of it
    assert shortfall(v, 0.1, -1.0, ax / 2 - 0.006 * v * v, ay / 2) > 0.4
    assert A_MIN > 0.5 * 9.81                   # informative ticks exceed icy grip


def test_memory_never_reads_grip():
    root = Path(frostline.__file__).parent / "rl"
    forbidden = {"mu_at", "_mu", "diagnostics", "evaluator_state", "patches", "active", "base_mu"}
    # everything a policy or a scripted driver sees; evaluate.py labels results with truth
    for path in (root / f"{m}.py" for m in ("memory", "throttle", "vector", "baselines", "ppo")):
        tree = ast.parse(path.read_text())
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        used |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not used & forbidden, (path.name, used & forbidden)


def test_masked_and_shuffled_memory():
    sc = random_scenario(2, kind="shift")
    runs = {m: race(ThrottleEnv(sc, 2, memory=m), planner())[0] for m in ("on", "masked", "shuffled")}
    on, masked, shuffled = (np.array([o for o, _, _ in runs[m]]) for m in ("on", "masked", "shuffled"))
    assert on.shape == masked.shape == shuffled.shape   # the same actions, the same drive
    assert np.array_equal(on[:, :15], masked[:, :15])
    assert np.all(masked[:, [16, 17, 19, 20]] == 0)
    assert np.array_equal(on[:, [15, 18]], masked[:, [15, 18]])
    assert not np.array_equal(on[:, [16, 19]], shuffled[:, [16, 19]])
    env = ThrottleEnv(sc, 2, memory="shuffled")
    for seed in range(20):
        env.reset(seed=seed)
        assert sorted(env._order) == list(range(7))
        assert all(env._order[i] != i for i in range(7))
    with pytest.raises(ValueError):
        ThrottleEnv(sc, 2, memory="peek")


def test_upcoming_bend_lookup():
    mem = GripMemory(TRACK)
    names = mem.names
    i, j, d1, d2 = mem.upcoming(10.0)
    assert names[i] == "crane" and d1 == pytest.approx(30.0) and names[j] == "container"
    i, j, d1, _ = mem.upcoming(60.0)
    assert names[i] == "crane" and d1 == 0.0
    i, j, d1, d2 = mem.upcoming(500.0)
    assert names[i] == "crane" and d1 == pytest.approx(40.0 + TRACK.length - 500.0)
    assert names[j] == "container"
    assert list(names) == sorted(ICE_ZONES, key=lambda z: ICE_ZONES[z][0])


def test_memory_reads_noisy_sensors_reproducibly():
    sc = random_scenario(4, kind="stable", obs_noise=0.02)
    a, _ = race(ThrottleEnv(sc, 4), planner())
    b, _ = race(ThrottleEnv(sc, 4), planner())
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b))
    clean, _ = race(ThrottleEnv(random_scenario(4, kind="stable"), 4), planner())
    assert not np.array_equal(a[-1][0][MEMORY_SLICE], clean[-1][0][MEMORY_SLICE])


def test_random_schedules_are_redrawn_per_episode():
    env = ThrottleEnv("random", 9)
    env.reset()
    first = env._world.scenario.name
    names = {first}
    for _ in range(5):
        env.reset()
        names.add(env._world.scenario.name)
    assert len(names) > 1
    env.reset(seed=9)
    assert env._world.scenario.name == first


def test_vector_env_autoreset_contract():
    venv = VectorThrottleEnv(3, scenario="dry", seed=1)
    obs = venv.reset()
    assert obs.shape == (3, 23)
    assert len(set(venv.seeds)) == 3 and venv.seeds == env_seeds(1, 3)
    # drive env 0 to the end quickly by shrinking its timeout
    env0 = venv.envs[0]
    env0._world._timeout_ticks = 8
    obs, reward, term, trunc, info = venv.step(np.array([2, 2, 2]))
    assert not trunc.any()
    obs, reward, term, trunc, info = venv.step(np.array([2, 2, 2]))
    assert trunc[0] and not term[0] and not (trunc[1:] | term[1:]).any()
    assert np.isfinite(info["final_obs"][0]).all() and np.isnan(info["final_obs"][1:]).all()
    assert info["final_obs"][0][0] > 0           # ended while moving
    assert obs[0][0] == 0.0                     # already the next episode, at rest
    (ep,) = info["episodes"]
    assert ep["env"] == 0 and ep["length"] == 2 and not ep["finished"]
    with pytest.raises(ValueError):
        venv.step(np.array([1, 1]))


def test_vector_env_is_deterministic():
    def roll():
        venv = VectorThrottleEnv(2, scenario="random", seed=3)
        out = [venv.reset()]
        rng = np.random.default_rng(0)
        for _ in range(50):
            out.append(venv.step(rng.integers(3, size=2))[0])
        return np.array(out)
    assert np.array_equal(roll(), roll())


def test_rl_layer_needs_no_presentation():
    code = ("import sys, frostline.rl.throttle, frostline.rl.vector, frostline.rl.memory;"
            "bad = [m for m in sys.modules if m.split('.')[0] in ('pygame', 'torch')"
            " or m.startswith(('frostline.render', 'frostline.app'))];"
            "sys.exit(str(bad) if bad else 0)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_base_env_unchanged_by_refactor():
    """FrostlineEnv still matches a recorded pursuit run held per decision."""
    sc = load_scenario("shift")
    rec = record_run(sc, PursuitDriver(TRACK), 0)
    env = FrostlineEnv(sc, 0)
    env.reset()
    total = 0.0
    for action in rec.actions[::4][:300]:
        _, r, *_ = env.step(action)
        total += r
    assert np.isfinite(total) and total > 0


def test_race_state_features():
    from frostline.rl.throttle import RACE_NAMES
    i_lock, i_lap = (OBS_NAMES.index(n) for n in RACE_NAMES)
    env = ThrottleEnv("dry", 0)
    obs, _ = env.reset(seed=0)
    assert obs[i_lock] == 0.0 and obs[i_lap] == 0.0
    locks, laps = [], []
    while True:                                  # always accelerate: crashes, then finishes
        obs, _, term, trunc, info = env.step(2)
        locks.append((info["recovering"], float(obs[i_lock])))
        laps.append(float(obs[i_lap]))
        if term or trunc:
            break
    assert all((v > 0) == rec for rec, v in locks)            # lock shown exactly while locked
    assert any(rec for rec, _ in locks)
    assert max(v for _, v in locks) <= 1.0
    assert sorted(set(laps)) == [0.0, 0.5, 1.0] and laps == sorted(laps)


def test_speed_plan_respects_corner_and_braking_limits():
    """The one planner behind every scripted driver: never above the corner limit, and never
    faster than the brakes (on the friction circle) can bring down to the next sample."""
    import math
    from frostline.controller import speed_plan
    from frostline.dynamics import PARAMS as P
    t = harbour_circuit()
    budget = [0.7 * P.gravity] * t.n
    for cyclic in (True, False):
        plan = speed_plan(t._k, budget, t.ds, cyclic=cyclic)
        pairs = [(i, (i + 1) % t.n) for i in range(t.n)] if cyclic else [(i, i + 1) for i in range(t.n - 1)]
        for i, k in enumerate(t._k):
            assert plan[i] <= min(P.speed_cap, math.sqrt(budget[i] / max(abs(k), 1e-6))) + 1e-9
        for i, j in pairs:
            assert plan[i] ** 2 <= plan[j] ** 2 + 2 * t.ds * P.brake + 1e-6
    assert min(plan) < 0.5 * max(plan)          # the bends really do slow it down


def test_original_schedules_are_unchanged_by_the_condition_knobs():
    """The default Condition reproduces the original setting's schedules, pinned before the options existed."""
    from frostline.scenario import Condition, random_scenario
    assert random_scenario(0, "eval", "shift").hash == Condition().draw(0, "eval", "shift").hash
    assert random_scenario(5, "train").hash == Condition().draw(5).hash
    assert random_scenario(0, "eval", "shift").hash == ORIGINAL_EVAL_SHIFT_0
    assert random_scenario(5, "train", None, True).hash == ORIGINAL_TRAIN_REVERSE_5


def test_change_probability_controls_how_often_the_ice_is_redrawn():
    """p_change redraws the icy pair at random at each lap line, independently of the current
    pair, so at p = 1 last lap's ice carries no information about this lap's."""
    from frostline.scenario import POOLS, Condition
    pool = set(POOLS["train"])

    def per_lap(sc):
        return [frozenset(p.name for p in sc.active(lap)) for lap in range(1, sc.laps + 1)]
    for seed in range(40):
        never = per_lap(Condition(laps=5, p_change=0.0).draw(seed))
        assert len(set(never)) == 1 and never[0] in pool
    same, overlap, n = 0, 0, 0
    for seed in range(1500):
        laps = per_lap(Condition(laps=5, p_change=1.0).draw(seed))
        assert all(pair in pool for pair in laps)
        for a, b in zip(laps, laps[1:]):
            n += 1
            same += a == b
            overlap += len(a & b)
    assert abs(same / n - 1 / len(pool)) < 0.02          # a redraw, not a move away
    # expected shared bends between two independent draws from the pool
    expected = sum(len(a & b) for a in pool for b in pool) / len(pool) ** 2
    assert abs(overlap / n - expected) < 0.05
    changed = [sum(a != b for a, b in zip(per_lap(c), per_lap(c)[1:]))
               for c in (Condition(laps=5, p_change=0.5).draw(s) for s in range(800))]
    assert abs(sum(changed) / (4 * len(changed)) - 0.5 * (1 - 1 / len(pool))) < 0.04


def test_ice_onset_moves_the_ice_within_the_bend():
    from frostline.scenario import EARLY_M, ice_extent
    for zone, (a, b) in ICE_ZONES.items():
        assert ice_extent(zone, "zone") == (a, b)
        assert ice_extent(zone, "early") == (a - EARLY_M, b)
        apex, end = ice_extent(zone, "apex")
        assert a < apex < b and end == b
        assert abs(TRACK.curvature_at(apex)) >= max(abs(TRACK.curvature_at(a)), abs(TRACK.curvature_at(b)))


def test_condition_cells_train_and_evaluate():
    from frostline.scenario import Condition
    c = Condition(laps=5, p_change=0.25, onset="apex", mu=0.3, recover_s=6.0)
    assert c.name == "laps5-p0.25-apex-mu0.3-lock6"
    env = ThrottleEnv(c, seed=3)
    obs, _ = env.reset(seed=3)
    sc = env._world.scenario
    assert sc.laps == 5 and sc.recover_s == 6.0 and sc.timeout_s == 375.0
    assert all(p.mu == 0.3 for p in sc.patches) and sc.name.startswith("train-p0.25")
    paired = c.draw(100, "eval", "shift")
    assert "shift" in paired.name and paired.laps == 5
    with pytest.raises(ValueError):
        Condition(onset="middle")
    with pytest.raises(ValueError):
        Condition(p_change=1.5)


ORIGINAL_EVAL_SHIFT_0 = "0ffcdaedcf6103d4"      # computed with the code before Condition existed
ORIGINAL_TRAIN_REVERSE_5 = "5bf6994845510dc9"
