"""Evaluation harness and scripted throttle baselines."""
import numpy as np
import pytest

from frostline.rl.baselines import MemoryPlanThrottle, PlanThrottle
from frostline.rl.evaluate import evaluate, run_race
from frostline.scenario import random_scenario
from frostline.track import harbour_circuit

TRACK = harbour_circuit()


@pytest.fixture(scope="module")
def baseline_eval():
    return evaluate(lambda: PlanThrottle(TRACK), seeds=(100,))


def test_four_races_per_seed_and_two_pairs(baseline_eval):
    races, pairs = baseline_eval["races"], baseline_eval["pairs"]
    assert len(races) == 4 and len(pairs) == 2
    assert {(r["kind"], r["reverse"]) for r in races} == {(k, rv) for k in ("stable", "shift") for rv in (False, True)}
    assert all(r["scenario"].startswith("eval-") for r in races)
    for p in pairs:
        assert len(p["newly_icy"]) == 2 and len(p["thawed"]) == 2
        assert not set(p["newly_icy"]) & set(p["thawed"])
    fwd, rev = pairs
    assert fwd["newly_icy"] == rev["thawed"] and fwd["thawed"] == rev["newly_icy"]   # counterbalanced


def test_pairs_share_the_first_laps_exactly(baseline_eval):
    races = baseline_eval["races"]
    for reverse in (False, True):
        stable, shift = (next(r for r in races if r["kind"] == k and r["reverse"] == reverse)
                         for k in ("stable", "shift"))
        assert stable["lap_seconds"][:2] == shift["lap_seconds"][:2]
        rows = [(b["sector_s"], b["approach_speed"]) for b in stable["bends"] if b["lap"] < 3]
        assert rows == [(b["sector_s"], b["approach_speed"]) for b in shift["bends"] if b["lap"] < 3]


def test_race_metrics_are_consistent(baseline_eval):
    for r in baseline_eval["races"]:
        assert r["finished"] and not r["timed_out"]
        assert sum(r["lap_seconds"]) == pytest.approx(r["seconds"], abs=1e-9)
        assert len(r["bends"]) == 3 * 7
        lap1 = [b for b in r["bends"] if b["lap"] == 1]
        assert all(b["valid"] is False for b in lap1)           # nothing remembered yet
        assert all(b["sector_s"] > 0 and b["approach_speed"] > 0 for b in r["bends"])
        icy3 = {b["bend"] for b in r["bends"] if b["lap"] == 3 and b["icy"]}
        assert len(icy3) == 2


def test_masked_memory_driver_is_exactly_the_baseline():
    sc = random_scenario(102, "eval", "shift")
    _, a, _ = run_race(PlanThrottle(TRACK), sc, 102, record=True)
    _, b, _ = run_race(MemoryPlanThrottle(TRACK), sc, 102, "masked", record=True)
    assert np.array_equal(a.actions, b.actions)


def test_memory_driver_uses_memory_and_pays_for_stale_evidence():
    stable = random_scenario(104, "eval", "stable")
    shift = random_scenario(104, "eval", "shift")
    on_s, _, _ = run_race(MemoryPlanThrottle(TRACK), stable, 104)
    off_s, _, _ = run_race(MemoryPlanThrottle(TRACK), stable, 104, "masked")
    on_x, _, _ = run_race(MemoryPlanThrottle(TRACK), shift, 104)
    assert on_s.seconds < off_s.seconds - 3          # persistent ice: memory pays
    assert on_x.recoveries > on_s.recoveries          # moved ice: stale memory crashes


def test_throttle_recordings_replay_exactly():
    sc = random_scenario(105, "eval", "shift")
    race, rec, tables = run_race(MemoryPlanThrottle(TRACK), sc, 105, record=True)
    assert rec.verify(TRACK) == 0.0
    assert len(tables) == 4 and not any(tables[0][1]) and all(tables[1][1])


def test_continuous_demand_only_through_step_demand():
    from frostline.rl.throttle import ThrottleEnv
    env = ThrottleEnv("dry", 0)
    env.reset()
    with pytest.raises(ValueError):
        env.step(0.5)
    env.step_demand(0.5)


def test_oracle_reads_the_schedule_and_beats_the_memory_plan():
    from frostline.rl.baselines import MemoryPlanThrottle
    from frostline.rl.oracle import OracleThrottle
    from frostline.scenario import random_scenario
    from frostline.track import harbour_circuit
    track = harbour_circuit()
    with pytest.raises(RuntimeError):
        OracleThrottle(track).reset()                       # never drives without the schedule
    sc = random_scenario(100, "eval", "shift")
    oracle = run_race(OracleThrottle(track, outside=0.70), sc, 100)[0]
    memory = run_race(MemoryPlanThrottle(track), sc, 100)[0]
    assert oracle.finished and oracle.recoveries == 0
    assert oracle.seconds < memory.seconds - 5               # memory plan crashes on the moved ice
    assert "ORACLE" in OracleThrottle(track).name


def test_trust_plan_spans_the_baseline_and_the_memory_plan():
    """The hand-tuned drivers' endpoints are the existing scripted drivers, exactly; reacting to
    felt ice recovers most of what stale memory costs."""
    from frostline.rl.baselines import MemoryPlanThrottle, PlanThrottle, TrustPlanThrottle
    from frostline.scenario import random_scenario
    sc = random_scenario(100, "eval", "shift")
    t = harbour_circuit()
    secs = lambda a: run_race(a, sc, 100)[0].seconds
    assert secs(TrustPlanThrottle(t, 0.93, 0.465)) == secs(MemoryPlanThrottle(t))
    assert secs(TrustPlanThrottle(t, 0.70, 0.70)) == secs(PlanThrottle(t))
    react = run_race(TrustPlanThrottle(t, 0.93, 0.465, react=True), sc, 100)[0]
    assert react.seconds < secs(MemoryPlanThrottle(t)) - 5 and react.recoveries == 0


@pytest.mark.parametrize("shortfall, ticks", [(0.7, 2), (0.3, 2), (0.5, 1)])
def test_reacting_driver_plans_for_the_grip_it_feels(shortfall, ticks):
    """Felt ice is replanned at MARGIN x (1 - shortfall), from telemetry alone, after
    react_ticks informative decisions in a row above the threshold."""
    from types import SimpleNamespace
    from frostline.dynamics import PARAMS as P
    from frostline.env import OBS_NAMES as BASE, OBS_SCALE
    from frostline.rl.baselines import MARGIN, TrustPlanThrottle
    from frostline.rl.throttle import OBS_NAMES
    from frostline.track import ICE_ZONES
    t = harbour_circuit()
    d = TrustPlanThrottle(t, 1.0, 0.465, react=True, react_ticks=ticks, react_shortfall=0.2)
    d.reset()
    scale = dict(zip(BASE, OBS_SCALE))
    v = 15.0
    obs = np.zeros(len(OBS_NAMES), np.float32)
    obs[OBS_NAMES.index("speed")] = v / scale["speed"]
    obs[OBS_NAMES.index("applied_demand")] = -1.0          # full braking: 9 m/s^2 commanded
    obs[OBS_NAMES.index("accel_long")] = (-P.brake * (1 - shortfall) - P.drag * v * v) / scale["accel_long"]
    a, b = ICE_ZONES["slipway"]
    snap = SimpleNamespace(s=(a + b) / 2, offroad=False, recovering=False, lap=2)
    bend = d.zones.bend_at(snap.s)
    for k in range(ticks):
        assert bend not in d._felt
        d._sense(obs, snap)
    assert d._felt[bend] == pytest.approx(min(0.70, MARGIN * (1 - shortfall)), abs=1e-3)
