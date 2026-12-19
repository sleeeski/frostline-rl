"""Random grip schedules, the price of crashing, and aids for human play."""
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest

from frostline.app import Keyboard, Session
from frostline.contracts import GRAVITY, MAX_STEER, WHEELBASE, FrameContext
from frostline.controller import PursuitDriver
from frostline.env import FrostlineEnv
from frostline.recording import Recording, record_run
from frostline.scenario import HELD_OUT, POOLS, load_scenario, random_scenario
from frostline.track import ICE_ZONES, harbour_circuit

TRACK = harbour_circuit()


def icy(sc, lap):
    return frozenset(p.name for p in sc.active(lap))


# -- schedules -------------------------------------------------------------------

def test_schedules_are_reproducible_and_vary():
    assert random_scenario(5) == random_scenario(5)
    assert len({random_scenario(i).patches for i in range(60)}) > 30
    assert {random_scenario(i).name.split("-")[1] for i in range(20)} == {"stable", "shift"}


@pytest.mark.parametrize("split", ["train", "eval"])
def test_stable_and_shift_are_matched_pairs(split):
    for seed in range(40):
        stable, shift, back = (random_scenario(seed, split, k, r) for k, r in
                               (("stable", False), ("shift", False), ("shift", True)))
        assert icy(stable, 1) == icy(stable, 2) == icy(stable, 3) == icy(shift, 1) == icy(shift, 2)
        assert len(icy(shift, 3)) == 2 and not icy(shift, 3) & icy(shift, 1)
        assert (icy(back, 1), icy(back, 3)) == (icy(shift, 3), icy(shift, 1))


def test_held_out_ice_never_appears_in_training():
    assert not set(POOLS["train"]) & set(POOLS["eval"])
    assert frozenset().union(*POOLS["train"]) == set(ICE_ZONES) == frozenset().union(*HELD_OUT)
    for seed in range(300):
        for lap in (1, 2, 3):
            assert icy(random_scenario(seed, "train"), lap) not in HELD_OUT
            assert icy(random_scenario(seed, "eval"), lap) in HELD_OUT


def test_env_draws_a_new_schedule_each_episode_and_reseeds():
    def schedules(seed):
        env = FrostlineEnv("random", seed=seed)
        env.reset(seed=seed)
        out = [env.evaluator_state()["scenario"]]
        for _ in range(6):
            env.reset()
            out.append(env.evaluator_state()["scenario"])
        return out
    assert schedules(3) == schedules(3) != schedules(4)
    assert len({s.patches for s in schedules(3)}) > 3
    a, b = FrostlineEnv("random", seed=1), FrostlineEnv("random", seed=2)
    (oa, ia), (ob, ib) = a.reset(), b.reset()
    assert np.array_equal(oa, ob) and ia == ib                 # the draw itself is not observable


def test_schedule_names_and_recordings(tmp_path):
    assert load_scenario("eval-shift", 7) == random_scenario(7, "eval", "shift")
    with pytest.raises(ValueError):
        load_scenario("random-nonsense", 1)
    rec = record_run(load_scenario("random", 9), PursuitDriver(TRACK), 9)
    assert rec.snapshots[-1].finished
    rec.save(tmp_path / "r")
    assert Recording.load(tmp_path / "r").verify() == 0.0


def test_every_ice_zone_matters():
    """Each zone costs the same careful driver a noticeable, similar time."""
    from frostline.scenario import GripPatch, Scenario
    dry = record_run(Scenario("d"), PursuitDriver(TRACK)).snapshots[-1].elapsed_ticks
    for name, (a, b) in ICE_ZONES.items():
        run = record_run(Scenario(name, patches=(GripPatch(name, a, b, 0.5, (2,)),)), PursuitDriver(TRACK))
        assert 1.0 < (run.snapshots[-1].elapsed_ticks - dry) / 60 < 3.0


def test_adapting_beats_crashing_through():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "belief_study", Path(__file__).parents[1] / "scripts" / "belief_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = mod.study(range(3))
    for kind in ("stable", "shift"):
        assert r["ignores the ice"][kind][0] > r["knows the truth"][kind][0] + 10
        assert r["ignores the ice"][kind][0] > r["pursuit"][kind][0]
    assert r["remembers lap 1"]["stable"][0] == r["knows the truth"]["stable"][0]
    assert r["remembers lap 1"]["shift"][0] > r["knows the truth"]["shift"][0] + 5


# -- steering ----------------------------------------------------------------------

def test_held_key_asks_for_a_sane_turn_at_speed():
    k = Keyboard()
    for v in (3.0, 8.0, 12.0, 20.0):
        k.steer = 0.0
        for _ in range(60):
            steer, _ = k.act(True, False, True, False, v)
        asked = v * v * math.tan(steer * MAX_STEER) / WHEELBASE
        assert asked <= k.LATERAL + 1e-6
        assert steer == 1.0 if v < 5 else asked > GRAVITY     # still able to use all dry grip


# -- visible ice --------------------------------------------------------------------

def session(**kw):
    sc = load_scenario("shift")
    s = Session(sc, 41, driver=PursuitDriver(TRACK), **kw)
    while s.counting:
        s.tick((0.0, 0.0))
    return s


def test_seeing_the_grip_marks_the_run():
    for attr in ("show_ice", "spectator"):
        sc = load_scenario("shift")
        s = Session(sc, 41)
        while s.counting:
            s.tick((0.0, 0.0))
        s.tick((0.0, 1.0))
        assert not s.recorder.assisted and s.context().ice is None
        setattr(s, attr, True)
        s.tick((0.0, 1.0))
        setattr(s, attr, False)
        assert s.recorder.assisted and not s.context().assisted   # marked, yet not called autopilot
        s.restart()
        assert not s.recorder.assisted


def test_ice_is_painted_only_where_it_is_and_only_when_asked():
    import pygame
    from frostline.render.renderer import Renderer
    rec = record_run(load_scenario("shift"), PursuitDriver(TRACK), 41)
    r = Renderer(TRACK)

    def shot(progress, ice):
        snap = next(s for s in rec.snapshots if s.progress >= progress)
        r.reset()
        return pygame.surfarray.array3d(r.render(snap, FrameContext(ice=ice))).copy()
    patches = rec.scenario.active(1)
    road = (slice(60, 260), slice(70, 100))
    assert (shot(50, patches)[road] != shot(50, None)[road]).any(-1).mean() > 0.25
    far = (slice(None), slice(56, 180))
    assert np.array_equal(shot(420, patches)[far][:, 30:], shot(420, ())[far][:, 30:])
    assert np.array_equal(shot(50, patches), shot(50, patches))
    # the thin skyline rows above the road never change
    assert np.array_equal(shot(50, patches)[:100, :25], shot(50, None)[:100, :25])
