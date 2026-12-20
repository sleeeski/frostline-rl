"""The follow-up experiment's training options: off by default, grip-free, deterministic."""
import numpy as np
import pytest

from frostline.rl.throttle import ThrottleEnv
from frostline.scenario import Condition


def test_ice_laps_dries_later_laps_and_keeps_lap_one():
    full, first = Condition(laps=5, p_change=0.0), Condition(laps=5, p_change=0.0, ice_laps=1)
    for seed in range(20):
        a, b = full.draw(seed), first.draw(seed)
        assert {p.name for p in a.patches if 1 in p.laps} == {p.name for p in b.patches if 1 in p.laps}
        assert all(p.laps == (1,) for p in b.patches)
    assert first.name == "laps5-p0-ice1"


def test_ice_laps_needs_p_change():
    with pytest.raises(ValueError):
        Condition(laps=5, ice_laps=1)


def _run(env, steps=4000):
    obs, _ = env.reset(seed=3)
    out = [obs]
    for _ in range(steps):
        obs, _, term, trunc, _ = env.step(2 if len(out) % 5 else 1)
        out.append(obs)
        if term or trunc:
            break
    return np.array(out)


def test_corruption_off_by_default_and_lap_one_untouched():
    plain = _run(ThrottleEnv(Condition(laps=5, p_change=0.0), 3))
    zero = _run(ThrottleEnv(Condition(laps=5, p_change=0.0), 3, corrupt="drop", corrupt_p=0.0))
    assert np.array_equal(plain, zero)


@pytest.mark.parametrize("mode,valid", [("drop", 0.0), ("lie", 1.0)])
def test_corruption_replaces_entries(mode, valid):
    env = ThrottleEnv(Condition(laps=5, p_change=0.0), 3, corrupt=mode, corrupt_p=1.0)
    env.reset(seed=3)
    env._hidden = [True] * len(env._hidden)
    for i in range(len(env._hidden)):
        assert env._entry(i) == (0.0, valid)


def test_corruption_rejects_bad_options():
    with pytest.raises(ValueError):
        ThrottleEnv("random", 0, corrupt="flip", corrupt_p=0.5)
