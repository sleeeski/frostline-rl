"""The statistical decision rules and settings of the analysis scripts: every verdict passes through these."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import settings  # noqa: E402
import stats  # noqa: E402
import study  # noqa: E402


def test_t_interval_matches_known_values():
    m, lo, hi = stats.ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0 and hi - m == pytest.approx(2.776 * (2.5 ** 0.5) / 5 ** 0.5, rel=1e-3)
    assert stats.ci([1.0]) is None


@pytest.mark.parametrize("interval, expected", [
    ((0.5, 0.2, 0.8), "supported (above SESOI)"),
    ((0.15, 0.05, 0.25), "supported"),
    ((-0.5, -0.8, -0.2), "opposite direction"),
    ((0.0, -0.05, 0.05), "no meaningful effect"),
    ((0.05, -0.2, 0.3), "inconclusive: add seeds"),
    (None, "not enough seeds"),
    # excludes 0 but lies inside +-SESOI: a real effect too small to matter, not "supported"
    ((0.05, 0.02, 0.08), "no meaningful effect"),
    ((-0.05, -0.08, -0.02), "no meaningful effect"),
])
def test_verdicts_follow_the_plan(interval, expected):
    assert stats.verdict(interval, 0.1) == expected


def test_welch_difference_has_the_right_sign_and_width():
    m, lo, hi = stats.welch([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
    assert m == 9.0 and lo < 9.0 < hi and lo > 0


def test_cells_are_valid_and_the_original_maps_to_the_original_runs():
    assert settings.run_dir("original", "on", 0) == settings.PPO / "on" / "seed0"
    assert settings.run_dir("positive", "on", 3).parts[-3:] == ("laps5-p0-apex-lock6", "on", "seed3")
    cmd = study.train_command("lock6", "masked", 2, 10)
    assert cmd[cmd.index("--recover-s") + 1] == "6.0" and cmd[cmd.index("--p-change") + 1] == "0.25"
    assert settings.seeds_arg("0-2,7") == [0, 1, 2, 7]
