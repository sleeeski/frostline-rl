"""Spectator comparison clip and the GIF writer."""
import os
import struct

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

from frostline.app import changed_bend, make_clip  # noqa: E402
from frostline.render.compare import Comparison, Memory, braking_onset, crossing  # noqa: E402
from frostline.render.gif import write_gif  # noqa: E402
from frostline.rl.baselines import MemoryPlanThrottle, PlanThrottle  # noqa: E402
from frostline.rl.evaluate import run_race  # noqa: E402
from frostline.rl.memory import GripMemory  # noqa: E402
from frostline.scenario import random_scenario  # noqa: E402
from frostline.track import ICE_ZONES, harbour_circuit  # noqa: E402

TRACK = harbour_circuit()


def _frames_in(data: bytes) -> int:
    """Count image descriptors by walking the GIF block structure."""
    flags = data[10]
    i = 13 + (3 * 2 ** ((flags & 7) + 1) if flags & 0x80 else 0)
    n = 0
    while data[i] != 0x3B:
        if data[i] == 0x21:                     # extension: skip sub-blocks
            i += 2
            while data[i]:
                i += data[i] + 1
            i += 1
        else:                                   # image
            n += 1
            i += 10 + 1                         # descriptor, LZW minimum size
            while data[i]:
                i += data[i] + 1
            i += 1
    return n


def test_gif_round_trip(tmp_path):
    pygame.init()
    rng = np.random.default_rng(0)
    colours = rng.integers(0, 256, (40, 3), dtype=np.uint8)
    frames = [colours[rng.integers(0, 40, (30, 50))] for _ in range(3)]
    frames.append(frames[-1].copy())            # an unchanged frame
    path = write_gif(tmp_path / "t.gif", frames, [5, 5, 5, 200])
    data = path.read_bytes()
    assert data[:6] == b"GIF89a" and struct.unpack("<HH", data[6:10]) == (50, 30)
    assert _frames_in(data) == 4
    first = pygame.surfarray.array3d(pygame.image.load(str(path))).transpose(1, 0, 2)
    assert np.array_equal(first, frames[0])     # lossless with <= 256 colours
    with pytest.raises(ValueError):
        write_gif(tmp_path / "x.gif", frames, [5])


def test_gif_quantises_more_than_256_colours(tmp_path):
    pygame.init()
    ramp = np.stack(np.meshgrid(np.arange(32) * 8, np.arange(32) * 8), -1)
    frame = np.concatenate([ramp, np.full((32, 32, 1), 77)], -1).astype(np.uint8)   # 1024 colours
    path = write_gif(tmp_path / "q.gif", [frame], [10])
    back = pygame.surfarray.array3d(pygame.image.load(str(path))).transpose(1, 0, 2).astype(int)
    assert np.abs(back - frame).max() <= 24


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("cmp")
    sc = random_scenario(100, "eval", "shift")
    m = GripMemory(TRACK)
    for name, agent in (("main", MemoryPlanThrottle(TRACK)), ("other", PlanThrottle(TRACK))):
        _, rec, tables = run_race(agent, sc, 100, record=True)
        rec.save(root / name)
        Memory(m.names, m.bounds, tables).save(root / name)
    return root, sc


def test_memory_file_round_trip(runs):
    root, _ = runs
    mem = Memory.load(root / "main")
    assert mem.names[0] == "crane" and len(mem.tables) == 4
    assert not any(mem.tables[0][1]) and all(mem.tables[1][1])
    assert Memory.load(root) is None


def test_braking_onset_ignores_the_previous_bend(runs):
    from frostline.recording import Recording
    root, sc = runs
    rec = Recording.load(root / "main")
    zone, L = ICE_ZONES["container"], TRACK.length
    k = braking_onset(rec, 3, zone, L, ICE_ZONES["crane"][1])
    assert k is not None
    assert rec.snapshots[k].s >= ICE_ZONES["crane"][1] - 1e-6
    assert crossing(rec, 1e9) is None


def test_clip_holds_at_braking_and_reports_the_exit(runs, tmp_path):
    root, sc = runs
    assert changed_bend(sc, 3) == "container"
    from frostline.recording import Recording
    cmp = Comparison(TRACK, Recording.load(root / "main"), Recording.load(root / "other"),
                     Memory.load(root / "main"), "MAIN", "OTHER")
    delays, captions = [], set()
    for surface, delay in cmp.clip(3, "container", every=8):
        assert surface.get_size() == (320, 180)
        delays.append(delay)
        if cmp.caption:
            captions.add(cmp.caption[0])
    assert delays.count(200) == 1 and set(delays) == {200, 13}
    assert {"BRAKES", "BEND EXIT"} <= captions
    path = make_clip(root / "main", root / "other", tmp_path / "c.gif", every=12, scale=1, stills=tmp_path)
    assert path.stat().st_size > 1000 and (tmp_path / "c_brakes.png").is_file()


def test_clip_needs_the_same_start(runs, tmp_path):
    root, _ = runs
    other = random_scenario(101, "eval", "shift")
    _, rec, _ = run_race(PlanThrottle(TRACK), other, 101, record=True)
    rec.save(tmp_path / "elsewhere")
    with pytest.raises(ValueError):
        make_clip(root / "main", tmp_path / "elsewhere", tmp_path / "x.gif")
