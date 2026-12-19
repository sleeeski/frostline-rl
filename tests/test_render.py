"""Presentation checks: projection contract, determinism, no grip leaks, HUD, session."""
from __future__ import annotations

import math
import os
from dataclasses import replace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from frostline import app
from frostline.contracts import EV_RECOVER, Diagnostics, FrameContext
from frostline.controller import PursuitDriver
from frostline.recording import record_run
from frostline.render import font, ground, scenery
from frostline.render.hud import Type, clock, split_text
from frostline.render.renderer import Renderer
from frostline.scenario import load_scenario
from frostline.track import harbour_circuit

TRACK = harbour_circuit()


@pytest.fixture(scope="module")
def run():
    return record_run(load_scenario("shift"), PursuitDriver(TRACK), 41)


@pytest.fixture(scope="module")
def renderer():
    return Renderer(TRACK)


def pixels(surface) -> np.ndarray:
    return pygame.surfarray.array3d(surface).copy()


def play(renderer, snaps, ctx=FrameContext()):
    renderer.reset()
    return [pixels(renderer.render(s, ctx)) for s in snaps]


# -- projection ----------------------------------------------------------------

def test_projection_formula():
    # 10 m ahead, 2 m to the right, heading +y
    x, y, z = ground.project(5.0, 5.0, math.pi / 2, 7.0, 15.0)
    assert (x, y, z) == pytest.approx((160 + 160 * 2 / 10, 54 + 160 * 2.4 / 10, 10.0))
    assert ground.project(0, 0, 0.0, 0.2, 0.0) is None


def test_ground_marker_and_billboard_coincide_through_a_turn(renderer):
    g, size = renderer.ground, 0.5
    mark = 63                                             # unused palette slot
    frame = np.zeros((180, 320), np.uint32)
    errors = []
    rows = len(g._near_d)
    lut = g.lut.copy()
    g.lut = lut.copy()
    g.lut.reshape(rows, 64)[:, mark] = 0x123456
    try:
        for s in np.arange(46.0, 96.0, 4.0):
            for lateral in (-3.0, 0.0, 2.5):
                mx, my = TRACK.position_at(s, lateral)
                ix = np.arange(int((mx - size / 2 - ground.X0) * 16 + .5), int((mx + size / 2 - ground.X0) * 16 + .5))
                iy = np.arange(int((my - size / 2 - ground.Y0) * 16 + .5), int((my + size / 2 - ground.Y0) * 16 + .5))
                # both must use one world point: the centre of the texels really painted
                mx, my = ground.X0 + (ix.mean() + 0.5) / 16, ground.Y0 + (iy.mean() + 0.5) / 16
                disc = np.hypot(*np.meshgrid(ix - ix.mean(), iy - iy.mean())) <= 4.0
                flat = (iy[:, None] * g.aw + ix)[disc]      # round: its middle is the same from any side
                old = g.atlas[flat]
                g.atlas[flat] = mark
                for back in (5.0, 7.0, 9.0):
                    cx, cy = TRACK.position_at(s - back)
                    h = TRACK.heading_at(s - back) + 0.06
                    g.draw(frame, cx, cy, h)
                    px, py, z = ground.project(cx, cy, h, mx, my)
                    if z > 9.5 or not 8 < px < 312:
                        continue
                    yy, xx = np.nonzero(frame == 0x123456)
                    assert len(xx), (s, lateral, back)
                    # one texel is up to 2 px here, so average the mid-line over every row
                    off = []
                    for row in np.unique(yy):
                        on_row = xx[yy == row]
                        # the disc's centre line, carried to this row's depth along the view
                        want = 160 + (px - 160) * z / (160 * 2.4 / (row - 54))
                        off.append((on_row.min() + on_row.max()) / 2 - want)
                    errors.append(float(np.mean(off)))
                    assert abs(errors[-1]) <= 1.0
                    top = 54 + 160 * 2.4 / (z + size * 0.75)
                    bottom = 54 + 160 * 2.4 / (z - size * 0.75)
                    assert top - 1 <= yy.min() and yy.max() <= bottom + 1
                    assert yy.min() - 1 <= py <= yy.max() + 1
                g.atlas[flat] = old
    finally:
        g.lut = lut
    assert len(errors) > 40 and abs(np.mean(errors)) < 0.1      # and no systematic offset
    print(len(errors), np.mean(errors), np.abs(errors).max())


def test_kart_stays_at_the_contact_point(renderer, run):
    renderer.reset()
    for s in run.snapshots[200:400:5]:
        renderer.render(s)
        x, y, z = ground.project(*renderer.camera(s), s.x, s.y)
        assert (x, y, z) == pytest.approx((160, 150, 4.0))


def test_far_field_and_edges_are_always_filled(renderer, run):
    sea_cases = [replace(run.snapshots[0], x=x, y=y, heading=h, tick=0)
                 for x, y, h in ((-55, 20, math.pi), (108, 40, 0), (0, -20, -1.6), (-58, -22, -2.4))]
    for s in run.snapshots[::400] + sea_cases:
        renderer.reset()
        renderer._grid[:] = 0xFF00FF
        renderer.frame.fill((255, 0, 255))
        f = pixels(renderer.render(s))
        assert not (f == (255, 0, 255)).all(-1).any()


# -- determinism and leaks -------------------------------------------------------

def test_same_sequence_same_pixels(renderer, run):
    snaps = run.snapshots[260:420]
    ctx = FrameContext(ghost=run.snapshots[300], split_ticks=-12)
    a, b = play(renderer, snaps, ctx), play(Renderer(TRACK), snaps, ctx)
    assert all(np.array_equal(p, q) for p, q in zip(a, b))


def test_achieved_forces_never_change_the_picture(renderer, run):
    """Same pose and commands, different tyre response: the frame must not tell."""
    snaps = run.snapshots[280:360]
    other = [replace(s, accel_long=s.accel_long * 0.3 - 1, accel_lat=s.accel_lat * 0.4, yaw_rate=s.yaw_rate * 0.5)
             for s in snaps]
    assert all(np.array_equal(p, q) for p, q in zip(play(renderer, snaps), play(renderer, other)))


def test_overlay_only_when_asked(renderer, run):
    s = run.snapshots[280]
    patches = run.scenario.active(1)
    plain = play(renderer, [s])[0]
    assert np.array_equal(plain, play(renderer, [s], FrameContext(patches=patches))[0])
    shown = play(renderer, [s], FrameContext(diagnostics=Diagnostics(0.5, 1.2, True), patches=patches))[0]
    assert not np.array_equal(plain, shown)


def test_camera_smooths_turns_and_snaps_on_recovery(renderer, run):
    s = run.snapshots[500]
    renderer.reset()
    renderer.render(s)
    renderer.render(replace(s, tick=s.tick + 1, heading=s.heading + 0.2))
    lag = s.heading + 0.2 - renderer.cam_heading
    assert lag == pytest.approx(0.2 * math.exp(-1 / 60 / 0.08), abs=1e-9)
    renderer.render(replace(s, tick=s.tick + 2, heading=s.heading + 0.5, events=(EV_RECOVER,), recovering=True))
    assert renderer.cam_heading == s.heading + 0.5


# -- scenery and type ---------------------------------------------------------------

def test_props_keep_off_the_road():
    props, _ = scenery.build(TRACK)
    assert len(props) > 200
    for p in props:
        if p.kind != "gantry":                            # spans the road; posts checked below
            assert scenery.clearance(TRACK, p.x, p.y) - min(p.half_width, 4.2) >= TRACK.half_width + 0.85, p.kind
    assert 6.6 - 0.48 > TRACK.half_width + 1.5


def test_direction_boards_point_into_the_bend():
    props, _ = scenery.build(TRACK)
    boards = [p for p in props if p.kind in ("left", "right")]
    assert {p.kind for p in boards} == {"left", "right"}
    for p in boards:
        q = TRACK.project(p.x, p.y)
        assert (p.kind == "left") == (q.curvature > 0)
        assert q.lateral * q.curvature < 0                # on the outside


def test_digits_are_tabular_and_clock_truncates():
    assert {font.BIG[c].shape for c in "0123456789"} == {(9, 7)}
    assert {font.SMALL[c].shape for c in "0123456789"} == {(7, 5)}
    t = Type()
    assert t.width("01:04.82") == t.width("11:11.11")
    assert clock(None) == "--:--.--"
    assert clock(60 * 64 + 49) == "01:04.81"
    assert split_text(-20) == "-00.33" and split_text(75) == "+01.25"


# -- session and window ----------------------------------------------------------------

def test_countdown_freezes_physics_then_go(run):
    s = app.Session(run.scenario, 41, run)
    texts = []
    for _ in range(3 * app.COUNT_TICKS):
        texts.append(s.context().countdown)
        assert s.snap.tick == 0
        s.tick((0.0, 1.0))
    assert [texts[0], texts[39], texts[78]] == ["3", "2", "1"] and texts.count("2") == 39
    assert s.context().countdown == "GO"
    for _ in range(app.GO_TICKS):
        s.tick((0.0, 1.0))
    assert s.snap.tick == app.GO_TICKS and s.context().countdown is None


def test_session_split_assist_restart_and_save(run, tmp_path):
    s = app.Session(run.scenario, 41, run)
    s.count = 3 * app.COUNT_TICKS
    s.tick((0.0, 1.0))
    s.toggle_auto()
    while s.snap.gates_passed < 1:
        s.tick((0.0, 0.0))
    assert s.context().split_ticks is None                # the line right after the spawn
    while s.snap.gates_passed < 2:
        s.tick((0.0, 0.0))
    assert s.context().split_ticks is not None and s.context().assisted
    assert s.save(tmp_path) is None                       # unfinished
    while not s.done:
        s.tick((0.0, 0.0))
    path = s.save(tmp_path)
    assert path and s.save(tmp_path) is None
    assert app.Recording.load(path).assisted
    s.restart()
    assert s.snap.tick == 0 and s.counting and not s.context().assisted


def test_keyboard_ramp():
    k = app.Keyboard()
    tap = [k.act(True, False, True, False)[0] for _ in range(4)]
    assert 0 < tap[0] < tap[-1] < 0.4                     # left is positive, a tap is gentle
    for _ in range(30):
        steer, demand = k.act(True, False, True, True)
    assert steer == 1.0 and demand == -1.0                # brake wins over gas


def test_window_loop_handles_every_key(run):
    pygame.display.init()
    for key in (pygame.K_TAB, pygame.K_g, pygame.K_b, pygame.K_p, pygame.K_PERIOD, pygame.K_r, pygame.K_p):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
    pygame.time.set_timer(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE), 400, 1)
    try:
        assert app._loop(app.Session(run.scenario, 41), 2, "kajo", False) == 0
    finally:
        pygame.quit()


def test_sound_is_finite_and_bounded():
    from frostline import sound
    waves = [sound.engine_loop(0), sound.engine_loop(sound.GEARS - 1), sound.skid_loop(), sound.jingle("finish")]
    assert all(np.isfinite(w).all() and 0.01 < np.abs(w).max() <= 1 for w in waves)


def test_presentation_never_changes_the_simulation():
    """One seed and action sequence, rendered or not, ghost on or off,
    overlay on or off, other cosmetic seeds: the state trace is identical."""
    from frostline.app import Playback, Session
    from frostline.controller import PursuitDriver
    from frostline.recording import record_run
    from frostline.render.renderer import Renderer
    from frostline.scenario import load_scenario
    from frostline.track import harbour_circuit
    track, scenario = harbour_circuit(), load_scenario("shift")
    base = record_run(scenario, PursuitDriver(track), 41)
    ticks = 900                                  # includes the first icy excursion
    for cosmetic, ghost, overlay in ((0, None, False), (7, base, True)):
        session = Session(scenario, 41, ghost, Playback(base.actions), replay=True)
        session.spectator = overlay
        while session.counting:
            session.tick((0.0, 0.0))
        renderer, trace = Renderer(track, cosmetic_seed=cosmetic), [session.snap]
        for n in range(ticks):
            session.tick((0.0, 0.0))
            trace.append(session.snap)
            if n % 5 == 0:
                renderer.render(session.snap, session.context())
        assert trace == base.snapshots[:ticks + 1]
    assert base.snapshots[ticks].excursions >= 1


def test_boats_never_float_over_land(renderer, run):
    """Under every opaque column of a boat's waterline the painted ground is sea."""
    qx0, qy0, qx1, qy1 = ground.QUAY
    seen, lap = set(), [s for s in run.snapshots if s.lap == 2][::6]
    renderer.reset()
    for s in lap:
        renderer._follow(s)
        renderer.cam_heading = s.heading
        cx, cy, h = renderer.camera(s)
        items, r = renderer._visible(s, cx, cy, h)
        for z, i, kind, view in items:
            if kind not in ("ferry", "tug"):
                continue
            k = 160 / z
            hit = scenery.sprite(kind, view).at_scale(k)
            if hit is None:
                continue
            surf, ax, ay = hit
            opaque = pygame.surfarray.array_alpha(surf)[:, max(0, ay - 2):ay + 1].any(1)
            row = 54 + 2.4 * k - 1.0                                  # one pixel of tolerance
            depth = 160 * 2.4 / (row - 54)
            for c in np.nonzero(opaque)[0]:
                x = round(160 + float(r[i]) * k) - ax + int(c)
                if not 0 <= x < 320:
                    continue
                side = (x - 160) * depth / 160
                gx = cx + depth * math.cos(h) + side * math.sin(h)
                gy = cy + depth * math.sin(h) - side * math.cos(h)
                assert not (qx0 < gx < qx1 and qy0 < gy < qy1), (kind, round(s.s), round(z), x)
                seen.add(i)
    assert len(seen) >= 3
