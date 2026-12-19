"""Play, replay and screenshot front ends: the only place where input, time,
simulation and rendering meet. The simulation advances in whole 60 Hz ticks."""
from __future__ import annotations

import math
import os
import time
from dataclasses import replace
from pathlib import Path

from .contracts import (DT, EV_GATE, EV_LAP, EV_OFFROAD, EV_RECOVER, MAX_STEER, WHEELBASE,
                        FrameContext, Snapshot)
from .controller import PursuitDriver
from .recording import Recorder, Recording, record_run, split_ticks
from .scenario import Scenario, load_scenario
from .track import harbour_circuit
from .world import World

COUNT_TICKS = 39                 # 0.65 s per numeral
GO_TICKS = 27                    # GO clears after 0.45 s
COUNTDOWN = ("3", "2", "1")
MAX_FRAME_S = 0.10               # a stalled window drops time instead of fast-forwarding


class Keyboard:
    """Digital keys -> analogue steering. Taps nudge, holds build to a firm turn.

    The driver's hand, not the kart: the simulation still applies its own slew.
    A held key asks for at most LATERAL at the current speed. Full lock at speed
    would request several times the available grip, which only pushes the kart
    wide and, because the tyres share one budget, takes away the brakes too.
    The limit assumes dry road and reads nothing hidden.
    """
    LATERAL = 10.5                                    # m/s^2, just past the dry grip limit
    ATTACK, RELEASE, REVERSE = 4.2, 9.0, 11.0         # full-scale units per second

    def __init__(self):
        self.steer = 0.0

    def limit(self, speed: float) -> float:
        """Largest useful steering command, 0..1, at this speed."""
        return min(1.0, math.atan(self.LATERAL * WHEELBASE / max(speed, 0.1) ** 2) / MAX_STEER)

    def act(self, left: bool, right: bool, gas: bool, brake: bool, speed: float = 0.0) -> tuple[float, float]:
        goal = (float(left) - float(right)) * self.limit(speed)       # + = LEFT
        rate = self.RELEASE if goal == 0 else self.REVERSE if goal * self.steer < 0 else self.ATTACK
        d = goal - self.steer
        self.steer += max(-rate * DT, min(rate * DT, d))
        return self.steer, -1.0 if brake else 1.0 if gas else 0.0


class Playback:
    """Feeds recorded commands back into a fresh world."""

    def __init__(self, actions):
        self.actions = actions.tolist()

    def reset(self):
        pass

    def act(self, snap: Snapshot):
        return self.actions[min(snap.tick, len(self.actions) - 1)]


class Session:
    """One race: countdown, world, recorder, ghost. No pygame in here."""

    def __init__(self, scenario: Scenario, seed: int, ghost: Recording | None = None, driver=None,
                 name: str = "human", replay: bool = False, assisted: bool = False):
        self.scenario, self.seed, self.ghost = scenario, seed, ghost
        self.track = harbour_circuit()
        self.world = World(scenario, seed, self.track)
        self.name, self.replay, self.was_assisted = name, replay, assisted
        self.pilot = driver or PursuitDriver(self.track)
        self.start_auto = driver is not None
        self.show_ghost, self.spectator, self.paused, self.show_ice = True, False, False, False
        self.restart()

    def restart(self) -> None:
        self.snap = self.world.reset(self.seed)
        self.recorder = Recorder(self.world, self.name)
        self.auto = self.start_auto
        self.recorder.assisted = self.was_assisted or (self.auto and not self.replay)
        self.auto_used = self.was_assisted or (self.auto and not self.replay)
        self.pilot.reset()
        self.count = 0
        self.paused = False
        self.human_ticks = 0
        self.saved: Path | None = None

    @property
    def counting(self) -> bool:
        return self.count < COUNT_TICKS * len(COUNTDOWN)

    @property
    def done(self) -> bool:
        return self.world.done

    def toggle_auto(self) -> None:
        if self.replay:
            return
        self.auto = not self.auto
        if self.auto:
            self.pilot.reset()
            self.auto_used = self.recorder.assisted = True

    def tick(self, command: tuple[float, float]) -> tuple[str, ...]:
        """One 1/60 s step of countdown or race. Returns sound-worthy cues."""
        if self.counting:
            cue = ("beep",) if self.count % COUNT_TICKS == 0 else ()
            self.count += 1
            return cue if self.counting else cue + ("go",)
        if self.done:
            return ()
        steer, demand = self.pilot.act(self.snap) if self.auto else command
        self.human_ticks += not self.auto
        if self.spectator or self.show_ice:           # the driver could see the hidden grip
            self.recorder.assisted = True
        self.snap = self.world.step(steer, demand)
        self.recorder.append(steer, demand, self.snap)
        ev = self.snap.events
        if self.snap.finished:
            return ("finish",)
        if EV_LAP in ev:
            return ("best" if self.snap.last_lap_ticks == self.snap.best_lap_ticks else "lap",)
        return ("thud",) if EV_OFFROAD in ev or EV_RECOVER in ev else ()

    def context(self) -> FrameContext:
        s = self.snap
        ghost = self.ghost if self.show_ghost else None
        text = None
        if self.counting:
            text = COUNTDOWN[self.count // COUNT_TICKS]
        elif s.tick < GO_TICKS:
            text = "GO"
        # the pass of the line just after the spawn is gate 1; it compares nothing
        split = split_ticks(s, ghost) if ghost and s.gates_passed > 1 else None
        return FrameContext(
            ghost=ghost.snapshot_at(s.tick) if ghost else None, split_ticks=split, countdown=text,
            paused=self.paused, assisted=self.auto_used, replay=self.replay,
            ice=self.scenario.active(s.lap) if self.show_ice else None,
            diagnostics=self.world.diagnostics if self.spectator else None,
            patches=self.scenario.active(s.lap) if self.spectator else ())

    def save(self, root: str | Path = "runs") -> Path | None:
        """Store a finished race in which a human drove."""
        if self.saved or self.replay or not self.snap.finished or not self.human_ticks:
            return None
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = Path(root) / f"{self.name}-{self.scenario.name}-s{self.seed}-{stamp}"
        path, n = base, 2
        while path.exists():
            path, n = base.with_name(f"{base.name}-{n}"), n + 1
        self.saved = self.recorder.finish().save(path)
        return self.saved


# -- window --------------------------------------------------------------------

class Window:
    """Resizable, integer scaled, centred, nearest neighbour."""

    def __init__(self, scale: int, title: str):
        import pygame
        self.pg = pygame
        pygame.display.init()
        scale = max(1, scale)
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode((320 * scale, 180 * scale), pygame.RESIZABLE)

    def show(self, frame) -> None:
        w, h = self.screen.get_size()
        k = max(1, min(w // 320, h // 180))
        big = self.pg.transform.scale(frame, (320 * k, 180 * k))
        self.screen.fill((24, 24, 50))
        self.screen.blit(big, ((w - 320 * k) // 2, (h - 180 * k) // 2))
        self.pg.display.flip()


def _slide(s: Snapshot) -> float:
    from .render.effects import requested_lateral
    if s.speed < 4 or s.finished:
        return 0.0
    return min(1.0, max((abs(requested_lateral(s)) - 6.5) / 5, (-s.demand - 0.4), 0.8 * s.offroad, 0.0))


def title_card():
    """Shown while the art is being painted."""
    import pygame as pg

    from .render import font, skyline
    from .render.hud import Type
    from .render.palette import tone
    from .render.pixelart import to_surface
    sky, far, near = skyline.layers()
    f = pg.Surface((320, 180), 0, 32)
    f.fill(skyline.HAZE)
    f.blit(pg.surfarray.make_surface(sky.transpose(1, 0, 2)), (-330, 62))
    f.fill([int(c) for c in sky[0, 0]], (0, 0, 320, 62))
    for lay in (far, near):
        f.blit(to_surface(lay), (-330, 62))
    sea = [tone("violet", 1), tone("violet", 0), tone("violet", 2), tone("peach", 1), tone("peach", 3)]
    for y in range(120, 180):                                 # ice-dark water with the sun laid across it
        f.fill(sea[0], (0, y, 320, 1))
        for x in range(0, 320, 4):
            wave = math.sin(y * 2.1 + x * 0.13) + math.sin(x * 0.31 - y * 1.3)
            near = abs(x - 106) < 10 + (y - 120) * 0.7 + 8 * math.sin(y * 1.9)
            n = 4 if near and wave > 0.3 else 3 if near else 2 if wave > 1.1 else 1 if wave < -0.6 else 0
            if n:
                f.fill(sea[n], (x, y, 4, 1))
    t = Type()
    h = t.headline("FROSTLINE", 3, 2)
    f.blit(h, (160 - h.get_width() // 2, 30))
    t.draw(f, "HARBOUR CIRCUIT", 160, 68, "teal", font.SMALL, "c")
    t.draw(f, "PREPARING THE ICE", 160, 146, "cream", font.SMALL, "c")
    return f


def _loop(session: Session, scale: int, character: str, mute: bool) -> int:
    import pygame as pg

    from .render.renderer import Renderer
    from .sound import Audio
    win = Window(scale, "FROSTLINE / Harbour Circuit")
    win.show(title_card())
    pg.event.pump()
    renderer = Renderer(session.track, character)
    if session.ghost:
        renderer.prewarm(session.ghost.snapshots[:int(len(session.ghost.snapshots) * 0.40):2])
    audio = Audio(mute)
    keys = Keyboard()
    clock = pg.time.Clock()
    debt = 0.0
    while True:
        step_once = False
        for e in pg.event.get():
            if e.type == pg.QUIT:
                return 0
            if e.type == pg.WINDOWFOCUSLOST and not session.done and not session.replay:
                session.paused = True
            if e.type != pg.KEYDOWN:
                continue
            if e.key == pg.K_ESCAPE:
                return 0
            if e.key == pg.K_r:
                session.restart()
                renderer.reset()
                keys.steer, debt = 0.0, 0.0
            elif e.key == pg.K_g:
                session.show_ghost = not session.show_ghost
            elif e.key == pg.K_TAB:
                session.spectator = not session.spectator
            elif e.key == pg.K_i:
                session.show_ice = not session.show_ice
            elif e.key == pg.K_b:
                session.toggle_auto()
            elif e.key == pg.K_p:
                session.paused = not session.paused
            elif e.key == pg.K_PERIOD and session.paused:
                step_once = True
        down = pg.key.get_pressed()
        held = (down[pg.K_LEFT] or down[pg.K_a], down[pg.K_RIGHT] or down[pg.K_d],
                down[pg.K_UP] or down[pg.K_w], down[pg.K_DOWN] or down[pg.K_s] or down[pg.K_SPACE])
        debt = min(debt + clock.tick(60) / 1000, MAX_FRAME_S)
        if session.paused:
            debt = DT if step_once else 0.0
        while debt >= DT * 0.999:
            debt -= DT
            for cue in session.tick(keys.act(*held, session.snap.speed)):
                audio.play(cue)
        s = session.snap
        audio.drive(s.speed, s.demand, _slide(s), not session.paused and not session.done)
        saved = session.save()
        if saved:
            print(f"run saved to {saved}" + ("  (assisted)" if session.recorder.assisted else ""))
        win.show(renderer.render(s, session.context()))


def _load_ghost(path: str, scenario: Scenario) -> Recording:
    rec = Recording.load(path)
    rec.check_compatible(harbour_circuit(), scenario)
    return rec


def play_command(args) -> int:
    import pygame
    try:
        scenario = load_scenario(args.scenario, args.seed)
        ghost = None
        if not args.no_ghost:
            ghost = _load_ghost(args.ghost, scenario) if args.ghost else \
                record_run(scenario, PursuitDriver(harbour_circuit()), args.seed)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"cannot start: {exc}")
        return 1
    if args.driver == "ppo":
        # race the trained policy in its own throttle environment, then show that exact race
        from .rl.ppo import record_policy_run
        try:
            rec = record_policy_run(args.model, scenario, args.seed)[0]
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"cannot load {args.model}: {exc}")
            return 1
        session = Session(scenario, args.seed, ghost, Playback(rec.actions), name=rec.driver, replay=True)
    else:
        auto = args.driver == "pursuit"
        session = Session(scenario, args.seed, ghost, PursuitDriver(harbour_circuit()) if auto else None,
                          name=args.driver)
    session.show_ice = not args.hidden_ice
    try:
        return _loop(session, args.scale, args.character, args.mute)
    except pygame.error as exc:
        print(f"no usable display: {exc}\n  'frostline shots' and 'frostline replay RUN --export DIR' work offscreen")
        return 1
    finally:
        pygame.quit()


def replay_command(args) -> int:
    if args.export:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    rec = Recording.load(args.run)
    try:
        ghost = _load_ghost(args.ghost, rec.scenario) if args.ghost else None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"cannot use ghost: {exc}")
        return 1
    session = Session(rec.scenario, rec.seed, ghost, Playback(rec.actions), name=rec.driver, replay=True,
                      assisted=rec.assisted)
    session.show_ice = True                                   # replays are for watching
    if args.export:
        return _export(session, Path(args.export), max(1, args.every), max(1, args.scale))
    try:
        return _loop(session, args.scale, "kajo", False)
    except pygame.error as exc:
        print(f"no usable display: {exc}\n  use --export DIR to render frames offscreen")
        return 1
    finally:
        pygame.quit()


def _write(frame, path: Path, scale: int = 1) -> None:
    import pygame
    if scale > 1:
        frame = pygame.transform.scale(frame, (320 * scale, 180 * scale))
    pygame.image.save(frame, str(path))


def _export(session: Session, out: Path, every: int, scale: int) -> int:
    from .render.renderer import Renderer
    out.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(session.track)
    tick = written = tail = 0
    while tail < 150:                                         # hold the results for 2.5 s
        frame = renderer.render(session.snap, session.context())
        if tick % every == 0:
            _write(frame, out / f"frame_{written:05d}.png", scale)
            written += 1
        tail += session.done
        session.tick((0.0, 0.0))
        tick += 1
    print(f"{written} frames in {out.resolve()}  ({60 / every:g} fps)")
    return 0


# -- comparison clip --------------------------------------------------------------

def changed_bend(scenario: Scenario, lap: int) -> str | None:
    """The first bend (in lap order) that is icy on ``lap`` but was not on the lap before."""
    from .track import ICE_ZONES
    now = {p.name for p in scenario.active(lap)}
    before = {p.name for p in scenario.active(lap - 1)} if lap > 1 else set()
    fresh = [z for z in sorted(ICE_ZONES, key=lambda z: ICE_ZONES[z][0]) if z in now - before]
    return fresh[0] if fresh else None


def make_clip(main_dir, other_dir, out, lap=None, bend=None, main_label=None, other_label=None,
              scale=2, every=4, stills=None) -> Path:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from .render.compare import Comparison, Memory, to_array
    from .render.gif import write_gif
    pygame.init()
    main, other = Recording.load(main_dir), Recording.load(other_dir)
    if main.scenario.hash != other.scenario.hash or main.seed != other.seed:
        raise ValueError("the two runs must share scenario and seed (the same start)")
    track = harbour_circuit()
    lap = lap or main.scenario.laps
    bend = bend or changed_bend(main.scenario, lap)
    if bend is None:
        raise ValueError(f"no bend turned icy on lap {lap}; pass --bend")
    cmp = Comparison(track, main, other, Memory.load(main_dir),
                     main_label or main.driver, other_label or other.driver)
    frames, delays, held, exit_frame = [], [], None, None
    for surface, delay in cmp.clip(lap, bend, every):
        frames.append(to_array(surface, scale))
        delays.append(delay)
        if delay > 50 and held is None:
            held = surface
        if cmp.caption and cmp.caption[0] == "BEND EXIT" and exit_frame is None:
            exit_frame = surface
    path = write_gif(out, frames, delays)
    if stills:
        Path(stills).mkdir(parents=True, exist_ok=True)
        stem = Path(out).stem
        for name, surface in (("brakes", held), ("exit", exit_frame)):
            if surface is not None:
                _write(surface, Path(stills) / f"{stem}_{name}.png", 4)
    print(f"{len(frames)} frames, {sum(delays) / 100:.1f} s, lap {lap} {bend}: {path.resolve()}")
    return path


def compare_command(args) -> int:
    try:
        make_clip(args.main, args.other, args.out, args.lap, args.bend, args.main_label,
                  args.other_label, max(1, args.scale), max(1, args.every), args.stills)
    except (OSError, ValueError, KeyError) as exc:
        print(f"cannot make the comparison: {exc}")
        return 1
    return 0


# -- screenshots -----------------------------------------------------------------

# name, lap, arc length (m), spectator overlay
SHOTS = (
    ("03_braking", 2, 60.0, False), ("04_crane_hero", 2, 50.0, False), ("05_crane_apex", 2, 72.0, False),
    ("06_container_s", 2, 136.0, False), ("07_lighthouse", 2, 238.0, False),
    ("08_ferry_sprint", 2, 418.0, False), ("10_spectator", 2, 38.0, True), ("12_home_straight", 2, 560.0, False),
    ("13_slipway", 2, 322.0, False), ("14_net_loft", 2, 372.0, False),
)


def shots_command(args) -> int:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from .render.renderer import FINISH_HOLD, Renderer
    track = harbour_circuit()
    scenario = load_scenario(args.scenario, args.seed)

    def drive(sc):
        # the rival is a second, genuinely driven run: the same controller, a little bolder
        return (sc, record_run(sc, PursuitDriver(track), args.seed),
                record_run(sc, PursuitDriver(track, mu_assumed=0.78), args.seed))
    main = drive(scenario)
    # the overlay needs something to show, so that one always comes from the grip-shift scenario
    shift = main if scenario.patches else drive(load_scenario("shift"))
    rec = main[1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(track)

    def shoot(name: str, tick: int, spectator: bool = False, hold: int = 0, **extra) -> None:
        scenario, rec, ghost = shift if spectator else main
        session = Session(scenario, args.seed, ghost, Playback(rec.actions), replay=True)
        session.count = COUNT_TICKS * 3
        session.spectator = spectator
        renderer.reset()
        world_ctx = None
        for _ in range(tick):                                  # re-simulated, so the overlay is true
            session.tick((0.0, 0.0))
            if session.snap.tick > tick - 60 or EV_GATE in session.snap.events:
                world_ctx = replace(session.context(), replay=False, **extra)
                frame = renderer.render(session.snap, world_ctx)
        for _ in range(hold + (tick == 0)):
            frame = renderer.render(session.snap, replace(session.context(), replay=False, **extra))
        _write(frame, out / f"{name}.png")
        _write(frame, out / f"{name}_4x.png", 4)
        print(f"  {name}: {scenario.name}, tick {tick}, lap {session.snap.lap}, s {session.snap.s:.1f} m")

    shoot("01_grid", 0, countdown="3")
    shoot("02_go", 18)
    for name, lap, s, spec in SHOTS:
        tick = next(q.tick for q in (shift if spec else main)[1].snapshots if q.progress >= (lap - 1) * track.length + s)
        shoot(name, tick, spec)
    for name, lap, s in (("15_visible_ice", 2, 47.0), ("16_ice_reflection", 3, 246.0)):
        tick = next(q.tick for q in shift[1].snapshots if q.progress >= (lap - 1) * track.length + s)
        shoot(name, tick, True, hold=1, diagnostics=None, patches=(), ice=shift[0].active(lap))
    # the README pair: one moment with the ice drawn, and as it is without (what the road tells a driver)
    tick = next(q.tick for q in shift[1].snapshots if q.progress >= track.length + 47.0)
    for name, ice in (("17_ice_shown", shift[0].active(2)), ("18_ice_hidden", None)):
        shoot(name, tick, True, hold=1, diagnostics=None, patches=(), ice=ice)
    last = len(rec.snapshots) - 1
    shoot("09_finish", last, hold=1)
    shoot("11_results", last, hold=FINISH_HOLD + 20)
    print(f"screenshots (native and 4x) in {out.resolve()}")
    return 0
