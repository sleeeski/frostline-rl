"""Commands that need no window: run, replay verification and benchmark."""
from __future__ import annotations

import os
import platform
import time
from zipfile import BadZipFile

import numpy as np

from . import __version__
from .contracts import PHYSICS_HZ, TICKS_PER_ACTION, FrameContext
from .controller import PursuitDriver
from .env import FrostlineEnv
from .recording import Recording, record_run
from .scenario import load_scenario
from .track import harbour_circuit

VERIFY_TOLERANCE = 1e-6
WARMUP_DECISIONS = 1000


def _clock(ticks: int) -> str:
    cs = ticks * 100 // PHYSICS_HZ          # truncated, like the HUD
    return f"{cs // 100}.{cs % 100:02d} s"


def run_command(args) -> int:
    scenario = load_scenario(args.scenario, args.seed)
    if getattr(args, "driver", "pursuit") == "ppo":
        from .rl.ppo import record_policy_run          # torch is imported only for this driver
        rec = record_policy_run(args.model, scenario, args.seed)[0]
    else:
        rec = record_run(scenario, PursuitDriver(harbour_circuit()), args.seed)
    end = rec.snapshots[-1]
    print(f"scenario {rec.scenario.name}  seed {rec.seed}  driver {rec.driver}")
    laps = [s.last_lap_ticks for s in rec.snapshots if "lap" in s.events]
    for i, ticks in enumerate(laps, 1):
        print(f"  lap {i}   {_clock(ticks)}")
    print(f"  total   {_clock(end.elapsed_ticks)}" + ("" if end.finished else "  (TIMED OUT)"))
    print(f"  excursions {end.excursions}   recoveries "
          f"{sum('recover' in s.events for s in rec.snapshots)}")
    if args.record:
        print(f"  recorded to {rec.save(args.record).resolve()}")
    return 0 if end.finished else 1


def verify_command(args) -> int:
    try:
        rec = Recording.load(args.run)
        error = rec.verify()
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        print(f"cannot verify {args.run}: {exc}")
        return 1
    ok = error <= VERIFY_TOLERANCE
    print(f"replay {args.run}: {len(rec.actions)} ticks, max state error {error:.3g} "
          f"(limit {VERIFY_TOLERANCE:g}) {'OK' if ok else 'FAILED'}")
    if ok and rec.version != __version__:
        print(f"  note: recorded by version {rec.version}, running {__version__}")
    return 0 if ok else 1


def bench_command(args) -> int:
    if args.steps <= 0:
        print("--steps must be positive")
        return 1
    scenario = load_scenario(args.scenario, args.seed)
    rec = record_run(scenario, PursuitDriver(harbour_circuit()), args.seed)
    print(f"frostline {__version__}  python {platform.python_version()}  numpy {np.__version__}")
    print(f"cpu {_cpu_name()}  ({platform.platform()})")

    # The baseline's own commands, sampled per decision: a realistic load with
    # no driver inside the timed loop.
    actions = rec.actions[::TICKS_PER_ACTION].astype(np.float32)
    env = FrostlineEnv(scenario, args.seed)
    _rollout(env, actions, WARMUP_DECISIONS)
    start = time.perf_counter()
    episodes = _rollout(env, actions, args.steps)
    elapsed = time.perf_counter() - start
    rate = args.steps / elapsed
    print(f"env    {args.steps} decisions in {elapsed:.3f} s = {rate:,.0f} decisions/s "
          f"({rate * TICKS_PER_ACTION:,.0f} ticks/s, {episodes} episodes ended, single process)")
    if getattr(args, "throttle", 0) > 0:
        _bench_throttle(args.throttle, args.steps, args.seed)
    if not args.no_render:
        _bench_render(rec)
    return 0


def _bench_throttle(num_envs: int, steps: int, seed: int) -> None:
    """Random actions on random training schedules, the load a fresh policy makes.
    Random throttle crashes often, so this includes many recoveries and resets."""
    from .rl.vector import VectorThrottleEnv
    venv = VectorThrottleEnv(num_envs, "random", seed)
    venv.reset()
    rng = np.random.default_rng(seed)
    actions = rng.integers(3, size=(max(steps // num_envs, 1) + WARMUP_DECISIONS, num_envs))
    for a in actions[:WARMUP_DECISIONS // num_envs + 1]:
        venv.step(a)
    start = time.perf_counter()
    episodes = 0
    for a in actions[WARMUP_DECISIONS // num_envs + 1:]:
        episodes += len(venv.step(a)[4]["episodes"])
    elapsed = time.perf_counter() - start
    n = (len(actions) - WARMUP_DECISIONS // num_envs - 1) * num_envs
    print(f"throttle env, {num_envs} envs: {n} decisions in {elapsed:.3f} s = {n / elapsed:,.0f} "
          f"decisions/s (pursuit steering every tick, memory on, {episodes} episodes ended)")


def _rollout(env: FrostlineEnv, actions: np.ndarray, steps: int) -> int:
    episodes = i = 0
    env.reset()
    for _ in range(steps):
        _, _, terminated, truncated, _ = env.step(actions[i])
        i += 1
        if terminated or truncated:
            episodes += 1
            env.reset()
            i = 0
        elif i == len(actions):
            i = 0
    return episodes


def _bench_render(rec: Recording) -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    try:
        import pygame
        from .render.renderer import Renderer
    except ImportError as exc:
        print(f"render skipped, renderer unavailable: {exc}")
        return
    pygame.init()
    renderer = Renderer(harbour_circuit())
    start = time.perf_counter()
    renderer.prewarm(rec.snapshots[:int(len(rec.snapshots) * 0.40):2])      # as the app does
    print(f"render art prepared in {time.perf_counter() - start:.1f} s (once, at launch)")
    frames = rec.snapshots[::2]             # every tick pair, so motion per frame is realistic
    ms = []
    for snap in frames:
        start = time.perf_counter()
        renderer.render(snap, FrameContext())
        ms.append((time.perf_counter() - start) * 1e3)
    p50, p95, p99 = np.percentile(ms, (50, 95, 99))
    print(f"render {len(ms)} frames, native size, pygame {pygame.version.ver}: "
          f"p50 {p50:.2f} ms  p95 {p95:.2f} ms  p99 {p99:.2f} ms  max {max(ms):.2f} ms")


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()
