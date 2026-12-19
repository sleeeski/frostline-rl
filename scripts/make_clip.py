"""The README clip: PPO and the best hand-tuned driver side by side, at a bend where the ice has just
moved in while the memory still says "dry".

The race is chosen by a fixed rule, not by eye: among the test races of the chosen setting (memory in
place, scripts/study.py evaluate), the first, by seed, in which PPO slides off at such a bend and the
hand-tuned driver gets through. The caption gives how often each driver slides off at such bends over
all test races, so the clip is an example of the rate, not a substitute for it.

    uv run python scripts/make_clip.py [--cell p0.5] [--seed 0]    # docs/results/clip.gif
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402
from study import CELLS, EVAL, ICY_EVIDENCE, normative_best, run_dir  # noqa: E402

from frostline.contracts import PHYSICS_HZ, FrameContext  # noqa: E402
from frostline.render import font  # noqa: E402
from frostline.render.compare import to_array  # noqa: E402
from frostline.render.gif import write_gif  # noqa: E402
from frostline.render.hud import Type  # noqa: E402
from frostline.render.renderer import Renderer  # noqa: E402
from frostline.rl.evaluate import run_race  # noqa: E402
from frostline.track import ICE_ZONES, harbour_circuit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W, H, GAP, TOP, BOTTOM = 320, 180, 4, 22, 16
INK, PANEL = (25, 22, 48), (44, 42, 84)


def stale_dry_bends(race: dict) -> list[tuple[int, str, bool]]:
    """(lap, bend, slid off) for each icy bend the memory showed as dry, laps 2+."""
    return [(b["lap"], b["bend"], b["recoveries"] > 0) for b in race["bends"]
            if b["lap"] >= 2 and b["icy"] and b["valid"] and b["evidence"] <= ICY_EVIDENCE]


def choose(cell: str, seed: int):
    ppo = json.loads((EVAL / cell / f"on_seed{seed}_on.json").read_text())["races"]
    hand = json.loads((EVAL / cell / "normative_on.json").read_text())["races"]
    rate = lambda races: [s for r in races for *_, s in stale_dry_bends(r)]     # noqa: E731
    pick = None
    for a, b in zip(ppo, hand):
        assert a["seed"] == b["seed"]
        hand_ok = {(lap, bend) for lap, bend, slid in stale_dry_bends(b) if not slid}
        for lap, bend, slid in stale_dry_bends(a):
            if slid and (lap, bend) in hand_ok:
                pick = pick or (a["seed"], lap, bend)
    ppo_rate, hand_rate = rate(ppo), rate(hand)
    return pick, sum(ppo_rate) / len(ppo_rate), sum(hand_rate) / len(hand_rate)


def record(agent, cell: str, seed: int):
    scenario = CELLS[cell][0].draw(seed, "eval")
    _, rec, _ = run_race(agent, scenario, seed, "on", record=True)
    return rec


def window(rec, lap: int, bend: str, length: float) -> tuple[int, int]:
    a, b = ICE_ZONES[bend]
    progress = [s.progress for s in rec.snapshots]
    start = next(k for k, x in enumerate(progress) if x >= (lap - 1) * length + a)
    end = next((k for k, x in enumerate(progress) if x >= (lap - 1) * length + b), len(progress) - 1)
    return start, end


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="base", choices=CELLS)
    ap.add_argument("--seed", type=int, default=None,
                    help="PPO training seed (default: the memory-using seed with the median race time)")
    ap.add_argument("--scale", type=int, default=1, help="integer upscale of the 320x180 frames")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "clip.gif"))
    args = ap.parse_args()
    if args.seed is None:
        study = json.loads((ROOT / "docs" / "results" / "study" / f"{args.cell}.json").read_text())
        users = sorted((r["total"], r["seed"]) for r in study["memory_runs"] if r["uses"])
        args.seed = users[(len(users) - 1) // 2][1]
    print(f"setting {args.cell}, PPO seed {args.seed}")
    pick, ppo_rate, hand_rate = choose(args.cell, args.seed)
    if pick is None:
        print("no race matches the rule")
        return 1
    race_seed, lap, bend = pick
    print(f"race {race_seed}, lap {lap}, {bend}: PPO slides off at {ppo_rate:.0%} of such bends, "
          f"hand-tuned at {hand_rate:.0%}")

    import torch
    torch.set_num_threads(1)
    from frostline.rl.baselines import TrustPlanThrottle
    from frostline.rl.ppo import PPOPolicy
    track = harbour_circuit()
    best, (ticks, short) = normative_best(args.cell)
    recs = [record(PPOPolicy.load(run_dir(args.cell, "on", args.seed) / "agent.pt"), args.cell, race_seed),
            record(TrustPlanThrottle(track, best["m_dry"], best["m_icy"], react=True, react_ticks=ticks,
                                     react_shortfall=short), args.cell, race_seed)]
    spans = [window(r, lap, bend, track.length) for r in recs]
    before, after = int(2.0 * PHYSICS_HZ), int(3.5 * PHYSICS_HZ)
    lengths = [e - s for s, e in spans]
    total = before + max(lengths) + after

    pygame.init()
    renderers = [Renderer(track) for _ in recs]
    t = Type()
    names = ("PPO", "BEST HAND-TUNED DRIVER")
    outcome = ("SLIDES OFF", "FEELS THE ICE AND BRAKES")
    frames, delays, every = [], [], 3
    slid = [False, False]
    for k in range(0, total, every):
        canvas = pygame.Surface((2 * W + GAP, TOP + H + BOTTOM))
        canvas.fill(INK)
        t.draw(canvas, f"LAP {lap}: MEMORY SAYS DRY - BUT THE ICE HAS MOVED HERE", W + GAP // 2, 7,
               "cream", font.SMALL, "c")
        for i, (rec, (s, _), ren) in enumerate(zip(recs, spans, renderers)):
            tick = min(max(0, s - before + k), len(rec.snapshots) - 1)
            snap = rec.snapshot_at(tick)
            frame = ren.render(snap, FrameContext(ice=rec.scenario.active(snap.lap)))
            x = i * (W + GAP)
            canvas.blit(frame, (x, TOP))
            label = names[i]
            slid[i] = slid[i] or snap.recovering
            if k >= before + 20 and (i == 1 or slid[i] or k >= before + lengths[0]):
                label = f"{names[i]}: {outcome[i]}"
            t.draw(canvas, label, x + W // 2, TOP + H + 5, "gold" if i == 0 else "teal", font.SMALL, "c")
        frames.append(to_array(canvas, args.scale))
        delays.append(round(100 * every / PHYSICS_HZ))
    # closing card: the rate, so the example is read as an example
    card = pygame.Surface((2 * W + GAP, TOP + H + BOTTOM))
    card.fill(INK)
    lines = (("AT BENDS WHERE THE MEMORY WRONGLY SAYS DRY", "cream"),
             (f"PPO SLIDES OFF IN {ppo_rate:.0%} OF THEM", "gold"),
             (f"THE HAND-TUNED DRIVER IN {hand_rate:.0%}", "teal"))
    for j, (text, face) in enumerate(lines):
        t.draw(card, text, W + GAP // 2, 80 + 22 * j, face, font.SMALL, "c")
    frames.append(to_array(card, args.scale))
    delays.append(350)
    path = write_gif(args.out, frames, delays)
    print(f"{path} ({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
