"""The README clips: two drivers side by side at one icy bend, in the game's own graphics.

  feel    lap 1, memory empty, identical ice: PPO trained where the memory was always right against PPO
          trained where it was useless (docs/results/clip_memory_feel.gif)
  wrong   ice moves a quarter of the time; the memory wrongly says "dry". PPO with memory against the
          best hand-tuned driver (docs/results/clip_memory_wrong.gif)

Everything is chosen by fixed rules, not by eye. PPO agents: the median training seed by race time
(for PPO with memory, among the seeds that use the memory). Race: the first test race, by seed, where
the left driver's outcome at such a bend is the typical one for the story and the right driver's is
the opposite. The closing card gives the rates over all 128 test races, so the clip is an example of
the rate, not a substitute for it.

    uv run python scripts/make_clip.py feel|wrong
"""
from __future__ import annotations

import argparse
import json
import statistics
import os


os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402
from metrics import attributable_bends, icy_bend_where_memory_says  # noqa: E402
from settings import CELLS, DOCS, EVAL, ROOT, normative_best, run_dir, trials  # noqa: E402

from frostline.contracts import PHYSICS_HZ, FrameContext  # noqa: E402
from frostline.render import font  # noqa: E402
from frostline.render.compare import to_array  # noqa: E402
from frostline.render.gif import write_gif  # noqa: E402
from frostline.render.hud import Type  # noqa: E402
from frostline.render.renderer import Renderer  # noqa: E402
from frostline.rl.evaluate import run_race  # noqa: E402
from frostline.track import ICE_ZONES, harbour_circuit  # noqa: E402

W, H, GAP, TOP, BOTTOM = 320, 180, 4, 22, 16
INK, PANEL = (25, 22, 48), (44, 42, 84)


def median_seed(cell: str, variant: str, mode: str, users_only: bool) -> int:
    if users_only:
        study = json.loads((DOCS / "study" / f"{cell}.json").read_text())
        ranked = sorted((r["race_time"], r["seed"]) for r in study["memory_runs"] if r["uses_memory"])
    else:
        ranked = sorted((sum(x["seconds"] for x in json.loads(p.read_text())["races"]),
                         int(p.name.split("_seed")[1].split("_")[0]))
                        for p in (EVAL / cell).glob(f"{variant}_seed*_{mode}.json"))
    return ranked[(len(ranked) - 1) // 2][1]


def choose(left: list, right: list, left_says, right_says, left_slides: bool):
    """First (race, lap, bend) where left slides off (or not, per left_slides) and right does the opposite,
    with both drivers' rates of sliding off at the bends their filter selects."""
    def slid(x: dict) -> bool:
        return x["recoveries"] > 0

    pick = None
    for a, b in zip(left, right):
        assert a["seed"] == b["seed"]
        other = {(x["lap"], x["bend"]) for x in attributable_bends(b)
                 if icy_bend_where_memory_says(x, right_says) and slid(x) != left_slides}
        for x in attributable_bends(a):
            if (icy_bend_where_memory_says(x, left_says) and slid(x) == left_slides
                    and (x["lap"], x["bend"]) in other):
                pick = pick or (a["seed"], x["lap"], x["bend"])

    def rate(races: list, says) -> float:
        hits = [slid(x) for r in races for x in attributable_bends(r) if icy_bend_where_memory_says(x, says)]
        return sum(hits) / len(hits)

    return pick, rate(left, left_says), rate(right, right_says)


def choose_lap1(left: list, right: list):
    """First (race, 1, bend) where left slides off at a lap-1 icy bend and right does not, with both
    drivers' lap-1 slide-off rates."""
    pick, hits = None, ([], [])
    for a, b in zip(left, right):
        assert a["seed"] == b["seed"]
        slid_b = {x["bend"]: x["recoveries"] > 0 for x in attributable_bends(b) if x["lap"] == 1 and x["icy"]}
        for x in attributable_bends(a):
            if x["lap"] == 1 and x["icy"]:
                hits[0].append(x["recoveries"] > 0)
                if x["recoveries"] > 0 and slid_b.get(x["bend"]) is False:
                    pick = pick or (a["seed"], 1, x["bend"])
        hits[1].extend(slid_b.values())
    return pick, sum(hits[0]) / len(hits[0]), sum(hits[1]) / len(hits[1])


def record(agent, cell: str, seed: int, memory: str):
    scenario = CELLS[cell][0].draw(seed, "eval")
    _, rec, _ = run_race(agent, scenario, seed, memory, record=True)
    return rec


def window(rec, lap: int, bend: str, length: float) -> tuple[int, int]:
    a, b = ICE_ZONES[bend]
    progress = [s.progress for s in rec.snapshots]
    start = next(k for k, x in enumerate(progress) if x >= (lap - 1) * length + a)
    end = next((k for k, x in enumerate(progress) if x >= (lap - 1) * length + b), len(progress) - 1)
    return start, end


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("story", choices=("feel", "wrong"))
    ap.add_argument("--scale", type=int, default=1, help="integer upscale of the 320x180 frames")
    ap.add_argument("--every", type=int, default=4, help="keep one frame in this many physics ticks")
    ap.add_argument("--before", type=float, default=1.5, help="seconds shown before the bend")
    ap.add_argument("--after", type=float, default=2.0, help="seconds shown after the bend")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from frostline.rl.baselines import TrustPlanThrottle
    from frostline.rl.ppo import PPOPolicy
    track = harbour_circuit()

    def races(cell: str, name: str) -> list[dict]:
        return trials(cell, name)["races"]

    if args.story == "feel":
        cell = "p0"        # lap 1 has the same ice at every setting; only lap 1 is shown
        # the pre-registered replication's agents: arm A (map always right) and arm B (map useless)
        follow = ROOT / "runs" / "eval" / "followup"

        def follow_races(arm: str, seed: int) -> list[dict]:
            return json.loads((follow / arm / f"seed{seed}_on.json").read_text())["races"]

        def follow_median(arm: str) -> int:
            ranked = sorted((sum(x["seconds"] for x in json.loads(p.read_text())["races"]),
                             int(p.name.split("seed")[1].split("_")[0])) for p in (follow / arm).glob("seed*_on.json"))
            return ranked[(len(ranked) - 1) // 2][1]
        left, right = follow_median("A"), follow_median("B")
        arms = json.loads((DOCS / "followup.json").read_text())["arms"]

        def group(arm: str) -> float:
            return sum(arms[arm]["lap1"]) / len(arms[arm]["lap1"]) / 100
        left_group, right_group = "A", "B"
        pick, lrate, rrate = choose_lap1(follow_races("A", left), follow_races("B", right))
        drivers = [(PPOPolicy.load(ROOT / "runs" / "ppo" / "followup" / "A" / f"seed{left}" / "agent.pt"), "on"),
                   (PPOPolicy.load(ROOT / "runs" / "ppo" / "followup" / "B" / f"seed{right}" / "agent.pt"), "on")]
        header = "LAP 1: MEMORY STILL EMPTY - SAME ICE FOR BOTH"
        names = ("TRAINED: MEMORY ALWAYS RIGHT", "TRAINED: MEMORY USELESS")
        outcome = ("SLIDES OFF", "STAYS ON THE ROAD")
        card = ("AT ICY BENDS ON LAP 1 OF THE TEST RACES",
                f"THIS ALWAYS-RIGHT-MEMORY AGENT SLIDES OFF AT {lrate:.0%} - ITS GROUP {group(left_group):.0%}",
                f"THIS USELESS-MEMORY AGENT AT {rrate:.0%} - ITS GROUP {group(right_group):.0%}")
    if args.story == "wrong":
        cell = "base"
        seed = median_seed(cell, "on", "on", True)
        pick, lrate, rrate = choose(races(cell, f"on_seed{seed}_on"), races(cell, "normative_on"), "dry", "dry", True)
        best, (ticks, short) = normative_best(cell)
        drivers = [(PPOPolicy.load(run_dir(cell, "on", seed) / "agent.pt"), "on"),
                   (TrustPlanThrottle(track, best["m_dry"], best["m_icy"], react=True, react_ticks=ticks,
                                      react_shortfall=short), "on")]
        header = "LAP {lap}: MEMORY SAYS DRY - BUT THE ICE HAS MOVED HERE"
        names = ("PPO WITH MEMORY", "BEST HAND-TUNED DRIVER")
        outcome = ("SLIDES OFF", "FEELS THE ICE AND BRAKES")
        res = json.loads((DOCS / "results.json").read_text())
        group = statistics.fmean(next(r for r in res if r["p"] == 0.25)["slide_off_memory_says_dry"]) / 100
        card = ("AT BENDS WHERE THE MEMORY WRONGLY SAYS DRY",
                f"THIS PPO AGENT SLIDES OFF AT {lrate:.0%} OF THEM - ITS GROUP {group:.0%}",
                f"THE HAND-TUNED DRIVER AT {rrate:.0%}")
    if pick is None:
        print("no race matches the rule")
        return 1
    race_seed, lap, bend = pick
    print(f"{args.story}: setting {cell}, race {race_seed}, lap {lap}, {bend}; rates {lrate:.0%} / {rrate:.0%}")
    recs = [record(agent, cell, race_seed, memory) for agent, memory in drivers]
    spans = [window(r, lap, bend, track.length) for r in recs]
    before, after = int(args.before * PHYSICS_HZ), int(args.after * PHYSICS_HZ)
    lengths = [e - s for s, e in spans]
    total = before + max(lengths) + after
    slides = [outcome[i] == "SLIDES OFF" for i in range(2)]

    pygame.init()
    renderers = [Renderer(track) for _ in recs]
    t = Type()
    frames, delays, every = [], [], args.every
    slid = [False, False]
    braked = [False, False]
    for k in range(0, total, every):
        canvas = pygame.Surface((2 * W + GAP, TOP + H + BOTTOM))
        canvas.fill(INK)
        t.draw(canvas, header.format(lap=lap), W + GAP // 2, 7,
               "cream", font.SMALL, "c")
        for i, (rec, (s, _), ren) in enumerate(zip(recs, spans, renderers)):
            tick = min(max(0, s - before + k), len(rec.snapshots) - 1)
            snap = rec.snapshot_at(tick)
            frame = ren.render(snap, FrameContext(ice=rec.scenario.active(snap.lap)))
            x = i * (W + GAP)
            canvas.blit(frame, (x, TOP))
            label = names[i]
            slid[i] = slid[i] or snap.recovering
            # "feels the ice and brakes" appears when that driver brakes inside the bend
            braked[i] = braked[i] or (k >= before and snap.demand < -0.1)
            done = braked[i] if args.story == "wrong" else k >= before + lengths[i]
            if k >= before + 20 and (slid[i] if slides[i] else done):
                label = f"{names[i]}: {outcome[i]}"
            t.draw(canvas, label, x + W // 2, TOP + H + 5, "gold" if i == 0 else "teal", font.SMALL, "c")
        frames.append(to_array(canvas, args.scale))
        delays.append(round(100 * every / PHYSICS_HZ))
    # closing card: the rate, so the example is read as an example
    end = pygame.Surface((2 * W + GAP, TOP + H + BOTTOM))
    end.fill(INK)
    for j, (text, face) in enumerate(zip(card, ("cream", "gold", "teal"))):
        t.draw(end, text, W + GAP // 2, 80 + 22 * j, face, font.SMALL, "c")
    frames.append(to_array(end, args.scale))
    delays.append(700)  # long enough to read the closing card
    path = write_gif(DOCS / f"clip_memory_{args.story}.gif", frames, delays)
    print(f"{path} ({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
