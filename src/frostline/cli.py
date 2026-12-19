"""Command line entry point. pygame is imported only by play/replay/shots."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Resolved from the repository root so `uv run --project <repo> frostline ...` works from any folder.
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "ppo_memory.pt"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="frostline", description="FROSTLINE / Harbour Circuit")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--scenario", default="dry", 
                       help="dry, shift, random[-stable|-shift], eval[-stable|-shift] (ice placed by "
                            "--seed), or a path to a JSON file")
        q.add_argument("--seed", type=int, default=41)

    q = sub.add_parser("play", help="drive in a window")
    common(q)
    q.add_argument("--scale", type=int, default=4, help="integer window scale of 320x180")
    q.add_argument("--driver", choices=("human", "pursuit", "ppo"), default="human",
                   help="ppo: race a trained policy (--model), then watch it")
    q.add_argument("--model", default=str(DEFAULT_MODEL), help="with --driver ppo")
    q.add_argument("--character", choices=("kip", "kajo"), default="kajo")
    q.add_argument("--ghost", metavar="RUN", help="recorded run to race against (default: baseline)")
    q.add_argument("--no-ghost", action="store_true")
    q.add_argument("--mute", action="store_true")
    q.add_argument("--hidden-ice", action="store_true",
                   help="do not paint the ice (key I toggles): feel it, as the agent must. Runs with "
                        "the ice shown are recorded as assisted")

    q = sub.add_parser("run", help="headless race with a scripted or trained driver")
    common(q)
    q.add_argument("--driver", choices=("pursuit", "ppo"), default="pursuit")
    q.add_argument("--model", default=str(DEFAULT_MODEL), help="with --driver ppo")
    q.add_argument("--record", metavar="DIR")

    q = sub.add_parser("replay", help="verify a recorded run, then show it")
    q.add_argument("run")
    q.add_argument("--ghost", metavar="RUN")
    q.add_argument("--scale", type=int, default=4)
    q.add_argument("--verify-only", action="store_true", help="re-simulate and compare, no window")
    q.add_argument("--export", metavar="DIR", help="render PNG frames offscreen instead of a window")
    q.add_argument("--every", type=int, default=2, help="with --export: keep every Nth tick")

    q = sub.add_parser("compare", help="spectator comparison clip of two recorded runs (animated GIF)")
    q.add_argument("main", help="run drawn as the kart (its memory.json, if any, feeds the memory strip)")
    q.add_argument("other", help="run drawn as the ghost")
    q.add_argument("--out", required=True, help="output .gif")
    q.add_argument("--lap", type=int, help="default: the last lap")
    q.add_argument("--bend", help="ice zone to centre on; default: the first bend that turned icy on --lap")
    q.add_argument("--main-label", default=None)
    q.add_argument("--other-label", default=None)
    q.add_argument("--scale", type=int, default=2)
    q.add_argument("--every", type=int, default=4, help="keep every Nth tick (4 = 15 fps)")
    q.add_argument("--stills", metavar="DIR", help="also save the held frame and the exit frame as PNG")

    q = sub.add_parser("shots", help="render screenshots offscreen")
    common(q)
    q.add_argument("--out", default="runs/shots")

    q = sub.add_parser("bench", help="headless throughput, then render frame times")
    common(q)
    q.add_argument("--steps", type=int, default=10000)
    q.add_argument("--no-render", action="store_true")
    q.add_argument("--throttle", type=int, metavar="N", default=0,
                   help="also time the throttle-only vector env with N environments")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        from .headless import run_command as fn
    elif args.cmd == "bench":
        from .headless import bench_command as fn
    elif args.cmd == "replay":
        from .headless import verify_command
        code = verify_command(args)
        if code or args.verify_only:
            return code
        from .app import replay_command as fn
    elif args.cmd == "compare":
        from .app import compare_command as fn
    elif args.cmd == "play":
        from .app import play_command as fn
    else:
        from .app import shots_command as fn
    return fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
