"""Train the throttle policy with PPO on the random training schedules.

The defaults (--laps 3, 120 iterations) are the original 3-lap setup. The experiment's agents
are trained by `scripts/study.py train`, which calls this script with each setting's arguments.

    uv run python scripts/train_ppo.py
    uv run python scripts/train_ppo.py --memory masked --seed 1 --iterations 610

Each iteration drives num_envs x num_steps decisions, then updates. Written to <out>/ (default
runs/ppo/<memory>/seed<seed>; runs/ is not in git): agent.pt (final weights), checkpoints/ (every
--checkpoint-every iterations), config.json (arguments, git SHA) and log.jsonl (one line per
iteration). --memory masked trains the no-memory baseline.
--scenario dry --iterations 150 is a smoke test: PPO should overfit one dry scenario.
Update statistics in the log are averages over all minibatches of the update.
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import torch

from frostline.rl.evaluate import git_sha
from frostline.rl.ppo import OBS_DIM, Agent, collect_rollout, compute_gae, ppo_update
from frostline.rl.throttle import MEMORY_MODES
from frostline.rl.vector import VectorThrottleEnv
from frostline.scenario import ONSETS, RECOVER_S, Condition


def mean(xs) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                epilog="The experiment's agents are trained by `scripts/study.py train`; "
                                       "these defaults are the original 3-lap setup.")
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads (tiny nets: 1 is enough)")
    p.add_argument("--memory", choices=MEMORY_MODES, default="on")
    p.add_argument("--scenario", default="random",
                   help="training schedules: random (default), or e.g. dry for an overfit smoke test")
    g = p.add_argument_group("experimental setting; the defaults give the original 3-lap schedules")
    g.add_argument("--laps", type=int, default=3)
    g.add_argument("--p-change", type=float, default=None,
                   help="ice moves at every lap line with this probability (default: once, before the last lap, in half the races)")
    g.add_argument("--onset", choices=ONSETS, default="zone", help="where in a bend the ice starts")
    g.add_argument("--ice-mu", type=float, default=0.5, help="grip on ice (dry is 1.0)")
    g.add_argument("--recover-s", type=float, default=RECOVER_S, help="seconds a crash locks the controls")
    g.add_argument("--obs-noise", type=float, default=0.0, help="sensor noise (scaled units)")
    g.add_argument("--ice-laps", type=int, default=None, help="laps after this one are dry (needs --p-change)")
    p.add_argument("--corrupt", choices=("drop", "lie"), default=None,
                   help="training only: hide memory entries as unmeasured (drop) or as dry (lie)")
    p.add_argument("--corrupt-p", type=float, default=0.0, help="chance per bend and lap of hiding an entry")
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    condition = Condition(args.laps, args.p_change, args.onset, args.ice_mu, args.recover_s, args.obs_noise,
                          args.ice_laps)
    if condition != Condition() and args.scenario != "random":
        p.error("the condition options apply to random training schedules only")
    if args.out is None:
        if args.scenario != "random":
            args.out = Path("runs/ppo") / args.scenario / f"seed{args.seed}"
        elif condition == Condition():
            args.out = Path("runs/ppo") / args.memory / f"seed{args.seed}"
        else:
            args.out = Path("runs/ppo") / condition.name / args.memory / f"seed{args.seed}"

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(
        {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "git": git_sha(),
         "condition": condition.to_dict(), "condition_name": condition.name,
         "ppo_update": {k: v.default for k, v in inspect.signature(ppo_update).parameters.items()
                        if v.kind is inspect.Parameter.KEYWORD_ONLY},
         "network": {"obs_dim": OBS_DIM, "layers": [str(m) for m in Agent().actor]}},
        indent=1) + "\n")

    agent = Agent()
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr)
    source = condition if args.scenario == "random" and condition != Condition() else args.scenario
    envs = VectorThrottleEnv(args.num_envs, scenario=source, seed=args.seed, memory=args.memory,
                             corrupt=args.corrupt, corrupt_p=args.corrupt_p)
    obs = envs.reset()
    start = time.perf_counter()

    with open(args.out / "log.jsonl", "w") as log:
        for iteration in range(args.iterations):
            obs_buf, actions, log_probs, values, rewards, dones, obs, episodes = collect_rollout(
                agent, envs, obs, args.num_steps, args.gamma)

            with torch.no_grad():
                next_value = agent.get_value(torch.as_tensor(obs))
            advantages, returns = compute_gae(rewards, values, dones, next_value, args.gamma, args.lam)

            stats = ppo_update(
                agent, optimizer,
                obs_buf.reshape(-1, obs_buf.shape[-1]), actions.reshape(-1), log_probs.reshape(-1),
                advantages.reshape(-1), returns.reshape(-1))

            finished = [e for e in episodes if e["finished"]]
            row = {"iteration": iteration, "steps": (iteration + 1) * args.num_steps * args.num_envs,
                   "wall_s": round(time.perf_counter() - start, 1),
                   "races": len(episodes), "finished": len(finished),
                   "return": mean([e["return"] for e in episodes]),
                   "seconds": mean([e["seconds"] for e in finished]),
                   "excursions": mean([e["excursions"] for e in episodes]),
                   "lr": optimizer.param_groups[0]["lr"], **stats}
            log.write(json.dumps({k: None if v != v else v for k, v in row.items()}) + "\n")   # NaN -> null
            log.flush()
            print(f"iter {iteration:3d}  steps {row['steps']:7d}  races {len(episodes)}  "
                  f"return {row['return']:6.1f}  finished {len(finished)}/{len(episodes)}  "
                  f"time {row['seconds']:6.1f}  exc {row['excursions']:4.1f}  "
                  f"ent {stats['entropy']:.2f}  vloss {stats['value_loss']:.3f}  "
                  f"kl {stats['approx_kl']:.3f}  clip {stats['clip_frac']:.2f}", flush=True)
            if args.checkpoint_every and (iteration + 1) % args.checkpoint_every == 0:
                (args.out / "checkpoints").mkdir(exist_ok=True)
                torch.save(agent.state_dict(), args.out / "checkpoints" / f"iter{iteration + 1:04d}.pt")

    torch.save(agent.state_dict(), args.out / "agent.pt")
    print(f"saved {args.out / 'agent.pt'}")


if __name__ == "__main__":
    main()
