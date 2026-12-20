"""The main study's tables, from the test races in runs/eval/at_p/ (scripts/study.py evaluate).

Every driver raced the same 128 held-out races per setting, with the ice redrawn at each lap line with
the setting's probability p. Per setting:

  race time           mean 5-lap time per driver (PPO: per training seed, then mean and 95% interval
                      over seeds)
  memory gain         PPO without memory minus PPO with memory, race time (Welch 95% interval over
                      seeds)
  laps 2-5 control    laps 2-5 time of the memory agents trained at p = 1 (same inputs, but the
                      memory carries no information) minus this setting's memory agents
  reliance            race time with the memory shuffled between bends minus with it in place
  slide-offs          share of icy bends (laps 2+) where the driver needed a recovery, split by the
                      schedule into newly iced bends (dry last lap, so the memory is out of date) and
                      bends that stayed icy (the memory is right); every driver on the same bends
  worse on new ice    training seeds that slide off more on newly iced bends than on those that stayed
                      icy: a comparison within each agent, so training luck cancels out

    uv run python scripts/results.py      # docs/results/results.md and results.json
"""
from __future__ import annotations

import json
import statistics

from metrics import later_laps, race_time, slide_off_by_ice_age, slide_off_lap1, slide_off_rate
from settings import DOCS, P_CELLS, p_of, trials, trials_per_seed
from stats import ci, spearman, spearman_permutation_p, welch


def drop_none(xs: list) -> list:
    return [x for x in xs if x is not None]


def cell_results(cell: str) -> dict:
    on, sh = trials_per_seed(cell, "on", "on"), trials_per_seed(cell, "on", "shuffled")
    nomem = trials_per_seed(cell, "masked", "masked")
    useless = trials_per_seed("p1", "on", "on")      # memory agents trained where the memory carries no information
    oracle, hand_on, hand_sh = trials(cell, "oracle_on"), trials(cell, "normative_on"), trials(cell, "normative_shuffled")
    return {
        "p": p_of(cell),
        "ppo_memory": [race_time(r) for r in on],
        "ppo_no_memory": [race_time(r) for r in nomem],
        "hand_tuned": race_time(hand_on),
        "oracle": race_time(oracle),
        "memory_gain": welch([race_time(r) for r in nomem], [race_time(r) for r in on]),
        "ppo_memory_later_laps": [later_laps(r) for r in on],
        "ppo_no_memory_later_laps": [later_laps(r) for r in nomem],
        "later_laps_gain_vs_no_memory": welch([later_laps(r) for r in nomem], [later_laps(r) for r in on]),
        "later_laps_gain_vs_p1_memory": welch([later_laps(r) for r in useless], [later_laps(r) for r in on]),
        "reliance": ci([race_time(s) - race_time(o) for o, s in zip(on, sh)]),
        "hand_tuned_reliance": race_time(hand_sh) - race_time(hand_on),
        "race_time_gain_vs_p1_memory": welch([race_time(r) for r in useless], [race_time(r) for r in on]),
        "slide_off_lap1": [slide_off_lap1(r) for r in on],
        "no_memory_slide_off_lap1": [slide_off_lap1(r) for r in nomem],
        "hand_tuned_slide_off_lap1": slide_off_lap1(hand_on),
        "slide_off_new_ice": [slide_off_by_ice_age(r)[0] for r in on],
        "slide_off_old_ice": [slide_off_by_ice_age(r)[1] for r in on],
        "no_memory_slide_off_new_ice": [slide_off_by_ice_age(r)[0] for r in nomem],
        "no_memory_slide_off_old_ice": [slide_off_by_ice_age(r)[1] for r in nomem],
        "hand_tuned_slide_off_new_ice": slide_off_by_ice_age(hand_on)[0],
        "slide_off_memory_says_icy": [slide_off_rate(r, "icy") for r in on],
        "slide_off_memory_says_dry": [slide_off_rate(r, "dry") for r in on],
        "slide_off_no_memory": [slide_off_rate(r) for r in nomem],
        "hand_tuned_slide_off": slide_off_rate(hand_on),
        "timeouts": {"ppo_memory": sum(x["timed_out"] for r in on for x in r["races"]),
                     "ppo_memory_shuffled": sum(x["timed_out"] for r in sh for x in r["races"]),
                     "ppo_no_memory": sum(x["timed_out"] for r in nomem for x in r["races"]),
                     "hand_tuned": sum(x["timed_out"] for x in hand_on["races"])},
        "ppo_seeds": len(on), "no_memory_seeds": len(nomem), "races": len(on[0]["races"]),
    }


def worse_on_new_ice(r: dict) -> str:
    pairs = [(n, o) for n, o in zip(r["slide_off_new_ice"], r["slide_off_old_ice"]) if n is not None and o is not None]
    return f"{sum(n > o for n, o in pairs)} of {len(pairs)}" if pairs else "-"


def fmt_ci(iv, d=1) -> str:
    return "-" if iv is None else f"{iv[0]:.{d}f} ({iv[1]:.{d}f} to {iv[2]:.{d}f})"


def pct(xs) -> str:
    xs = drop_none(xs) if isinstance(xs, list) else xs
    if xs is None or xs == []:
        return "-"
    if not isinstance(xs, list):
        return f"{xs:.0f}%"
    return f"{statistics.fmean(xs):.0f}% ({min(xs):.0f}-{max(xs):.0f})"


def main() -> int:
    res = [cell_results(c) for c in P_CELLS]
    xs = [r["p"] for r in res for v in drop_none(r["slide_off_lap1"])]
    ys = [v for r in res for v in drop_none(r["slide_off_lap1"])]
    rho, rho_p = spearman(xs, ys), spearman_permutation_p(xs, ys)
    head = " | ".join(f"p = {r['p']:g}" for r in res)
    rows = [
        ("ORACLE (reads the hidden grip)", [f"{r['oracle']:.1f}" for r in res]),
        ("SCRIPTED: best hand-tuned driver", [f"{r['hand_tuned']:.1f}" for r in res]),
        ("PPO with memory", [f"{statistics.fmean(r['ppo_memory']):.1f}" for r in res]),
        ("PPO without memory", [f"{statistics.fmean(r['ppo_no_memory']):.1f}" for r in res]),
        ("Memory gain, PPO (95% interval)", [fmt_ci(r["memory_gain"]) for r in res]),
        ("Race-time gain over memory agents trained at p = 1", [fmt_ci(r["race_time_gain_vs_p1_memory"]) for r in res]),
        ("Laps 2-5, PPO with memory", [f"{statistics.fmean(r['ppo_memory_later_laps']):.1f}" for r in res]),
        ("Laps 2-5, PPO without memory", [f"{statistics.fmean(r['ppo_no_memory_later_laps']):.1f}" for r in res]),
        ("Laps 2-5 gain over PPO without memory", [fmt_ci(r["later_laps_gain_vs_no_memory"]) for r in res]),
        ("Laps 2-5 gain over memory agents trained at p = 1", [fmt_ci(r["later_laps_gain_vs_p1_memory"]) for r in res]),
        ("Reliance: slower with shuffled memory, PPO", [fmt_ci(r["reliance"]) for r in res]),
        ("Reliance, best hand-tuned driver", [f"{r['hand_tuned_reliance']:.1f}" for r in res]),
        ("Lap 1 (memory empty): slide-offs, PPO with memory: mean (seed range)", [pct(r["slide_off_lap1"]) for r in res]),
        ("Lap 1: slide-offs, PPO without memory", [pct(r["no_memory_slide_off_lap1"]) for r in res]),
        ("Lap 1: slide-offs, best hand-tuned driver", [pct([r["hand_tuned_slide_off_lap1"]]) for r in res]),
        ("Slide-offs, PPO with memory, newly iced bends: mean (seed range)", [pct(r["slide_off_new_ice"]) for r in res]),
        ("Slide-offs, PPO with memory, bends icy last lap too", [pct(r["slide_off_old_ice"]) for r in res]),
        ("Memory agents sliding off more on new ice than old", [worse_on_new_ice(r) for r in res]),
        ("Slide-offs, PPO without memory, newly iced bends", [pct(r["no_memory_slide_off_new_ice"]) for r in res]),
        ("Slide-offs, PPO without memory, bends icy last lap too", [pct(r["no_memory_slide_off_old_ice"]) for r in res]),
        ("Slide-offs, PPO without memory, any icy bend", [pct(r["slide_off_no_memory"]) for r in res]),
        ("Slide-offs, best hand-tuned driver, any icy bend", [pct(r["hand_tuned_slide_off"]) for r in res]),
        ("Timed-out races (PPO memory / shuffled / no memory / hand-tuned)",
         [" / ".join(str(v) for v in r["timeouts"].values()) for r in res]),
    ]
    lines = ["# Results at each chance of the ice moving", "",
             f"{res[0]['races']} held-out test races per driver and setting; PPO: {res[0]['ppo_seeds']}-"
             f"{max(r['ppo_seeds'] for r in res)} training seeds with memory, {res[0]['no_memory_seeds']} "
             "without (one set, trained at p = 0.25: without memory a policy cannot tell p apart). Seconds per "
             "5-lap race unless stated; intervals are Welch or t 95% intervals over training seeds. Slide-offs: "
             "share of icy bends that needed a recovery, counted at bends whose previous bend on the same lap is dry; "
             "newly iced = dry last lap. Lap 1 has the same ice at every p and an empty memory for every driver. "
             f"Across the {len(ys)} memory agents, Spearman correlation of training p with lap-1 slide-offs: "
             f"{rho:.2f} (permutation p = {rho_p:.4f}).", "",
             f"| | {head} |", "|---" * (len(res) + 1) + "|"]
    lines += [f"| {name} | {' | '.join(vals)} |" for name, vals in rows]
    DOCS.joinpath("results.md").write_text("\n".join(lines) + "\n")
    DOCS.joinpath("results.json").write_text(json.dumps(res, indent=1) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
