"""The README's figures and tables, from the test races in runs/eval/at_p/ (scripts/study.py evaluate).

Every driver raced the same 128 held-out races per setting, with the ice redrawn at each lap line with
the setting's probability p. Per setting:

  race time           mean 5-lap time per driver (PPO: per training seed, then mean and 95% interval
                      over seeds)
  memory gain         PPO without memory minus PPO with memory, race time (Welch 95% interval over
                      seeds)
  laps 2-5 control    laps 2-5 time of the memory agents trained at p = 1 (same inputs, but the
                      memory carries no information) minus this setting's memory agents
  reliance            race time with the memory shuffled between bends minus with it in place
  slide-offs          share of icy bends (laps 2+) where the driver needed a recovery, with the real
                      memory: split by whether the memory said "icy" or (wrongly) "dry"; PPO without
                      memory: any icy bend

    uv run python scripts/results.py      # docs/results/race_times.png, slide_offs.png, results.md
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from study import CELLS, EVAL, ICY_EVIDENCE, ci, welch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "results"
P_CELLS = ("p0", "base", "p0.5", "p0.75", "p1")
BLUE, ORANGE, GREY, INK = "#257DE0", "#F47230", "#8C8C8C", "#191919"


def load(cell: str, name: str) -> dict | None:
    path = EVAL / cell / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def race_time(r: dict) -> float:
    """Mean race time; a timed-out race counts at the time limit."""
    return statistics.fmean(x["seconds"] for x in r["races"])


def later_laps(r: dict) -> float:
    """Mean time for laps 2-5 of the finished races, when the memory is available."""
    return statistics.fmean(sum(x["lap_seconds"][1:]) for x in r["races"] if x["finished"])


def slide_off_rate(r: dict, says: str | None = None) -> float | None:
    """Share of icy bends, laps 2+, with a recovery. says: "icy" or "dry" filters on what the memory
    showed (valid entries only); None counts every icy bend."""
    hits = []
    for race in r["races"]:
        for b in race["bends"]:
            if b["lap"] < 2 or not b["icy"]:
                continue
            if says is not None and (not b["valid"] or (b["evidence"] > ICY_EVIDENCE) != (says == "icy")):
                continue
            hits.append(b["recoveries"] > 0)
    return 100 * statistics.fmean(hits) if hits else None


def seeds(cell: str, variant: str, mode: str) -> list[dict]:
    return [r for f in sorted((EVAL / cell).glob(f"{variant}_seed*_{mode}.json"))
            if (r := json.loads(f.read_text()))]


def drop_none(xs: list) -> list:
    return [x for x in xs if x is not None]


def cell_results(cell: str) -> dict:
    on, sh = seeds(cell, "on", "on"), seeds(cell, "on", "shuffled")
    nomem = seeds(cell, "masked", "masked")
    useless = seeds("p1", "on", "on")
    oracle, hand_on, hand_sh = load(cell, "oracle_on"), load(cell, "normative_on"), load(cell, "normative_shuffled")
    return {
        "p": CELLS[cell][0].p_change,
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


def style(ax, title: str) -> None:
    ax.set_title(title, fontsize=12, loc="left", color=INK)
    ax.set_xlabel("Chance the ice moves each lap")
    ax.grid(axis="y", color="#E2E2E2", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def mean_band(ax, ps, per_seed, colour, label, offset=0.0, ls="-", band=True):
    """Mean over training seeds with a 95% band, and one small dot per seed."""
    keep = [(p, drop_none(s)) for p, s in zip(ps, per_seed) if len(drop_none(s)) >= 2]
    xs = [p + offset for p, _ in keep]
    for p, s in keep:
        ax.scatter([p + offset] * len(s), s, s=10, color=colour, alpha=0.45, lw=0, zorder=2)
    ax.plot(xs, [statistics.fmean(s) for _, s in keep], ls, marker="o", color=colour, lw=2, ms=6,
            label=label, zorder=4)
    if band:
        bands = [ci(s) for _, s in keep]
        ax.fill_between(xs, [b[1] for b in bands], [b[2] for b in bands], color=colour, alpha=0.12, lw=0)


def race_time_figure(res: list[dict], path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ps = [r["p"] for r in res]
    mean_band(ax, ps, [r["ppo_no_memory"] for r in res], GREY, "PPO without memory (10 seeds)", offset=-0.015)
    mean_band(ax, ps, [r["ppo_memory"] for r in res], BLUE, "PPO with memory (5-10 seeds)", offset=0.015)
    ax.plot(ps, [r["hand_tuned"] for r in res], "-o", color=ORANGE, lw=2, ms=6, label="Best hand-tuned driver")
    ax.plot(ps, [r["oracle"] for r in res], "--", color=INK, lw=1.5, label="Knows where the ice is")
    style(ax, "5-lap race time (lower is faster)")
    ax.set_ylabel("seconds")
    ax.set_xticks(ps, [f"{p:g}" for p in ps])
    ax.set_ylim(top=272)
    ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def slide_off_figure(res: list[dict], path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ps = [r["p"] for r in res]                    # at p = 0 the memory is never wrong: no "dry" point
    mean_band(ax, ps, [r["slide_off_memory_says_dry"] for r in res], BLUE,
              'PPO with memory, memory wrongly says "dry"', offset=0.012, band=False)
    mean_band(ax, ps, [r["slide_off_memory_says_icy"] for r in res], BLUE,
              'PPO with memory, memory says "icy"', offset=0.004, ls="--", band=False)
    mean_band(ax, ps, [r["slide_off_no_memory"] for r in res], GREY, "PPO without memory", offset=-0.004,
              band=False)
    ax.plot(ps, [r["hand_tuned_slide_off"] for r in res], "-o", color=ORANGE, lw=2, ms=6,
            label="Best hand-tuned driver (either)", zorder=3)
    style(ax, "Icy bends where the driver slides off the road, laps 2-5")
    ax.set_ylabel("% of icy bends")
    ax.set_xticks(ps, [f"{p:g}" for p in ps])
    ax.set_ylim(-3, 118)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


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
    race_time_figure(res, DOCS / "race_times.png")
    slide_off_figure(res, DOCS / "slide_offs.png")
    head = " | ".join(f"p = {r['p']:g}" for r in res)
    rows = [
        ("Knows where the ice is", [f"{r['oracle']:.1f}" for r in res]),
        ("Best hand-tuned driver", [f"{r['hand_tuned']:.1f}" for r in res]),
        ("PPO with memory", [f"{statistics.fmean(r['ppo_memory']):.1f}" for r in res]),
        ("PPO without memory", [f"{statistics.fmean(r['ppo_no_memory']):.1f}" for r in res]),
        ("Memory gain, PPO (95% interval)", [fmt_ci(r["memory_gain"]) for r in res]),
        ("Laps 2-5, PPO with memory", [f"{statistics.fmean(r['ppo_memory_later_laps']):.1f}" for r in res]),
        ("Laps 2-5, PPO without memory", [f"{statistics.fmean(r['ppo_no_memory_later_laps']):.1f}" for r in res]),
        ("Laps 2-5 gain over PPO without memory", [fmt_ci(r["later_laps_gain_vs_no_memory"]) for r in res]),
        ("Laps 2-5 gain over memory agents trained at p = 1", [fmt_ci(r["later_laps_gain_vs_p1_memory"]) for r in res]),
        ("Reliance: slower with shuffled memory, PPO", [fmt_ci(r["reliance"]) for r in res]),
        ("Reliance, best hand-tuned driver", [f"{r['hand_tuned_reliance']:.1f}" for r in res]),
        ('Slide-offs, PPO, memory says "icy": mean (seed range)', [pct(r["slide_off_memory_says_icy"]) for r in res]),
        ('Slide-offs, PPO, memory wrongly says "dry"', [pct(r["slide_off_memory_says_dry"]) for r in res]),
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
             "share of icy bends on laps 2-5 that needed a recovery, with the real memory.", "",
             f"| | {head} |", "|---" * (len(res) + 1) + "|"]
    lines += [f"| {name} | {' | '.join(vals)} |" for name, vals in rows]
    DOCS.joinpath("results.md").write_text("\n".join(lines) + "\n")
    DOCS.joinpath("results.json").write_text(json.dumps(res, indent=1) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
