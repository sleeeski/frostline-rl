"""The README figures, in plain standard forms.

    fig_reliance.png     how much each driver relies on its memory, against p
    fig_slide_offs.png   slide-offs where the memory is wrong or empty, against p
    fig2_tests.png       the pre-registered lap-1 comparisons (bar chart)
    fig1_learning.png    learning curves of the 4x-training groups
    fig_race_times.png   race time against p

Reads results.json (main study) and the follow-up's cached evaluations and checkpoint curves; run
`results.py` and `followup.py all` first.
    uv run python scripts/readme_figures.py
"""

from __future__ import annotations

import json
import statistics

import followup as f
import matplotlib.pyplot as plt
from metrics import slide_off_by_ice_age
from settings import DOCS
from stats import ci

BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#257DE0", "#F47230", "#00B894", "#8C8C8C", "#191919", "#666666"
STEPS = 8192 / 1e6  # million decisions per PPO iteration
PS = [0, 0.25, 0.5, 0.75, 1]
# memory agents trained 4x as long, by training p (all but A-long added after seeing the results)
LONG = {0.0: "A-long", 0.25: "Q-long", 0.5: "M-long", 0.75: "T-long", 1.0: "B-long"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#444444", "axes.labelcolor": INK, "xtick.color": "#444444", "ytick.color": "#444444",
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E6E6E6", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
    })


def mean_ci(vals, top: float | None = None) -> tuple[float, float, float]:
    """Mean and 95% t interval; with top, a rate clipped to [0, top]."""
    vals = [v for v in vals if v is not None]
    m, iv = statistics.fmean(vals), ci(vals)
    if not iv:
        return m, m, m
    return (m, max(iv[1], 0), min(iv[2], top)) if top is not None else (m, iv[1], iv[2])


def errorline(ax, xs, stats_, **kw) -> None:
    ax.errorbar(xs, [m for m, _, _ in stats_], yerr=[[m - lo for m, lo, _ in stats_], [hi - m for m, _, hi in stats_]],
                capsize=3, **kw)


def long_points(per_arm: dict, top: float | None = None) -> tuple[list[float], list[tuple]]:
    """(p, mean/ci) for the 4x-training memory agents that exist."""
    xs, st = [], []
    for p, arm in LONG.items():
        vals = per_arm.get(arm)
        if vals:
            xs.append(p)
            st.append(mean_ci(vals, top))
    return xs, st


def new_ice_rates(arm: str) -> list[float]:
    out = []
    for path in sorted((f.EVAL / arm).glob("seed*_on.json")):
        new, _ = slide_off_by_ice_age(json.loads(path.read_text()))
        if new is not None:
            out.append(new)
    return out


def reliance(res: list[dict], summ: dict) -> None:
    """Seconds per race the memory saves (scrambled minus intact), against p, for three drivers."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    errorline(ax, PS, [tuple(r["reliance"]) for r in res], color=BLUE, lw=2.2, marker="o", ms=6,
              label="PPO with memory (5M steps)")
    path = DOCS / "plan_only_reliance.json"
    if path.exists():
        blind = json.loads(path.read_text())
        ax.plot([r["p"] for r in blind], [r["reliance"] for r in blind], color=AQUA, lw=2, ls="--", marker="s",
                ms=5, mfc="white", label="Hand-tuned driver without slip detector")
    ax.plot(PS, [r["hand_tuned_reliance"] for r in res], color=AQUA, lw=2, marker="s", ms=5,
            label="Hand-tuned driver with slip detector")
    xs, st = long_points({a: summ[a]["shuffle_cost"] for a in LONG.values() if a in summ})
    errorline(ax, [x + 0.015 for x in xs], st, color=BLUE, lw=1.4, ls="--", marker="o", ms=7, mfc="white",
              mew=2, label="PPO with memory (20M steps)")
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xticks(PS)
    ax.set_xlabel("Chance the ice moves each lap (p)")
    ax.set_ylabel("Seconds lost when the memory is scrambled")
    ax.set_title("How much each driver relies on its memory", loc="left", fontsize=12, color=INK)
    ax.legend(loc="upper right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(DOCS / "fig_reliance.png")
    plt.close(fig)


def slide_offs(res: list[dict], summ: dict) -> None:
    """Slide-off rate against p: where the memory wrongly says dry, and on lap 1 (memory empty)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=150, sharey=True)
    panels = [("Where the memory wrongly says dry", "slide_off_new_ice", "no_memory_slide_off_new_ice",
               "hand_tuned_slide_off_new_ice", {a: new_ice_rates(a) for a in LONG.values()}),
              ("On lap 1, where the memory is empty", "slide_off_lap1", "no_memory_slide_off_lap1",
               "hand_tuned_slide_off_lap1", {a: summ[a]["lap1"] for a in LONG.values() if a in summ})]
    for ax, (title, key, none_key, hand_key, long_vals) in zip(axes, panels):
        rows = [r for r in res if any(v is not None for v in r[key])]
        ps = [r["p"] for r in rows]
        none = mean_ci(rows[0][none_key], 100)  # the same no-memory agents at every p
        ax.axhspan(none[1], none[2], color=GREY, alpha=0.15, lw=0, label="PPO without memory, 5M steps (95% interval)")
        ax.axhline(none[0], color=GREY, lw=1.6, ls="--", label="PPO without memory, 5M steps (mean)")
        ax.plot(ps, [0 if r[hand_key] is None else r[hand_key] for r in rows], color=AQUA, lw=1.8,
                marker="s", ms=5, label="Hand-tuned driver")
        errorline(ax, ps, [mean_ci(r[key], 100) for r in rows], color=BLUE, lw=2, marker="o", ms=6,
                  label="PPO with memory, 5M steps")
        xs, st = long_points(long_vals, 100)
        xs = [x for x in xs if x in ps]
        st = st[-len(xs):] if xs else []
        errorline(ax, [x + 0.02 for x in xs], st, color=BLUE, lw=1.4, ls="--", marker="o", ms=7, mfc="white",
                  mew=2, label="PPO with memory, 20M steps")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xticks(PS)
        ax.set_xlim(-0.08, 1.08)
        ax.set_xlabel("Chance the ice moves each lap (p)")
    axes[0].text(0, 50, "memory\nnever\nwrong", ha="center", va="center", fontsize=8.5, color="#777777")
    axes[0].set_ylabel("Icy bends slid off (%)")
    axes[0].set_ylim(-3, 103)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9.5, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(DOCS / "fig_slide_offs.png")
    plt.close(fig)


def swarm(vals: list[float], width: float = 0.32, step: float = 3.0) -> list[float]:
    """Horizontal offsets so that equal or close values sit side by side instead of on top of each other."""
    offsets, placed = [], []
    for v in vals:
        k = sum(abs(v - u) < step for u in placed)
        placed.append(v)
        offsets.append(((k + 1) // 2) * (1 if k % 2 else -1) * width / 4)
    return offsets


def tests(summ: dict) -> None:
    groups = [("Replication", [("A", "Memory\nalways right\n(p = 0)", BLUE), ("B", "Memory\nuseless\n(p = 1)", ORANGE),
                               ("D", "No memory", GREY)]),
              ("Testing the explanation", [("C", "No memory,\nice only\non lap 1", "#555555"),
                                           ("E", "Memory\nalways right,\n2-lap races", "#1A5296")]),
              ("Secondary", [("F", "Memory\nhalf hidden", BLUE), ("G", "Memory\nhalf falsified", BLUE)])]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    x, ticks, names = 0.0, [], []
    for title, bars in groups:
        start = x
        for arm, name, colour in bars:
            vals = sorted(summ[arm]["lap1"])
            m, lo, hi = mean_ci(vals, 100)
            light = arm in ("F", "G")
            ax.bar(x, m, width=0.7, color=colour, alpha=0.45 if light else 0.85)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=INK, capsize=4, lw=1.2)
            ax.scatter([x + o for o in swarm(vals)], vals, s=12, color=INK, alpha=0.5, lw=0, zorder=3)
            ax.text(x, max(hi, max(vals)) + 3, f"{m:.0f}%", ha="center", fontsize=10, color=INK)
            ticks.append(x)
            names.append(name)
            x += 1
        ax.plot([start - 0.35, x - 0.65], [116, 116], color=MUTED, lw=1)
        ax.text((start + x - 1) / 2, 118, title, ha="center", color=MUTED, fontsize=10)
        x += 0.6
    ax.set_xticks(ticks, names, fontsize=9)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Icy bends slid off on lap 1 (%)")
    ax.set_title("At 5M steps, agents raised on a reliable memory slide off three times as often", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(DOCS / "fig2_tests.png")
    plt.close(fig)


def crossing(xs: list[float], ys: list[float], level: float) -> float:
    """First x where ys falls to level (linear interpolation)."""
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 > level >= y1:
            return x0 + (x1 - x0) * (y0 - level) / (y0 - y1)
    return xs[-1]


def learning_curves(curve: dict) -> None:
    # (group, label, colour, dashed): the useless-memory group was added after seeing the results
    groups = [("A-long", "memory always right (p = 0)", BLUE, False), ("D-long", "no memory", GREY, False),
              ("B-long", "memory useless (p = 1)", ORANGE, True)]
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=150)
    at50 = {}
    for group, label, colour, dashed in groups:
        runs = curve[group]
        iters = sorted({it for r in runs for it, _ in r})
        per = [[v for r in runs for it2, v in r if it2 == it] for it in iters]
        mean = [statistics.fmean(v) for v in per]
        se = [statistics.stdev(v) / len(v) ** 0.5 for v in per]
        # smooth over three checkpoints; single checkpoints are noisy
        sm = lambda xs: [statistics.fmean(xs[max(0, i - 1):i + 2]) for i in range(len(xs))]  # noqa: E731
        mean, se = sm(mean), sm(se)
        xs = [i * STEPS for i in iters]
        at50[group] = crossing(xs, mean, 50)
        ax.fill_between(xs, [m - s for m, s in zip(mean, se)], [m + s for m, s in zip(mean, se)],
                        color=colour, alpha=0.15 if group == "A-long" else 0.10, lw=0)
        ax.plot(xs, mean, color=colour, lw=2.4 if group == "A-long" else 1.6, ls="--" if dashed else "-",
                label=label.replace("\n", " ").capitalize())
    ax.legend(loc="upper right", fontsize=9.5)
    x0, x1 = at50["D-long"], at50["A-long"]
    ax.annotate("", xy=(x1, 50), xytext=(x0, 50), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.2})
    ax.text((x0 + x1) / 2, 52, f"{x1 - x0:.0f}M steps later", ha="center", va="bottom", fontsize=10, color=INK)
    print(f"50% crossing: no memory {x0:.1f}M, always right {x1:.1f}M, useless {at50['B-long']:.1f}M")
    ax.axvline(610 * STEPS, color=MUTED, lw=1, ls=":")
    ax.text(610 * STEPS + 0.2, 3, "5M steps: the main study", color=MUTED, fontsize=9)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Icy bends slid off on lap 1 (%)")
    ax.set_title("A reliable memory delays learning to react to surprise ice", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(DOCS / "fig1_learning.png")
    plt.close(fig)


def race_times(res: list[dict], summ: dict) -> None:
    """Race time against p for every driver, with the 20M-step agents."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    ax.plot(PS, [r["oracle"] for r in res], color=INK, lw=1.2, ls=":", label="Scripted driver that sees the ice")
    ax.plot(PS, [r["hand_tuned"] for r in res], color=AQUA, lw=2, marker="s", ms=5, label="Hand-tuned driver")
    errorline(ax, [p - 0.015 for p in PS], [mean_ci(r["ppo_no_memory"]) for r in res], color=GREY, lw=1.4,
              marker="o", ms=5, alpha=0.7, label="PPO without memory, 5M steps")
    errorline(ax, [p + 0.015 for p in PS], [mean_ci(r["ppo_memory"]) for r in res], color=BLUE, lw=1.4,
              marker="o", ms=5, alpha=0.7, label="PPO with memory, 5M steps")
    xs, st = long_points({a: summ[a]["race_time"] for a in LONG.values() if a in summ})
    errorline(ax, xs, st, color=BLUE, lw=2.2, marker="o", ms=7, mfc="white", mew=2,
              label="PPO with memory, 20M steps")
    errorline(ax, [0.215], [mean_ci(summ["D-long"]["race_time"])], color=GREY, lw=2.2, marker="o", ms=7,
              mfc="white", mew=2, label="PPO without memory, 20M steps")
    ax.set_xticks(PS)
    ax.set_xlabel("Chance the ice moves each lap (p)")
    ax.set_ylabel("5-lap race time (s, lower is better)")
    ax.set_title("Trained for 20M steps, PPO beats the hand-tuned driver", loc="left", fontsize=12, color=INK)
    ax.set_ylim(210, 252)
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(DOCS / "fig_race_times.png")
    plt.close(fig)


def main() -> None:
    style()
    arms = ["A", "B", "C", "D", "E", "F", "G", "D-long"] + list(LONG.values())
    summ = {a: f.arm_summary(a) for a in arms}
    summ = {a: s for a, s in summ.items() if s["lap1"]}
    res = json.loads((DOCS / "results.json").read_text())
    reliance(res, summ)
    slide_offs(res, summ)
    tests(summ)
    learning_curves(f.curves())
    race_times(res, summ)


if __name__ == "__main__":
    main()
