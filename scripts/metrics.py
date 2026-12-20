"""Metrics computed from cached test races (the JSON written by scripts/study.py evaluate).

A trials dict holds one driver's races; each race lists its bends with the lap, whether the bend was
icy, what the memory showed ("evidence", "valid"), the sector time, minimum speed and recoveries.
"""
from __future__ import annotations

import statistics

from stats import ci

# Evaluation-side label: the memory "said icy" at a bend when its evidence is above this. It is not
# the hand-tuned driver's own threshold (rl.baselines.ICE_EVIDENCE = 0.1), which decides how that
# driver drives; this one only classifies what the memory showed. In the p cells the evidence of dry
# bends stays near 0 and that of icy bends above 0.3 (docs/results/memory_validation.md), so 0.2
# reads every entry correctly there. It misreads about half the icy entries in the apex and mu0.7
# settings, which is why it is used for the p settings only.
MEMORY_SAYS_ICY_ABOVE = 0.2
# A bend's counting window starts 30 m before the bend, and for most bends that lead-in overlaps the
# end of the previous bend, where a crash on the previous bend's ice would be counted again. Slide-offs
# are therefore counted only at bends whose previous bend on the same lap is dry.
BEND_ORDER = ("crane", "container", "dock", "lighthouse", "slipway", "net_loft", "harbour")
_PREVIOUS = dict(zip(BEND_ORDER[1:], BEND_ORDER))


def attributable_bends(race: dict):
    """The race's bends whose previous bend on the same lap is dry, so a recovery in the bend's window
    belongs to it."""
    icy = {(b["lap"], b["bend"]): b["icy"] for b in race["bends"]}
    for b in race["bends"]:
        prev = _PREVIOUS.get(b["bend"])
        if prev is None or not icy.get((b["lap"], prev), False):
            yield b
USES_MEMORY_ABOVE = 0.1     # s per bend: a seed "uses" the memory when its shuffle cost's CI is above this


def memory_said_icy(bend: dict) -> bool:
    return bend["evidence"] > MEMORY_SAYS_ICY_ABOVE


def icy_bend_where_memory_says(bend: dict, says: str | None) -> bool:
    """An icy bend on lap 2+ where the memory showed `says` ("icy" or "dry", valid entries only);
    None: any icy bend on lap 2+."""
    if bend["lap"] < 2 or not bend["icy"]:
        return False
    return says is None or (bend["valid"] and memory_said_icy(bend) == (says == "icy"))


def race_time(r: dict) -> float:
    """Mean race time; a timed-out race counts at the time limit."""
    return statistics.fmean(x["seconds"] for x in r["races"])


def later_laps(r: dict) -> float:
    """Mean time for laps 2-5 of the finished races, when the memory is available."""
    return statistics.fmean(sum(x["lap_seconds"][1:]) for x in r["races"] if x["finished"])


def slide_off_rate(r: dict, says: str | None = None) -> float | None:
    """% of icy bends, laps 2+, with a recovery, filtered on what the memory showed (see
    icy_bend_where_memory_says)."""
    hits = [b["recoveries"] > 0 for race in r["races"] for b in attributable_bends(race)
            if icy_bend_where_memory_says(b, says)]
    return 100 * statistics.fmean(hits) if hits else None


def slide_off_by_ice_age(r: dict) -> tuple[float | None, float | None]:
    """% of icy bends (laps 2+) with a recovery, split by the schedule alone: (newly iced: dry last lap,
    stayed icy: icy last lap too). Unlike the memory's label, this does not depend on how the driver drove
    last lap, so every driver is scored on exactly the same bends."""
    new, old = [], []
    for race in r["races"]:
        icy = {(b["lap"], b["bend"]): b["icy"] for b in race["bends"]}
        for b in attributable_bends(race):
            if b["lap"] >= 2 and b["icy"]:
                (old if icy.get((b["lap"] - 1, b["bend"])) else new).append(b["recoveries"] > 0)
    pct = lambda xs: 100 * statistics.fmean(xs) if xs else None      # noqa: E731
    return pct(new), pct(old)


def slide_off_lap1(r: dict) -> float | None:
    """% of icy bends on lap 1 with a recovery. On lap 1 the memory is empty for every driver and the
    ice placements are the same at every setting, so this measures feel alone."""
    hits = [b["recoveries"] > 0 for race in r["races"] for b in attributable_bends(race)
            if b["lap"] == 1 and b["icy"]]
    return 100 * statistics.fmean(hits) if hits else None


def _paired_bends(a: dict, b: dict):
    """(race, bend in a, bend in b) for every lap-2+ bend both drivers completed, same races."""
    for ra, rb in zip(a["races"], b["races"]):
        assert (ra["seed"], ra["scenario"]) == (rb["seed"], rb["scenario"])
        for ba, bb in zip(ra["bends"], rb["bends"]):
            if ba["lap"] >= 2 and ba["sector_s"] is not None and bb["sector_s"] is not None:
                yield ra, ba, bb


def shuffle_cost(on: dict, shuffled: dict) -> dict:
    """How much slower the same weights are with the memory shuffled between bends than in place,
    on the same races, laps 2+ (positive = the memory helps):
      shuffle_cost_per_bend   s per bend
      shuffle_cost_per_race   the same summed over a race's laps 2+ bends, s per race
      uses_memory             the per-bend 95% CI (over this seed's bends) lies above USES_MEMORY_ABOVE
    """
    per_bend, per_race = [], {}
    for race, b_on, b_shuffled in _paired_bends(on, shuffled):
        d = b_shuffled["sector_s"] - b_on["sector_s"]
        per_bend.append(d)
        k = (race["seed"], race["scenario"])
        per_race[k] = per_race.get(k, 0.0) + d
    interval = ci(per_bend)
    return {"shuffle_cost_per_bend": statistics.fmean(per_bend),
            "shuffle_cost_per_race": statistics.fmean(per_race.values()),
            "uses_memory": bool(interval and interval[1] > USES_MEMORY_ABOVE)}


def trust(shuffled: dict) -> float | None:
    """The pooled min-speed measure of trust (m/s; > 0 = slows down when the memory says "icy").

    Minimum speed in the bend when the shown memory says "dry" minus when it says "icy", computed
    separately for icy and dry road and averaged over the two. Measured with the memory SHUFFLED, so
    what is shown is independent of which bend it is. Pooling over bends lets crashes dominate: a
    recovery's minimum speed is 0, so a driver that crashes on icy bends the memory calls dry scores
    negative; see the notes in docs/results/study/."""
    by = {}
    for r in shuffled["races"]:
        for b in r["bends"]:
            if b["lap"] >= 2 and b["valid"] and b.get("min_speed") is not None:
                by.setdefault((b["icy"], memory_said_icy(b)), []).append(b["min_speed"])
    diffs = [statistics.fmean(by[(road, False)]) - statistics.fmean(by[(road, True)])
             for road in (False, True) if by.get((road, False)) and by.get((road, True))]
    return statistics.fmean(diffs) if diffs else None
