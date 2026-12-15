"""Paired experimental controls with raw seed-level metrics."""
from statistics import mean
from .core import Learner, RandomBaseline, World, run


def summarize(trace):
    return {"reward": mean(s.reward for s in trace), "brier": mean(s.brier for s in trace)}


def experiment(steps: int = 2000, seeds: int = 20) -> dict:
    if steps < 2 or seeds < 1:
        raise ValueError("need at least two steps and one seed")
    results = {}
    for null in (False, True):
        rows = []
        for seed in range(seeds):
            a = run(World(seed, null=null), Learner(seed + 100000), steps)
            b = run(World(seed, null=null), RandomBaseline(seed + 200000), steps)
            rows.append({"seed": seed, "learner": summarize(a[steps // 2:]),
                         "baseline": summarize(b[steps // 2:])})
        results["null" if null else "structured"] = {
            "rows": rows,
            "reward_advantage": mean(r["learner"]["reward"] - r["baseline"]["reward"] for r in rows),
            "brier_improvement": mean(r["baseline"]["brier"] - r["learner"]["brier"] for r in rows),
        }
    return {"steps": steps, "seeds": seeds, "evaluation": "second_half_prequential",
            "worlds": results}
