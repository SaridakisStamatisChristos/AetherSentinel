"""Temporal learning, memory ablation and randomized causal confirmation."""
import argparse
import json
from statistics import mean
from .temporal import DelayedWorld, TemporalLearner, episodes
from .causal import causal_experiment


def summarize(rows):
    return {"reward": mean(r.reward for r in rows),
            "initial_brier": mean((r.initial_prediction-r.reward)**2 for r in rows),
            "terminal_brier": mean((r.terminal_prediction-r.reward)**2 for r in rows)}


def experiment(count=3000, seeds=20):
    if count < 2 or not 1 <= seeds <= 10000:
        raise ValueError("invalid experiment size")
    result = {}
    for null in (False, True):
        rows = []
        for seed in range(seeds):
            a = episodes(DelayedWorld(seed, null=null), TemporalLearner(seed+10000), count)
            b = episodes(DelayedWorld(seed, null=null), TemporalLearner(seed+10000, depth=0), count)
            rows.append({"seed": seed, "temporal": summarize(a[count//2:]),
                         "memoryless": summarize(b[count//2:]),
                         "causal": causal_experiment(seed+20000, null=null)})
        result["null" if null else "structured"] = {
            "rows": rows,
            "reward_advantage": mean(r["temporal"]["reward"]-r["memoryless"]["reward"] for r in rows),
            "terminal_brier_improvement": mean(r["memoryless"]["terminal_brier"]-
                                               r["temporal"]["terminal_brier"] for r in rows),
            "confirmed": sum(r["causal"]["confirmed"] for r in rows)}
    return {"episodes": count, "seeds": seeds, "worlds": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(experiment(args.episodes, args.seeds), indent=2, sort_keys=True))
