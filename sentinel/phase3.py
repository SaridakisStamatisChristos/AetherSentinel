"""Frozen holdout evaluation of exploration, abstraction and self-estimates."""
import argparse
import json
from statistics import mean
from .curiosity import DiscoveryWorld, Explorer, explore
from .representation import AliasWorld, Representation


def evaluate_estimates(world, estimates, repetitions=100):
    """Fixed predictions; holdout samples never enter training."""
    errors, decisions = [], []
    bins = {i: [] for i in range(10)}
    for channel, e in enumerate(estimates):
        for _ in range(repetitions):
            bit = world.sample(channel)
            errors.append((e.probability-bit)**2)
            predicted = int(e.probability >= 0.5)
            correct = int(predicted == bit)
            bins[min(9, int(e.confidence*10))].append((e.confidence, correct))
            if e.decision() is not None:
                decisions.append(correct)
    ece = sum(len(b)/len(errors)*abs(mean(x[0] for x in b)-mean(x[1] for x in b))
              for b in bins.values() if b)
    return {"brier": mean(errors), "coverage": len(decisions)/len(errors),
            "selective_accuracy": mean(decisions) if decisions else None,
            "ece": ece}


def discovery(seed, steps, misspecified=False):
    results = {}
    for strategy in ("information", "surprise", "uniform"):
        world = DiscoveryWorld(seed, misspecified=misspecified)
        agent = Explorer(world.channels, seed+10000, strategy)
        estimates = explore(world, agent, steps)
        # Fresh world with the same channel mapping but independently seeded draws
        # are not needed: the next unused draws are iid conditional on that mapping.
        scores = evaluate_estimates(world, estimates)
        results[strategy] = dict(scores,
            mean_information_gain=mean(e.information_gain for e in estimates),
            mean_noise=mean(e.expected_noise for e in estimates),
            visits=[b.count for b in agent.beliefs])
    return results


def abstraction(seed):
    w = AliasWorld(seed)
    m = Representation(w.dataset(seed+10000, 24))
    holdout = w.dataset(seed+20000, 200)
    return {"clusters": len(m.clusters),
            "pooled_brier": mean((m.predict(x.token,x.action)-x.bit)**2 for x in holdout),
            "raw_brier": mean((m.predict(x.token,x.action,pooled=False)-x.bit)**2 for x in holdout)}


def experiment(seeds=20, steps=240):
    if seeds < 1 or steps < 1:
        raise ValueError("positive seeds and steps required")
    rows = [{"seed": s, "matched": discovery(s,steps), "misspecified": discovery(s,steps,True),
             "abstraction": abstraction(s)} for s in range(seeds)]
    summary = {}
    for condition in ("matched","misspecified"):
        summary[condition] = {strategy: {
            metric: mean(r[condition][strategy][metric] for r in rows)
            for metric in ("brier","coverage","ece","mean_information_gain","mean_noise")}
            for strategy in ("information","surprise","uniform")}
    summary["abstraction"] = {metric: mean(r["abstraction"][metric] for r in rows)
                              for metric in ("clusters","pooled_brier","raw_brier")}
    return {"seeds": seeds, "steps": steps, "rows": rows, "summary": summary}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=20)
    p.add_argument("--steps",type=int,default=240)
    a = p.parse_args()
    print(json.dumps(experiment(a.seeds,a.steps),indent=2,sort_keys=True,allow_nan=False))
