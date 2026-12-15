"""Matched-budget model-based planning and controller evolution."""
import argparse
import json
from statistics import mean
from .planning import ChainWorld, collect, evaluate
from .evolution import search


def planning(seed, *, null=False):
    model = collect(ChainWorld(seed,null=null),seed+10000,600)
    result = {}
    for name,horizon in (("planning",8),("myopic",1),("random",0)):
        rows = evaluate(ChainWorld(seed,null=null),model,seed+20000,horizon=horizon)
        result[name] = {"success":mean(r["success"] for r in rows),
                        "steps":mean(r["steps"] for r in rows)}
    return result


def experiment(seeds=12):
    if seeds < 1:
        raise ValueError("positive seed count required")
    rows = []
    for seed in range(seeds):
        rows.append({"seed":seed,"planning":planning(seed),"null":planning(seed,null=True),
                     "evolved":search(seed),"random_search":search(seed,control=True)})
    summary = {condition:{agent:mean(r[condition][agent]["success"] for r in rows)
                          for agent in ("planning","myopic","random")}
               for condition in ("planning","null")}
    summary["evolution"] = {agent:{metric:mean(r[agent][metric] for r in rows)
                                    for metric in ("holdout","train","nodes","evaluations")}
                            for agent in ("evolved","random_search")}
    return {"seeds":seeds,"rows":rows,"summary":summary}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=12)
    a = p.parse_args()
    print(json.dumps(experiment(a.seeds),sort_keys=True,allow_nan=False))
