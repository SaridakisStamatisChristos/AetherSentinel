"""Shared-world integration, module ablation and out-of-sample deployment."""
import argparse
import json
from statistics import mean
from .integration import IntegratedWorld, IntegratedOrganism, RandomPolicy, collect, deploy


def run(seed, *, null=False, size=8, train=1600, confirmation=2400, test=1000):
    a = collect(IntegratedWorld(seed,seed+100000,null=null,size=size),seed+200000,train)
    b = collect(IntegratedWorld(seed,seed+300000,null=null,size=size),seed+400000,confirmation)
    organism = IntegratedOrganism(a,b,seed+500000)
    results = {}
    for mode in ("integrated","no_causal","founder","planner","random"):
        policy = RandomPolicy(seed+600000) if mode=="random" else organism.policy(seed+600000,mode)
        results[mode] = deploy(IntegratedWorld(seed,seed+700000,null=null,size=size),policy,test)
    return {"clusters":len(organism.abstraction.model.clusters),
            "codes":organism.abstraction.codes,"causal":organism.causal_result,
            "genome":organism.genome.nodes,"founder":organism.founder.nodes,
            "lineage":organism.lineage,"results":results}


def experiment(seeds=12,seed_offset=0):
    if seeds < 1:
        raise ValueError("positive seed count required")
    rows = [{"seed":s,"structured":run(s),"null":run(s,null=True),
             "larger":run(s,size=16)} for s in range(seed_offset,seed_offset+seeds)]
    summary = {}
    for condition in ("structured","null","larger"):
        summary[condition] = {
            "confirmed":sum(r[condition]["causal"]["confirmed"] for r in rows),
            "policies":{mode:{metric:mean(r[condition]["results"][mode][metric] for r in rows)
                              for metric in ("reward","brier","overrides")}
                        for mode in ("integrated","no_causal","founder","planner","random")}}
    return {"seeds":seeds,"seed_offset":seed_offset,"rows":rows,"summary":summary}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=12)
    p.add_argument("--seed-offset",type=int,default=0)
    a=p.parse_args()
    print(json.dumps(experiment(a.seeds,a.seed_offset),sort_keys=True,allow_nan=False))
