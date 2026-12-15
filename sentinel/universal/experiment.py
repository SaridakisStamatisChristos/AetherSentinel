"""Cross-world transfer, negative-transfer controls and novel interface tests."""
import argparse
import hashlib
import json
from statistics import mean
from .agent import CognitiveAgent, interact
from .checkpoint import dump_agent,load_agent
from .worlds import Bandit,Delayed,Chain,Switchboard

MODES=("persistent","no_transfer","random")


def suite(seed):
    # All environment construction is outside the cognitive agent.
    return (("source",lambda:Bandit(seed+11),800),
            ("related",lambda:Bandit(seed+23),300),
            ("reversed",lambda:Bandit(seed+37,reversed=True),600),
            ("delayed",lambda:Delayed(seed+47),1200),
            ("chain",lambda:Chain(seed+59),900),
            ("novel_actions",lambda:Switchboard(seed+71),600),
            ("null",lambda:Bandit(seed+83,null=True),400))


def summarize(rows):
    return {"reward":mean(x["reward"] for x in rows),
            "brier":mean((x["prediction"]-x["reward"])**2 for x in rows),
            "transfer_weight":mean(x["transfer_weight"] for x in rows),
            "depth_counts":[sum(x["depth"]==d for x in rows) for d in (0,1,2)],
            "randomized":sum(x["exploration"]=="randomized" for x in rows),
            "curiosity":sum(x["exploration"]=="curiosity" for x in rows)}


def run(seed):
    result={}
    for mode in MODES:
        a=CognitiveAgent(seed+100003,transfer=mode=="persistent",
                         random_policy=mode=="random")
        records={}
        for name,factory,steps in suite(seed):
            rows=interact(a,factory(),steps)
            records[name]={"first":summarize(rows[:min(50,steps)]),
                           "last":summarize(rows[-steps//2:]),
                           "all":summarize(rows)}
        snapshot=dump_agent(a)
        restored=load_agent(snapshot)
        left=interact(a,Switchboard(seed+113),80)
        right=interact(restored,Switchboard(seed+113),80)
        result[mode]={"worlds":records,"exact_resume":left==right and dump_agent(a)==dump_agent(restored),
                      "checkpoint_sha256":hashlib.sha256(snapshot).hexdigest(),
                      "bank_size":len(a.bank.events),"steps":a.steps}
    return result


def experiment(seeds=4,offset=0):
    if type(seeds) is not int or not 1<=seeds<=64:
        raise ValueError("invalid seed count")
    rows=[{"seed":s,"modes":run(s)} for s in range(offset,offset+seeds)]
    summary={name:{mode:{part:{metric:mean(r["modes"][mode]["worlds"][name][part][metric] for r in rows)
                              for metric in ("reward","brier","transfer_weight")}
                        for part in ("first","last","all")}
                   for mode in MODES}
             for name,_,_ in suite(offset)}
    return {"schema":1,"seeds":seeds,"seed_offset":offset,"rows":rows,"summary":summary,
            "all_resumes_exact":all(r["modes"][m]["exact_resume"] for r in rows for m in MODES)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=4)
    p.add_argument("--seed-offset",type=int,default=0)
    a=p.parse_args()
    print(json.dumps(experiment(a.seeds,a.seed_offset),sort_keys=True,allow_nan=False))
