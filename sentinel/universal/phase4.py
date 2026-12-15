"""Causal and structural integration ablation on common experience streams."""
import argparse
import json
from statistics import mean
from .integrated import IntegratedAgent,run_integrated
from .relational_worlds import RelationalChoice,RelationalSequence

ARMS={"integrated":(True,True),"no_causal":(False,True),
      "no_evolution":(True,False),"neither":(False,False)}


def suite(seed):
    return (("source",lambda:RelationalChoice(seed+11),1400),
            ("renamed",lambda:RelationalChoice(seed+23,variant="renamed"),1000),
            ("drift",lambda:RelationalChoice(seed+37,switch_at=800),1600),
            ("sequence",lambda:RelationalSequence(seed+47),800),
            ("null",lambda:RelationalChoice(seed+59,null=True),1400))


def summary(rows):
    return {"reward":mean(x["reward"] for x in rows),
            "brier":mean((x["prediction"]-x["reward"])**2 for x in rows)}


def run(seed):
    result={}
    for mode,(causal,evolution) in ARMS.items():
        a=IntegratedAgent(seed+100003,causal=causal,evolution=evolution)
        worlds={}
        for name,factory,n in suite(seed):
            rows,evidence=run_integrated(a,factory(),n)
            worlds[name]={"first":summary(rows[:100]),"last":summary(rows[-n//2:]),
                          "all":summary(rows),"rows":rows,"evidence":evidence}
        result[mode]=worlds
    return result


def experiment(seeds=4,offset=0):
    if type(seeds) is not int or not 1<=seeds<=64:
        raise ValueError("invalid seed count")
    rows=[{"seed":s,"arms":run(s)} for s in range(offset,offset+seeds)]
    summary_rows={name:{mode:{
        "reward":mean(r["arms"][mode][name]["all"]["reward"] for r in rows),
        "last_reward":mean(r["arms"][mode][name]["last"]["reward"] for r in rows),
        "brier":mean(r["arms"][mode][name]["all"]["brier"] for r in rows),
        "confirmed":sum(sum(c["confirmed"] for c in r["arms"][mode][name]["evidence"]["contrasts"]) for r in rows),
        "overrides":sum(r["arms"][mode][name]["evidence"]["overrides"] for r in rows),
        "promotions":sum(r["arms"][mode][name]["evidence"]["promotions"] for r in rows)}
        for mode in ARMS} for name,_,_ in suite(offset)}
    return {"schema":1,"seeds":seeds,"seed_offset":offset,"rows":rows,"summary":summary_rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=4)
    p.add_argument("--seed-offset",type=int,default=0)
    a=p.parse_args()
    print(json.dumps(experiment(a.seeds,a.seed_offset),sort_keys=True,allow_nan=False))
