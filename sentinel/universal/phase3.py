"""Prequential representation competition and held-out relational transfer."""
import argparse
import json
from statistics import mean
from .relational import RepresentationAgent,run_scenes
from .relational_worlds import RelationalChoice,RelationalSequence

ARMS={"adaptive":("exact","relational","compositional"),
      "exact":("exact",),"relational":("relational",),"compositional":("compositional",)}
VIEWS=("exact","relational","compositional")


def summary(rows):
    return {"reward":mean(x["reward"] for x in rows),
            "brier":mean((x["prediction"]-x["reward"])**2 for x in rows),
            "transfer_weight":mean(x["transfer_weight"] for x in rows),
            "view_counts":{v:sum(x["view"]==v for x in rows) for v in VIEWS}}


def suite(seed):
    return (("source",lambda:RelationalChoice(seed+11),500),
            ("renamed",lambda:RelationalChoice(seed+23,variant="renamed"),250),
            ("distractors",lambda:RelationalChoice(seed+37,variant="distractors"),350),
            ("drift",lambda:RelationalChoice(seed+47,variant="linked",switch_at=300),600),
            ("sequence",lambda:RelationalSequence(seed+59),600),
            ("null",lambda:RelationalChoice(seed+71,variant="renamed",null=True),300))


def run(seed):
    results={}
    for mode,views in (*ARMS.items(),("no_transfer",ARMS["adaptive"])):
        agent=RepresentationAgent(seed+100003,views=views,transfer=mode!="no_transfer")
        record={}
        for name,factory,n in suite(seed):
            rows=run_scenes(agent,factory(),n)
            record[name]={"first":summary(rows[:50]),"last":summary(rows[-n//2:]),
                          "all":summary(rows),"rows":rows}
        results[mode]=record
    return results


def experiment(seeds=4,offset=0):
    if type(seeds) is not int or not 1<=seeds<=64:
        raise ValueError("invalid seed count")
    rows=[{"seed":s,"arms":run(s)} for s in range(offset,offset+seeds)]
    summary_rows={name:{mode:{part:{metric:mean(r["arms"][mode][name][part][metric] for r in rows)
                                   for metric in ("reward","brier","transfer_weight")}
                               for part in ("first","last","all")}
                        for mode in (*ARMS,"no_transfer")} for name,_,_ in suite(offset)}
    return {"schema":1,"seeds":seeds,"seed_offset":offset,"rows":rows,"summary":summary_rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=4)
    p.add_argument("--seed-offset",type=int,default=0)
    a=p.parse_args()
    print(json.dumps(experiment(a.seeds,a.seed_offset),sort_keys=True,allow_nan=False))
