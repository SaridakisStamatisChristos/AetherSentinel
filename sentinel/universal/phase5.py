"""Unified cognitive ecology: communication and inheritance ablations."""
import argparse
import json
from statistics import mean
from .ecology import CognitiveEcology,Config,MODES


def summarize(rows):
    interactions=[x for r in rows for x in r["interactions"]]
    social=[x for x in interactions if x["kind"]=="social"]
    solo=[x for x in interactions if x["kind"]=="solo"]
    return {"population":rows[-1]["population"],"extinct":rows[-1]["population"]==0,
            "births":sum(len(r["births"]) for r in rows),"deaths":sum(len(r["deaths"]) for r in rows),
            "harvest":sum(x["harvest"] for x in interactions),
            "interactions":len(interactions),"social_interactions":len(social),
            "social_success":mean(x["success"] for x in social) if social else None,
            "solo_success":mean(x["success"] for x in solo) if solo else None,
            "promotions":sum(f["promotion"] for x in interactions for f in x["feedback"]),
            "inherited_events":sum(b["inherited_events"] for r in rows for b in r["births"]),
            "balanced":all(r["energy_before"]+r["regenerated"]-r["spent"]==r["energy_after"] for r in rows)}


def run(seed,steps=300,*,null=False,scarce=False):
    if type(steps) is not int or steps<4:
        raise ValueError("invalid length")
    config=Config(switch_at=steps//2,null=null,regeneration=2 if scarce else 8)
    result={}
    for mode in MODES:
        e=CognitiveEcology(seed,config,mode)
        rows=e.advance(steps)
        result[mode]={"before":summarize(rows[:steps//2]),"after":summarize(rows[steps//2:]),
                      "all":summarize(rows),"rows":rows}
    return result


def experiment(seeds=4,offset=0,steps=300):
    if type(seeds) is not int or not 1<=seeds<=64:
        raise ValueError("invalid seed count")
    rows=[{"seed":s,"structured":run(s,steps),"null":run(s,steps,null=True),
           "scarce":run(s,steps,scarce=True)} for s in range(offset,offset+seeds)]
    summary={}
    for condition in ("structured","null","scarce"):
        summary[condition]={}
        for mode in MODES:
            records=[r[condition][mode]["all"] for r in rows]
            social=[x["social_success"] for x in records if x["social_success"] is not None]
            summary[condition][mode]={"extinctions":sum(x["extinct"] for x in records),
                "mean_population":mean(x["population"] for x in records),
                "mean_births":mean(x["births"] for x in records),
                "mean_harvest":mean(x["harvest"] for x in records),
                "mean_social_success":mean(social) if social else None,
                "social_seeds":len(social),"promotions":sum(x["promotions"] for x in records),
                "all_balanced":all(x["balanced"] for x in records)}
    return {"schema":1,"seeds":seeds,"seed_offset":offset,"steps":steps,"rows":rows,"summary":summary}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=4)
    p.add_argument("--seed-offset",type=int,default=0)
    p.add_argument("--steps",type=int,default=300)
    a=p.parse_args()
    print(json.dumps(experiment(a.seeds,a.seed_offset,a.steps),sort_keys=True,allow_nan=False))
