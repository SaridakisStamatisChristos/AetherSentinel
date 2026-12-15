"""Resource ecology experiments, demographic controls and exact recovery."""
import argparse
import hashlib
import json
from statistics import mean

from .ecology import Config, Ecology, MODES
from .ecology_checkpoint import dump_ecology, load_ecology


def summarize(rows):
    actions=[a for r in rows for a in r["actions"]]
    return {"final_population":rows[-1]["population"],
            "extinct":rows[-1]["population"]==0,
            "mean_population":mean(r["population"] for r in rows),
            "births":sum(len(r["births"]) for r in rows),
            "deaths":sum(len(r["deaths"]) for r in rows),
            "probes":sum(a["probe"] for a in actions),
            "interactions":len(actions),
            "harvest":sum(a["harvest"] for a in actions),
            "brier":mean((a["prediction"]-a["outcome"])**2 for a in actions) if actions else None,
            "max_genotypes":max(r["genotypes"] for r in rows),
            "all_energy_balanced":all(r["energy_before"]+r["regenerated"]-r["spent"]==r["energy_after"]
                                      for r in rows)}


def run(seed,steps=200,*,null=False,scarce=False):
    if steps<4:
        raise ValueError("need at least four ticks")
    c=Config(switch_at=steps//2,null=null,regeneration=1 if scarce else 6)
    result={}
    for mode in MODES:
        e=Ecology(seed,c,mode)
        first=e.advance(steps//2)
        data=dump_ecology(e)
        restored=load_ecology(data)
        later=e.advance(steps-steps//2)
        other=restored.advance(steps-steps//2)
        result[mode]={"before":summarize(first),"after":summarize(later),
                      "total":summarize(first+later),
                      "exact_replay":later==other and dump_ecology(e)==dump_ecology(restored),
                      "checkpoint_sha256":hashlib.sha256(data).hexdigest(),
                      "trace":first+later}
    return result


def experiment(seeds=8,steps=200,seed_offset=0):
    if not 1<=seeds<=128:
        raise ValueError("invalid seed count")
    rows=[{"seed":s,"structured":run(s,steps),"null":run(s,steps,null=True),
           "scarce":run(s,steps,scarce=True)} for s in range(seed_offset,seed_offset+seeds)]
    summary={}
    for condition in ("structured","null","scarce"):
        summary[condition]={mode:{
            "extinctions":sum(r[condition][mode]["total"]["extinct"] for r in rows),
            "mean_final_population":mean(r[condition][mode]["total"]["final_population"] for r in rows),
            "mean_births":mean(r[condition][mode]["total"]["births"] for r in rows),
            "mean_deaths":mean(r[condition][mode]["total"]["deaths"] for r in rows),
            "mean_harvest":mean(r[condition][mode]["total"]["harvest"] for r in rows),
            "all_replays_exact":all(r[condition][mode]["exact_replay"] for r in rows)}
            for mode in MODES}
    return {"seeds":seeds,"seed_offset":seed_offset,"steps":steps,"summary":summary,"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=8)
    p.add_argument("--steps",type=int,default=200)
    p.add_argument("--seed-offset",type=int,default=0)
    a=p.parse_args()
    print(json.dumps(experiment(a.seeds,a.steps,a.seed_offset),sort_keys=True,allow_nan=False))
