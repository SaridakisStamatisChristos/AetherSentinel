"""Active-state continuity and bounded planning accounting."""
import argparse
import hashlib
import json
from .active_checkpoint import ActiveSession,dump,load
from .integrated import IntegratedAgent
from .relational_worlds import RelationalChoice,RelationalSequence
from .ecology import CognitiveEcology,Config,MODES


def resume(obj,steps):
    data=dump(obj)
    restored=load(data)
    before=dump(restored)==data
    a=obj.advance(steps)
    b=restored.advance(steps)
    return {"roundtrip":before,"trace_exact":a==b,"state_exact":dump(obj)==dump(restored),
            "bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}


def run(seed):
    results={}
    for name,world in (("choice",RelationalChoice(seed,switch_at=300)),
                       ("sequence",RelationalSequence(seed+1))):
        s=ActiveSession(IntegratedAgent(seed+20,probe_rate=0.5),world)
        s.advance(250)
        s.decide()
        results[name]=resume(s,200)
        results[name]["planning_expansions"]=sum(m.plan_expansions for m in s.agent.models.values())
    for mode in MODES:
        e=CognitiveEcology(seed,Config(switch_at=30,bootstrap=48,capacity=8),mode)
        e.advance(30)
        results[mode]=resume(e,40)
    return results


def experiment(seeds=4,offset=0):
    if type(seeds) is not int or not 1<=seeds<=64:
        raise ValueError("invalid seeds")
    rows=[{"seed":s,"results":run(s)} for s in range(offset,offset+seeds)]
    exact=all(x["roundtrip"] and x["trace_exact"] and x["state_exact"]
              for r in rows for x in r["results"].values())
    return {"schema":1,"seeds":seeds,"seed_offset":offset,"rows":rows,"all_exact":exact}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=4)
    p.add_argument("--seed-offset",type=int,default=0)
    a=p.parse_args()
    print(json.dumps(experiment(a.seeds,a.seed_offset),sort_keys=True,allow_nan=False))
