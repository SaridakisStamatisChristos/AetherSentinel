"""Prospective mixed-interface and whole-lifetime experiments."""
import argparse
import hashlib
import json
from statistics import mean
from .bridge import SceneBridge
from .worlds import Bandit,Delayed,Switchboard
from .relational_worlds import RelationalChoice,RelationalSequence
from .challenge_worlds import DirectedRoute,HiddenChoice,Conjunction
from .integrated import IntegratedAgent,run_integrated
from .ecology import CognitiveEcology,Config,SoloWorld
from .active_checkpoint import dump,load

ARMS=("persistent","memory_disabled","random")


def suite(seed):
    return (("bandit",lambda:SceneBridge(Bandit(seed+11)),400),
            ("relational",lambda:RelationalChoice(seed+23),400),
            ("renamed",lambda:RelationalChoice(seed+37,variant="renamed"),250),
            ("reversed",lambda:SceneBridge(Bandit(seed+47,reversed=True)),400),
            ("route",lambda:SceneBridge(DirectedRoute(seed+59)),800),
            ("conjunction",lambda:Conjunction(seed+71),500),
            ("delayed",lambda:SceneBridge(Delayed(seed+83)),600),
            ("sequence",lambda:RelationalSequence(seed+97),600),
            ("fractional",lambda:SceneBridge(Switchboard(seed+101)),400),
            ("hidden",lambda:SceneBridge(HiddenChoice(seed+113)),600))


def report(rows):
    return {"reward":mean(x["reward"] for x in rows),
            "brier":mean((x["prediction"]-x["reward"])**2 for x in rows)}


def run(seed):
    arms={}
    for mode in ARMS:
        a=IntegratedAgent(seed+100003,transfer=mode=="persistent",
                          causal=mode!="random",evolution=mode!="random",
                          probe_rate=1 if mode=="random" else 0.2)
        stages={}
        for name,factory,n in suite(seed):
            before=a.tick
            rows,evidence=run_integrated(a,factory(),n)
            stages[name]={"first":report(rows[:50]),"last":report(rows[-n//2:]),
                          "all":report(rows),"rows":rows,"evidence":evidence,
                          "start_tick":before,"end_tick":a.tick,
                          "model_steps":{v:m.steps for v,m in a.models.items()}}
        arms[mode]=stages
    return arms


def lifetime(seed):
    # This additional integration test is not a population superiority trial.
    # The founder is the exact same live object throughout the entry boundary.
    a=IntegratedAgent(seed+200003,probe_rate=0.2)
    run_integrated(a,SceneBridge(Bandit(seed+1)),120)
    run_integrated(a,SoloWorld(seed+2),160)
    before=a.tick
    bank_sizes={v:len(m.bank.events) for v,m in a.models.items()}
    e=CognitiveEcology(seed,Config(founders=2,capacity=4,bootstrap=0,
                                  initial_energy=80,switch_at=40),
                       founder_agents={0:a})
    same=e.members[0].agent is a
    first=e.advance(40)
    data=dump(e)
    other=load(data)
    second=e.advance(40)
    replay=second==other.advance(40) and dump(e)==dump(other)
    alive=0 in e.members
    after=a.tick
    # Retire the simulation at its boundary. Do not revive a dead founder.
    for member in e.members.values():
        member.agent.end()
    if alive:
        rows,_=run_integrated(a,Conjunction(seed+3),120)
        final=report(rows)
    else:
        final=None
    return {"same_object_on_entry":same,"founder_survived":alive,
            "entry_tick":before,"exit_tick":after,"final_tick":a.tick,
            "initial_bank_sizes":bank_sizes,"post_ecology":final,
            "exact_replay":replay,"snapshot_sha256":hashlib.sha256(data).hexdigest(),
            "balanced":all(r["energy_before"]+r["regenerated"]-r["spent"]==r["energy_after"]
                           for r in first+second)}


def experiment(seeds=4,offset=0):
    if type(seeds) is not int or not 1<=seeds<=64:
        raise ValueError("invalid seed count")
    rows=[{"seed":s,"arms":run(s),"lifetime":lifetime(s)} for s in range(offset,offset+seeds)]
    summary={name:{mode:{part:{metric:mean(r["arms"][mode][name][part][metric] for r in rows)
                              for metric in ("reward","brier")}
                        for part in ("first","last","all")}
                   for mode in ARMS} for name,_,_ in suite(offset)}
    return {"schema":1,"seeds":seeds,"seed_offset":offset,"rows":rows,"summary":summary,
            "all_lifetimes_exact":all(r["lifetime"]["exact_replay"] and r["lifetime"]["balanced"]
                                     and r["lifetime"]["same_object_on_entry"] for r in rows)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=4)
    p.add_argument("--seed-offset",type=int,default=0)
    a=p.parse_args()
    print(json.dumps(experiment(a.seeds,a.seed_offset),sort_keys=True,allow_nan=False))
